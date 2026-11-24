"""
=========================================================================================
MODULE: cli.commands.promote
=========================================================================================
ARCHITECTURAL ROLE:
  Promotes explicitly selected `(substance, receptor_frame, mode_index)` docked poses
  from the 3NF `docked_poses` cache into physical `SubstanceState`, `Pose(origin='docked')`,
  and `System(state='raw')` records ready for `sbdd md-setup` and MD simulations.
  Automatically inherits structural binding-site cofactors and ions from the target frame.
=========================================================================================
"""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from rdkit import Chem
from rich.console import Console
from sqlalchemy.orm import Session
from core.chem.formats.sdf import write_v2000_sdf
from core.chem.identity import get_microstate_identity
from core.db import (
    DockedPose,
    DockingRun,
    DockingRunPose,
    Pose,
    ReceptorFrame,
    Substance,
    SubstanceState,
    System,
    get_session,
    resolve_frame_structural_poses,
)

console: Final[Console] = Console()


@dataclass(frozen=True)
class PromoteSpec:
    """Validated specification for promoting one docked pose into an MD System."""

    substance: str
    frame: str
    mode: int
    system_name: str | None


def _parse_promote_csv(csv_path: Path) -> list[PromoteSpec]:
    """Reads a CSV/TSV manifest with required columns `substance,frame,mode` and optional `name`."""
    if not csv_path.exists():
        raise FileNotFoundError(f"FATAL: Promotion manifest not found: {csv_path}")
    delimiter = "\t" if csv_path.suffix.lower() == ".tsv" else ","
    specs: list[PromoteSpec] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        if reader.fieldnames is None:
            raise ValueError(f"FATAL: Empty promotion manifest: {csv_path}")
        required = {"substance", "frame", "mode"}
        missing = sorted(required - {f.strip() for f in reader.fieldnames})
        if missing:
            raise ValueError(
                f"FATAL: Promotion manifest {csv_path} is missing required column(s): {missing}"
            )
        for line_no, raw_row in enumerate(reader, start=2):
            row = {k.strip(): (v.strip() if v is not None else "") for k, v in raw_row.items() if k is not None}
            sub_val = row["substance"]
            frame_val = row["frame"]
            mode_raw = row["mode"]
            if not sub_val or not frame_val or not mode_raw:
                raise ValueError(
                    f"FATAL: Empty substance/frame/mode on line {line_no} of {csv_path}!"
                )
            mode_int = int(mode_raw)
            if mode_int < 1:
                raise ValueError(
                    f"FATAL: mode must be >= 1 on line {line_no} of {csv_path}, got {mode_int}!"
                )
            custom_name = row["name"] if ("name" in row and row["name"]) else None
            specs.append(
                PromoteSpec(
                    substance=sub_val,
                    frame=frame_val,
                    mode=mode_int,
                    system_name=custom_name,
                )
            )
    if not specs:
        raise ValueError(f"FATAL: No promotion rows found in {csv_path}!")
    return specs


def _resolve_docked_pose(
    session: Session,
    frame: ReceptorFrame,
    sub: Substance,
    mode_index: int,
    run_name: str | None,
) -> DockedPose:
    """Resolves a unique cached `DockedPose` for `(frame, substance, mode_index)` fail-fast."""
    query = session.query(DockedPose).filter(
        DockedPose.receptor_frame_id == frame.id,
        DockedPose.substance_id == sub.id,
        DockedPose.engine == "unidock",
        DockedPose.mode_index == mode_index,
    )
    if run_name is not None:
        run_obj = session.query(DockingRun).filter_by(name=run_name).first()
        if run_obj is None:
            raise ValueError(f"FATAL: DockingRun '{run_name}' not found in database!")
        query = query.join(
            DockingRunPose, DockingRunPose.docked_pose_id == DockedPose.id
        ).filter(DockingRunPose.docking_run_id == run_obj.id)

    matches = query.order_by(DockedPose.created_at.desc()).all()
    if not matches:
        scope = f" in run '{run_name}'" if run_name is not None else ""
        raise ValueError(
            f"FATAL: No Uni-Dock DockedPose found for substance '{sub.name}' in frame "
            f"'{frame.name}' at mode {mode_index}{scope}!"
        )
    distinct_hashes = sorted({dp.param_hash for dp in matches})
    if len(distinct_hashes) > 1 and run_name is None:
        raise ValueError(
            f"FATAL: Multiple cached param_hashes ({distinct_hashes}) exist for "
            f"({frame.name}, {sub.name}, mode={mode_index})! Specify --run explicitly."
        )
    return matches[0]


def _extract_mode_mol(sdf_path: Path, mode_index: int) -> Chem.Mol:
    """Extracts the 1-based `mode_index` conformer from a multi-mode cache SDF fail-fast."""
    if not sdf_path.exists() or sdf_path.stat().st_size == 0:
        raise FileNotFoundError(f"FATAL: Cached pose SDF missing on disk: {sdf_path}")
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
    for idx, mol in enumerate(suppl, start=1):
        if idx == mode_index:
            if mol is None:
                raise ValueError(
                    f"FATAL: Corrupted molecule record at mode {mode_index} in {sdf_path}!"
                )
            if not any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
                raise ValueError(
                    f"FATAL: Mode {mode_index} in {sdf_path} lacks explicit hydrogens!"
                )
            return mol
    raise IndexError(
        f"FATAL: Requested mode {mode_index} exceeds available records in {sdf_path}!"
    )


def _promote_single_spec(
    session: Session,
    cwd: Path,
    spec: PromoteSpec,
    run_name: str | None,
    force: bool,
) -> tuple[str, str, int, float | None]:
    """Promotes one `PromoteSpec` into `SubstanceState`, `Pose`, and `System(state='raw')`."""
    sub = (
        session.query(Substance)
        .filter((Substance.name == spec.substance) | (Substance.inchikey == spec.substance))
        .first()
    )
    if sub is None:
        raise ValueError(f"FATAL: Substance '{spec.substance}' not found in database!")

    frame = session.query(ReceptorFrame).filter_by(name=spec.frame).first()
    if frame is None:
        raise ValueError(f"FATAL: ReceptorFrame '{spec.frame}' not found in database!")
    if frame.state != "ready":
        raise ValueError(
            f"FATAL: ReceptorFrame '{frame.name}' is in state '{frame.state}' (expected 'ready')!"
        )

    dp = _resolve_docked_pose(session, frame, sub, spec.mode, run_name)
    mol = _extract_mode_mol(Path(dp.path_sdf).resolve(), spec.mode)

    _, _, _, state_hash, iso_smiles, formal_charge = get_microstate_identity(mol)
    sub_base = cwd / "substances" / sub.inchikey[:2] / sub.inchikey

    st_obj = (
        session.query(SubstanceState)
        .filter_by(substance_id=sub.id, state_hash=state_hash)
        .first()
    )
    if st_obj is None:
        state_sdf = (sub_base / "states" / state_hash / f"{sub.res_name}_state.sdf").resolve()
        write_v2000_sdf(state_sdf, [mol])
        st_obj = SubstanceState(
            substance_id=sub.id,
            state_hash=state_hash,
            isomeric_smiles=iso_smiles,
            formal_charge=formal_charge,
            state="raw",
            path_sdf=str(state_sdf),
        )
        session.add(st_obj)
        session.flush()
    elif not st_obj.path_sdf or not Path(st_obj.path_sdf).exists():
        state_sdf = (sub_base / "states" / state_hash / f"{sub.res_name}_state.sdf").resolve()
        write_v2000_sdf(state_sdf, [mol])
        st_obj.path_sdf = str(state_sdf)

    dp.substance_state_id = st_obj.id

    pose_name = f"{frame.name}_{sub.name}_m{spec.mode}_docked"
    pose_sdf = (sub_base / "poses" / pose_name / f"{sub.res_name}_pose.sdf").resolve()
    write_v2000_sdf(pose_sdf, [mol])

    pose_obj = session.query(Pose).filter_by(name=pose_name).first()
    if pose_obj is None:
        pose_obj = Pose(
            substance_state_id=st_obj.id,
            receptor_frame_id=frame.id,
            name=pose_name,
            res_name=sub.res_name,
            origin="docked",
            state="ready",
            path=str(pose_sdf),
            path_sdf=str(pose_sdf),
            path_mae=None,
        )
        session.add(pose_obj)
        session.flush()
    else:
        pose_obj.substance_state_id = st_obj.id
        pose_obj.path = str(pose_sdf)
        pose_obj.path_sdf = str(pose_sdf)
        pose_obj.state = "ready"

    sys_name = spec.system_name if spec.system_name is not None else f"{frame.name}_{sub.name}"
    ex_sys = session.query(System).filter_by(name=sys_name).first()
    if ex_sys is not None:
        if not force:
            raise ValueError(
                f"FATAL: System '{sys_name}' already exists in database! Pass --force to replace it."
            )
        session.delete(ex_sys)
        session.flush()

    _, cof_poses = resolve_frame_structural_poses(session, frame)
    new_sys = System(
        target_id=frame.target_id,
        receptor_frame_id=frame.id,
        pose_id=pose_obj.id,
        name=sys_name,
        origin="docked",
        state="raw",
    )
    for cof in cof_poses:
        new_sys.cofactors.append(cof)
    session.add(new_sys)
    session.flush()
    return sys_name, state_hash, formal_charge, dp.vina_affinity


def run_promote(
    manifest_file: str | None,
    substance: str | None,
    frame: str | None,
    mode: int | None,
    run_name: str | None,
    name: str | None,
    force: bool,
) -> None:
    """
    Promotes one explicit `(substance, frame, mode)` or a batch CSV/TSV manifest of
    docked poses into 3NF `System(state='raw')` records ready for `sbdd md-setup`.
    """
    if manifest_file is not None:
        if substance is not None or frame is not None or mode is not None:
            raise ValueError(
                "FATAL: Pass either --file OR (--substance, --frame, --mode), not both!"
            )
        specs = _parse_promote_csv(Path(manifest_file).resolve())
    else:
        if substance is None or frame is None or mode is None:
            raise ValueError(
                "FATAL: Provide either --file <manifest.csv> or all of --substance, --frame, --mode!"
            )
        if mode < 1:
            raise ValueError(f"FATAL: --mode must be >= 1, got {mode}!")
        specs = [
            PromoteSpec(
                substance=substance.strip(),
                frame=frame.strip(),
                mode=mode,
                system_name=(name.strip() if name is not None and name.strip() else None),
            )
        ]

    cwd = Path.cwd()
    session = get_session()
    promoted: list[tuple[str, str, int, float | None]] = []
    try:
        for spec in specs:
            promoted.append(_promote_single_spec(session, cwd, spec, run_name, force))
        session.commit()
    finally:
        session.close()

    console.print(
        f"[bold green]✓ Promoted {len(promoted)} docked pose(s) to raw MD System(s):[/bold green]"
    )
    for sys_name, st_hash, q_val, vina in promoted:
        vina_str = f"{vina:.3f}" if vina is not None else "N/A"
        console.print(
            f"  • [cyan]{sys_name}[/cyan] (state={st_hash}, charge={q_val:+d}, Vina={vina_str})"
        )
    sys_csv = ",".join(item[0] for item in promoted)
    console.print(
        f"\n[dim]Next step: sbdd md-setup --systems {sys_csv}[/dim]"
    )
