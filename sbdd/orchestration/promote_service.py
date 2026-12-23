"""Docked-pose promotion service bridging 3NF DockingPose cache to raw MdSystem records."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Final

from rdkit import Chem
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from sbdd.db import (
    Artifact,
    DockingPose,
    DockingRun,
    DockingRunPose,
    MdSystem,
    ReceptorFrame,
    StructuralPose,
    Substance,
    SubstanceState,
    init_project_db,
    replace_md_system_cofactors,
    session_scope,
)
from sbdd.domain.chem.identity import get_microstate_identity
from sbdd.domain.chem.sdf import write_v2000_sdf
from sbdd.domain.errors import OrchestrationError
from sbdd.orchestration.import_service import PROJECT_DB_FILENAME
from sbdd.storage import ArtifactStore

_DOCKING_ENGINE: Final[str] = "unidock"
_COFACTOR_ROLES: Final[tuple[str, ...]] = ("cofactor", "ion")


@dataclass(frozen=True, slots=True)
class PromoteSpec:
    """Validated specification for promoting one docked pose into an MdSystem."""

    substance: str
    frame: str
    mode: int
    system_name: str | None = None


@dataclass(frozen=True, slots=True)
class PromotedSystemRecord:
    """Summary of one promoted MdSystem committed to 3NF SQLite."""

    system_name: str
    frame_name: str
    substance_name: str
    mode: int
    state_hash: str
    formal_charge: int
    vina_affinity: float | None
    membrane: bool
    cofactor_count: int


@dataclass(frozen=True, slots=True)
class PromoteResult:
    """Aggregate result returned by `run_promote`."""

    promoted: tuple[PromotedSystemRecord, ...]


def parse_promote_csv(csv_path: Path) -> list[PromoteSpec]:
    """Reads a CSV/TSV manifest with required columns `substance,frame,mode` and optional `name`."""
    resolved = csv_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Promotion manifest not found: {resolved}")
    delimiter = "\t" if resolved.suffix.lower() == ".tsv" else ","
    specs: list[PromoteSpec] = []
    with resolved.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        if reader.fieldnames is None:
            raise ValueError(f"Empty promotion manifest: {resolved}")
        required = {"substance", "frame", "mode"}
        missing = sorted(required - {f.strip() for f in reader.fieldnames})
        if missing:
            raise ValueError(
                f"Promotion manifest {resolved} is missing required column(s): {missing}"
            )
        for line_no, raw_row in enumerate(reader, start=2):
            row = {
                k.strip(): (v.strip() if v is not None else "")
                for k, v in raw_row.items()
                if k is not None
            }
            sub_val = row["substance"]
            frame_val = row["frame"]
            mode_raw = row["mode"]
            if not sub_val or not frame_val or not mode_raw:
                raise ValueError(
                    f"Empty substance/frame/mode on line {line_no} of {resolved}."
                )
            mode_int = int(mode_raw)
            if mode_int < 1:
                raise ValueError(
                    f"mode must be >= 1 on line {line_no} of {resolved}, got {mode_int}."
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
        raise ValueError(f"No promotion rows found in {resolved}.")
    return specs


def _resolve_docking_pose(
    session: Session,
    *,
    frame: ReceptorFrame,
    sub: Substance,
    mode_index: int,
    run_name: str | None,
) -> DockingPose:
    """Resolves a unique cached `DockingPose` for `(frame, substance, mode_index)` fail-fast."""
    stmt = select(DockingPose).where(
        DockingPose.receptor_frame_id == frame.id,
        DockingPose.substance_id == sub.id,
        DockingPose.engine == _DOCKING_ENGINE,
        DockingPose.mode_index == mode_index,
    )
    if run_name is not None:
        run_obj = session.scalar(select(DockingRun).where(DockingRun.name == run_name))
        if run_obj is None:
            raise OrchestrationError(f"DockingRun '{run_name}' not found in project database.")
        stmt = stmt.join(
            DockingRunPose, DockingRunPose.docking_pose_id == DockingPose.id
        ).where(DockingRunPose.docking_run_id == run_obj.id)

    matches = list(session.scalars(stmt.order_by(DockingPose.created_at.desc())).all())
    if not matches:
        scope = f" in run '{run_name}'" if run_name is not None else ""
        raise OrchestrationError(
            f"No Uni-Dock DockingPose found for substance '{sub.name}' in frame "
            f"'{frame.name}' at mode {mode_index}{scope}."
        )
    distinct_hashes = sorted({dp.param_hash for dp in matches})
    if len(distinct_hashes) > 1 and run_name is None:
        raise OrchestrationError(
            f"Multiple cached param_hashes ({distinct_hashes}) exist for "
            f"({frame.name}, {sub.name}, mode={mode_index}); specify --run explicitly."
        )
    return matches[0]


def _extract_mode_mol(
    store: ArtifactStore,
    *,
    artifact_key: str,
    mode_index: int,
) -> Chem.Mol:
    """Extracts the 1-based `mode_index` conformer from a cached pose SDF in `ArtifactStore`."""
    if not store.exists(artifact_key):
        raise OrchestrationError(
            f"Cached DockingPose SDF missing in ArtifactStore: {artifact_key!r}"
        )
    with tempfile.TemporaryDirectory(prefix="sbdd_promote_sdf_") as tmp_dir:
        local_sdf = Path(tmp_dir) / "pose.sdf"
        store.get_file(artifact_key, local_sdf)
        if not local_sdf.is_file() or local_sdf.stat().st_size == 0:
            raise OrchestrationError(f"Downloaded pose SDF is empty: {artifact_key!r}")
        suppl = Chem.SDMolSupplier(str(local_sdf), removeHs=False, sanitize=False)
        for idx, mol in enumerate(suppl, start=1):
            if idx == mode_index:
                if mol is None:
                    raise OrchestrationError(
                        f"Corrupted molecule record at mode {mode_index} in {artifact_key!r}."
                    )
                if not any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
                    raise OrchestrationError(
                        f"Mode {mode_index} in {artifact_key!r} lacks explicit hydrogens."
                    )
                return mol
    raise OrchestrationError(
        f"Requested mode {mode_index} exceeds available records in {artifact_key!r}."
    )


def _store_mol_sdf(
    session: Session,
    store: ArtifactStore,
    *,
    mol: Chem.Mol,
    artifact_key: str,
    kind: str,
) -> str:
    with tempfile.TemporaryDirectory(prefix="sbdd_promote_put_") as tmp_dir:
        out_sdf = Path(tmp_dir) / Path(artifact_key).name
        write_v2000_sdf(out_sdf, [mol])
        ref = store.put_file(artifact_key, out_sdf)

    existing = session.scalar(select(Artifact).where(Artifact.key == ref.key))
    if existing is None:
        session.add(
            Artifact(
                key=ref.key,
                sha256=ref.sha256,
                size_bytes=ref.size_bytes,
                kind=kind,
            )
        )
    else:
        existing.sha256 = ref.sha256
        existing.size_bytes = ref.size_bytes
        existing.kind = kind
    session.flush()
    return ref.key


def _upsert_substance_state(
    session: Session,
    store: ArtifactStore,
    *,
    sub: Substance,
    mol: Chem.Mol,
    state_hash: str,
    iso_smiles: str,
    formal_charge: int,
) -> SubstanceState:
    state_key = (
        f"substances/{sub.inchikey[:2]}/{sub.inchikey}/states/{state_hash}/{sub.res_name}_state.sdf"
    )
    st_obj = session.scalar(
        select(SubstanceState).where(
            SubstanceState.substance_id == sub.id,
            SubstanceState.state_hash == state_hash,
        )
    )
    if st_obj is None:
        stored_key = _store_mol_sdf(
            session, store, mol=mol, artifact_key=state_key, kind="state_sdf"
        )
        st_obj = SubstanceState(
            substance_id=sub.id,
            state_hash=state_hash,
            isomeric_smiles=iso_smiles,
            formal_charge=formal_charge,
            state="raw",
            sdf_artifact_key=stored_key,
        )
        session.add(st_obj)
        session.flush()
    elif not st_obj.sdf_artifact_key or not store.exists(st_obj.sdf_artifact_key):
        st_obj.sdf_artifact_key = _store_mol_sdf(
            session, store, mol=mol, artifact_key=state_key, kind="state_sdf"
        )
        session.flush()
    return st_obj


def _promote_single_spec(
    session: Session,
    store: ArtifactStore,
    spec: PromoteSpec,
    *,
    run_name: str | None,
    force: bool,
) -> PromotedSystemRecord:
    """Promotes one `PromoteSpec` into `SubstanceState`, `StructuralPose`, and `MdSystem`."""
    sub = session.scalar(
        select(Substance).where(
            or_(Substance.name == spec.substance, Substance.inchikey == spec.substance)
        )
    )
    if sub is None:
        raise OrchestrationError(f"Substance '{spec.substance}' not found in project database.")

    frame = session.scalar(select(ReceptorFrame).where(ReceptorFrame.name == spec.frame))
    if frame is None:
        raise OrchestrationError(f"ReceptorFrame '{spec.frame}' not found in project database.")
    if frame.state != "ready":
        raise OrchestrationError(
            f"ReceptorFrame '{frame.name}' is in state '{frame.state}' (expected 'ready')."
        )

    dp = _resolve_docking_pose(
        session, frame=frame, sub=sub, mode_index=spec.mode, run_name=run_name
    )
    mol = _extract_mode_mol(store, artifact_key=dp.artifact_key, mode_index=spec.mode)
    _, _, _, state_hash, iso_smiles, formal_charge = get_microstate_identity(mol)

    st_obj = _upsert_substance_state(
        session,
        store,
        sub=sub,
        mol=mol,
        state_hash=state_hash,
        iso_smiles=iso_smiles,
        formal_charge=formal_charge,
    )
    dp.substance_state_id = st_obj.id

    pose_name = f"{frame.name}_{sub.name}_m{spec.mode}_docked"
    pose_key = (
        f"substances/{sub.inchikey[:2]}/{sub.inchikey}/poses/{pose_name}/{sub.res_name}_pose.sdf"
    )
    stored_pose_key = _store_mol_sdf(
        session, store, mol=mol, artifact_key=pose_key, kind="pose_sdf"
    )

    pose_obj = session.scalar(select(StructuralPose).where(StructuralPose.name == pose_name))
    if pose_obj is None:
        pose_obj = StructuralPose(
            substance_state_id=st_obj.id,
            receptor_frame_id=frame.id,
            name=pose_name,
            role="ligand",
            res_name=sub.res_name,
            origin="docked",
            state="ready",
            artifact_key=stored_pose_key,
        )
        session.add(pose_obj)
        session.flush()
    else:
        pose_obj.substance_state_id = st_obj.id
        pose_obj.receptor_frame_id = frame.id
        pose_obj.role = "ligand"
        pose_obj.origin = "docked"
        pose_obj.state = "ready"
        pose_obj.artifact_key = stored_pose_key
        session.flush()

    sys_name = spec.system_name if spec.system_name is not None else f"{frame.name}_{sub.name}"
    existing_sys = session.scalar(select(MdSystem).where(MdSystem.name == sys_name))
    if existing_sys is not None:
        if not force:
            raise OrchestrationError(
                f"MdSystem '{sys_name}' already exists in project database; pass --force to replace it."
            )
        session.delete(existing_sys)
        session.flush()

    cof_poses = list(
        session.scalars(
            select(StructuralPose)
            .where(
                StructuralPose.receptor_frame_id == frame.id,
                StructuralPose.role.in_(_COFACTOR_ROLES),
            )
            .order_by(StructuralPose.id)
        ).all()
    )
    is_membrane = bool(frame.membrane_preset)
    new_sys = MdSystem(
        target_id=frame.target_id,
        receptor_frame_id=frame.id,
        ligand_state_id=st_obj.id,
        ligand_pose_id=pose_obj.id,
        name=sys_name,
        state="raw",
        membrane=is_membrane,
    )
    session.add(new_sys)
    session.flush()
    replace_md_system_cofactors(
        session,
        md_system_id=new_sys.id,
        cofactor_pose_ids=[c.id for c in cof_poses],
    )

    return PromotedSystemRecord(
        system_name=sys_name,
        frame_name=frame.name,
        substance_name=sub.name,
        mode=spec.mode,
        state_hash=state_hash,
        formal_charge=formal_charge,
        vina_affinity=dp.vina_affinity,
        membrane=is_membrane,
        cofactor_count=len(cof_poses),
    )


def run_promote(
    project_dir: Path,
    store: ArtifactStore,
    *,
    manifest_file: Path | None = None,
    substance: str | None = None,
    frame: str | None = None,
    mode: int | None = None,
    run_name: str | None = None,
    name: str | None = None,
    force: bool = False,
) -> PromoteResult:
    """
    Promotes one explicit `(substance, frame, mode)` or a CSV/TSV batch manifest of
    docked poses into 3NF `MdSystem(state='raw')` records ready for `sbdd md-setup`.
    """
    if manifest_file is not None:
        if substance is not None or frame is not None or mode is not None:
            raise ValueError(
                "Pass either --file OR (--substance, --frame, --mode), not both."
            )
        specs = parse_promote_csv(manifest_file)
    else:
        if substance is None or frame is None or mode is None:
            raise ValueError(
                "Provide either --file <manifest.csv> or all of --substance, --frame, --mode."
            )
        if mode < 1:
            raise ValueError(f"--mode must be >= 1, got {mode}.")
        cleaned_name = name.strip() if name is not None and name.strip() else None
        specs = [
            PromoteSpec(
                substance=substance.strip(),
                frame=frame.strip(),
                mode=mode,
                system_name=cleaned_name,
            )
        ]

    proj_dir = project_dir.expanduser().resolve()
    db_path = proj_dir / PROJECT_DB_FILENAME
    db_engine, factory = init_project_db(db_path, create_if_missing=False)
    promoted: list[PromotedSystemRecord] = []
    try:
        with session_scope(factory) as session:
            for spec in specs:
                promoted.append(
                    _promote_single_spec(
                        session,
                        store,
                        spec,
                        run_name=run_name,
                        force=force,
                    )
                )
    finally:
        db_engine.dispose()

    return PromoteResult(promoted=tuple(promoted))
