"""Distributed Slurm worker extracting 3D medoid complexes (PDB/SDF + Maestro MAE)."""

from __future__ import annotations

from abc import abstractmethod
import argparse
import importlib
from pathlib import Path
import tempfile
from typing import Final, Protocol

from pydantic import BaseModel, ConfigDict, Field
from rdkit import Chem
from rdkit.Geometry import Point3D

from sbdd.domain.chem.constants import deduce_atom_element
from sbdd.domain.chem.isomorphism import transfer_coordinates_to_template
from sbdd.domain.chem.sdf import read_first_sdf_mol, write_v2000_sdf
from sbdd.orchestration.contracts import CommandSpec
from sbdd.orchestration.runner import ProcessRunner

_STRUCTCONVERT_TIMEOUT_S: Final[int] = 600
_SINGLE_FRAME_TOL_NS: Final[float] = 0.001
_HALF_STEP_TOL_FACTOR: Final[float] = 0.51
_MIN_TWO_FRAMES: Final[int] = 2


class _TimestepLike(Protocol):
    @property
    @abstractmethod
    def frame(self) -> int:
        """Zero-based frame index."""

    @property
    @abstractmethod
    def time(self) -> float:
        """Frame timestamp in picoseconds."""


class _TrajectoryLike(Protocol):
    @abstractmethod
    def __len__(self) -> int:
        """Frame count."""

    @abstractmethod
    def __getitem__(self, idx: int) -> _TimestepLike:
        """Access timestep at index."""

    @abstractmethod
    def __iter__(self) -> _TimestepIterator:
        """Iterate over timesteps."""


class _TimestepIterator(Protocol):
    @abstractmethod
    def __next__(self) -> _TimestepLike:
        """Next timestep."""

    @abstractmethod
    def __iter__(self) -> _TimestepIterator:
        """Return self."""


class _UniverseLike(Protocol):
    @property
    @abstractmethod
    def trajectory(self) -> _TrajectoryLike:
        """Trajectory reader."""


class MedoidClusterSpec(BaseModel):
    """Target macro-basin medoid to materialize into 3D coordinates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cluster_id: int = Field(ge=1)
    rank: int = Field(ge=1)
    medoid_frame: int = Field(ge=0)
    medoid_replicate: str = Field(min_length=1)
    medoid_time_ns: float
    population: float = Field(ge=0.0, le=1.0)
    spread: float = Field(ge=0.0)


class MedoidMoleculeSpec(BaseModel):
    """Small-molecule (primary ligand, cofactor, or ion) template metadata for extraction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    res_name: str = Field(min_length=1)
    inchikey: str = Field(min_length=1)
    state_id: int = Field(ge=1)
    template_idx: int = Field(ge=0)
    is_ion: bool = False
    copy_idx: int = Field(ge=0)
    copy_count: int = Field(ge=1)


class MedoidExtractionSpec(BaseModel):
    """Complete input specification staged to the worker for medoid extraction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_name: str = Field(min_length=1)
    system_name: str = Field(min_length=1)
    clustering_name: str = Field(min_length=1)
    parent_frame_id: int | None = None
    membrane: bool = False
    feature_group: str = Field(min_length=1)
    align_group: str = Field(min_length=1)
    dim_reduction: str = Field(min_length=1)
    clusters: tuple[MedoidClusterSpec, ...] = Field(min_length=1)
    ligand: MedoidMoleculeSpec | None = None
    cofactors: tuple[MedoidMoleculeSpec, ...] = ()


class ExtractedFrameRecord(BaseModel):
    """Extracted medoid receptor frame metadata and relative work-dir filenames."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_name: str
    frame_name: str
    source_cluster_id: int
    parent_frame_id: int | None
    rank: int
    pdb_relpath: str
    mae_relpath: str | None
    pdb_logical_name: str
    mae_logical_name: str | None


class ExtractedPoseRecord(BaseModel):
    """Extracted small-molecule medoid pose metadata and relative work-dir filenames."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    frame_name: str
    pose_name: str
    inchikey: str
    res_name: str
    state_id: int
    is_primary_ligand: bool
    sdf_relpath: str
    mae_relpath: str | None
    sdf_logical_name: str
    mae_logical_name: str | None


class ExtractedSystemRecord(BaseModel):
    """Assembled medoid MdSystem linking extracted ReceptorFrame, ligand, and cofactors."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_name: str
    system_name: str
    frame_name: str
    membrane: bool
    ligand_pose_name: str | None
    ligand_state_id: int | None
    cofactor_pose_names: tuple[str, ...]


class MedoidExtractionReceipt(BaseModel):
    """Validated JSON receipt emitted by `medoids_extractor` for 3NF DB reconciliation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    frames: tuple[ExtractedFrameRecord, ...]
    poses: tuple[ExtractedPoseRecord, ...]
    systems: tuple[ExtractedSystemRecord, ...]


def convert_to_mae(
    src_path: Path,
    dst_path: Path,
    *,
    schrodinger_bin: str,
    runner: ProcessRunner | None = None,
) -> None:
    """Converts a PDB/SDF structure to Maestro `.mae` via `schrodinger run structconvert`."""
    proc = runner if runner is not None else ProcessRunner()
    cmd = CommandSpec(
        argv=(schrodinger_bin, "run", "structconvert", str(src_path), str(dst_path)),
        timeout_seconds=_STRUCTCONVERT_TIMEOUT_S,
    )
    res = proc.run(cmd, cwd=dst_path.parent)
    if res.returncode != 0:
        raise RuntimeError(
            f"FATAL: structconvert failed (rc={res.returncode}) for {src_path.name}: {res.stderr}"
        )
    if not dst_path.exists() or dst_path.stat().st_size == 0:
        raise RuntimeError(
            f"FATAL: structconvert failed to produce non-empty MAE file: {dst_path}"
        )


def find_exact_frame_by_time(
    universe: _UniverseLike,
    target_time_ns: float,
    rep_name: str,
    basin_rank: int,
) -> int:
    """Finds the exact raw trajectory frame matching `target_time_ns` within half a frame step."""
    n_frames = len(universe.trajectory)
    if n_frames == 0:
        raise ValueError(
            f"FATAL: Trajectory for replicate '{rep_name}' contains 0 frames!"
        )
    if n_frames >= _MIN_TWO_FRAMES:
        dt_ns = abs(float(universe.trajectory[1].time - universe.trajectory[0].time)) / 1000.0
        if dt_ns <= 0.0:
            raise ValueError(
                f"FATAL: Non-positive trajectory frame interval ({dt_ns} ns) in replicate '{rep_name}'!"
            )
        tol_ns = _HALF_STEP_TOL_FACTOR * dt_ns
    else:
        tol_ns = _SINGLE_FRAME_TOL_NS

    best_idx = -1
    best_err = float("inf")
    for ts in universe.trajectory:
        err = abs((float(ts.time) / 1000.0) - target_time_ns)
        if err < best_err:
            best_err = err
            best_idx = int(ts.frame)

    if best_idx < 0 or best_err > tol_ns:
        raise ValueError(
            f"FATAL: Medoid timestamp {target_time_ns:.4f} ns for basin #{basin_rank} not found "
            f"in replicate '{rep_name}' (closest error: {best_err:.4f} ns > tolerance {tol_ns:.4f} ns)!"
        )
    return best_idx


def _extract_single_molecule(
    *,
    universe: _UniverseLike,
    mol_spec: MedoidMoleculeSpec,
    is_primary_ligand: bool,
    staged_tmpls: list[Path],
    new_frame_name: str,
    system_name: str,
    m_frame: int,
    out_base: Path,
    schrodinger_bin: str,
    runner: ProcessRunner,
) -> ExtractedPoseRecord:
    res_clean = mol_spec.res_name.strip().upper()
    matching_atoms = getattr(universe, "select_atoms")(f"resname {res_clean}")
    if len(matching_atoms) == 0:
        raise ValueError(
            f"FATAL: Molecule '{res_clean}' not found in frame {m_frame} of {system_name}!"
        )
    res_group = matching_atoms.residues
    if len(res_group) != mol_spec.copy_count:
        raise ValueError(
            f"FATAL: Expected {mol_spec.copy_count} residue(s) with resname '{res_clean}' "
            f"in frame {m_frame} of {system_name}, found {len(res_group)}!"
        )
    if mol_spec.copy_idx < 0 or mol_spec.copy_idx >= len(res_group):
        raise IndexError(
            f"FATAL: copy_idx={mol_spec.copy_idx} out of range for resname '{res_clean}' "
            f"({len(res_group)} residue(s) in {system_name})!"
        )
    mol_atoms = res_group[mol_spec.copy_idx].atoms

    if mol_spec.template_idx < 0 or mol_spec.template_idx >= len(staged_tmpls):
        raise IndexError(
            f"FATAL: template_idx={mol_spec.template_idx} out of range for staged templates "
            f"({len(staged_tmpls)})!"
        )
    tmpl_mol = read_first_sdf_mol(staged_tmpls[mol_spec.template_idx], sanitize=False)

    if mol_spec.is_ion:
        if len(mol_atoms) != 1:
            raise ValueError(
                f"FATAL: Ion '{res_clean}' (copy {mol_spec.copy_idx}) in {system_name} "
                f"has {len(mol_atoms)} atoms, expected 1!"
            )
        raw_pos = mol_atoms.positions[0]
        restored_pose = Chem.Mol(tmpl_mol)
        restored_pose.GetConformer().SetAtomPosition(
            0, Point3D(float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2]))
        )
    else:
        mol_atoms.elements = [
            deduce_atom_element(str(a.name), "", True) for a in mol_atoms
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_pdb = Path(tmp_dir) / f"{res_clean}.pdb"
            mol_atoms.write(str(tmp_pdb))
            src_mol = Chem.MolFromPDBFile(str(tmp_pdb), removeHs=False, sanitize=False)
        if src_mol is None:
            raise ValueError(
                f"FATAL: RDKit failed to parse extracted PDB for '{res_clean}' "
                f"(copy {mol_spec.copy_idx}) in frame {m_frame} of {system_name}!"
            )
        restored_pose = transfer_coordinates_to_template(
            template_mol=tmpl_mol,
            source_mol=src_mol,
            relax_missing_hydrogens=False,
        )

    copy_suffix = f"_{mol_spec.copy_idx + 1}" if mol_spec.copy_count > 1 else ""
    pose_name = f"{new_frame_name}_{res_clean}{copy_suffix}_centroid"
    pose_dir = out_base / "poses" / pose_name
    pose_dir.mkdir(parents=True, exist_ok=True)
    pose_sdf = pose_dir / f"{res_clean}_pose.sdf"
    pose_mae = pose_dir / f"{res_clean}_pose.mae"

    write_v2000_sdf(pose_sdf, [restored_pose])
    convert_to_mae(pose_sdf, pose_mae, schrodinger_bin=schrodinger_bin, runner=runner)

    rel_sdf = f"poses/{pose_name}/{res_clean}_pose.sdf"
    rel_mae = f"poses/{pose_name}/{res_clean}_pose.mae"
    return ExtractedPoseRecord(
        frame_name=new_frame_name,
        pose_name=pose_name,
        inchikey=mol_spec.inchikey,
        res_name=res_clean,
        state_id=mol_spec.state_id,
        is_primary_ligand=is_primary_ligand,
        sdf_relpath=rel_sdf,
        mae_relpath=rel_mae,
        sdf_logical_name=f"pose_sdf_{pose_name}",
        mae_logical_name=f"pose_mae_{pose_name}",
    )


def run_medoid_extraction(
    *,
    spec: MedoidExtractionSpec,
    ref_pdb_path: Path,
    xtc_by_rep: dict[str, Path],
    staged_tmpls: list[Path],
    outdir: Path,
    schrodinger_bin: str,
    runner: ProcessRunner | None = None,
) -> MedoidExtractionReceipt:
    """Extracts 3D receptor/ligand/cofactor medoids and writes `medoids_receipt.json`."""
    resolved_ref = ref_pdb_path.resolve()
    if not resolved_ref.exists() or resolved_ref.stat().st_size == 0:
        raise FileNotFoundError(f"FATAL: Staged reference PDB missing: {resolved_ref}")

    out_base = outdir.resolve()
    out_base.mkdir(parents=True, exist_ok=True)
    proc = runner if runner is not None else ProcessRunner()
    mda = importlib.import_module("MDAnalysis")

    frames_out: list[ExtractedFrameRecord] = []
    poses_out: list[ExtractedPoseRecord] = []
    systems_out: list[ExtractedSystemRecord] = []
    universe_cache: dict[str, _UniverseLike] = {}

    for cl in spec.clusters:
        if cl.medoid_replicate not in xtc_by_rep:
            raise KeyError(
                f"FATAL: Medoid replicate '{cl.medoid_replicate}' for basin #{cl.rank} "
                f"not found in staged replicates {sorted(xtc_by_rep.keys())}!"
            )

        if cl.medoid_replicate not in universe_cache:
            u_rep = mda.Universe(str(resolved_ref), str(xtc_by_rep[cl.medoid_replicate]))
            u_rep.guess_TopologyAttrs(to_guess=["elements", "masses"])
            universe_cache[cl.medoid_replicate] = u_rep

        universe = universe_cache[cl.medoid_replicate]
        protein_atoms = getattr(universe, "select_atoms")("protein")
        if len(protein_atoms) == 0:
            raise ValueError(f"FATAL: Zero protein atoms found in {resolved_ref.name}!")

        m_frame = find_exact_frame_by_time(
            universe, cl.medoid_time_ns, cl.medoid_replicate, cl.rank
        )
        _ = universe.trajectory[m_frame]

        new_frame_name = f"{spec.system_name}_{spec.clustering_name}_c{cl.rank}"
        frame_dir = out_base / "frames" / new_frame_name
        frame_dir.mkdir(parents=True, exist_ok=True)
        rec_pdb = frame_dir / "receptor.pdb"
        rec_mae = frame_dir / "receptor.mae"

        protein_atoms.write(str(rec_pdb))
        convert_to_mae(rec_pdb, rec_mae, schrodinger_bin=schrodinger_bin, runner=proc)

        frames_out.append(
            ExtractedFrameRecord(
                target_name=spec.target_name,
                frame_name=new_frame_name,
                source_cluster_id=cl.cluster_id,
                parent_frame_id=spec.parent_frame_id,
                rank=cl.rank,
                pdb_relpath=f"frames/{new_frame_name}/receptor.pdb",
                mae_relpath=f"frames/{new_frame_name}/receptor.mae",
                pdb_logical_name=f"frame_pdb_{new_frame_name}",
                mae_logical_name=f"frame_mae_{new_frame_name}",
            )
        )

        lig_pose_name: str | None = None
        lig_res_name = ""
        lig_state_id: int | None = None
        if spec.ligand is not None:
            lig_rec = _extract_single_molecule(
                universe=universe,
                mol_spec=spec.ligand,
                is_primary_ligand=True,
                staged_tmpls=staged_tmpls,
                new_frame_name=new_frame_name,
                system_name=spec.system_name,
                m_frame=m_frame,
                out_base=out_base,
                schrodinger_bin=schrodinger_bin,
                runner=proc,
            )
            poses_out.append(lig_rec)
            lig_pose_name = lig_rec.pose_name
            lig_res_name = lig_rec.res_name
            lig_state_id = lig_rec.state_id

        cof_pose_names: list[str] = []
        for cof_spec in spec.cofactors:
            cof_rec = _extract_single_molecule(
                universe=universe,
                mol_spec=cof_spec,
                is_primary_ligand=False,
                staged_tmpls=staged_tmpls,
                new_frame_name=new_frame_name,
                system_name=spec.system_name,
                m_frame=m_frame,
                out_base=out_base,
                schrodinger_bin=schrodinger_bin,
                runner=proc,
            )
            poses_out.append(cof_rec)
            cof_pose_names.append(cof_rec.pose_name)

        sys_name = (
            f"{new_frame_name}_{lig_res_name}" if lig_res_name else new_frame_name
        )
        systems_out.append(
            ExtractedSystemRecord(
                target_name=spec.target_name,
                system_name=sys_name,
                frame_name=new_frame_name,
                membrane=spec.membrane,
                ligand_pose_name=lig_pose_name,
                ligand_state_id=lig_state_id,
                cofactor_pose_names=tuple(cof_pose_names),
            )
        )

    receipt = MedoidExtractionReceipt(
        frames=tuple(frames_out),
        poses=tuple(poses_out),
        systems=tuple(systems_out),
    )
    (out_base / "medoids_receipt.json").write_text(
        receipt.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return receipt


def main() -> None:
    """CLI entrypoint for `python -m sbdd.engines.analysis.medoids_extractor`."""
    parser = argparse.ArgumentParser(description="Extract 3D medoid complexes on Slurm node")
    parser.add_argument("--spec", required=True)
    parser.add_argument("--ref_pdb", required=True)
    parser.add_argument("--xtcs", nargs="+", required=True)
    parser.add_argument("--rep_names", nargs="+", required=True)
    parser.add_argument("--template_sdfs", nargs="*", default=[])
    parser.add_argument("--schrodinger_bin", required=True)
    parser.add_argument("--outdir", default=".")
    args = parser.parse_args()

    spec_file = Path(args.spec).resolve()
    if not spec_file.exists():
        raise FileNotFoundError(f"FATAL: Specification JSON not found: {spec_file}")
    spec = MedoidExtractionSpec.model_validate_json(spec_file.read_text(encoding="utf-8"))

    clean_xtcs = [Path(x).resolve() for x in args.xtcs if str(x).strip()]
    clean_reps = [str(r).strip() for r in args.rep_names if str(r).strip()]
    if len(clean_xtcs) != len(clean_reps):
        raise ValueError(
            f"FATAL: Staged XTC count ({len(clean_xtcs)}) does not match "
            f"replicate_names count ({len(clean_reps)})!"
        )
    xtc_by_rep: dict[str, Path] = {}
    for rep_lbl, xtc_p in zip(clean_reps, clean_xtcs, strict=True):
        if rep_lbl in xtc_by_rep:
            raise ValueError(f"FATAL: Duplicate replicate identifier '{rep_lbl}'!")
        xtc_by_rep[rep_lbl] = xtc_p

    staged_tmpls = [Path(t).resolve() for t in args.template_sdfs if str(t).strip()]
    run_medoid_extraction(
        spec=spec,
        ref_pdb_path=Path(args.ref_pdb),
        xtc_by_rep=xtc_by_rep,
        staged_tmpls=staged_tmpls,
        outdir=Path(args.outdir),
        schrodinger_bin=str(args.schrodinger_bin),
    )


if __name__ == "__main__":
    main()
