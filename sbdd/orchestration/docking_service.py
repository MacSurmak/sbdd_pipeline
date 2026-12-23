"""Full Uni-Dock screening, redocking, physical param_hash caching, ACID reconcile, and table export."""

from __future__ import annotations

import csv
import hashlib
import logging
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict
from rdkit import Chem
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session, joinedload, selectinload

from sbdd.config import (
    ConfigRepository,
    DockingConfig,
    PipelineConfig,
    ProjectConfig,
    compute_param_hash,
    resolve_effective_config,
)
from sbdd.db import (
    SQLITE_IN_BATCH_SIZE,
    DockedPoseBulkRow,
    DockingPose,
    DockingRun,
    DockingRunPose,
    Library,
    ReceptorFrame,
    StructuralPose,
    Substance,
    SubstanceState,
    Target,
    bulk_fetch_cached_docking_artifacts,
    bulk_fetch_latest_admet,
    bulk_fetch_latest_physchem,
    bulk_link_docking_run_poses,
    bulk_register_artifacts,
    bulk_replace_docked_poses,
    init_project_db,
    query_library_substances,
    register_artifact,
    session_scope,
    upsert_config_snapshot,
)
from sbdd.domain.chem.box import cgo_box_lines, compute_autobox_geometry, parse_box_dims
from sbdd.domain.chem.descriptors import (
    ADMET_AI_EXPORT_COLUMNS,
    PHYSCHEM_EXPORT_COLUMNS,
    compute_heavy_atom_count,
    compute_ligand_efficiency,
)
from sbdd.domain.chem.identity import get_microstate_identity
from sbdd.domain.chem.sdf import read_all_sdf_mols, write_v2000_sdf
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.docking import (
    UniDockTaskConfig,
    build_docking_pose_set_with_order,
    register_docking_adapters,
)
from sbdd.orchestration.contracts import (
    CommandSpec,
    TaskInputArtifact,
    TaskResult,
    TaskSpec,
)
from sbdd.orchestration.import_service import (
    PROJECT_CONFIG_FILENAME,
    PROJECT_DB_FILENAME,
)
from sbdd.orchestration.registry import EngineRegistry
from sbdd.orchestration.slurm import SlurmEngine, SlurmJobSubmission
from sbdd.orchestration.worker import execute_registered_task
from sbdd.storage import ArtifactRef, ArtifactStore

DOCKING_MANIFEST_FILENAME: Final[str] = "docking_manifest.json"
_DOCKING_ENGINE: Final[str] = "unidock"
_FLOAT_ROUND_DIGITS: Final[int] = 4
DEFAULT_RECONCILE_WORKERS: Final[int] = 8
_LOGGER: Final[logging.Logger] = logging.getLogger(__name__)


class _DockingPairHashPayload(BaseModel):
    """Canonical physical input payload for deterministic Uni-Dock cache hashing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: str
    search_mode: str
    scoring: str
    refine_step: int
    num_modes: int
    energy_range: float
    epik_penalties: bool
    autobox_add_angstrom: float
    seed: int
    box_dims_angstrom: tuple[float, float, float] | None
    receptor_sha256: str
    cofactor_fingerprints: tuple[str, ...]
    ref_ligand_sha256: str
    ligand_sdf_sha256: str


class ManifestBatchMember(BaseModel):
    """One substance member inside a batched multi-ligand GPU Uni-Dock task."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    substance_id: int
    substance_name: str
    substance_inchikey: str
    param_hash: str
    compute_insitu_rmsd: bool = False


class ManifestDockingTask(BaseModel):
    """Manifest entry for one single-ligand or multi-ligand GPU Uni-Dock task."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    receptor_frame_id: int
    receptor_frame_name: str
    target_name: str
    substance_id: int
    substance_name: str
    substance_inchikey: str
    param_hash: str
    ref_ligand_key: str
    receipt_key: str
    compute_insitu_rmsd: bool
    batch_members: tuple[ManifestBatchMember, ...] = ()


class ManifestCachedPair(BaseModel):
    """Manifest entry for an already-cached (receptor_frame, substance) pair."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    receptor_frame_id: int
    substance_id: int
    param_hash: str


class DockingManifest(BaseModel):
    """Typed manifest bridging Slurm/local docking execution and Single-Writer ACID reconcile."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_name: str
    mode: Literal["screening", "redocking"]
    config_snapshot_id: int | None
    cached_pairs: tuple[ManifestCachedPair, ...]
    delta_tasks: tuple[ManifestDockingTask, ...]
    force: bool = False


@dataclass(frozen=True, slots=True)
class DockingTableRow:
    """One ranked top-1 docking summary row for CLI tables and CSV/TSV export."""

    run_name: str
    mode: str
    target_name: str
    frame_name: str
    substance_name: str
    inchikey: str
    engine: str
    param_hash: str
    best_vina_affinity: float
    insitu_rmsd: float | None
    best_mode_index: int
    n_modes: int
    artifact_key: str
    ligand_efficiency: float | None = None
    physchem: Mapping[str, float | int | bool | str | None] | None = None
    admet: Mapping[str, float | None] | None = None


@dataclass(frozen=True, slots=True)
class DockingReconcileResult:
    """Outcome of reconciling a docking manifest into 3NF SQLite."""

    run_name: str
    mode: Literal["screening", "redocking"]
    reconciled_pairs: int
    cached_pairs: int
    pending_tasks: tuple[str, ...]
    failed_tasks: tuple[str, ...]
    rows: tuple[DockingTableRow, ...]


@dataclass(frozen=True, slots=True)
class DockingRunResult:
    """Top-level outcome of `run_dock` or `run_redock`."""

    run_name: str
    mode: Literal["screening", "redocking"]
    execution_mode: Literal["local", "slurm", "cache_hit"]
    cache_hits: int
    delta_count: int
    submitted_jobs: tuple[SlurmJobSubmission, ...]
    manifest_path: Path
    rows: tuple[DockingTableRow, ...]
    slurm_log_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class _PlannedPair:
    frame: ReceptorFrame
    target_name: str
    substance: Substance
    receptor_key: str
    receptor_sha256: str
    ref_ligand_key: str
    ref_ligand_sha256: str
    ligand_key: str
    ligand_sha256: str
    param_hash: str
    dock_cfg: DockingConfig
    compute_insitu_rmsd: bool


def _require_store_sha256(store: ArtifactStore, key: str, label: str) -> str:
    if not key or not store.exists(key):
        raise FileNotFoundError(f"FATAL: Missing {label} artifact in store: {key!r}")
    return store.stat(key).sha256


def compute_docking_pair_param_hash(
    dock_cfg: DockingConfig,
    *,
    receptor_sha256: str,
    cofactor_fingerprints: Sequence[str],
    ref_ligand_sha256: str,
    ligand_sdf_sha256: str,
) -> str:
    """Computes physical SHA-256 cache key covering config, receptor, cofactors, pocket, and ligand."""
    payload = _DockingPairHashPayload(
        engine=_DOCKING_ENGINE,
        search_mode=dock_cfg.search_mode,
        scoring=dock_cfg.scoring,
        refine_step=dock_cfg.effective_refine_step,
        num_modes=dock_cfg.num_modes,
        energy_range=dock_cfg.energy_range,
        epik_penalties=dock_cfg.epik_penalties,
        autobox_add_angstrom=dock_cfg.autobox_add,
        seed=dock_cfg.seed,
        box_dims_angstrom=dock_cfg.box_dims_angstrom,
        receptor_sha256=receptor_sha256,
        cofactor_fingerprints=tuple(sorted(cofactor_fingerprints)),
        ref_ligand_sha256=ref_ligand_sha256,
        ligand_sdf_sha256=ligand_sdf_sha256,
    )
    return compute_param_hash(payload)


def _cofactor_fingerprints_for_frame(
    frame: ReceptorFrame, store: ArtifactStore
) -> list[str]:
    fps: list[str] = []
    for pose in frame.structural_poses:
        if pose.role == "ligand":
            continue
        sha = _require_store_sha256(store, pose.artifact_key, f"cofactor pose '{pose.name}'")
        st_hash = pose.substance_state.state_hash
        fps.append(
            f"{pose.role}:{pose.res_name}:{pose.chain_id or ''}:{pose.resnum or 0}:{st_hash}:{sha}"
        )
    return sorted(fps)


def _split_csv_tokens(values: Sequence[str] | str | None) -> list[str]:
    if values is None:
        return []
    raw_items = [values] if isinstance(values, str) else list(values)
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        for part in item.split(","):
            tok = part.strip()
            if tok and tok not in seen:
                seen.add(tok)
                out.append(tok)
    return out


def _select_ready_frames(
    session: Session,
    *,
    target: str | None,
    frames: Sequence[str] | None,
) -> list[ReceptorFrame]:
    stmt = (
        select(ReceptorFrame)
        .options(
            joinedload(ReceptorFrame.target),
            selectinload(ReceptorFrame.structural_poses)
            .joinedload(StructuralPose.substance_state)
            .joinedload(SubstanceState.substance),
        )
        .where(ReceptorFrame.state == "ready")
    )
    if target is not None:
        t_obj = session.scalar(select(Target).where(Target.name == target))
        if t_obj is None:
            raise ValueError(f"FATAL: Target '{target}' not found in database.")
        stmt = stmt.where(ReceptorFrame.target_id == t_obj.id)
    frame_tokens = _split_csv_tokens(frames)
    if frame_tokens:
        stmt = stmt.where(ReceptorFrame.name.in_(frame_tokens))
    found = list(session.scalars(stmt.order_by(ReceptorFrame.name)).all())
    if not found:
        raise ValueError(
            "FATAL: No prepared ReceptorFrame (state='ready') matched selection. Run 'sbdd prep' first."
        )
    return found


def _select_ready_ligands(
    session: Session,
    *,
    library: str | None,
    ligands: Sequence[str] | None,
) -> list[Substance]:
    lib_names = _split_csv_tokens(library)
    if lib_names:
        by_id: dict[int, Substance] = {}
        for lib_name in lib_names:
            lib_row = session.scalar(select(Library).where(Library.name == lib_name))
            if lib_row is None:
                raise ValueError(f"FATAL: Library '{lib_name}' not found in database.")
            for sub in query_library_substances(session, lib_name):
                if sub.substance_type == "ligand":
                    by_id[sub.id] = sub
        candidates = sorted(by_id.values(), key=lambda s: (s.name, s.inchikey))
    else:
        candidates = list(
            session.scalars(
                select(Substance)
                .where(Substance.substance_type == "ligand")
                .order_by(Substance.name)
            ).all()
        )
    lig_tokens = _split_csv_tokens(ligands)
    if lig_tokens:
        wanted = set(lig_tokens)
        candidates = [s for s in candidates if s.name in wanted or s.inchikey in wanted]
    if not candidates:
        raise ValueError("FATAL: No ligands matched selection for docking.")
    unprepared = [s.name for s in candidates if s.state != "ready"]
    if unprepared:
        raise ValueError(
            f"FATAL: Refusing to dock unprepared (state!='ready') ligands: {unprepared[:5]}. "
            "Run 'sbdd prep' first."
        )
    return candidates


def _resolve_frame_ref_ligand_key(
    frame: ReceptorFrame,
    store: ArtifactStore,
    override_ref_path: Path | None,
) -> tuple[str, str]:
    if override_ref_path is not None:
        resolved = override_ref_path.expanduser().resolve()
        if not resolved.is_file() or resolved.stat().st_size == 0:
            raise FileNotFoundError(f"FATAL: Override ref_ligand missing or empty: {resolved}")
        key = f"docking/ref_ligands/{frame.name}_{resolved.name}"
        ref = store.put_file(key, resolved, overwrite=True)
        return ref.key, ref.sha256

    native_lig = next((p for p in frame.structural_poses if p.role == "ligand"), None)
    if native_lig is None:
        raise ValueError(
            f"FATAL: ReceptorFrame '{frame.name}' has no native ligand pose and no --ref-ligand was provided."
        )
    sha = _require_store_sha256(store, native_lig.artifact_key, f"native ligand '{native_lig.name}'")
    return native_lig.artifact_key, sha


def _write_cgo_box_artifact(
    store: ArtifactStore,
    *,
    frame_name: str,
    ref_ligand_key: str,
    dock_cfg: DockingConfig,
) -> str:
    with tempfile.TemporaryDirectory(prefix="sbdd_box_") as tmp_dir:
        ref_local = Path(tmp_dir) / "ref.sdf"
        store.get_file(ref_ligand_key, ref_local)
        geom = compute_autobox_geometry(ref_local, dock_cfg.autobox_add)
        cx, cy, cz = geom["autobox_center"]
        sx, sy, sz = (
            dock_cfg.box_dims_angstrom
            if dock_cfg.box_dims_angstrom is not None
            else geom["autobox_size"]
        )
        cgo_text = "\n".join(
            [
                "from pymol.cgo import *",
                "from pymol import cmd",
                f"obj_{frame_name} = [",
                *cgo_box_lines(
                    cx - sx / 2.0,
                    cx + sx / 2.0,
                    cy - sy / 2.0,
                    cy + sy / 2.0,
                    cz - sz / 2.0,
                    cz + sz / 2.0,
                    0.0,
                    1.0,
                    0.0,
                ),
                "]",
                f"cmd.load_cgo(obj_{frame_name}, 'box_{frame_name}')",
                "",
            ]
        )
        ref = store.put_bytes(
            f"docking/boxes/{frame_name}_box.py",
            cgo_text.encode("utf-8"),
            overwrite=True,
        )
        return ref.key


def _partition_cached_and_delta_pairs(
    session: Session,
    store: ArtifactStore,
    planned: Sequence[_PlannedPair],
    *,
    force: bool = False,
) -> tuple[list[_PlannedPair], list[_PlannedPair]]:
    if force:
        return [], list(planned)
    sub_ids_by_frame: dict[int, list[int]] = {}
    for pair in planned:
        sub_ids_by_frame.setdefault(pair.frame.id, []).append(pair.substance.id)

    cache_by_frame: dict[int, dict[tuple[int, str], list[tuple[int, str]]]] = {
        fid: bulk_fetch_cached_docking_artifacts(
            session,
            receptor_frame_id=fid,
            engine=_DOCKING_ENGINE,
            substance_ids=sids,
        )
        for fid, sids in sub_ids_by_frame.items()
    }

    cached: list[_PlannedPair] = []
    delta: list[_PlannedPair] = []
    for pair in planned:
        existing_entries = cache_by_frame[pair.frame.id].get(
            (pair.substance.id, pair.param_hash), []
        )
        if existing_entries and all(store.exists(key) for _, key in existing_entries):
            cached.append(pair)
        else:
            delta.append(pair)
    return cached, delta


def _apply_docking_resources(
    cmd: CommandSpec, *, dock_cfg: DockingConfig, urgent: bool
) -> CommandSpec:
    res = cmd.resources.model_copy(
        update={
            "cpus": dock_cfg.cpus,
            "mem_gb": dock_cfg.mem_gb,
            "gpus": dock_cfg.gpus,
            "partition": "urgent" if urgent else cmd.resources.partition,
        }
    )
    return cmd.model_copy(update={"resources": res})


def _make_unidock_task_config(dock_cfg: DockingConfig) -> UniDockTaskConfig:
    return UniDockTaskConfig(
        search_mode=dock_cfg.search_mode,
        scoring=dock_cfg.scoring,
        refine_step=dock_cfg.effective_refine_step,
        num_modes=dock_cfg.num_modes,
        energy_range=dock_cfg.energy_range,
        epik_penalties=dock_cfg.epik_penalties,
        autobox_add=dock_cfg.autobox_add,
        seed=dock_cfg.seed,
        box_dims=dock_cfg.box_dims_angstrom,
    )


def _build_unidock_task_spec(
    pair: _PlannedPair,
    *,
    registry: EngineRegistry,
    urgent: bool,
) -> tuple[TaskSpec, ManifestDockingTask]:
    adapter = registry.get("docking", _DOCKING_ENGINE)
    cfg = _make_unidock_task_config(pair.dock_cfg)
    inputs = (
        TaskInputArtifact(
            logical_name="receptor",
            artifact_key=pair.receptor_key,
            local_filename="receptor.pdb",
            expected_sha256=pair.receptor_sha256,
        ),
        TaskInputArtifact(
            logical_name="ligand",
            artifact_key=pair.ligand_key,
            local_filename="ligand.sdf",
            expected_sha256=pair.ligand_sha256,
        ),
        TaskInputArtifact(
            logical_name="ref_ligand",
            artifact_key=pair.ref_ligand_key,
            local_filename="ref_ligand.sdf",
            expected_sha256=pair.ref_ligand_sha256,
        ),
    )
    staged_map = {art.logical_name: Path("../in") / art.local_filename for art in inputs}
    cmd = _apply_docking_resources(
        adapter.build_command(staged_map, Path("."), cfg),
        dock_cfg=pair.dock_cfg,
        urgent=urgent,
    )
    short_h = pair.param_hash[:12]
    ik = pair.substance.inchikey
    task_id = f"dock_{pair.frame.name}_{ik[:14]}_{short_h}"
    out_prefix = f"docking/cache/{pair.frame.name}/{_DOCKING_ENGINE}_{short_h}/{ik[:2]}/{ik}"
    spec = TaskSpec(
        task_id=task_id,
        stage="docking",
        engine=_DOCKING_ENGINE,
        param_hash=pair.param_hash,
        command=cmd,
        inputs=inputs,
        output_prefix=out_prefix,
    )
    entry = ManifestDockingTask(
        task_id=task_id,
        receptor_frame_id=pair.frame.id,
        receptor_frame_name=pair.frame.name,
        target_name=pair.target_name,
        substance_id=pair.substance.id,
        substance_name=pair.substance.name,
        substance_inchikey=ik,
        param_hash=pair.param_hash,
        ref_ligand_key=pair.ref_ligand_key,
        receipt_key=f"{out_prefix}/{task_id}_result.json",
        compute_insitu_rmsd=pair.compute_insitu_rmsd,
    )
    return spec, entry


def _build_unidock_batch_task_spec(
    chunk: Sequence[_PlannedPair],
    *,
    batch_idx: int,
    project_id: str,
    store: ArtifactStore,
    registry: EngineRegistry,
    urgent: bool,
) -> tuple[TaskSpec, ManifestDockingTask]:
    lead = chunk[0]
    batch_hash = hashlib.sha256(
        "|".join(p.param_hash for p in chunk).encode("utf-8")
    ).hexdigest()
    short_h = batch_hash[:12]
    task_id = f"dock_{lead.frame.name}_batch{batch_idx:03d}_{short_h}"

    with tempfile.TemporaryDirectory(prefix="sbdd_dock_batch_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        combined_mols = []
        for idx, pair in enumerate(chunk):
            lig_local = tmp_root / f"lig_{idx:05d}.sdf"
            store.get_file(pair.ligand_key, lig_local)
            for mol in read_all_sdf_mols(lig_local, sanitize=False):
                mol.SetProp("_Name", pair.substance.inchikey)
                combined_mols.append(mol)
        batch_local = tmp_root / "batch_ligands.sdf"
        write_v2000_sdf(batch_local, combined_mols)
        batch_lig_key = f"_runs/{project_id}/docking/batches/{task_id}_ligands.sdf"
        batch_lig_ref = store.put_file(batch_lig_key, batch_local, overwrite=True)

    adapter = registry.get("docking", _DOCKING_ENGINE)
    cfg = _make_unidock_task_config(lead.dock_cfg)
    inputs = (
        TaskInputArtifact(
            logical_name="receptor",
            artifact_key=lead.receptor_key,
            local_filename="receptor.pdb",
            expected_sha256=lead.receptor_sha256,
        ),
        TaskInputArtifact(
            logical_name="ligand",
            artifact_key=batch_lig_ref.key,
            local_filename="ligand.sdf",
            expected_sha256=batch_lig_ref.sha256,
        ),
        TaskInputArtifact(
            logical_name="ref_ligand",
            artifact_key=lead.ref_ligand_key,
            local_filename="ref_ligand.sdf",
            expected_sha256=lead.ref_ligand_sha256,
        ),
    )
    staged_map = {art.logical_name: Path("../in") / art.local_filename for art in inputs}
    cmd = _apply_docking_resources(
        adapter.build_command(staged_map, Path("."), cfg),
        dock_cfg=lead.dock_cfg,
        urgent=urgent,
    )
    out_prefix = f"_runs/{project_id}/docking/batches/{task_id}"
    spec = TaskSpec(
        task_id=task_id,
        stage="docking",
        engine=_DOCKING_ENGINE,
        param_hash=batch_hash,
        command=cmd,
        inputs=inputs,
        output_prefix=out_prefix,
    )
    members = tuple(
        ManifestBatchMember(
            substance_id=p.substance.id,
            substance_name=p.substance.name,
            substance_inchikey=p.substance.inchikey,
            param_hash=p.param_hash,
            compute_insitu_rmsd=p.compute_insitu_rmsd,
        )
        for p in chunk
    )
    entry = ManifestDockingTask(
        task_id=task_id,
        receptor_frame_id=lead.frame.id,
        receptor_frame_name=lead.frame.name,
        target_name=lead.target_name,
        substance_id=lead.substance.id,
        substance_name=lead.substance.name,
        substance_inchikey=lead.substance.inchikey,
        param_hash=batch_hash,
        ref_ligand_key=lead.ref_ligand_key,
        receipt_key=f"{out_prefix}/{task_id}_result.json",
        compute_insitu_rmsd=False,
        batch_members=members,
    )
    return spec, entry


def _resolve_pose_state_ids_from_mols(
    mol_states_by_hash: Mapping[str, int],
    pose_mols: Sequence[Chem.Mol],
    sorted_indices: Sequence[int],
) -> dict[int, int | None]:
    """Maps energy-sorted 1-based `mode_index` to `SubstanceState.id` without re-reading SDF."""
    resolved: dict[int, int | None] = {}
    for rank_idx, orig_idx in enumerate(sorted_indices, start=1):
        _, _, _, st_hash, _, _ = get_microstate_identity(pose_mols[orig_idx])
        resolved[rank_idx] = mol_states_by_hash.get(st_hash)
    return resolved


def _stream_split_batch_sdf(
    batch_sdf: Path,
    out_dir: Path,
    name_by_ik: dict[str, str],
) -> dict[str, Path]:
    """
    Streams a multi-ligand batch SDF in O(1) memory, splitting molecule blocks by
    line-0 InChIKey title, rewriting line 0 to the canonical substance name, and
    appending each block directly to `<out_dir>/<inchikey>.sdf`.
    """
    written: dict[str, Path] = {}
    block_lines: list[str] = []
    with batch_sdf.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            block_lines.append(raw_line)
            if raw_line.strip() != "$$$$":
                continue
            ik = block_lines[0].strip() if block_lines else ""
            if ik in name_by_ik:
                block_lines[0] = f"{name_by_ik[ik]}\n"
                target = out_dir / f"{ik}.sdf"
                with target.open("a", encoding="utf-8") as out_f:
                    out_f.writelines(block_lines)
                written[ik] = target
            block_lines = []
    return written


def _link_run_poses(session: Session, run_id: int, pose_ids: Sequence[int]) -> None:
    bulk_link_docking_run_poses(session, docking_run_id=run_id, pose_ids=pose_ids)


def _get_or_create_docking_run(
    session: Session,
    *,
    run_name: str,
    mode: Literal["screening", "redocking"],
    config_snapshot_id: int | None,
) -> DockingRun:
    existing = session.scalar(select(DockingRun).where(DockingRun.name == run_name))
    if existing is not None:
        return existing
    run = DockingRun(
        name=run_name,
        mode=mode,
        config_snapshot_id=config_snapshot_id,
    )
    session.add(run)
    session.flush()
    return run


def _upsert_pose_set_for_substance(
    session: Session,
    *,
    receptor_frame_id: int,
    receptor_frame_name: str,
    substance_id: int,
    substance_inchikey: str,
    param_hash: str,
    artifact_key: str,
    local_sdf: Path,
    ref_local: Path | None,
    run_id: int,
    force: bool,
) -> None:
    states_by_hash = {
        st.state_hash: st.id
        for st in session.scalars(
            select(SubstanceState).where(SubstanceState.substance_id == substance_id)
        ).all()
    }
    pose_mols = read_all_sdf_mols(local_sdf, sanitize=False)
    pose_set, sorted_indices = build_docking_pose_set_with_order(
        local_sdf,
        receptor_frame_name=receptor_frame_name,
        substance_inchikey=substance_inchikey,
        param_hash=param_hash,
        artifact_key=artifact_key,
        reference_ligand_sdf=ref_local,
        pose_mols=pose_mols,
    )

    sub_obj = session.get(Substance, substance_id)
    heavy_atoms = compute_heavy_atom_count(sub_obj.smiles) if sub_obj is not None else 0
    state_ids_by_mode = _resolve_pose_state_ids_from_mols(
        states_by_hash, pose_mols, sorted_indices
    )
    pose_ids: list[int] = []
    for rec in pose_set.poses:
        st_id = state_ids_by_mode.get(rec.mode_index)
        existing = session.scalar(
            select(DockingPose).where(
                DockingPose.receptor_frame_id == receptor_frame_id,
                DockingPose.substance_id == substance_id,
                DockingPose.substance_state_id == st_id,
                DockingPose.engine == _DOCKING_ENGINE,
                DockingPose.param_hash == param_hash,
                DockingPose.mode_index == rec.mode_index,
            )
        )
        rounded_aff = round(rec.vina_affinity, _FLOAT_ROUND_DIGITS)
        le_val = (
            compute_ligand_efficiency(rounded_aff, heavy_atoms) if heavy_atoms > 0 else None
        )
        if existing is None:
            existing = DockingPose(
                receptor_frame_id=receptor_frame_id,
                substance_id=substance_id,
                substance_state_id=st_id,
                engine=_DOCKING_ENGINE,
                param_hash=param_hash,
                mode_index=rec.mode_index,
                vina_affinity=rounded_aff,
                ligand_efficiency=le_val,
                insitu_rmsd=rec.insitu_rmsd,
                artifact_key=artifact_key,
            )
            session.add(existing)
            session.flush()
        elif force:
            existing.vina_affinity = rounded_aff
            existing.ligand_efficiency = le_val
            existing.insitu_rmsd = rec.insitu_rmsd
            existing.artifact_key = artifact_key
            session.flush()
        pose_ids.append(existing.id)

    if force:
        stale_rows = list(
            session.scalars(
                select(DockingPose).where(
                    DockingPose.receptor_frame_id == receptor_frame_id,
                    DockingPose.substance_id == substance_id,
                    DockingPose.engine == _DOCKING_ENGINE,
                    DockingPose.param_hash == param_hash,
                    DockingPose.mode_index > len(pose_set.poses),
                )
            ).all()
        )
        for stale in stale_rows:
            session.delete(stale)
        if stale_rows:
            session.flush()

    _link_run_poses(session, run_id, pose_ids)


def _fetch_substance_states_map(
    session: Session, substance_ids: Sequence[int]
) -> dict[int, dict[str, int]]:
    unique_ids = sorted(set(substance_ids))
    result: dict[int, dict[str, int]] = {}
    for start in range(0, len(unique_ids), SQLITE_IN_BATCH_SIZE):
        chunk = unique_ids[start : start + SQLITE_IN_BATCH_SIZE]
        rows = session.execute(
            select(
                SubstanceState.id,
                SubstanceState.substance_id,
                SubstanceState.state_hash,
            ).where(SubstanceState.substance_id.in_(chunk))
        ).all()
        for st_id, sub_id, st_hash in rows:
            result.setdefault(int(sub_id), {})[str(st_hash)] = int(st_id)
    return result


def _fetch_substance_heavy_atoms(
    session: Session, substance_ids: Sequence[int]
) -> dict[int, int]:
    unique_ids = sorted(set(substance_ids))
    result: dict[int, int] = {}
    for start in range(0, len(unique_ids), SQLITE_IN_BATCH_SIZE):
        chunk = unique_ids[start : start + SQLITE_IN_BATCH_SIZE]
        for sid, smi in session.execute(
            select(Substance.id, Substance.smiles).where(Substance.id.in_(chunk))
        ).all():
            result[int(sid)] = compute_heavy_atom_count(str(smi))
    return result


@dataclass(frozen=True, slots=True)
class _PreparedBatchMember:
    """Thread-safe parsed output and uploaded artifact ref for one batched ligand."""

    artifact_ref: ArtifactRef
    pose_rows: tuple[DockedPoseBulkRow, ...]


def _prepare_one_batch_member(
    store: ArtifactStore,
    receptor_frame_name: str,
    member: ManifestBatchMember,
    sub_local: Path,
    ref_local: Path | None,
    sub_states: Mapping[str, int],
    member_heavy: int,
) -> _PreparedBatchMember:
    short_h = member.param_hash[:12]
    ik = member.substance_inchikey
    cache_key = (
        f"docking/cache/{receptor_frame_name}/"
        f"{_DOCKING_ENGINE}_{short_h}/{ik[:2]}/{ik}/docked_poses.sdf"
    )
    sub_ref = store.put_file(cache_key, sub_local, overwrite=True)
    pose_mols = read_all_sdf_mols(sub_local, sanitize=False)
    pose_set, sorted_indices = build_docking_pose_set_with_order(
        sub_local,
        receptor_frame_name=receptor_frame_name,
        substance_inchikey=ik,
        param_hash=member.param_hash,
        artifact_key=sub_ref.key,
        reference_ligand_sdf=ref_local if member.compute_insitu_rmsd else None,
        pose_mols=pose_mols,
    )
    state_ids_by_mode = _resolve_pose_state_ids_from_mols(
        sub_states, pose_mols, sorted_indices
    )
    member_rows: list[DockedPoseBulkRow] = []
    for rec in pose_set.poses:
        st_id = state_ids_by_mode.get(rec.mode_index)
        rounded_aff = round(rec.vina_affinity, _FLOAT_ROUND_DIGITS)
        le_val = (
            compute_ligand_efficiency(rounded_aff, member_heavy)
            if member_heavy > 0
            else None
        )
        member_rows.append(
            DockedPoseBulkRow(
                substance_id=member.substance_id,
                substance_state_id=st_id,
                param_hash=member.param_hash,
                mode_index=rec.mode_index,
                vina_affinity=rounded_aff,
                ligand_efficiency=le_val,
                insitu_rmsd=rec.insitu_rmsd,
                artifact_key=sub_ref.key,
            )
        )
    return _PreparedBatchMember(artifact_ref=sub_ref, pose_rows=tuple(member_rows))


def _ingest_batch_docking_task(
    session: Session,
    store: ArtifactStore,
    entry: ManifestDockingTask,
    batch_sdf_key: str,
    run_id: int,
    *,
    force: bool,
    reconcile_workers: int,
) -> int:
    with tempfile.TemporaryDirectory(prefix="sbdd_dock_batch_rec_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        batch_local = tmp_root / "batch_docked.sdf"
        store.get_file(batch_sdf_key, batch_local)
        name_by_ik = {m.substance_inchikey: m.substance_name for m in entry.batch_members}
        sdfs_by_ik = _stream_split_batch_sdf(batch_local, tmp_root, name_by_ik)

        ref_local: Path | None = None
        if any(m.compute_insitu_rmsd for m in entry.batch_members):
            ref_local = tmp_root / "ref_ligand.sdf"
            store.get_file(entry.ref_ligand_key, ref_local)

        present_items: list[tuple[ManifestBatchMember, Path]] = []
        for member in entry.batch_members:
            sub_local = sdfs_by_ik.get(member.substance_inchikey)
            if sub_local is None:
                _LOGGER.warning(
                    "Batched docking task '%s' produced zero poses for substance '%s' (%s); skipping.",
                    entry.task_id,
                    member.substance_name,
                    member.substance_inchikey,
                )
                continue
            present_items.append((member, sub_local))

        if not present_items:
            raise OrchestrationError(
                f"Batched docking task {entry.task_id!r} produced zero valid poses for all "
                f"{len(entry.batch_members)} substance(s)."
            )

        member_sub_ids = [m.substance_id for m, _ in present_items]
        states_by_sub = _fetch_substance_states_map(session, member_sub_ids)
        heavy_by_sub = _fetch_substance_heavy_atoms(session, member_sub_ids)

        worker_count = max(1, min(reconcile_workers, len(present_items)))
        if worker_count == 1:
            prepared_list = [
                _prepare_one_batch_member(
                    store,
                    entry.receptor_frame_name,
                    member,
                    sub_local,
                    ref_local,
                    states_by_sub.get(member.substance_id, {}),
                    heavy_by_sub.get(member.substance_id, 0),
                )
                for member, sub_local in present_items
            ]
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                futures = [
                    pool.submit(
                        _prepare_one_batch_member,
                        store,
                        entry.receptor_frame_name,
                        member,
                        sub_local,
                        ref_local,
                        states_by_sub.get(member.substance_id, {}),
                        heavy_by_sub.get(member.substance_id, 0),
                    )
                    for member, sub_local in present_items
                ]
                prepared_list = [fut.result() for fut in futures]

        sub_refs = [item.artifact_ref for item in prepared_list]
        pose_rows = [row for item in prepared_list for row in item.pose_rows]
        bulk_register_artifacts(session, sub_refs, kind="docked_poses_sdf", overwrite=force)
        bulk_replace_docked_poses(
            session,
            receptor_frame_id=entry.receptor_frame_id,
            engine=_DOCKING_ENGINE,
            rows=pose_rows,
            docking_run_id=run_id,
            force=force,
        )
        return len(prepared_list)


def _ingest_one_docking_task(
    session: Session,
    store: ArtifactStore,
    entry: ManifestDockingTask,
    res_obj: TaskResult,
    run_id: int,
    *,
    force: bool,
    reconcile_workers: int,
) -> int:
    out_by_name = {o.logical_name: o for o in res_obj.outputs}
    if "docked_sdf" not in out_by_name:
        raise OrchestrationError(
            f"Docking task {entry.task_id!r} missing required 'docked_sdf' output."
        )
    if entry.batch_members:
        return _ingest_batch_docking_task(
            session,
            store,
            entry,
            out_by_name["docked_sdf"].artifact_key,
            run_id,
            force=force,
            reconcile_workers=reconcile_workers,
        )

    sdf_ref = store.stat(out_by_name["docked_sdf"].artifact_key)
    register_artifact(session, sdf_ref, kind="docked_poses_sdf", overwrite=force)

    with tempfile.TemporaryDirectory(prefix="sbdd_dock_rec_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        local_sdf = tmp_root / "docked_poses.sdf"
        store.get_file(sdf_ref.key, local_sdf)
        ref_local: Path | None = None
        if entry.compute_insitu_rmsd:
            ref_local = tmp_root / "ref_ligand.sdf"
            store.get_file(entry.ref_ligand_key, ref_local)
        _upsert_pose_set_for_substance(
            session,
            receptor_frame_id=entry.receptor_frame_id,
            receptor_frame_name=entry.receptor_frame_name,
            substance_id=entry.substance_id,
            substance_inchikey=entry.substance_inchikey,
            param_hash=entry.param_hash,
            artifact_key=sdf_ref.key,
            local_sdf=local_sdf,
            ref_local=ref_local,
            run_id=run_id,
            force=force,
        )
    return 1


def query_docking_table_rows(
    session: Session,
    *,
    run_name: str | None = None,
    mode: Literal["screening", "redocking"] | None = None,
) -> list[DockingTableRow]:
    """Queries top-1 ranked docking results via SQL window functions and scalar joins."""
    run_stmt = select(DockingRun.id, DockingRun.name, DockingRun.mode)
    if run_name is not None:
        run_stmt = run_stmt.where(DockingRun.name == run_name)
    if mode is not None:
        run_stmt = run_stmt.where(DockingRun.mode == mode)
    runs = session.execute(run_stmt.order_by(DockingRun.created_at.desc())).all()
    if not runs:
        return []

    rows: list[DockingTableRow] = []
    for run_id, r_name, r_mode in runs:
        partition_cols = (
            DockingPose.receptor_frame_id,
            DockingPose.substance_id,
            DockingPose.engine,
            DockingPose.param_hash,
        )
        if r_mode == "redocking":
            order_cols = (
                case((DockingPose.insitu_rmsd.is_(None), 1), else_=0),
                DockingPose.insitu_rmsd.asc(),
                DockingPose.vina_affinity.asc(),
                DockingPose.mode_index.asc(),
            )
        else:
            order_cols = (
                DockingPose.vina_affinity.asc(),
                DockingPose.mode_index.asc(),
            )

        ranked_subq = (
            select(
                DockingPose.receptor_frame_id.label("receptor_frame_id"),
                DockingPose.substance_id.label("substance_id"),
                DockingPose.engine.label("engine"),
                DockingPose.param_hash.label("param_hash"),
                DockingPose.vina_affinity.label("vina_affinity"),
                DockingPose.ligand_efficiency.label("ligand_efficiency"),
                DockingPose.insitu_rmsd.label("insitu_rmsd"),
                DockingPose.mode_index.label("mode_index"),
                DockingPose.artifact_key.label("artifact_key"),
                func.row_number()
                .over(partition_by=partition_cols, order_by=order_cols)
                .label("rn"),
                func.count(DockingPose.id)
                .over(partition_by=partition_cols)
                .label("n_modes"),
            )
            .join(DockingRunPose, DockingRunPose.docking_pose_id == DockingPose.id)
            .where(DockingRunPose.docking_run_id == int(run_id))
            .subquery()
        )
        top_stmt = (
            select(
                Target.name,
                ReceptorFrame.name,
                Substance.name,
                Substance.inchikey,
                ranked_subq.c.engine,
                ranked_subq.c.param_hash,
                ranked_subq.c.vina_affinity,
                ranked_subq.c.ligand_efficiency,
                ranked_subq.c.insitu_rmsd,
                ranked_subq.c.mode_index,
                ranked_subq.c.n_modes,
                ranked_subq.c.artifact_key,
            )
            .join(ReceptorFrame, ReceptorFrame.id == ranked_subq.c.receptor_frame_id)
            .join(Target, Target.id == ReceptorFrame.target_id)
            .join(Substance, Substance.id == ranked_subq.c.substance_id)
            .where(ranked_subq.c.rn == 1)
        )
        for (
            target_name,
            frame_name,
            sub_name,
            ik,
            eng,
            p_hash,
            vina_aff,
            le_val,
            rmsd_val,
            mode_idx,
            n_modes,
            art_key,
        ) in session.execute(top_stmt).all():
            rows.append(
                DockingTableRow(
                    run_name=str(r_name),
                    mode=str(r_mode),
                    target_name=str(target_name),
                    frame_name=str(frame_name),
                    substance_name=str(sub_name),
                    inchikey=str(ik),
                    engine=str(eng),
                    param_hash=str(p_hash),
                    best_vina_affinity=float(vina_aff),
                    ligand_efficiency=float(le_val) if le_val is not None else None,
                    insitu_rmsd=float(rmsd_val) if rmsd_val is not None else None,
                    best_mode_index=int(mode_idx),
                    n_modes=int(n_modes),
                    artifact_key=str(art_key),
                )
            )
    rows = _attach_profiles_to_rows(session, rows)
    rows.sort(key=lambda r: (r.best_vina_affinity, r.frame_name, r.substance_name))
    return rows


def _attach_profiles_to_rows(
    session: Session, rows: list[DockingTableRow]
) -> list[DockingTableRow]:
    if not rows:
        return rows
    iks = sorted({r.inchikey for r in rows})
    ik_to_sub_id: dict[str, int] = {}
    for start in range(0, len(iks), SQLITE_IN_BATCH_SIZE):
        chunk = iks[start : start + SQLITE_IN_BATCH_SIZE]
        for sid, ik in session.execute(
            select(Substance.id, Substance.inchikey).where(Substance.inchikey.in_(chunk))
        ).all():
            ik_to_sub_id[str(ik)] = int(sid)
    sub_ids = list(ik_to_sub_id.values())
    physchem_map = bulk_fetch_latest_physchem(session, sub_ids)
    admet_map = bulk_fetch_latest_admet(session, sub_ids)
    if not physchem_map and not admet_map:
        return rows
    return [
        DockingTableRow(
            run_name=r.run_name,
            mode=r.mode,
            target_name=r.target_name,
            frame_name=r.frame_name,
            substance_name=r.substance_name,
            inchikey=r.inchikey,
            engine=r.engine,
            param_hash=r.param_hash,
            best_vina_affinity=r.best_vina_affinity,
            ligand_efficiency=r.ligand_efficiency,
            insitu_rmsd=r.insitu_rmsd,
            best_mode_index=r.best_mode_index,
            n_modes=r.n_modes,
            artifact_key=r.artifact_key,
            physchem=physchem_map.get(ik_to_sub_id[r.inchikey])
            if r.inchikey in ik_to_sub_id
            else None,
            admet=admet_map.get(ik_to_sub_id[r.inchikey])
            if r.inchikey in ik_to_sub_id
            else None,
        )
        for r in rows
    ]


def _format_export_scalar(val: float | int | bool | str | None) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def _write_docking_table_csv(
    rows: Sequence[DockingTableRow],
    dest: Path,
    *,
    fmt: Literal["csv", "tsv"],
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    delim = "\t" if fmt == "tsv" else ","
    has_le = any(r.ligand_efficiency is not None for r in rows)
    has_physchem = any(r.physchem is not None for r in rows)
    has_admet = any(r.admet is not None for r in rows)
    headers = [
        "run_name",
        "mode",
        "target",
        "frame",
        "substance",
        "inchikey",
        "engine",
        "param_hash",
        "vina_affinity_kcal_mol",
    ]
    if has_le:
        headers.append("ligand_efficiency")
    headers.extend(
        [
            "insitu_rmsd_angstrom",
            "best_mode_index",
            "n_modes",
            "artifact_key",
        ]
    )
    if has_physchem:
        headers.extend(PHYSCHEM_EXPORT_COLUMNS)
    if has_admet:
        headers.extend(csv_col for csv_col, _ in ADMET_AI_EXPORT_COLUMNS)

    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter=delim)
        writer.writerow(headers)
        for r in rows:
            row_vals: list[str | int] = [
                r.run_name,
                r.mode,
                r.target_name,
                r.frame_name,
                r.substance_name,
                r.inchikey,
                r.engine,
                r.param_hash[:12],
                f"{r.best_vina_affinity:.4f}",
            ]
            if has_le:
                row_vals.append(_format_export_scalar(r.ligand_efficiency))
            row_vals.extend(
                [
                    "" if r.insitu_rmsd is None else f"{r.insitu_rmsd:.3f}",
                    r.best_mode_index,
                    r.n_modes,
                    r.artifact_key,
                ]
            )
            if has_physchem:
                phy = r.physchem
                row_vals.extend(
                    "" if phy is None else _format_export_scalar(phy.get(col))
                    for col in PHYSCHEM_EXPORT_COLUMNS
                )
            if has_admet:
                adm = r.admet
                row_vals.extend(
                    "" if adm is None else _format_export_scalar(adm.get(sql_col))
                    for _, sql_col in ADMET_AI_EXPORT_COLUMNS
                )
            writer.writerow(row_vals)


def export_docking_tables(
    project_dir: Path,
    *,
    run_name: str | None = None,
    mode: Literal["screening", "redocking"] | None = None,
    out_path: Path | None = None,
    fmt: Literal["csv", "tsv"] = "csv",
) -> list[DockingTableRow]:
    """Queries ranked docking rows and optionally exports them to CSV or TSV."""
    resolved_dir = project_dir.expanduser().resolve()
    _, factory = init_project_db(resolved_dir / PROJECT_DB_FILENAME, create_if_missing=False)
    with session_scope(factory) as session:
        rows = query_docking_table_rows(session, run_name=run_name, mode=mode)

    if out_path is not None:
        _write_docking_table_csv(rows, out_path.expanduser().resolve(), fmt=fmt)
    return rows


def reconcile_docking_manifest(
    project_dir: Path,
    store: ArtifactStore,
    *,
    manifest_path: Path | None = None,
    reconcile_workers: int = DEFAULT_RECONCILE_WORKERS,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> DockingReconcileResult:
    """Single-Writer ACID reconciliation of completed Uni-Dock tasks into 3NF SQLite."""
    resolved_dir = project_dir.expanduser().resolve()
    m_path = (
        manifest_path.expanduser().resolve()
        if manifest_path is not None
        else resolved_dir / DOCKING_MANIFEST_FILENAME
    )
    if not m_path.is_file():
        raise FileNotFoundError(f"FATAL: Docking manifest not found: {m_path}")

    manifest = DockingManifest.model_validate_json(m_path.read_text(encoding="utf-8"))
    _, factory = init_project_db(resolved_dir / PROJECT_DB_FILENAME, create_if_missing=False)

    pending: list[str] = []
    failed: list[str] = []
    reconciled_pairs = 0

    with session_scope(factory) as session:
        run = _get_or_create_docking_run(
            session,
            run_name=manifest.run_name,
            mode=manifest.mode,
            config_snapshot_id=manifest.config_snapshot_id,
        )
        for cp in manifest.cached_pairs:
            cached_ids = list(
                session.scalars(
                    select(DockingPose.id).where(
                        DockingPose.receptor_frame_id == cp.receptor_frame_id,
                        DockingPose.substance_id == cp.substance_id,
                        DockingPose.engine == _DOCKING_ENGINE,
                        DockingPose.param_hash == cp.param_hash,
                    )
                ).all()
            )
            _link_run_poses(session, run.id, cached_ids)

        total_tasks = len(manifest.delta_tasks)
        for task_idx, entry in enumerate(manifest.delta_tasks, start=1):
            if not store.exists(entry.receipt_key):
                pending.append(entry.task_id)
            else:
                res_obj = TaskResult.model_validate_json(
                    store.read_bytes(entry.receipt_key).decode("utf-8")
                )
                if res_obj.status != "succeeded":
                    failed.append(entry.task_id)
                else:
                    reconciled_pairs += _ingest_one_docking_task(
                        session,
                        store,
                        entry,
                        res_obj,
                        run.id,
                        force=manifest.force,
                        reconcile_workers=reconcile_workers,
                    )
            if progress_callback is not None:
                progress_callback(task_idx, total_tasks, entry.task_id)

        rows = query_docking_table_rows(session, run_name=manifest.run_name)

    return DockingReconcileResult(
        run_name=manifest.run_name,
        mode=manifest.mode,
        reconciled_pairs=reconciled_pairs,
        cached_pairs=len(manifest.cached_pairs),
        pending_tasks=tuple(pending),
        failed_tasks=tuple(failed),
        rows=tuple(rows),
    )


def _resolve_frame_docking_config(
    session: Session,
    project_cfg: ProjectConfig,
    *,
    frame_name: str,
    box_dims_override: tuple[float, float, float] | None,
) -> DockingConfig:
    resolved_cfg, _ = resolve_effective_config(
        project_cfg,
        session=session,
        frame_name=frame_name,
    )
    frame_dock_cfg = resolved_cfg.docking
    if frame_dock_cfg is None:
        raise ValueError(f"FATAL: Effective docking config missing for frame '{frame_name}'.")
    if box_dims_override is not None:
        return frame_dock_cfg.model_copy(update={"box_dims_angstrom": box_dims_override})
    return frame_dock_cfg


def _plan_screening_pairs(
    session: Session,
    store: ArtifactStore,
    project_cfg: ProjectConfig,
    *,
    target: str | None,
    frames: Sequence[str] | None,
    library: str | None,
    ligands: Sequence[str] | None,
    ref_ligand_override: Path | None,
    box_dims_override: tuple[float, float, float] | None,
) -> list[_PlannedPair]:
    ready_frames = _select_ready_frames(session, target=target, frames=frames)
    ready_ligands = _select_ready_ligands(session, library=library, ligands=ligands)

    planned: list[_PlannedPair] = []
    for frame in ready_frames:
        if not frame.artifact_key:
            raise ValueError(
                f"FATAL: Prepared ReceptorFrame '{frame.name}' is missing pdb_artifact_key."
            )
        eff_cfg = _resolve_frame_docking_config(
            session,
            project_cfg,
            frame_name=frame.name,
            box_dims_override=box_dims_override,
        )
        rec_sha = _require_store_sha256(store, frame.artifact_key, f"receptor '{frame.name}'")
        ref_key, ref_sha = _resolve_frame_ref_ligand_key(frame, store, ref_ligand_override)
        cof_fps = _cofactor_fingerprints_for_frame(frame, store)
        _write_cgo_box_artifact(
            store, frame_name=frame.name, ref_ligand_key=ref_key, dock_cfg=eff_cfg
        )
        for sub in ready_ligands:
            if not sub.artifact_key:
                raise ValueError(f"FATAL: Ligand '{sub.name}' is missing artifact_key.")
            lig_sha = _require_store_sha256(store, sub.artifact_key, f"ligand '{sub.name}'")
            p_hash = compute_docking_pair_param_hash(
                eff_cfg,
                receptor_sha256=rec_sha,
                cofactor_fingerprints=cof_fps,
                ref_ligand_sha256=ref_sha,
                ligand_sdf_sha256=lig_sha,
            )
            planned.append(
                _PlannedPair(
                    frame=frame,
                    target_name=frame.target.name,
                    substance=sub,
                    receptor_key=frame.artifact_key,
                    receptor_sha256=rec_sha,
                    ref_ligand_key=ref_key,
                    ref_ligand_sha256=ref_sha,
                    ligand_key=sub.artifact_key,
                    ligand_sha256=lig_sha,
                    param_hash=p_hash,
                    dock_cfg=eff_cfg,
                    compute_insitu_rmsd=False,
                )
            )
    return planned


def _plan_redock_pairs(
    session: Session,
    store: ArtifactStore,
    project_cfg: ProjectConfig,
    *,
    target: str | None,
    frames: Sequence[str] | None,
    box_dims_override: tuple[float, float, float] | None,
) -> list[_PlannedPair]:
    ready_frames = _select_ready_frames(session, target=target, frames=frames)

    planned: list[_PlannedPair] = []
    for frame in ready_frames:
        native_pose = next((p for p in frame.structural_poses if p.role == "ligand"), None)
        if native_pose is None:
            continue
        if not frame.artifact_key:
            raise ValueError(
                f"FATAL: Prepared ReceptorFrame '{frame.name}' is missing pdb_artifact_key."
            )
        eff_cfg = _resolve_frame_docking_config(
            session,
            project_cfg,
            frame_name=frame.name,
            box_dims_override=box_dims_override,
        )
        native_sub = native_pose.substance_state.substance
        if native_sub.state != "ready":
            raise ValueError(
                f"FATAL: Native ligand '{native_sub.name}' on frame '{frame.name}' is not prepared "
                f"(state={native_sub.state!r}). Run 'sbdd prep' first."
            )
        rec_sha = _require_store_sha256(store, frame.artifact_key, f"receptor '{frame.name}'")
        ref_sha = _require_store_sha256(
            store, native_pose.artifact_key, f"native ligand '{native_pose.name}'"
        )
        if not native_sub.artifact_key:
            raise ValueError(f"FATAL: Native ligand '{native_sub.name}' is missing artifact_key.")
        lig_sha = _require_store_sha256(store, native_sub.artifact_key, f"ligand '{native_sub.name}'")
        cof_fps = _cofactor_fingerprints_for_frame(frame, store)
        _write_cgo_box_artifact(
            store, frame_name=frame.name, ref_ligand_key=native_pose.artifact_key, dock_cfg=eff_cfg
        )
        p_hash = compute_docking_pair_param_hash(
            eff_cfg,
            receptor_sha256=rec_sha,
            cofactor_fingerprints=cof_fps,
            ref_ligand_sha256=ref_sha,
            ligand_sdf_sha256=lig_sha,
        )
        planned.append(
            _PlannedPair(
                frame=frame,
                target_name=frame.target.name,
                substance=native_sub,
                receptor_key=frame.artifact_key,
                receptor_sha256=rec_sha,
                ref_ligand_key=native_pose.artifact_key,
                ref_ligand_sha256=ref_sha,
                ligand_key=native_sub.artifact_key,
                ligand_sha256=lig_sha,
                param_hash=p_hash,
                dock_cfg=eff_cfg,
                compute_insitu_rmsd=True,
            )
        )
    if not planned:
        raise ValueError(
            "FATAL: No prepared holo ReceptorFrame with a native ligand pose found for redocking."
        )
    return planned


def _build_docking_task_specs(
    delta_pairs: Sequence[_PlannedPair],
    *,
    mode: Literal["screening", "redocking"],
    batch_size: int,
    project_id: str,
    store: ArtifactStore,
    registry: EngineRegistry,
    urgent: bool,
) -> tuple[list[TaskSpec], list[ManifestDockingTask]]:
    specs: list[TaskSpec] = []
    entries: list[ManifestDockingTask] = []
    if mode != "screening":
        for pair in delta_pairs:
            spec, entry = _build_unidock_task_spec(pair, registry=registry, urgent=urgent)
            specs.append(spec)
            entries.append(entry)
        return specs, entries

    grouped: dict[tuple[int, str], list[_PlannedPair]] = {}
    for pair in delta_pairs:
        grouped.setdefault((pair.frame.id, pair.ref_ligand_key), []).append(pair)

    batch_idx = 0
    for group_pairs in grouped.values():
        eff_batch_size = max(1, group_pairs[0].dock_cfg.batch_size or batch_size)
        for start in range(0, len(group_pairs), eff_batch_size):
            chunk = group_pairs[start : start + eff_batch_size]
            if len(chunk) == 1:
                spec, entry = _build_unidock_task_spec(
                    chunk[0], registry=registry, urgent=urgent
                )
            else:
                spec, entry = _build_unidock_batch_task_spec(
                    chunk,
                    batch_idx=batch_idx,
                    project_id=project_id,
                    store=store,
                    registry=registry,
                    urgent=urgent,
                )
                batch_idx += 1
            specs.append(spec)
            entries.append(entry)
    return specs, entries


def _execute_docking_plan(
    *,
    resolved_dir: Path,
    project_id: str,
    pipeline_cfg: PipelineConfig,
    store: ArtifactStore,
    mode: Literal["screening", "redocking"],
    run_name: str,
    dock_cfg: DockingConfig,
    planned: Sequence[_PlannedPair],
    force: bool,
    local: bool,
    urgent: bool,
    pipeline_config_path: Path | None,
    registry: EngineRegistry | None,
    slurm_engine: SlurmEngine | None,
    scratch_root: Path | None,
) -> DockingRunResult:
    _, factory = init_project_db(resolved_dir / PROJECT_DB_FILENAME, create_if_missing=False)
    active_registry = registry if registry is not None else EngineRegistry()
    if registry is None:
        register_docking_adapters(active_registry, unidock_bin=pipeline_cfg.tools.unidock_bin)
    active_slurm = (
        slurm_engine
        if slurm_engine is not None
        else SlurmEngine(cluster_config=pipeline_cfg.slurm)
    )

    with session_scope(factory) as session:
        snap = upsert_config_snapshot(
            session,
            stage="docking",
            engine=_DOCKING_ENGINE,
            param_hash=compute_param_hash(dock_cfg),
            canonical_json=dock_cfg.model_dump_json(),
        )
        cached_pairs, delta_pairs = _partition_cached_and_delta_pairs(
            session, store, planned, force=force
        )

    specs, delta_entries = _build_docking_task_specs(
        delta_pairs,
        mode=mode,
        batch_size=dock_cfg.batch_size,
        project_id=project_id,
        store=store,
        registry=active_registry,
        urgent=urgent,
    )

    manifest = DockingManifest(
        run_name=run_name,
        mode=mode,
        config_snapshot_id=snap.id,
        cached_pairs=tuple(
            ManifestCachedPair(
                receptor_frame_id=p.frame.id,
                substance_id=p.substance.id,
                param_hash=p.param_hash,
            )
            for p in cached_pairs
        ),
        delta_tasks=tuple(delta_entries),
        force=force,
    )
    manifest_path = resolved_dir / DOCKING_MANIFEST_FILENAME
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    if not specs:
        rec = reconcile_docking_manifest(resolved_dir, store, manifest_path=manifest_path)
        return DockingRunResult(
            run_name=run_name,
            mode=mode,
            execution_mode="cache_hit",
            cache_hits=len(cached_pairs),
            delta_count=0,
            submitted_jobs=(),
            manifest_path=manifest_path,
            rows=rec.rows,
        )

    if local:
        for spec in specs:
            execute_registered_task(
                spec,
                store=store,
                registry=active_registry,
                scratch_root=scratch_root,
            )
        rec = reconcile_docking_manifest(resolved_dir, store, manifest_path=manifest_path)
        return DockingRunResult(
            run_name=run_name,
            mode=mode,
            execution_mode="local",
            cache_hits=len(cached_pairs),
            delta_count=len(delta_pairs),
            submitted_jobs=(),
            manifest_path=manifest_path,
            rows=rec.rows,
        )

    if pipeline_cfg.storage.nfs_root is None:
        raise OrchestrationError(
            "Slurm log directory requires pipeline_cfg.storage.nfs_root to be configured."
        )
    log_dir = pipeline_cfg.storage.nfs_root / "_runs" / project_id / "docking" / "logs"
    submissions: list[SlurmJobSubmission] = []
    for spec in specs:
        spec_key = f"_runs/{project_id}/docking/{spec.task_id}_spec.json"
        store.put_bytes(
            spec_key,
            spec.model_dump_json(indent=2).encode("utf-8"),
            overwrite=True,
        )
        worker_argv: list[str] = [
            sys.executable,
            "-m",
            "sbdd",
            "worker",
            f"store://{spec_key}",
        ]
        if pipeline_config_path is not None:
            worker_argv.extend(["--config", str(pipeline_config_path.resolve())])
        submissions.append(
            active_slurm.submit_task(spec, worker_argv=worker_argv, log_dir=log_dir)
        )
    return DockingRunResult(
        run_name=run_name,
        mode=mode,
        execution_mode="slurm",
        cache_hits=len(cached_pairs),
        delta_count=len(delta_pairs),
        submitted_jobs=tuple(submissions),
        manifest_path=manifest_path,
        rows=(),
        slurm_log_dir=log_dir,
    )


def _default_run_name(prefix: str) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}"


def run_dock(
    project_dir: Path,
    pipeline_cfg: PipelineConfig,
    store: ArtifactStore,
    *,
    run_name: str | None = None,
    target: str | None = None,
    frames: Sequence[str] | None = None,
    library: str | None = None,
    ligands: Sequence[str] | None = None,
    ref_ligand: Path | None = None,
    box_dims: str | None = None,
    force: bool = False,
    local: bool = False,
    urgent: bool = False,
    pipeline_config_path: Path | None = None,
    registry: EngineRegistry | None = None,
    slurm_engine: SlurmEngine | None = None,
    scratch_root: Path | None = None,
) -> DockingRunResult:
    """Runs or submits virtual screening via Uni-Dock with 3NF physical param_hash caching."""
    resolved_dir = project_dir.expanduser().resolve()
    project_cfg = ConfigRepository.load_project_config(resolved_dir / PROJECT_CONFIG_FILENAME)
    dock_cfg = project_cfg.docking
    if dock_cfg is None:
        raise ValueError("FATAL: project.yaml is missing 'docking' configuration.")
    parsed_box = parse_box_dims(box_dims) if box_dims and box_dims.strip() else None
    _, factory = init_project_db(resolved_dir / PROJECT_DB_FILENAME, create_if_missing=False)
    with session_scope(factory) as session:
        planned = _plan_screening_pairs(
            session,
            store,
            project_cfg,
            target=target,
            frames=frames,
            library=library,
            ligands=ligands,
            ref_ligand_override=ref_ligand,
            box_dims_override=parsed_box,
        )
    return _execute_docking_plan(
        resolved_dir=resolved_dir,
        project_id=project_cfg.project_id,
        pipeline_cfg=pipeline_cfg,
        store=store,
        mode="screening",
        run_name=run_name or _default_run_name("dock"),
        dock_cfg=dock_cfg,
        planned=planned,
        force=force,
        local=local,
        urgent=urgent,
        pipeline_config_path=pipeline_config_path,
        registry=registry,
        slurm_engine=slurm_engine,
        scratch_root=scratch_root,
    )


def run_redock(
    project_dir: Path,
    pipeline_cfg: PipelineConfig,
    store: ArtifactStore,
    *,
    run_name: str | None = None,
    target: str | None = None,
    frames: Sequence[str] | None = None,
    box_dims: str | None = None,
    force: bool = False,
    local: bool = False,
    urgent: bool = False,
    pipeline_config_path: Path | None = None,
    registry: EngineRegistry | None = None,
    slurm_engine: SlurmEngine | None = None,
    scratch_root: Path | None = None,
) -> DockingRunResult:
    """Runs or submits 1-to-1 holo cognate redocking with automorphism-aware in-situ RMSD."""
    resolved_dir = project_dir.expanduser().resolve()
    project_cfg = ConfigRepository.load_project_config(resolved_dir / PROJECT_CONFIG_FILENAME)
    dock_cfg = project_cfg.docking
    if dock_cfg is None:
        raise ValueError("FATAL: project.yaml is missing 'docking' configuration.")
    parsed_box = parse_box_dims(box_dims) if box_dims and box_dims.strip() else None
    _, factory = init_project_db(resolved_dir / PROJECT_DB_FILENAME, create_if_missing=False)
    with session_scope(factory) as session:
        planned = _plan_redock_pairs(
            session,
            store,
            project_cfg,
            target=target,
            frames=frames,
            box_dims_override=parsed_box,
        )
    return _execute_docking_plan(
        resolved_dir=resolved_dir,
        project_id=project_cfg.project_id,
        pipeline_cfg=pipeline_cfg,
        store=store,
        mode="redocking",
        run_name=run_name or _default_run_name("redock"),
        dock_cfg=dock_cfg,
        planned=planned,
        force=force,
        local=local,
        urgent=urgent,
        pipeline_config_path=pipeline_config_path,
        registry=registry,
        slurm_engine=slurm_engine,
        scratch_root=scratch_root,
    )
