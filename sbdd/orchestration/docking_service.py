"""Full Uni-Dock screening, redocking, physical param_hash caching, ACID reconcile, and table export."""

from __future__ import annotations

import csv
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.orm import Session

from sbdd.config import (
    ConfigRepository,
    DockingConfig,
    PipelineConfig,
    compute_param_hash,
)
from sbdd.db import (
    DockingPose,
    DockingRun,
    DockingRunPose,
    Library,
    ReceptorFrame,
    Substance,
    SubstanceState,
    Target,
    init_project_db,
    query_library_substances,
    register_artifact,
    session_scope,
    upsert_config_snapshot,
)
from sbdd.domain.chem.box import cgo_box_lines, compute_autobox_geometry, parse_box_dims
from sbdd.domain.chem.identity import get_microstate_identity
from sbdd.domain.chem.sdf import read_all_sdf_mols
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.docking import (
    UniDockTaskConfig,
    build_docking_pose_set,
    register_docking_adapters,
)
from sbdd.orchestration.contracts import (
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
from sbdd.storage import ArtifactStore

DOCKING_MANIFEST_FILENAME: Final[str] = "docking_manifest.json"
_DOCKING_ENGINE: Final[str] = "unidock"
_FLOAT_ROUND_DIGITS: Final[int] = 4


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


class ManifestDockingTask(BaseModel):
    """Manifest entry for one Uni-Dock (receptor_frame, substance) pair."""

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


def _select_ready_frames(
    session: Session,
    *,
    target: str | None,
    frames: Sequence[str] | None,
) -> list[ReceptorFrame]:
    stmt = select(ReceptorFrame).where(ReceptorFrame.state == "ready")
    if target is not None:
        t_obj = session.scalar(select(Target).where(Target.name == target))
        if t_obj is None:
            raise ValueError(f"FATAL: Target '{target}' not found in database.")
        stmt = stmt.where(ReceptorFrame.target_id == t_obj.id)
    if frames:
        stmt = stmt.where(ReceptorFrame.name.in_(list(frames)))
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
    if library is not None:
        lib_row = session.scalar(select(Library).where(Library.name == library))
        if lib_row is None:
            raise ValueError(f"FATAL: Library '{library}' not found in database.")
        candidates = [
            s
            for s in query_library_substances(session, library)
            if s.substance_type == "ligand"
        ]
    else:
        candidates = list(
            session.scalars(
                select(Substance)
                .where(Substance.substance_type == "ligand")
                .order_by(Substance.name)
            ).all()
        )
    if ligands:
        wanted = set(ligands)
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
) -> tuple[list[_PlannedPair], list[_PlannedPair]]:
    cached: list[_PlannedPair] = []
    delta: list[_PlannedPair] = []
    for pair in planned:
        existing_poses = list(
            session.scalars(
                select(DockingPose).where(
                    DockingPose.receptor_frame_id == pair.frame.id,
                    DockingPose.substance_id == pair.substance.id,
                    DockingPose.engine == _DOCKING_ENGINE,
                    DockingPose.param_hash == pair.param_hash,
                )
            ).all()
        )
        if existing_poses and all(store.exists(p.artifact_key) for p in existing_poses):
            cached.append(pair)
        else:
            delta.append(pair)
    return cached, delta


def _build_unidock_task_spec(
    pair: _PlannedPair,
    *,
    registry: EngineRegistry,
    urgent: bool,
) -> tuple[TaskSpec, ManifestDockingTask]:
    adapter = registry.get("docking", _DOCKING_ENGINE)
    cfg = UniDockTaskConfig(
        search_mode=pair.dock_cfg.search_mode,
        scoring=pair.dock_cfg.scoring,
        refine_step=pair.dock_cfg.effective_refine_step,
        num_modes=pair.dock_cfg.num_modes,
        energy_range=pair.dock_cfg.energy_range,
        epik_penalties=pair.dock_cfg.epik_penalties,
        autobox_add=pair.dock_cfg.autobox_add,
        seed=pair.dock_cfg.seed,
        box_dims=pair.dock_cfg.box_dims_angstrom,
    )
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
    cmd = adapter.build_command(staged_map, Path("."), cfg)
    if urgent:
        cmd = cmd.model_copy(
            update={"resources": cmd.resources.model_copy(update={"partition": "urgent"})}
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


def _match_pose_state_id(
    mol_states_by_hash: dict[str, int],
    docked_sdf: Path,
    mode_idx: int,
) -> int | None:
    mols = read_all_sdf_mols(docked_sdf, sanitize=False)
    if mode_idx < 1 or mode_idx > len(mols):
        return None
    _, _, _, st_hash, _, _ = get_microstate_identity(mols[mode_idx - 1])
    return mol_states_by_hash.get(st_hash)


def _link_run_poses(session: Session, run_id: int, pose_ids: Sequence[int]) -> None:
    existing = set(
        session.scalars(
            select(DockingRunPose.docking_pose_id).where(
                DockingRunPose.docking_run_id == run_id
            )
        ).all()
    )
    for pid in pose_ids:
        if pid not in existing:
            session.add(DockingRunPose(docking_run_id=run_id, docking_pose_id=pid))
            existing.add(pid)
    session.flush()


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


def _ingest_one_docking_task(
    session: Session,
    store: ArtifactStore,
    entry: ManifestDockingTask,
    res_obj: TaskResult,
    run_id: int,
) -> None:
    out_by_name = {o.logical_name: o for o in res_obj.outputs}
    if "docked_sdf" not in out_by_name:
        raise OrchestrationError(
            f"Docking task {entry.task_id!r} missing required 'docked_sdf' output."
        )
    sdf_ref = store.stat(out_by_name["docked_sdf"].artifact_key)
    register_artifact(session, sdf_ref, kind="docked_poses_sdf")

    states_by_hash = {
        st.state_hash: st.id
        for st in session.scalars(
            select(SubstanceState).where(SubstanceState.substance_id == entry.substance_id)
        ).all()
    }

    with tempfile.TemporaryDirectory(prefix="sbdd_dock_rec_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        local_sdf = tmp_root / "docked_poses.sdf"
        store.get_file(sdf_ref.key, local_sdf)
        ref_local: Path | None = None
        if entry.compute_insitu_rmsd:
            ref_local = tmp_root / "ref_ligand.sdf"
            store.get_file(entry.ref_ligand_key, ref_local)

        pose_set = build_docking_pose_set(
            local_sdf,
            receptor_frame_name=entry.receptor_frame_name,
            substance_inchikey=entry.substance_inchikey,
            param_hash=entry.param_hash,
            artifact_key=sdf_ref.key,
            reference_ligand_sdf=ref_local,
        )

        pose_ids: list[int] = []
        for rec in pose_set.poses:
            st_id = _match_pose_state_id(states_by_hash, local_sdf, rec.mode_index)
            existing = session.scalar(
                select(DockingPose).where(
                    DockingPose.receptor_frame_id == entry.receptor_frame_id,
                    DockingPose.substance_id == entry.substance_id,
                    DockingPose.substance_state_id == st_id,
                    DockingPose.engine == _DOCKING_ENGINE,
                    DockingPose.param_hash == entry.param_hash,
                    DockingPose.mode_index == rec.mode_index,
                )
            )
            if existing is None:
                existing = DockingPose(
                    receptor_frame_id=entry.receptor_frame_id,
                    substance_id=entry.substance_id,
                    substance_state_id=st_id,
                    engine=_DOCKING_ENGINE,
                    param_hash=entry.param_hash,
                    mode_index=rec.mode_index,
                    vina_affinity=round(rec.vina_affinity, _FLOAT_ROUND_DIGITS),
                    insitu_rmsd=rec.insitu_rmsd,
                    artifact_key=sdf_ref.key,
                )
                session.add(existing)
                session.flush()
            pose_ids.append(existing.id)
        _link_run_poses(session, run_id, pose_ids)


def query_docking_table_rows(
    session: Session,
    *,
    run_name: str | None = None,
    mode: Literal["screening", "redocking"] | None = None,
) -> list[DockingTableRow]:
    """Queries top-1 ranked docking results from 3NF SQLite sorted by ascending physical energy."""
    run_stmt = select(DockingRun)
    if run_name is not None:
        run_stmt = run_stmt.where(DockingRun.name == run_name)
    if mode is not None:
        run_stmt = run_stmt.where(DockingRun.mode == mode)
    runs = list(session.scalars(run_stmt.order_by(DockingRun.created_at.desc())).all())
    if not runs:
        return []

    rows: list[DockingTableRow] = []
    for run in runs:
        poses = list(
            session.scalars(
                select(DockingPose)
                .join(DockingRunPose, DockingRunPose.docking_pose_id == DockingPose.id)
                .where(DockingRunPose.docking_run_id == run.id)
                .order_by(DockingPose.vina_affinity.asc(), DockingPose.mode_index.asc())
            ).all()
        )
        grouped: dict[tuple[int, int, str, str], list[DockingPose]] = {}
        for pose in poses:
            key = (pose.receptor_frame_id, pose.substance_id, pose.engine, pose.param_hash)
            grouped.setdefault(key, []).append(pose)

        for (fid, sid, eng, p_hash), grp in grouped.items():
            if run.mode == "redocking":
                best = min(
                    grp,
                    key=lambda p: (
                        p.insitu_rmsd if p.insitu_rmsd is not None else float("inf"),
                        p.vina_affinity,
                        p.mode_index,
                    ),
                )
            else:
                best = grp[0]
            frame = session.get(ReceptorFrame, fid)
            sub = session.get(Substance, sid)
            if frame is None or sub is None:
                continue
            rows.append(
                DockingTableRow(
                    run_name=run.name,
                    mode=run.mode,
                    target_name=frame.target.name,
                    frame_name=frame.name,
                    substance_name=sub.name,
                    inchikey=sub.inchikey,
                    engine=eng,
                    param_hash=p_hash,
                    best_vina_affinity=best.vina_affinity,
                    insitu_rmsd=best.insitu_rmsd,
                    best_mode_index=best.mode_index,
                    n_modes=len(grp),
                    artifact_key=best.artifact_key,
                )
            )
    rows.sort(key=lambda r: (r.best_vina_affinity, r.frame_name, r.substance_name))
    return rows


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
        dest = out_path.expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        delim = "\t" if fmt == "tsv" else ","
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
            "insitu_rmsd_angstrom",
            "best_mode_index",
            "n_modes",
            "artifact_key",
        ]
        with dest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter=delim)
            writer.writerow(headers)
            for r in rows:
                writer.writerow(
                    [
                        r.run_name,
                        r.mode,
                        r.target_name,
                        r.frame_name,
                        r.substance_name,
                        r.inchikey,
                        r.engine,
                        r.param_hash[:12],
                        f"{r.best_vina_affinity:.4f}",
                        "" if r.insitu_rmsd is None else f"{r.insitu_rmsd:.3f}",
                        r.best_mode_index,
                        r.n_modes,
                        r.artifact_key,
                    ]
                )
    return rows


def reconcile_docking_manifest(
    project_dir: Path,
    store: ArtifactStore,
    *,
    manifest_path: Path | None = None,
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

        for entry in manifest.delta_tasks:
            if not store.exists(entry.receipt_key):
                pending.append(entry.task_id)
                continue
            res_obj = TaskResult.model_validate_json(
                store.read_bytes(entry.receipt_key).decode("utf-8")
            )
            if res_obj.status != "succeeded":
                failed.append(entry.task_id)
                continue
            _ingest_one_docking_task(session, store, entry, res_obj, run.id)
            reconciled_pairs += 1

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


def _plan_screening_pairs(
    session: Session,
    store: ArtifactStore,
    project_cfg_dock: DockingConfig,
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
    eff_cfg = (
        project_cfg_dock.model_copy(update={"box_dims_angstrom": box_dims_override})
        if box_dims_override is not None
        else project_cfg_dock
    )

    planned: list[_PlannedPair] = []
    for frame in ready_frames:
        if not frame.artifact_key:
            raise ValueError(
                f"FATAL: Prepared ReceptorFrame '{frame.name}' is missing pdb_artifact_key."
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
    project_cfg_dock: DockingConfig,
    *,
    target: str | None,
    frames: Sequence[str] | None,
    box_dims_override: tuple[float, float, float] | None,
) -> list[_PlannedPair]:
    ready_frames = _select_ready_frames(session, target=target, frames=frames)
    eff_cfg = (
        project_cfg_dock.model_copy(update={"box_dims_angstrom": box_dims_override})
        if box_dims_override is not None
        else project_cfg_dock
    )

    planned: list[_PlannedPair] = []
    for frame in ready_frames:
        native_pose = next((p for p in frame.structural_poses if p.role == "ligand"), None)
        if native_pose is None:
            continue
        if not frame.artifact_key:
            raise ValueError(
                f"FATAL: Prepared ReceptorFrame '{frame.name}' is missing pdb_artifact_key."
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
        cached_pairs, delta_pairs = _partition_cached_and_delta_pairs(session, store, planned)

    specs: list[TaskSpec] = []
    delta_entries: list[ManifestDockingTask] = []
    for pair in delta_pairs:
        spec, entry = _build_unidock_task_spec(pair, registry=active_registry, urgent=urgent)
        specs.append(spec)
        delta_entries.append(entry)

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
            delta_count=len(specs),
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
        delta_count=len(specs),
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
            dock_cfg,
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
            dock_cfg,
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
        local=local,
        urgent=urgent,
        pipeline_config_path=pipeline_config_path,
        registry=registry,
        slurm_engine=slurm_engine,
        scratch_root=scratch_root,
    )
