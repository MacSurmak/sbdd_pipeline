"""3NF project management services: `sbdd rm`, `sbdd clean`, and live Slurm `squeue` status."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess

from sqlalchemy import select
from sqlalchemy.orm import Session

from sbdd.config import ConfigRepository
from sbdd.db import (
    ClusteringRun,
    ConfigOverride,
    DockingPose,
    DockingRun,
    EpikRun,
    EpikRunState,
    Library,
    MdSystem,
    ReceptorFrame,
    StructuralPose,
    Substance,
    SubstanceState,
    Target,
    init_project_db,
    md_system_cofactors,
    session_scope,
)
from sbdd.orchestration.import_service import (
    PROJECT_CONFIG_FILENAME,
    PROJECT_DB_FILENAME,
)
from sbdd.storage import ArtifactStore

SLURM_LOGS_DIRNAME: str = "slurm_logs"
_PREP_MANIFEST_FILENAME: str = "prep_manifest.json"
_DOCKING_MANIFEST_FILENAME: str = "docking_manifest.json"


@dataclass(frozen=True, slots=True)
class EntityRemovalResult:
    """Outcome of deleting a single named 3NF entity via `sbdd rm <name>`."""

    entity_type: str
    name: str
    detail: str
    deleted: bool


@dataclass(frozen=True, slots=True)
class LibraryPurgeResult:
    """Outcome of purging all screening libraries and non-structural substances."""

    removed_libraries: int
    removed_substances: int
    removed_screening_runs: int
    pruned_states: int


@dataclass(frozen=True, slots=True)
class ProjectCleanResult:
    """Outcome of `sbdd clean` across local project scratch and ArtifactStore `_runs/`."""

    removed_local_paths: tuple[str, ...]
    removed_store_keys: int


@dataclass(frozen=True, slots=True)
class SlurmQueueStatus:
    """Snapshot of live Slurm queue output for `sbdd status`."""

    available: bool
    output: str
    error: str | None = None


def _delete_scope_overrides(
    session: Session, *, scope_type: str, scope_ids: set[int]
) -> None:
    if not scope_ids:
        return
    rows = session.scalars(
        select(ConfigOverride).where(
            ConfigOverride.scope_type == scope_type,
            ConfigOverride.scope_id.in_(scope_ids),
        )
    ).all()
    for row in rows:
        session.delete(row)


def _cleanup_empty_epik_runs(
    session: Session, affected_epik_run_ids: set[int]
) -> None:
    if not affected_epik_run_ids:
        return
    non_empty_er_ids = set(
        session.scalars(
            select(EpikRunState.epik_run_id)
            .where(EpikRunState.epik_run_id.in_(affected_epik_run_ids))
            .distinct()
        ).all()
    )
    empty_er_ids = sorted(affected_epik_run_ids - non_empty_er_ids)
    if not empty_er_ids:
        return
    for er_obj in session.scalars(
        select(EpikRun).where(EpikRun.id.in_(empty_er_ids))
    ).all():
        session.delete(er_obj)


def _delete_substance_state_cascade(
    session: Session, st: SubstanceState, name: str
) -> EntityRemovalResult:
    poses = list(
        session.scalars(
            select(StructuralPose).where(StructuralPose.substance_state_id == st.id)
        ).all()
    )
    pose_ids = [p.id for p in poses]
    affected_systems: dict[int, MdSystem] = {}
    candidate_frame_ids: set[int] = set()

    for sys_lig in session.scalars(
        select(MdSystem).where(MdSystem.ligand_state_id == st.id)
    ).all():
        affected_systems[sys_lig.id] = sys_lig
        candidate_frame_ids.add(sys_lig.receptor_frame_id)

    for pose in poses:
        candidate_frame_ids.add(pose.receptor_frame_id)

    if pose_ids:
        for sys_cof in session.scalars(
            select(MdSystem)
            .join(
                md_system_cofactors,
                md_system_cofactors.c.md_system_id == MdSystem.id,
            )
            .where(md_system_cofactors.c.structural_pose_id.in_(pose_ids))
        ).all():
            affected_systems[sys_cof.id] = sys_cof
            candidate_frame_ids.add(sys_cof.receptor_frame_id)

    sys_ids_to_del = set(affected_systems)
    frames_to_del: list[ReceptorFrame] = []
    if candidate_frame_ids:
        candidate_frames = session.scalars(
            select(ReceptorFrame).where(ReceptorFrame.id.in_(candidate_frame_ids))
        ).all()
        sys_rows = session.execute(
            select(MdSystem.receptor_frame_id, MdSystem.id).where(
                MdSystem.receptor_frame_id.in_(candidate_frame_ids)
            )
        ).all()
        sys_by_frame: dict[int, list[int]] = {}
        for fid, sid in sys_rows:
            sys_by_frame.setdefault(int(fid), []).append(int(sid))
        for f_obj in candidate_frames:
            remaining_sys_ids = [
                sid for sid in sys_by_frame.get(f_obj.id, ()) if sid not in sys_ids_to_del
            ]
            if not remaining_sys_ids:
                frames_to_del.append(f_obj)

    frame_ids_to_del = {f_obj.id for f_obj in frames_to_del}
    affected_epik_run_ids = set(
        session.scalars(
            select(EpikRunState.epik_run_id).where(
                EpikRunState.substance_state_id == st.id
            )
        ).all()
    )

    _delete_scope_overrides(session, scope_type="system", scope_ids=sys_ids_to_del)
    _delete_scope_overrides(session, scope_type="frame", scope_ids=frame_ids_to_del)

    for s_obj in affected_systems.values():
        if s_obj.receptor_frame_id not in frame_ids_to_del:
            session.delete(s_obj)
    session.flush()

    for f_obj in frames_to_del:
        session.delete(f_obj)
    session.flush()

    session.delete(st)
    session.flush()

    _cleanup_empty_epik_runs(session, affected_epik_run_ids)

    return EntityRemovalResult(
        entity_type="SubstanceState",
        name=name,
        detail=(
            f"cascaded {len(pose_ids)} pose(s), {len(affected_systems)} system(s), "
            f"{len(frames_to_del)} orphaned frame(s)"
        ),
        deleted=True,
    )


def _remove_primary_entity(session: Session, name: str) -> EntityRemovalResult | None:
    target = session.scalar(select(Target).where(Target.name == name))
    if target is not None:
        frame_ids = set(
            session.scalars(
                select(ReceptorFrame.id).where(ReceptorFrame.target_id == target.id)
            ).all()
        )
        sys_ids = set(
            session.scalars(
                select(MdSystem.id).where(MdSystem.target_id == target.id)
            ).all()
        )
        _delete_scope_overrides(session, scope_type="system", scope_ids=sys_ids)
        _delete_scope_overrides(session, scope_type="frame", scope_ids=frame_ids)
        _delete_scope_overrides(session, scope_type="target", scope_ids={target.id})
        session.delete(target)
        return EntityRemovalResult(
            entity_type="Target",
            name=name,
            detail="and all associated frames/systems (CASCADE)",
            deleted=True,
        )

    sys_obj = session.scalar(select(MdSystem).where(MdSystem.name == name))
    if sys_obj is not None:
        _delete_scope_overrides(session, scope_type="system", scope_ids={sys_obj.id})
        session.delete(sys_obj)
        return EntityRemovalResult(
            entity_type="MdSystem",
            name=name,
            detail="and all associated trajectory chunks/analysis (CASCADE)",
            deleted=True,
        )

    frame = session.scalar(select(ReceptorFrame).where(ReceptorFrame.name == name))
    if frame is not None:
        sys_ids = set(
            session.scalars(
                select(MdSystem.id).where(MdSystem.receptor_frame_id == frame.id)
            ).all()
        )
        _delete_scope_overrides(session, scope_type="system", scope_ids=sys_ids)
        _delete_scope_overrides(session, scope_type="frame", scope_ids={frame.id})
        session.delete(frame)
        return EntityRemovalResult(
            entity_type="ReceptorFrame",
            name=name,
            detail="and associated poses/systems (CASCADE)",
            deleted=True,
        )

    pose = session.scalar(select(StructuralPose).where(StructuralPose.name == name))
    if pose is not None:
        session.delete(pose)
        return EntityRemovalResult(
            entity_type="StructuralPose", name=name, detail="", deleted=True
        )

    return None


def _remove_secondary_entity(session: Session, name: str) -> EntityRemovalResult | None:
    c_run = session.scalar(select(ClusteringRun).where(ClusteringRun.name == name))
    if c_run is not None:
        session.delete(c_run)
        return EntityRemovalResult(
            entity_type="ClusteringRun",
            name=name,
            detail="and associated clusters (CASCADE)",
            deleted=True,
        )

    d_run = session.scalar(select(DockingRun).where(DockingRun.name == name))
    if d_run is not None:
        session.delete(d_run)
        return EntityRemovalResult(
            entity_type="DockingRun",
            name=name,
            detail="(cached DockingPose records preserved)",
            deleted=True,
        )

    lib_obj = session.scalar(select(Library).where(Library.name == name))
    if lib_obj is not None:
        session.delete(lib_obj)
        return EntityRemovalResult(
            entity_type="Library",
            name=name,
            detail="(substances and docking cache preserved)",
            deleted=True,
        )

    st = session.scalar(select(SubstanceState).where(SubstanceState.state_hash == name))
    if st is not None:
        return _delete_substance_state_cascade(session, st, name)

    sub = session.scalar(
        select(Substance).where((Substance.name == name) | (Substance.inchikey == name))
    )
    if sub is not None:
        session.delete(sub)
        return EntityRemovalResult(
            entity_type="Substance", name=name, detail="", deleted=True
        )

    return None


def remove_entity(project_dir: Path, name: str) -> EntityRemovalResult:
    """Cascades deletion of a single named 3NF entity from the project SQLite database."""
    token = name.strip()
    if not token:
        raise ValueError("Entity name must be non-empty.")

    resolved_dir = project_dir.expanduser().resolve()
    _, factory = init_project_db(resolved_dir / PROJECT_DB_FILENAME, create_if_missing=False)
    with session_scope(factory) as session:
        res = _remove_primary_entity(session, token)
        if res is not None:
            return res
        res = _remove_secondary_entity(session, token)
        if res is not None:
            return res
    return EntityRemovalResult(
        entity_type="unknown", name=token, detail="not found in database", deleted=False
    )


def remove_all_libraries(project_dir: Path) -> LibraryPurgeResult:
    """
    Removes all screening Libraries, screening DockingRuns, and non-structural Substances
    while strictly preserving crystal/medoid receptors, native ligands, ready parameterized
    states (mol2+frcmod), and MD Systems.
    """
    resolved_dir = project_dir.expanduser().resolve()
    _, factory = init_project_db(resolved_dir / PROJECT_DB_FILENAME, create_if_missing=False)
    with session_scope(factory) as session:
        protected_sub_ids: set[int] = set(
            session.scalars(
                select(SubstanceState.substance_id)
                .join(StructuralPose, StructuralPose.substance_state_id == SubstanceState.id)
                .distinct()
            ).all()
        )
        protected_sub_ids.update(
            session.scalars(
                select(SubstanceState.substance_id)
                .join(MdSystem, MdSystem.ligand_state_id == SubstanceState.id)
                .distinct()
            ).all()
        )
        protected_sub_ids.update(
            session.scalars(
                select(SubstanceState.substance_id)
                .where(
                    SubstanceState.mol2_artifact_key.is_not(None),
                    SubstanceState.frcmod_artifact_key.is_not(None),
                )
                .distinct()
            ).all()
        )

        libs = session.scalars(select(Library)).all()
        n_libs = len(libs)
        for lib in libs:
            session.delete(lib)

        screen_runs = session.scalars(
            select(DockingRun).where(DockingRun.mode == "screening")
        ).all()
        n_runs = len(screen_runs)
        for run in screen_runs:
            session.delete(run)
        session.flush()

        all_subs = session.scalars(select(Substance)).all()
        n_subs = 0
        for sub in all_subs:
            if sub.id not in protected_sub_ids:
                session.delete(sub)
                n_subs += 1
        session.flush()

        referenced_state_ids: set[int] = set(
            session.scalars(select(StructuralPose.substance_state_id).distinct()).all()
        )
        referenced_state_ids.update(
            s_id
            for s_id in session.scalars(
                select(MdSystem.ligand_state_id).where(MdSystem.ligand_state_id.is_not(None))
            ).all()
            if s_id is not None
        )
        referenced_state_ids.update(
            s_id
            for s_id in session.scalars(
                select(DockingPose.substance_state_id).where(
                    DockingPose.substance_state_id.is_not(None)
                )
            ).all()
            if s_id is not None
        )

        raw_states = session.scalars(
            select(SubstanceState).where(SubstanceState.state == "raw")
        ).all()
        n_pruned = 0
        for st in raw_states:
            if st.id not in referenced_state_ids:
                session.delete(st)
                n_pruned += 1

    return LibraryPurgeResult(
        removed_libraries=n_libs,
        removed_substances=n_subs,
        removed_screening_runs=n_runs,
        pruned_states=n_pruned,
    )


def clean_project_scratch(
    project_dir: Path,
    *,
    store: ArtifactStore | None = None,
) -> ProjectCleanResult:
    """
    Cleans transient local manifests, Slurm log directories, `.tmp` scratch files,
    and ephemeral `_runs/{project_id}/` keys from ArtifactStore while preserving all
    canonical 3NF artifacts (`receptors/`, `ligands/`, `prep/`, `docking/cache/`).
    """
    resolved_dir = project_dir.expanduser().resolve()
    removed_local: list[str] = []

    for fname in (_PREP_MANIFEST_FILENAME, _DOCKING_MANIFEST_FILENAME):
        candidate = resolved_dir / fname
        if candidate.is_file():
            candidate.unlink()
            removed_local.append(fname)

    logs_dir = resolved_dir / SLURM_LOGS_DIRNAME
    if logs_dir.is_dir():
        shutil.rmtree(logs_dir)
        removed_local.append(f"{SLURM_LOGS_DIRNAME}/")

    for entry in sorted(resolved_dir.iterdir()):
        if entry.is_file() and entry.suffix == ".tmp":
            entry.unlink()
            removed_local.append(entry.name)

    removed_store_keys = 0
    cfg_path = resolved_dir / PROJECT_CONFIG_FILENAME
    if store is not None and cfg_path.is_file():
        proj_cfg = ConfigRepository.load_project_config(cfg_path)
        run_prefix = f"_runs/{proj_cfg.project_id}/"
        for key in store.list_keys(prefix=run_prefix):
            if store.delete(key):
                removed_store_keys += 1

    return ProjectCleanResult(
        removed_local_paths=tuple(removed_local),
        removed_store_keys=removed_store_keys,
    )


def query_slurm_queue(
    *,
    squeue_bin: str = "squeue",
    timeout_s: int = 15,
) -> SlurmQueueStatus:
    """Queries live Slurm `squeue` status gracefully without failing on non-Slurm hosts."""
    resolved_bin = shutil.which(squeue_bin)
    if resolved_bin is None:
        return SlurmQueueStatus(
            available=False,
            output="",
            error=f"squeue binary not found on this host ({squeue_bin})",
        )

    res = subprocess.run(
        [resolved_bin, "-o", "%.10i %.10P %.26j %.10u %.2t %.10M %.6D %R"],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        timeout=timeout_s,
        check=False,
    )
    if res.returncode != 0:
        stderr_txt = res.stderr.strip()
        err = stderr_txt if stderr_txt else f"squeue exited with code {res.returncode}"
        return SlurmQueueStatus(available=False, output="", error=err)
    return SlurmQueueStatus(available=True, output=res.stdout.rstrip())
