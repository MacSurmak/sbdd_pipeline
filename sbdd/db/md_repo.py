"""Database repository helpers for MD setup, dynamics, restraints, and trajectory chunks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, TypeAlias

TrajectoryReplicateStatus: TypeAlias = Literal["raw", "cleaned", "drifted", "disabled"]

from sqlalchemy import delete, func, select
from sqlalchemy.orm import joinedload

from dataclasses import dataclass

from sbdd.db.models import (
    ClusteringRun,
    TrajectoryCluster,
    Artifact,
    DockingPose,
    MdSystem,
    MmpbsaReplicate,
    ReceptorFrame,
    StructuralPose,
    SubstanceState,
    SystemRestraint,
    Target,
    TrajectoryChunk,
    TrajectoryReplicate,
    TrajectoryChunkStatus,
    md_system_cofactors,
)
from sbdd.db.session import DbSession
from sbdd.domain.errors import OrchestrationError


def get_max_done_chunk_end_ns(
    session: DbSession,
    *,
    md_system_id: int,
    replicate: int,
) -> float | None:
    """Returns the maximum `end_ns` among `status == 'completed'` trajectory chunks."""
    done_end_ns = session.scalar(
        select(func.max(TrajectoryChunk.end_ns)).where(
            TrajectoryChunk.md_system_id == md_system_id,
            TrajectoryChunk.replicate == replicate,
            TrajectoryChunk.status == "completed",
        )
    )
    return float(done_end_ns) if done_end_ns is not None else None


def query_md_systems(
    session: DbSession,
    *,
    state_filter: str | None = None,
    systems: Sequence[str] | None = None,
    target: str | None = None,
) -> list[MdSystem]:
    """Queries MdSystems filtered by optional state, system names, or target name."""
    stmt = select(MdSystem).order_by(MdSystem.id)
    if state_filter is not None:
        stmt = stmt.where(MdSystem.state == state_filter)
    if systems:
        cleaned = [s.strip() for s in systems if s.strip()]
        stmt = stmt.where(MdSystem.name.in_(cleaned))
    elif target:
        target_obj = session.scalar(select(Target).where(Target.name == target.strip()))
        if target_obj is None:
            raise OrchestrationError(
                f"Target '{target}' not found in project database."
            )
        stmt = stmt.where(MdSystem.target_id == target_obj.id)

    rows = list(session.scalars(stmt).all())
    if systems:
        requested = [s.strip() for s in systems if s.strip()]
        existing = set(
            session.scalars(
                select(MdSystem.name).where(MdSystem.name.in_(requested))
            ).all()
        )
        missing = [n for n in requested if n not in existing]
        if missing:
            raise OrchestrationError(
                f"MdSystem(s) not found in project database: {', '.join(missing)}"
            )
    return rows


def list_system_restraints(
    session: DbSession,
    md_system_id: int,
) -> list[SystemRestraint]:
    """Lists ordered position-restraint ladder rows for an MdSystem."""
    return list(
        session.scalars(
            select(SystemRestraint)
            .where(SystemRestraint.md_system_id == md_system_id)
            .order_by(SystemRestraint.step_order)
        ).all()
    )


def replace_system_restraints(
    session: DbSession,
    *,
    md_system_id: int,
    force_constants_kj: Sequence[float],
    selection_group: str,
    duration_ps: float,
) -> None:
    """Replaces all SystemRestraint ladder rows for an MdSystem atomically."""
    session.execute(
        delete(SystemRestraint).where(SystemRestraint.md_system_id == md_system_id)
    )
    for idx, fc_val in enumerate(force_constants_kj, start=1):
        session.add(
            SystemRestraint(
                md_system_id=md_system_id,
                step_order=idx,
                force_constant_kj=float(fc_val),
                selection_group=selection_group,
                duration_ps=duration_ps,
            )
        )


def list_completed_trajectory_chunks(
    session: DbSession,
    *,
    md_system_id: int,
    replicate: int,
) -> list[TrajectoryChunk]:
    """Lists completed TrajectoryChunk rows for `(md_system_id, replicate)` ordered by index."""
    return list(
        session.scalars(
            select(TrajectoryChunk)
            .where(
                TrajectoryChunk.md_system_id == md_system_id,
                TrajectoryChunk.replicate == replicate,
                TrajectoryChunk.status == "completed",
            )
            .order_by(TrajectoryChunk.chunk_index)
        ).all()
    )


def find_latest_equil_artifact_triplet(
    session: DbSession,
    *,
    system_name: str,
) -> tuple[str, str, str] | None:
    """Finds the latest completed `(eq_final.gro, eq_final.cpt, eq_final.tpr)` keys in 3NF `artifacts`."""
    prefix = f"systems/{system_name}/md/equil/"
    tpr_keys = list(
        session.scalars(
            select(Artifact.key)
            .where(Artifact.key.like(f"{prefix}%/eq_final.tpr"))
            .order_by(Artifact.id.desc())
        ).all()
    )
    for tpr_key in tpr_keys:
        parent = tpr_key.rsplit("/", 1)[0]
        gro_key = f"{parent}/eq_final.gro"
        cpt_key = f"{parent}/eq_final.cpt"
        present = set(
            session.scalars(
                select(Artifact.key).where(Artifact.key.in_((gro_key, cpt_key, tpr_key)))
            ).all()
        )
        if present == {gro_key, cpt_key, tpr_key}:
            return (gro_key, cpt_key, tpr_key)
    return None


def has_completed_trajectory_chunks(
    session: DbSession,
    *,
    md_system_id: int,
) -> bool:
    """Returns True if any replicate of `md_system_id` has a completed TrajectoryChunk row."""
    stmt = (
        select(TrajectoryChunk.id)
        .where(
            TrajectoryChunk.md_system_id == md_system_id,
            TrajectoryChunk.status == "completed",
        )
        .limit(1)
    )
    return session.execute(stmt).scalar_one_or_none() is not None


def upsert_trajectory_chunk(
    session: DbSession,
    *,
    md_system_id: int,
    replicate: int,
    chunk_index: int,
    start_ns: float,
    end_ns: float,
    status: TrajectoryChunkStatus,
    slurm_job_id: str | None = None,
    tpr_key: str | None = None,
    xtc_key: str | None = None,
    cpt_key: str | None = None,
) -> TrajectoryChunk:
    """Idempotently inserts or updates a TrajectoryChunk row by `(md_system_id, replicate, chunk_index)`."""
    existing = session.scalar(
        select(TrajectoryChunk).where(
            TrajectoryChunk.md_system_id == md_system_id,
            TrajectoryChunk.replicate == replicate,
            TrajectoryChunk.chunk_index == chunk_index,
        )
    )
    if existing is None:
        chunk = TrajectoryChunk(
            md_system_id=md_system_id,
            replicate=replicate,
            chunk_index=chunk_index,
            start_ns=start_ns,
            end_ns=end_ns,
            status=status,
            slurm_job_id=slurm_job_id,
            tpr_artifact_key=tpr_key,
            xtc_artifact_key=xtc_key,
            cpt_artifact_key=cpt_key,
        )
        session.add(chunk)
        return chunk

    existing.start_ns = start_ns
    existing.end_ns = end_ns
    existing.status = status
    if slurm_job_id is not None:
        existing.slurm_job_id = slurm_job_id
    if tpr_key is not None:
        existing.tpr_artifact_key = tpr_key
    if xtc_key is not None:
        existing.xtc_artifact_key = xtc_key
    if cpt_key is not None:
        existing.cpt_artifact_key = cpt_key
    return existing


def get_md_system_by_id(session: DbSession, md_system_id: int) -> MdSystem | None:
    """Fetches an MdSystem row by primary key."""
    return session.get(MdSystem, md_system_id)


def get_receptor_frame_by_id(session: DbSession, frame_id: int) -> ReceptorFrame | None:
    """Fetches a ReceptorFrame row by primary key."""
    return session.get(ReceptorFrame, frame_id)


def get_structural_pose_by_id(session: DbSession, pose_id: int) -> StructuralPose | None:
    """Fetches a StructuralPose row by primary key."""
    return session.get(StructuralPose, pose_id)


def find_frame_ligand_structural_pose(
    session: DbSession,
    *,
    receptor_frame_id: int,
    substance_state_id: int,
) -> StructuralPose | None:
    """Finds the first crystal/structural ligand pose for `(frame, state)`."""
    return session.scalar(
        select(StructuralPose)
        .where(
            StructuralPose.receptor_frame_id == receptor_frame_id,
            StructuralPose.substance_state_id == substance_state_id,
            StructuralPose.role == "ligand",
        )
        .order_by(StructuralPose.id)
    )


def find_frame_ligand_docking_pose(
    session: DbSession,
    *,
    receptor_frame_id: int,
    substance_state_id: int,
) -> DockingPose | None:
    """Finds the top-ranked DockingPose for `(frame, state)`."""
    return session.scalar(
        select(DockingPose)
        .where(
            DockingPose.receptor_frame_id == receptor_frame_id,
            DockingPose.substance_state_id == substance_state_id,
        )
        .order_by(DockingPose.mode_index, DockingPose.id)
    )


def get_substance_state_with_substance(
    session: DbSession,
    state_id: int,
) -> SubstanceState | None:
    """Fetches a SubstanceState with its parent Substance eagerly loaded."""
    return session.scalar(
        select(SubstanceState)
        .options(joinedload(SubstanceState.substance))
        .where(SubstanceState.id == state_id)
    )


def list_md_system_cofactor_poses(
    session: DbSession,
    md_system_id: int,
) -> list[StructuralPose]:
    """Lists cofactor/ion StructuralPoses attached to an MdSystem with state and substance eagerly loaded."""
    return list(
        session.scalars(
            select(StructuralPose)
            .options(
                joinedload(StructuralPose.substance_state).joinedload(
                    SubstanceState.substance
                )
            )
            .join(
                md_system_cofactors,
                md_system_cofactors.c.structural_pose_id == StructuralPose.id,
            )
            .where(md_system_cofactors.c.md_system_id == md_system_id)
            .order_by(StructuralPose.id.asc())
        ).all()
    )



def get_or_create_trajectory_replicate(
    session: DbSession,
    *,
    md_system_id: int,
    replicate: int,
    name: str,
) -> TrajectoryReplicate:
    """Returns an existing `TrajectoryReplicate` or creates a new `raw` row."""
    existing = session.scalar(
        select(TrajectoryReplicate).where(
            TrajectoryReplicate.md_system_id == md_system_id,
            TrajectoryReplicate.replicate == replicate,
        )
    )
    if existing is not None:
        return existing
    row = TrajectoryReplicate(
        md_system_id=md_system_id,
        replicate=replicate,
        name=name,
        status="raw",
    )
    session.add(row)
    session.flush()
    return row


def get_trajectory_replicate_by_name(
    session: DbSession,
    name: str,
) -> TrajectoryReplicate | None:
    """Returns a `TrajectoryReplicate` by unique trajectory name, or None."""
    return session.scalar(
        select(TrajectoryReplicate).where(TrajectoryReplicate.name == name)
    )


def query_trajectory_replicates(
    session: DbSession,
    *,
    systems: Sequence[str] | None = None,
    target: str | None = None,
    traj_names: Sequence[str] | None = None,
    statuses: Sequence[TrajectoryReplicateStatus] | None = None,
) -> list[TrajectoryReplicate]:
    """Queries `TrajectoryReplicate` rows filtered by system, target, trajectory name, and status."""
    stmt = (
        select(TrajectoryReplicate)
        .join(MdSystem, MdSystem.id == TrajectoryReplicate.md_system_id)
        .order_by(TrajectoryReplicate.name.asc())
    )
    if systems:
        stmt = stmt.where(MdSystem.name.in_(list(systems)))
    if target is not None and target.strip():
        stmt = (
            stmt.join(ReceptorFrame, ReceptorFrame.id == MdSystem.receptor_frame_id)
            .join(Target, Target.id == ReceptorFrame.target_id)
            .where(Target.name == target.strip())
        )
    if traj_names:
        stmt = stmt.where(TrajectoryReplicate.name.in_(list(traj_names)))
    if statuses:
        stmt = stmt.where(TrajectoryReplicate.status.in_(list(statuses)))
    return list(session.scalars(stmt).all())


def list_completed_replicates_for_system(
    session: DbSession,
    *,
    md_system_id: int,
) -> list[int]:
    """Returns sorted distinct replicate indices with at least one completed `TrajectoryChunk`."""
    stmt = (
        select(TrajectoryChunk.replicate)
        .where(
            TrajectoryChunk.md_system_id == md_system_id,
            TrajectoryChunk.status == "completed",
        )
        .distinct()
        .order_by(TrajectoryChunk.replicate.asc())
    )
    return [int(r) for r in session.scalars(stmt).all()]


def update_trajectory_replicate_cleaned(
    session: DbSession,
    *,
    md_system_id: int,
    replicate: int,
    name: str,
    cleaned_end_ns: float,
    clean_xtc_key: str,
    ref_pdb_key: str,
    clean_ndx_key: str,
) -> TrajectoryReplicate:
    """Marks a trajectory replicate as `cleaned` and binds its cleaned artifact keys."""
    row = get_or_create_trajectory_replicate(
        session,
        md_system_id=md_system_id,
        replicate=replicate,
        name=name,
    )
    row.cleaned_end_ns = cleaned_end_ns
    row.clean_xtc_artifact_key = clean_xtc_key
    row.ref_pdb_artifact_key = ref_pdb_key
    row.clean_ndx_artifact_key = clean_ndx_key
    row.status = "cleaned"
    session.flush()
    return row


def update_trajectory_replicate_metrics(
    session: DbSession,
    *,
    replicate_id: int,
    metrics_summary_key: str,
    rmsd_csv_key: str,
    rmsf_csv_key: str,
    contacts_csv_key: str,
    rmsd_plot_key: str,
    prot_bb_rmsd_mean_a: float,
    prot_bb_rmsd_std_a: float,
    prot_bb_rmsd_last_a: float,
    lig_heavy_rmsd_mean_a: float | None = None,
    lig_heavy_rmsd_last_a: float | None = None,
) -> TrajectoryReplicate:
    """Persists post-MD metrics artifact keys and scalar RMSD statistics on a replicate."""
    row = session.get(TrajectoryReplicate, replicate_id)
    if row is None:
        raise ValueError(f"TrajectoryReplicate id={replicate_id} not found.")
    row.metrics_summary_artifact_key = metrics_summary_key
    row.rmsd_csv_artifact_key = rmsd_csv_key
    row.rmsf_csv_artifact_key = rmsf_csv_key
    row.contacts_csv_artifact_key = contacts_csv_key
    row.rmsd_plot_artifact_key = rmsd_plot_key
    row.prot_bb_rmsd_mean_a = prot_bb_rmsd_mean_a
    row.prot_bb_rmsd_std_a = prot_bb_rmsd_std_a
    row.prot_bb_rmsd_last_a = prot_bb_rmsd_last_a
    row.lig_heavy_rmsd_mean_a = lig_heavy_rmsd_mean_a
    row.lig_heavy_rmsd_last_a = lig_heavy_rmsd_last_a
    session.flush()
    return row


@dataclass(frozen=True)
class ClusterBasinInput:
    """Validated input row for persisting a `TrajectoryCluster` basin in 3NF."""

    cluster_index: int
    cluster_rank: int
    population_fraction: float
    frame_count: int
    medoid_replicate: int
    medoid_frame: int
    medoid_time_ns: float
    compactness_spread: float


def save_clustering_run(
    session: DbSession,
    *,
    md_system_id: int,
    name: str,
    feature_group: str,
    align_group: str,
    algorithm: str,
    dim_reduction: str,
    labels_artifact_key: str,
    time_map_artifact_key: str,
    basins: Sequence[ClusterBasinInput],
    start_ns: float | None = None,
    sample_interval_ps: float | None = None,
    overwrite: bool = False,
) -> ClusteringRun:
    """Atomically inserts (or replaces with `overwrite=True`) a ClusteringRun and its basins."""
    existing = session.scalar(
        select(ClusteringRun).where(
            ClusteringRun.md_system_id == md_system_id,
            ClusteringRun.name == name,
        )
    )
    if existing is not None:
        if not overwrite:
            raise ValueError(
                f"ClusteringRun '{name}' already exists for md_system_id={md_system_id}; "
                "pass overwrite=True to replace it."
            )
        session.delete(existing)
        session.flush()

    run = ClusteringRun(
        md_system_id=md_system_id,
        name=name,
        feature_group=feature_group,
        align_group=align_group,
        algorithm=algorithm,
        dim_reduction=dim_reduction,
        labels_artifact_key=labels_artifact_key,
        time_map_artifact_key=time_map_artifact_key,
        start_ns=start_ns,
        sample_interval_ps=sample_interval_ps,
    )
    session.add(run)
    session.flush()

    for b in basins:
        session.add(
            TrajectoryCluster(
                clustering_run_id=run.id,
                cluster_index=b.cluster_index,
                cluster_rank=b.cluster_rank,
                population_fraction=b.population_fraction,
                frame_count=b.frame_count,
                medoid_replicate=b.medoid_replicate,
                medoid_frame=b.medoid_frame,
                medoid_time_ns=b.medoid_time_ns,
                compactness_spread=b.compactness_spread,
            )
        )
    session.flush()
    return run


def list_clustering_runs(
    session: DbSession,
    *,
    name: str | None = None,
    md_system_id: int | None = None,
) -> list[ClusteringRun]:
    """Queries ClusteringRun rows filtered by optional run name and/or MdSystem ID."""
    stmt = select(ClusteringRun)
    if name is not None:
        stmt = stmt.where(ClusteringRun.name == name)
    if md_system_id is not None:
        stmt = stmt.where(ClusteringRun.md_system_id == md_system_id)
    stmt = stmt.order_by(ClusteringRun.id.asc())
    return list(session.scalars(stmt).all())


def list_clusters_for_run(
    session: DbSession,
    *,
    clustering_run_id: int,
) -> list[TrajectoryCluster]:
    """Returns all TrajectoryCluster basins for a ClusteringRun ordered by rank."""
    stmt = (
        select(TrajectoryCluster)
        .where(TrajectoryCluster.clustering_run_id == clustering_run_id)
        .order_by(TrajectoryCluster.cluster_rank.asc())
    )
    return list(session.scalars(stmt).all())


def upsert_medoid_receptor_frame(
    session: DbSession,
    *,
    target_id: int,
    name: str,
    parent_frame_id: int | None,
    source_cluster_id: int | None,
    artifact_key: str,
    mae_artifact_key: str | None,
) -> tuple[ReceptorFrame, bool]:
    """Creates or updates an MD medoid ReceptorFrame linked to its parent frame and cluster."""
    existing = session.scalar(select(ReceptorFrame).where(ReceptorFrame.name == name))
    if existing is not None:
        existing.target_id = target_id
        existing.source_type = "md_centroid"
        existing.state = "ready"
        existing.parent_frame_id = parent_frame_id
        existing.source_cluster_id = source_cluster_id
        existing.artifact_key = artifact_key
        existing.mae_artifact_key = mae_artifact_key
        session.flush()
        return existing, False

    frame = ReceptorFrame(
        target_id=target_id,
        name=name,
        source_type="md_centroid",
        state="ready",
        parent_frame_id=parent_frame_id,
        source_cluster_id=source_cluster_id,
        artifact_key=artifact_key,
        mae_artifact_key=mae_artifact_key,
    )
    session.add(frame)
    session.flush()
    return frame, True




@dataclass(frozen=True)
class BasinStratifyUpdate:
    """Per-basin equilibrium delta_g statistics to commit onto TrajectoryCluster."""

    cluster_index: int
    delta_g_mean: float | None
    delta_g_sem: float | None
    delta_g_std: float | None


def upsert_mmpbsa_replicate(
    session: DbSession,
    *,
    md_system_id: int,
    replicate: int,
    config_snapshot_id: int,
    delta_g_mean: float,
    delta_g_sem: float,
    csv_artifact_key: str,
    start_ns: float | None = None,
    sample_interval_ps: float | None = None,
    decomp_csv_artifact_key: str | None = None,
) -> tuple[MmpbsaReplicate, bool]:
    """Creates or updates a per-replicate MM-PBSA/GBSA thermodynamic record."""
    existing = session.scalar(
        select(MmpbsaReplicate).where(
            MmpbsaReplicate.md_system_id == md_system_id,
            MmpbsaReplicate.replicate == replicate,
            MmpbsaReplicate.config_snapshot_id == config_snapshot_id,
        )
    )
    if existing is not None:
        existing.delta_g_mean = delta_g_mean
        existing.delta_g_sem = delta_g_sem
        existing.csv_artifact_key = csv_artifact_key
        existing.start_ns = start_ns
        existing.sample_interval_ps = sample_interval_ps
        existing.decomp_csv_artifact_key = decomp_csv_artifact_key
        session.flush()
        return existing, False

    row = MmpbsaReplicate(
        md_system_id=md_system_id,
        replicate=replicate,
        config_snapshot_id=config_snapshot_id,
        delta_g_mean=delta_g_mean,
        delta_g_sem=delta_g_sem,
        csv_artifact_key=csv_artifact_key,
        start_ns=start_ns,
        sample_interval_ps=sample_interval_ps,
        decomp_csv_artifact_key=decomp_csv_artifact_key,
    )
    session.add(row)
    session.flush()
    return row, True


def list_mmpbsa_replicates(
    session: DbSession,
    *,
    md_system_id: int | None = None,
) -> list[MmpbsaReplicate]:
    """Lists MmpbsaReplicate rows filtered by optional MdSystem ID, newest first per replicate."""
    stmt = select(MmpbsaReplicate)
    if md_system_id is not None:
        stmt = stmt.where(MmpbsaReplicate.md_system_id == md_system_id)
    stmt = stmt.order_by(
        MmpbsaReplicate.md_system_id.asc(),
        MmpbsaReplicate.replicate.asc(),
        MmpbsaReplicate.id.desc(),
    )
    return list(session.scalars(stmt).all())


def save_stratification_results(
    session: DbSession,
    *,
    clustering_run_id: int,
    equilibrium_delta_g_mean: float,
    equilibrium_delta_g_sem: float,
    stratify_summary_artifact_key: str,
    stratify_plot_artifact_key: str,
    stratify_ts_artifact_key: str,
    basin_updates: Sequence[BasinStratifyUpdate],
) -> ClusteringRun:
    """Commits equilibrium MM-PBSA stratification metrics and per-basin dG onto 3NF rows."""
    c_run = session.get(ClusteringRun, clustering_run_id)
    if c_run is None:
        raise ValueError(f"ClusteringRun id={clustering_run_id} not found.")
    c_run.equilibrium_delta_g_mean = equilibrium_delta_g_mean
    c_run.equilibrium_delta_g_sem = equilibrium_delta_g_sem
    c_run.stratify_summary_artifact_key = stratify_summary_artifact_key
    c_run.stratify_plot_artifact_key = stratify_plot_artifact_key
    c_run.stratify_ts_artifact_key = stratify_ts_artifact_key

    by_idx = {u.cluster_index: u for u in basin_updates}
    clusters = list_clusters_for_run(session, clustering_run_id=clustering_run_id)
    for tc in clusters:
        upd = by_idx.get(tc.cluster_index)
        if upd is not None:
            tc.delta_g_mean = upd.delta_g_mean
            tc.delta_g_sem = upd.delta_g_sem
            tc.delta_g_std = upd.delta_g_std
    session.flush()
    return c_run


__all__ = [
    "find_frame_ligand_docking_pose",
    "find_frame_ligand_structural_pose",
    "get_max_done_chunk_end_ns",
    "get_md_system_by_id",
    "get_receptor_frame_by_id",
    "get_structural_pose_by_id",
    "get_substance_state_with_substance",
    "list_completed_trajectory_chunks",
    "list_md_system_cofactor_poses",
    "list_system_restraints",
    "query_md_systems",
    "replace_system_restraints",
    "upsert_trajectory_chunk",
]
