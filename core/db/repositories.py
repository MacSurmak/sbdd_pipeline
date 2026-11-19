"""
=========================================================================================
MODULE: core.db.repositories
=========================================================================================
ARCHITECTURAL ROLE:
  Provides reusable, domain-specific 3NF SQLAlchemy queries shared across multiple CLI
  commands (docking, redocking, trajectory cleaning, metrics, clustering, and MM-PBSA).

WHY THIS MODULE EXISTS:
  Centralizing relational queries here eliminates query duplication across command
  handlers and guarantees that lineage resolution (such as inheriting structural
  reference ligands and cofactors from a `parent_frame_id` for MD medoid frames) is
  enforced identically everywhere.
=========================================================================================
"""

from typing import Sequence
from sqlalchemy.orm import Session
from core.db.models import (
    Pose,
    ReceptorFrame,
    Substance,
    SubstanceState,
    System,
    Target,
    Trajectory,
)


def resolve_frame_structural_poses(
    session: Session, frame: ReceptorFrame
) -> tuple[Pose | None, list[Pose]]:
    """
    Deterministically resolves the reference pocket ligand pose and structural
    cofactor/ion poses strictly from structural origins ('crystal' or 'md_centroid').
    If `frame` is a derived frame lacking direct poses, walks up to `frame.parent_frame_id`.
    """
    ref_lig_pose = (
        session.query(Pose)
        .join(SubstanceState, Pose.substance_state_id == SubstanceState.id)
        .join(Substance, SubstanceState.substance_id == Substance.id)
        .filter(
            Pose.receptor_frame_id == frame.id,
            Pose.origin.in_(["crystal", "md_centroid"]),
            Substance.substance_type == "ligand",
        )
        .first()
    )
    if not ref_lig_pose and frame.parent_frame_id:
        ref_lig_pose = (
            session.query(Pose)
            .join(SubstanceState, Pose.substance_state_id == SubstanceState.id)
            .join(Substance, SubstanceState.substance_id == Substance.id)
            .filter(
                Pose.receptor_frame_id == frame.parent_frame_id,
                Pose.origin.in_(["crystal", "md_centroid"]),
                Substance.substance_type == "ligand",
            )
            .first()
        )

    cofactor_poses = (
        session.query(Pose)
        .join(SubstanceState, Pose.substance_state_id == SubstanceState.id)
        .join(Substance, SubstanceState.substance_id == Substance.id)
        .filter(
            Pose.receptor_frame_id == frame.id,
            Pose.origin.in_(["crystal", "md_centroid"]),
            Substance.substance_type.in_(["cofactor", "ion"]),
        )
        .all()
    )
    if not cofactor_poses and frame.parent_frame_id:
        cofactor_poses = (
            session.query(Pose)
            .join(SubstanceState, Pose.substance_state_id == SubstanceState.id)
            .join(Substance, SubstanceState.substance_id == Substance.id)
            .filter(
                Pose.receptor_frame_id == frame.parent_frame_id,
                Pose.origin.in_(["crystal", "md_centroid"]),
                Substance.substance_type.in_(["cofactor", "ion"]),
            )
            .all()
        )

    return ref_lig_pose, cofactor_poses


def query_ready_structural_frames(
    session: Session, target_name: str | None, frame_names: list[str] | None
) -> list[ReceptorFrame]:
    """
    Queries all `ready` structural ReceptorFrames (`crystal`, `crystal_healed`, `nmr`,
    `md_centroid`), optionally scoped by `target_name` or `frame_names`.
    Raises `ValueError` if the requested target or frames do not exist.
    """
    query = session.query(ReceptorFrame).filter(
        ReceptorFrame.state == "ready",
        ReceptorFrame.source_type.in_(
            ["crystal", "crystal_healed", "nmr", "md_centroid"]
        ),
    )
    if target_name:
        target_obj = session.query(Target).filter_by(name=target_name).first()
        if not target_obj:
            raise ValueError(f"FATAL: Target '{target_name}' not found in database.")
        query = query.filter(ReceptorFrame.target_id == target_obj.id)
    if frame_names:
        query = query.filter(ReceptorFrame.name.in_(frame_names))

    frames = query.order_by(ReceptorFrame.name).all()
    if frame_names:
        found_names = {str(f.name) for f in frames}
        missing_frames = sorted(set(frame_names) - found_names)
        if missing_frames:
            raise ValueError(
                f"FATAL: Requested ready ReceptorFrame(s) not found in selected scope: {missing_frames}"
            )
    if not frames:
        raise ValueError(
            "FATAL: No ready ReceptorFrames found. Run 'sbdd prep' first!"
        )
    return frames


def query_trajectories(
    session: Session,
    systems: list[str] | None,
    target_name: str | None,
    traj_names: list[str] | None,
    target_statuses: Sequence[str] | None,
) -> list[Trajectory]:
    """
    Queries `Trajectory` records filtered by `target_statuses` and intersected
    independently across `target_name`, `systems`, and `traj_names`, always ordered
    deterministically by `(Trajectory.replicate, Trajectory.id)`.
    """
    query = session.query(Trajectory)

    if target_name:
        target_obj = session.query(Target).filter_by(name=target_name).first()
        if not target_obj:
            raise ValueError(f"FATAL: Target '{target_name}' not found in database.")
        target_sys_objs = session.query(System).filter_by(target_id=target_obj.id).all()
        target_sys_ids = [int(str(s.id)) for s in target_sys_objs]
        query = query.filter(Trajectory.system_id.in_(target_sys_ids))

    if systems:
        sys_objs = session.query(System).filter(System.name.in_(systems)).all()
        found_sys = {str(s.name) for s in sys_objs}
        missing_sys = sorted(set(systems) - found_sys)
        if missing_sys:
            raise ValueError(
                f"FATAL: Requested System(s) not found in database: {missing_sys}"
            )
        sys_ids = [int(str(s.id)) for s in sys_objs]
        query = query.filter(Trajectory.system_id.in_(sys_ids))

    if traj_names:
        existing_trajs = (
            session.query(Trajectory).filter(Trajectory.name.in_(traj_names)).all()
        )
        found_trajs = {str(t.name) for t in existing_trajs}
        missing_trajs = sorted(set(traj_names) - found_trajs)
        if missing_trajs:
            raise ValueError(
                f"FATAL: Requested Trajectory record(s) not found in database: {missing_trajs}"
            )
        query = query.filter(Trajectory.name.in_(traj_names))

    if target_statuses is not None:
        if isinstance(target_statuses, str):
            raise TypeError(
                "FATAL: target_statuses must be a sequence of status strings (e.g. ('cleaned',)), not a bare str!"
            )
        if target_statuses:
            query = query.filter(Trajectory.status.in_(list(target_statuses)))

    return query.order_by(Trajectory.replicate, Trajectory.id).all()
