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
    elif frame_names:
        query = query.filter(ReceptorFrame.name.in_(frame_names))

    frames = query.order_by(ReceptorFrame.name).all()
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
    target_status: str,
) -> list[Trajectory]:
    """
    Queries `Trajectory` records filtered by `target_status` (e.g. 'raw' or 'cleaned')
    and optionally restricted by `systems`, `target_name`, or `traj_names`.
    """
    query = session.query(Trajectory)

    if systems:
        sys_objs = session.query(System).filter(System.name.in_(systems)).all()
        sys_ids = [s.id for s in sys_objs]
        query = query.filter(Trajectory.system_id.in_(sys_ids))
    elif target_name:
        target_obj = session.query(Target).filter_by(name=target_name).first()
        if not target_obj:
            raise ValueError(f"FATAL: Target '{target_name}' not found in database.")
        sys_objs = session.query(System).filter_by(target_id=target_obj.id).all()
        sys_ids = [s.id for s in sys_objs]
        query = query.filter(Trajectory.system_id.in_(sys_ids))
    elif traj_names:
        query = query.filter(Trajectory.name.in_(traj_names))

    if target_status:
        query = query.filter(Trajectory.status == target_status)

    return query.all()
