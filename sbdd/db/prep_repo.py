"""Database repository helpers for two-phase receptor and ligand preparation."""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import exists, select
from sqlalchemy.orm import joinedload, selectinload

from sbdd.db.bulk import SQLITE_IN_BATCH_SIZE
from sbdd.db.models import (
    DockingPose,
    EpikRun,
    EpikRunState,
    MdSystem,
    ReceptorFrame,
    StructuralPose,
    Substance,
    SubstanceState,
    Target,
)
from sbdd.db.repositories import replace_md_system_cofactors
from sbdd.db.session import DbSession
from sbdd.domain.errors import OrchestrationError


def list_md_systems_for_frame(
    session: DbSession,
    receptor_frame_id: int,
) -> list[MdSystem]:
    """Returns all MdSystem rows linked to a ReceptorFrame."""
    return list(
        session.scalars(
            select(MdSystem).where(MdSystem.receptor_frame_id == receptor_frame_id)
        ).all()
    )


def list_epik_runs_with_states(
    session: DbSession,
    *,
    substance_id: int,
    max_states: int,
) -> list[EpikRun]:
    """Loads EpikRun rows with their EpikRunState and SubstanceState graphs eagerly loaded."""
    return list(
        session.scalars(
            select(EpikRun)
            .options(
                selectinload(EpikRun.run_states).joinedload(
                    EpikRunState.substance_state
                )
            )
            .where(
                EpikRun.substance_id == substance_id,
                EpikRun.max_states == max_states,
            )
        ).all()
    )


def query_bound_organic_substances_for_frames(
    session: DbSession,
    frame_ids: Sequence[int],
) -> list[Substance]:
    """Returns distinct non-ion Substances bound to the given ReceptorFrame IDs."""
    if not frame_ids:
        return []
    return list(
        session.scalars(
            select(Substance)
            .join(SubstanceState, SubstanceState.substance_id == Substance.id)
            .join(
                StructuralPose, StructuralPose.substance_state_id == SubstanceState.id
            )
            .where(
                StructuralPose.receptor_frame_id.in_(frame_ids),
                Substance.substance_type != "ion",
            )
            .distinct()
        ).all()
    )


def receptor_frame_name_exists(session: DbSession, name: str) -> bool:
    """Returns True if a ReceptorFrame with the given name already exists."""
    return (
        session.scalar(select(ReceptorFrame.id).where(ReceptorFrame.name == name))
        is not None
    )


def md_system_name_exists(session: DbSession, name: str) -> bool:
    """Returns True if an MdSystem with the given name already exists."""
    return (
        session.scalar(select(MdSystem.id).where(MdSystem.name == name)) is not None
    )


def structural_pose_name_exists(session: DbSession, name: str) -> bool:
    """Returns True if a StructuralPose with the given name already exists."""
    return (
        session.scalar(select(StructuralPose.id).where(StructuralPose.name == name))
        is not None
    )


def query_target_names_by_ids(
    session: DbSession,
    target_ids: set[int],
) -> dict[int, str]:
    """Returns `{target_id: target_name}` for the given Target IDs."""
    if not target_ids:
        return {}
    return {
        int(tid): str(tname)
        for tid, tname in session.execute(
            select(Target.id, Target.name).where(Target.id.in_(target_ids))
        ).all()
    }


def query_structural_poses_by_frame_ids(
    session: DbSession,
    frame_ids: Sequence[int],
) -> dict[int, list[StructuralPose]]:
    """Batch-loads StructuralPoses (with state and substance) grouped by `receptor_frame_id`."""
    poses_by_frame: dict[int, list[StructuralPose]] = {}
    if not frame_ids:
        return poses_by_frame
    all_poses = session.scalars(
        select(StructuralPose)
        .options(
            joinedload(StructuralPose.substance_state).joinedload(
                SubstanceState.substance
            )
        )
        .where(StructuralPose.receptor_frame_id.in_(frame_ids))
    ).all()
    for pose in all_poses:
        poses_by_frame.setdefault(pose.receptor_frame_id, []).append(pose)
    return poses_by_frame


def replace_epik_run_for_substance(
    session: DbSession,
    *,
    substance_id: int,
    target_ph: float,
    ph_tolerance: float,
    max_states: int,
    ph_eps: float,
) -> EpikRun:
    """Replaces any matching EpikRun for `(substance_id, target_ph, ph_tolerance, max_states)`."""
    existing_runs = list(
        session.scalars(
            select(EpikRun).where(
                EpikRun.substance_id == substance_id,
                EpikRun.max_states == max_states,
            )
        ).all()
    )
    for old_run in existing_runs:
        if (
            abs(old_run.target_ph - target_ph) <= ph_eps
            and abs(old_run.ph_tolerance - ph_tolerance) <= ph_eps
        ):
            session.delete(old_run)
    session.flush()

    new_run = EpikRun(
        substance_id=substance_id,
        target_ph=target_ph,
        ph_tolerance=ph_tolerance,
        max_states=max_states,
    )
    session.add(new_run)
    session.flush()
    return new_run


def add_epik_run_state(
    session: DbSession,
    *,
    epik_run_id: int,
    substance_state_id: int,
    state_penalty: float,
    population_pct: float,
) -> EpikRunState:
    """Adds an EpikRunState association row linking an EpikRun to a SubstanceState."""
    row = EpikRunState(
        epik_run_id=epik_run_id,
        substance_state_id=substance_state_id,
        state_penalty=state_penalty,
        population_pct=population_pct,
    )
    session.add(row)
    return row


def upsert_reconciled_branch_pose(
    session: DbSession,
    *,
    is_branched: bool,
    orig_pose_id: int,
    receptor_frame_id: int,
    substance_state_id: int,
    pose_name: str,
    role: str,
    res_name: str,
    chain_id: str | None,
    resnum: int | None,
    origin: str,
    sdf_key: str,
    mae_key: str,
) -> StructuralPose:
    """Updates an existing StructuralPose in place or inserts a new branched pose."""
    if not is_branched:
        pose_obj = session.scalar(
            select(StructuralPose).where(StructuralPose.id == orig_pose_id)
        )
        if pose_obj is None:
            raise OrchestrationError(f"StructuralPose '{pose_name}' missing in DB.")
        pose_obj.substance_state_id = substance_state_id
        pose_obj.artifact_key = sdf_key
        pose_obj.mae_artifact_key = mae_key
        pose_obj.state = "ready"
        return pose_obj

    existing_pose = session.scalar(
        select(StructuralPose).where(StructuralPose.name == pose_name)
    )
    if existing_pose is not None:
        existing_pose.substance_state_id = substance_state_id
        existing_pose.receptor_frame_id = receptor_frame_id
        existing_pose.artifact_key = sdf_key
        existing_pose.mae_artifact_key = mae_key
        existing_pose.state = "ready"
        session.flush()
        return existing_pose

    pose_obj = StructuralPose(
        substance_state_id=substance_state_id,
        receptor_frame_id=receptor_frame_id,
        name=pose_name,
        role=role,
        res_name=res_name,
        chain_id=chain_id,
        resnum=resnum,
        origin=origin,
        state="ready",
        artifact_key=sdf_key,
        mae_artifact_key=mae_key,
    )
    session.add(pose_obj)
    session.flush()
    return pose_obj


def get_substance_state_by_id(
    session: DbSession,
    state_id: int,
) -> SubstanceState | None:
    """Fetches a SubstanceState row by primary key."""
    return session.get(SubstanceState, state_id)


def upsert_reconciled_branch_frame(
    session: DbSession,
    *,
    is_branched: bool,
    orig_frame_id: int,
    target_id: int,
    branch_frame_name: str,
    source_type: str,
    parent_frame_id: int | None,
    source_cluster_id: int | None,
    pdb_key: str,
    mae_key: str,
) -> tuple[ReceptorFrame, int | None]:
    """Updates an existing ReceptorFrame or inserts a branched frame, returning `(frame, orig_id_to_delete)`."""
    if not is_branched:
        frame_obj = session.scalar(
            select(ReceptorFrame).where(ReceptorFrame.id == orig_frame_id)
        )
        if frame_obj is None:
            raise OrchestrationError(
                f"ReceptorFrame id={orig_frame_id} missing in DB."
            )
        frame_obj.artifact_key = pdb_key
        frame_obj.mae_artifact_key = mae_key
        frame_obj.state = "ready"
        return frame_obj, None

    existing = session.scalar(
        select(ReceptorFrame).where(ReceptorFrame.name == branch_frame_name)
    )
    if existing is not None:
        existing.artifact_key = pdb_key
        existing.mae_artifact_key = mae_key
        existing.state = "ready"
        session.flush()
        return existing, orig_frame_id

    frame_obj = ReceptorFrame(
        target_id=target_id,
        name=branch_frame_name,
        source_type=source_type,
        state="ready",
        parent_frame_id=parent_frame_id,
        source_cluster_id=source_cluster_id,
        artifact_key=pdb_key,
        mae_artifact_key=mae_key,
    )
    session.add(frame_obj)
    session.flush()
    return frame_obj, orig_frame_id


def upsert_reconciled_branch_system(
    session: DbSession,
    *,
    is_branched: bool,
    orig_system_id: int | None,
    target_id: int,
    receptor_frame_id: int,
    ligand_state_id: int | None,
    branch_system_name: str,
    membrane: bool,
    cofactor_pose_ids: Sequence[int],
) -> MdSystem | None:
    """Updates an existing MdSystem or inserts a branched MdSystem with its cofactor links."""
    if orig_system_id is None:
        return None
    if not is_branched:
        sys_entity = session.scalar(
            select(MdSystem).where(MdSystem.id == orig_system_id)
        )
        if sys_entity is None:
            return None
        sys_entity.ligand_state_id = ligand_state_id
        sys_entity.membrane = membrane
        session.flush()
        replace_md_system_cofactors(
            session,
            md_system_id=sys_entity.id,
            cofactor_pose_ids=cofactor_pose_ids,
        )
        return sys_entity

    existing_sys = session.scalar(
        select(MdSystem).where(MdSystem.name == branch_system_name)
    )
    if existing_sys is not None:
        existing_sys.receptor_frame_id = receptor_frame_id
        existing_sys.ligand_state_id = ligand_state_id
        existing_sys.membrane = membrane
        sys_entity = existing_sys
    else:
        sys_entity = MdSystem(
            target_id=target_id,
            receptor_frame_id=receptor_frame_id,
            ligand_state_id=ligand_state_id,
            name=branch_system_name,
            state="raw",
            membrane=membrane,
        )
        session.add(sys_entity)
    session.flush()
    replace_md_system_cofactors(
        session,
        md_system_id=sys_entity.id,
        cofactor_pose_ids=cofactor_pose_ids,
    )
    return sys_entity


def query_substance_ids_by_names(
    session: DbSession,
    names: Sequence[str],
) -> dict[str, int]:
    """Chunked lookup returning `{substance_name: substance_id}`."""
    unique_names = sorted(set(names))
    result: dict[str, int] = {}
    for start in range(0, len(unique_names), SQLITE_IN_BATCH_SIZE):
        chunk = unique_names[start : start + SQLITE_IN_BATCH_SIZE]
        rows = session.execute(
            select(Substance.id, Substance.name).where(Substance.name.in_(chunk))
        ).all()
        for sub_id, sub_name in rows:
            result[str(sub_name)] = int(sub_id)
    return result


def cleanup_superseded_prep_entities(
    session: DbSession,
    branched_frame_ids_to_delete: set[int],
) -> None:
    """Deletes superseded raw ReceptorFrames and orphaned raw SubstanceStates after branching."""
    for orig_fid in sorted(branched_frame_ids_to_delete):
        orig_f = session.scalar(
            select(ReceptorFrame).where(ReceptorFrame.id == orig_fid)
        )
        if orig_f is not None:
            session.delete(orig_f)
    session.flush()

    orphan_raw_states = session.scalars(
        select(SubstanceState).where(
            SubstanceState.state == "raw",
            ~exists(
                select(StructuralPose.id).where(
                    StructuralPose.substance_state_id == SubstanceState.id
                )
            ),
            ~exists(
                select(DockingPose.id).where(
                    DockingPose.substance_state_id == SubstanceState.id
                )
            ),
        )
    ).all()
    for raw_st in orphan_raw_states:
        session.delete(raw_st)


def query_raw_prep_frames(
    session: DbSession,
    *,
    target: str | None,
    frames: Sequence[str] | None,
) -> list[ReceptorFrame]:
    """Queries unprepared non-centroid ReceptorFrames filtered by target or frame names."""
    stmt = select(ReceptorFrame).where(
        ReceptorFrame.state == "raw",
        ReceptorFrame.source_type != "md_centroid",
    )
    if target is not None:
        t_obj = session.scalar(select(Target).where(Target.name == target))
        if t_obj is None:
            raise ValueError(f"FATAL: Target '{target}' not found in database.")
        stmt = stmt.where(ReceptorFrame.target_id == t_obj.id)
    elif frames:
        stmt = stmt.where(ReceptorFrame.name.in_(list(frames)))
    return list(session.scalars(stmt.order_by(ReceptorFrame.name)).all())


def query_raw_prep_ligands(session: DbSession) -> list[Substance]:
    """Returns unprepared ligand Substances ordered by name."""
    return list(
        session.scalars(
            select(Substance)
            .where(Substance.state == "raw", Substance.substance_type == "ligand")
            .order_by(Substance.name)
        ).all()
    )


__all__ = [
    "add_epik_run_state",
    "cleanup_superseded_prep_entities",
    "get_substance_state_by_id",
    "list_epik_runs_with_states",
    "list_md_systems_for_frame",
    "md_system_name_exists",
    "query_bound_organic_substances_for_frames",
    "query_raw_prep_frames",
    "query_raw_prep_ligands",
    "query_structural_poses_by_frame_ids",
    "query_substance_ids_by_names",
    "query_target_names_by_ids",
    "receptor_frame_name_exists",
    "replace_epik_run_for_substance",
    "structural_pose_name_exists",
    "upsert_reconciled_branch_frame",
    "upsert_reconciled_branch_pose",
    "upsert_reconciled_branch_system",
]
