"""Database repository helpers for entity cascade removal and library purging."""

from __future__ import annotations

from sqlalchemy import select

from sbdd.db.models import (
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
    md_system_cofactors,
)
from sbdd.db.session import DbSession


def _delete_scope_overrides(
    session: DbSession,
    *,
    scope_type: str,
    scope_ids: set[int],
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
    session: DbSession,
    affected_epik_run_ids: set[int],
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
    session: DbSession,
    st: SubstanceState,
) -> tuple[str, str, bool]:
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
                sid
                for sid in sys_by_frame.get(f_obj.id, ())
                if sid not in sys_ids_to_del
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

    detail = (
        f"cascaded {len(pose_ids)} pose(s), {len(affected_systems)} system(s), "
        f"{len(frames_to_del)} orphaned frame(s)"
    )
    return "SubstanceState", detail, True


def _remove_primary_entity(
    session: DbSession,
    name: str,
) -> tuple[str, str, bool] | None:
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
        return "Target", "and all associated frames/systems (CASCADE)", True

    sys_obj = session.scalar(select(MdSystem).where(MdSystem.name == name))
    if sys_obj is not None:
        _delete_scope_overrides(session, scope_type="system", scope_ids={sys_obj.id})
        session.delete(sys_obj)
        return "MdSystem", "and all associated trajectory chunks/analysis (CASCADE)", True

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
        return "ReceptorFrame", "and associated poses/systems (CASCADE)", True

    pose = session.scalar(select(StructuralPose).where(StructuralPose.name == name))
    if pose is not None:
        session.delete(pose)
        return "StructuralPose", "", True

    return None


def _remove_secondary_entity(
    session: DbSession,
    name: str,
) -> tuple[str, str, bool] | None:
    c_run = session.scalar(select(ClusteringRun).where(ClusteringRun.name == name))
    if c_run is not None:
        session.delete(c_run)
        return "ClusteringRun", "and associated clusters (CASCADE)", True

    d_run = session.scalar(select(DockingRun).where(DockingRun.name == name))
    if d_run is not None:
        session.delete(d_run)
        return "DockingRun", "(cached DockingPose records preserved)", True

    lib_obj = session.scalar(select(Library).where(Library.name == name))
    if lib_obj is not None:
        session.delete(lib_obj)
        return "Library", "(substances and docking cache preserved)", True

    st = session.scalar(select(SubstanceState).where(SubstanceState.state_hash == name))
    if st is not None:
        return _delete_substance_state_cascade(session, st)

    sub = session.scalar(
        select(Substance).where((Substance.name == name) | (Substance.inchikey == name))
    )
    if sub is not None:
        session.delete(sub)
        return "Substance", "", True

    return None


def delete_named_entity_cascade(
    session: DbSession,
    name: str,
) -> tuple[str, str, bool]:
    """Cascades deletion of a single named 3NF entity, returning `(entity_type, detail, deleted)`."""
    res = _remove_primary_entity(session, name)
    if res is not None:
        return res
    res = _remove_secondary_entity(session, name)
    if res is not None:
        return res
    return "unknown", "not found in database", False


def purge_all_libraries_and_unprotected(
    session: DbSession,
) -> tuple[int, int, int, int]:
    """
    Removes all Libraries, screening DockingRuns, unprotected Substances, and unreferenced
    raw SubstanceStates while preserving structural, MD, and parameterized entities.
    """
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

    return n_libs, n_subs, n_runs, n_pruned


__all__ = [
    "delete_named_entity_cascade",
    "purge_all_libraries_and_unprotected",
]
