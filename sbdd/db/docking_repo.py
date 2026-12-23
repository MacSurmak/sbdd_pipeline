"""Database repository helpers for Uni-Dock screening, redocking, ranking, and pose promotion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import case, func, or_, select
from sqlalchemy.orm import joinedload, selectinload

from sbdd.db.bulk import SQLITE_IN_BATCH_SIZE
from sbdd.db.models import (
    Artifact,
    DockingPose,
    DockingRun,
    DockingRunPose,
    Library,
    MdSystem,
    ReceptorFrame,
    StructuralPose,
    Substance,
    SubstanceState,
    Target,
)
from sbdd.db.repositories import (
    query_library_substances,
    replace_md_system_cofactors,
)
from sbdd.db.session import DbSession
from sbdd.domain.errors import OrchestrationError


@dataclass(frozen=True, slots=True)
class RankedDockingPoseRow:
    """Window-ranked top-1 docking pose row returned from ANSI SQL."""

    run_name: str
    mode: str
    target_name: str
    frame_name: str
    substance_name: str
    inchikey: str
    engine: str
    param_hash: str
    best_vina_affinity: float
    ligand_efficiency: float | None
    insitu_rmsd: float | None
    best_mode_index: int
    n_modes: int
    artifact_key: str


def query_ready_frames_with_poses(
    session: DbSession,
    *,
    target: str | None,
    frame_names: Sequence[str],
) -> list[ReceptorFrame]:
    """Loads ready ReceptorFrames with eager target and structural pose/substance graphs."""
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
    if frame_names:
        stmt = stmt.where(ReceptorFrame.name.in_(frame_names))
    found = list(session.scalars(stmt.order_by(ReceptorFrame.name)).all())
    if not found:
        raise ValueError(
            "FATAL: No prepared ReceptorFrame (state='ready') matched selection. Run 'sbdd prep' first."
        )
    return found


def query_docking_candidate_ligands(
    session: DbSession,
    *,
    library_names: Sequence[str],
) -> list[Substance]:
    """Loads candidate ligand Substances from specified Libraries or all project ligands."""
    if library_names:
        by_id: dict[int, Substance] = {}
        for lib_name in library_names:
            lib_row = session.scalar(select(Library).where(Library.name == lib_name))
            if lib_row is None:
                raise ValueError(f"FATAL: Library '{lib_name}' not found in database.")
            for sub in query_library_substances(session, lib_name):
                if sub.substance_type == "ligand":
                    by_id[sub.id] = sub
        return sorted(by_id.values(), key=lambda s: (s.name, s.inchikey))

    return list(
        session.scalars(
            select(Substance)
            .where(Substance.substance_type == "ligand")
            .order_by(Substance.name)
        ).all()
    )


def get_or_create_docking_run(
    session: DbSession,
    *,
    run_name: str,
    mode: Literal["screening", "redocking"],
    config_snapshot_id: int | None,
) -> DockingRun:
    """Returns an existing DockingRun by name or creates and flushes a new one."""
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


def get_substance_by_id(session: DbSession, substance_id: int) -> Substance | None:
    """Fetches a Substance row by primary key."""
    return session.get(Substance, substance_id)


def query_substance_states_by_hash(
    session: DbSession,
    substance_id: int,
) -> dict[str, int]:
    """Returns `{state_hash: state_id}` for a single Substance."""
    return {
        st.state_hash: st.id
        for st in session.scalars(
            select(SubstanceState).where(SubstanceState.substance_id == substance_id)
        ).all()
    }


def query_substance_states_map_bulk(
    session: DbSession,
    substance_ids: Sequence[int],
) -> dict[int, dict[str, int]]:
    """Chunked lookup returning `{substance_id: {state_hash: state_id}}`."""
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


def query_substance_smiles_bulk(
    session: DbSession,
    substance_ids: Sequence[int],
) -> dict[int, str]:
    """Chunked lookup returning `{substance_id: smiles}`."""
    unique_ids = sorted(set(substance_ids))
    result: dict[int, str] = {}
    for start in range(0, len(unique_ids), SQLITE_IN_BATCH_SIZE):
        chunk = unique_ids[start : start + SQLITE_IN_BATCH_SIZE]
        for sid, smi in session.execute(
            select(Substance.id, Substance.smiles).where(Substance.id.in_(chunk))
        ).all():
            result[int(sid)] = str(smi)
    return result


def query_substance_ids_by_inchikeys(
    session: DbSession,
    inchikeys: Sequence[str],
) -> dict[str, int]:
    """Chunked lookup returning `{inchikey: substance_id}`."""
    unique_iks = sorted(set(inchikeys))
    result: dict[str, int] = {}
    for start in range(0, len(unique_iks), SQLITE_IN_BATCH_SIZE):
        chunk = unique_iks[start : start + SQLITE_IN_BATCH_SIZE]
        for sid, ik in session.execute(
            select(Substance.id, Substance.inchikey).where(Substance.inchikey.in_(chunk))
        ).all():
            result[str(ik)] = int(sid)
    return result


def upsert_docking_pose_row(
    session: DbSession,
    *,
    receptor_frame_id: int,
    substance_id: int,
    substance_state_id: int | None,
    engine: str,
    param_hash: str,
    mode_index: int,
    vina_affinity: float,
    ligand_efficiency: float | None,
    insitu_rmsd: float | None,
    artifact_key: str,
    force: bool,
) -> DockingPose:
    """Idempotently inserts or force-updates a single DockingPose row."""
    existing = session.scalar(
        select(DockingPose).where(
            DockingPose.receptor_frame_id == receptor_frame_id,
            DockingPose.substance_id == substance_id,
            DockingPose.substance_state_id == substance_state_id,
            DockingPose.engine == engine,
            DockingPose.param_hash == param_hash,
            DockingPose.mode_index == mode_index,
        )
    )
    if existing is None:
        existing = DockingPose(
            receptor_frame_id=receptor_frame_id,
            substance_id=substance_id,
            substance_state_id=substance_state_id,
            engine=engine,
            param_hash=param_hash,
            mode_index=mode_index,
            vina_affinity=vina_affinity,
            ligand_efficiency=ligand_efficiency,
            insitu_rmsd=insitu_rmsd,
            artifact_key=artifact_key,
        )
        session.add(existing)
        session.flush()
    elif force:
        existing.vina_affinity = vina_affinity
        existing.ligand_efficiency = ligand_efficiency
        existing.insitu_rmsd = insitu_rmsd
        existing.artifact_key = artifact_key
        session.flush()
    return existing


def delete_stale_docking_poses(
    session: DbSession,
    *,
    receptor_frame_id: int,
    substance_id: int,
    engine: str,
    param_hash: str,
    max_mode_index: int,
) -> int:
    """Deletes stale DockingPose rows with `mode_index > max_mode_index`."""
    stale_rows = list(
        session.scalars(
            select(DockingPose).where(
                DockingPose.receptor_frame_id == receptor_frame_id,
                DockingPose.substance_id == substance_id,
                DockingPose.engine == engine,
                DockingPose.param_hash == param_hash,
                DockingPose.mode_index > max_mode_index,
            )
        ).all()
    )
    for stale in stale_rows:
        session.delete(stale)
    if stale_rows:
        session.flush()
    return len(stale_rows)


def query_docking_pose_ids_for_pair(
    session: DbSession,
    *,
    receptor_frame_id: int,
    substance_id: int,
    engine: str,
    param_hash: str,
) -> list[int]:
    """Returns all cached DockingPose IDs for a `(frame, substance, engine, param_hash)`."""
    return list(
        session.scalars(
            select(DockingPose.id).where(
                DockingPose.receptor_frame_id == receptor_frame_id,
                DockingPose.substance_id == substance_id,
                DockingPose.engine == engine,
                DockingPose.param_hash == param_hash,
            )
        ).all()
    )


def query_ranked_docking_top_rows(
    session: DbSession,
    *,
    run_name: str | None = None,
    mode: Literal["screening", "redocking"] | None = None,
) -> list[RankedDockingPoseRow]:
    """Queries top-1 ranked docking results via ANSI SQL window functions and scalar joins."""
    run_stmt = select(DockingRun.id, DockingRun.name, DockingRun.mode)
    if run_name is not None:
        run_stmt = run_stmt.where(DockingRun.name == run_name)
    if mode is not None:
        run_stmt = run_stmt.where(DockingRun.mode == mode)
    runs = session.execute(run_stmt.order_by(DockingRun.created_at.desc())).all()
    if not runs:
        return []

    rows: list[RankedDockingPoseRow] = []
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
                RankedDockingPoseRow(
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
    return rows


def find_substance_by_name_or_inchikey(
    session: DbSession,
    token: str,
) -> Substance | None:
    """Finds a Substance by exact name or Standard InChIKey."""
    return session.scalar(
        select(Substance).where(
            or_(Substance.name == token, Substance.inchikey == token)
        )
    )


def query_matching_docking_poses(
    session: DbSession,
    *,
    receptor_frame_id: int,
    substance_id: int,
    engine: str,
    mode_index: int,
    run_name: str | None,
) -> list[DockingPose]:
    """Queries cached DockingPoses for `(frame, substance, engine, mode_index)` and optional run."""
    stmt = select(DockingPose).where(
        DockingPose.receptor_frame_id == receptor_frame_id,
        DockingPose.substance_id == substance_id,
        DockingPose.engine == engine,
        DockingPose.mode_index == mode_index,
    )
    if run_name is not None:
        run_obj = session.scalar(select(DockingRun).where(DockingRun.name == run_name))
        if run_obj is None:
            raise OrchestrationError(
                f"DockingRun '{run_name}' not found in project database."
            )
        stmt = stmt.join(
            DockingRunPose, DockingRunPose.docking_pose_id == DockingPose.id
        ).where(DockingRunPose.docking_run_id == run_obj.id)
    return list(session.scalars(stmt.order_by(DockingPose.created_at.desc())).all())


def upsert_artifact_record(
    session: DbSession,
    *,
    key: str,
    sha256: str,
    size_bytes: int,
    kind: str,
) -> None:
    """Idempotently inserts or updates an Artifact metadata row."""
    existing = session.scalar(select(Artifact).where(Artifact.key == key))
    if existing is None:
        session.add(
            Artifact(
                key=key,
                sha256=sha256,
                size_bytes=size_bytes,
                kind=kind,
            )
        )
    else:
        existing.sha256 = sha256
        existing.size_bytes = size_bytes
        existing.kind = kind
    session.flush()


def find_substance_state_by_hash(
    session: DbSession,
    *,
    substance_id: int,
    state_hash: str,
) -> SubstanceState | None:
    """Finds a SubstanceState by `(substance_id, state_hash)`."""
    return session.scalar(
        select(SubstanceState).where(
            SubstanceState.substance_id == substance_id,
            SubstanceState.state_hash == state_hash,
        )
    )


def create_substance_state_row(
    session: DbSession,
    *,
    substance_id: int,
    state_hash: str,
    isomeric_smiles: str,
    formal_charge: int,
    state: str,
    sdf_artifact_key: str,
) -> SubstanceState:
    """Creates and flushes a new SubstanceState row."""
    st_obj = SubstanceState(
        substance_id=substance_id,
        state_hash=state_hash,
        isomeric_smiles=isomeric_smiles,
        formal_charge=formal_charge,
        state=state,
        sdf_artifact_key=sdf_artifact_key,
    )
    session.add(st_obj)
    session.flush()
    return st_obj


def upsert_promoted_structural_pose(
    session: DbSession,
    *,
    substance_state_id: int,
    receptor_frame_id: int,
    name: str,
    res_name: str,
    artifact_key: str,
) -> StructuralPose:
    """Creates or updates a promoted docked StructuralPose row."""
    pose_obj = session.scalar(select(StructuralPose).where(StructuralPose.name == name))
    if pose_obj is None:
        pose_obj = StructuralPose(
            substance_state_id=substance_state_id,
            receptor_frame_id=receptor_frame_id,
            name=name,
            role="ligand",
            res_name=res_name,
            origin="docked",
            state="ready",
            artifact_key=artifact_key,
        )
        session.add(pose_obj)
        session.flush()
    else:
        pose_obj.substance_state_id = substance_state_id
        pose_obj.receptor_frame_id = receptor_frame_id
        pose_obj.role = "ligand"
        pose_obj.origin = "docked"
        pose_obj.state = "ready"
        pose_obj.artifact_key = artifact_key
        session.flush()
    return pose_obj


def list_frame_cofactor_poses(
    session: DbSession,
    *,
    receptor_frame_id: int,
    roles: Sequence[str],
) -> list[StructuralPose]:
    """Lists cofactor/ion StructuralPoses belonging to a ReceptorFrame."""
    return list(
        session.scalars(
            select(StructuralPose)
            .where(
                StructuralPose.receptor_frame_id == receptor_frame_id,
                StructuralPose.role.in_(roles),
            )
            .order_by(StructuralPose.id)
        ).all()
    )


def create_promoted_md_system(
    session: DbSession,
    *,
    target_id: int,
    receptor_frame_id: int,
    ligand_state_id: int,
    ligand_pose_id: int,
    name: str,
    membrane: bool,
    cofactor_pose_ids: Sequence[int],
    force: bool,
) -> MdSystem:
    """Creates a raw MdSystem for a promoted docked pose, replacing an existing one if `force=True`."""
    existing_sys = session.scalar(select(MdSystem).where(MdSystem.name == name))
    if existing_sys is not None:
        if not force:
            raise OrchestrationError(
                f"MdSystem '{name}' already exists in project database; pass --force to replace it."
            )
        session.delete(existing_sys)
        session.flush()

    new_sys = MdSystem(
        target_id=target_id,
        receptor_frame_id=receptor_frame_id,
        ligand_state_id=ligand_state_id,
        ligand_pose_id=ligand_pose_id,
        name=name,
        state="raw",
        membrane=membrane,
    )
    session.add(new_sys)
    session.flush()
    replace_md_system_cofactors(
        session,
        md_system_id=new_sys.id,
        cofactor_pose_ids=cofactor_pose_ids,
    )
    return new_sys


__all__ = [
    "RankedDockingPoseRow",
    "create_promoted_md_system",
    "create_substance_state_row",
    "delete_stale_docking_poses",
    "find_substance_by_name_or_inchikey",
    "find_substance_state_by_hash",
    "get_or_create_docking_run",
    "get_substance_by_id",
    "list_frame_cofactor_poses",
    "query_docking_candidate_ligands",
    "query_docking_pose_ids_for_pair",
    "query_matching_docking_poses",
    "query_ranked_docking_top_rows",
    "query_ready_frames_with_poses",
    "query_substance_ids_by_inchikeys",
    "query_substance_smiles_bulk",
    "query_substance_states_by_hash",
    "query_substance_states_map_bulk",
    "upsert_artifact_record",
    "upsert_docking_pose_row",
    "upsert_promoted_structural_pose",
]
