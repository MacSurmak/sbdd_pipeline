"""Pure SQLAlchemy 2.0 ORM repositories for SBDD v2 (zero raw SQL strings)."""

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import case, delete, func, insert, select
from sqlalchemy.orm import Session, joinedload, selectinload

from sbdd.db.models import (
    Artifact,
    ClusteringRun,
    ConfigOverride,
    ConfigSnapshot,
    DockingPose,
    DockingRun,
    DockingRunPose,
    EpikRun,
    EpikRunState,
    Library,
    MdSystem,
    MmpbsaReplicate,
    ReceptorFrame,
    StructuralPose,
    Substance,
    SubstanceState,
    Target,
    TrajectoryChunk,
    library_substances,
    md_system_cofactors,
)
from sbdd.domain.errors import DatabaseError
from sbdd.storage.protocol import ArtifactRef


@dataclass(frozen=True, slots=True)
class DockingRankingRow:
    """Physical-energy docking ranking row (strictly sorted by vina_affinity ASC)."""

    substance_id: int
    inchikey: str
    substance_name: str
    mode_index: int
    vina_affinity: float
    insitu_rmsd: float | None
    artifact_key: str


@dataclass(frozen=True, slots=True)
class PoseTreeSummary:
    """Read-only summary of a StructuralPose inside a ReceptorFrame."""

    pose_id: int
    name: str
    role: str
    res_name: str
    chain_id: str | None
    resnum: int | None
    formal_charge: int


AUTO_EXPAND_LIBRARY_MAX_SUBSTANCES: int = 5


@dataclass(frozen=True, slots=True)
class TrajectoryReplicateSummary:
    """Aggregated MD trajectory replicate status inside an MdSystem."""

    replicate: int
    chunk_count: int
    total_ns: float
    latest_status: str


@dataclass(frozen=True, slots=True)
class MmpbsaReplicateSummary:
    """Per-replicate MM-PBSA free energy record inside an MdSystem."""

    replicate: int
    delta_g_mean: float
    delta_g_sem: float


@dataclass(frozen=True, slots=True)
class ClusterBasinSummary:
    """Conformational macro-basin summary inside a ClusteringRun."""

    cluster_rank: int
    population_fraction: float
    frame_count: int
    medoid_replicate: int
    medoid_time_ns: float


@dataclass(frozen=True, slots=True)
class ClusteringRunSummary:
    """Conformational clustering run attached to an MdSystem."""

    name: str
    algorithm: str
    feature_group: str
    align_group: str
    clusters: tuple[ClusterBasinSummary, ...]


@dataclass(frozen=True, slots=True)
class MdSystemTreeSummary:
    """Read-only summary of a physical MdSystem with Prime MM-GBSA and MD/analysis children."""

    system_id: int
    name: str
    state: str
    frame_name: str
    ligand_desc: str | None
    cofactor_names: tuple[str, ...]
    membrane: bool
    epik_state_penalty: float | None = None
    prime_mmgbsa_dg: float | None = None
    prime_lig_strain: float | None = None
    prime_total_dg: float | None = None
    trajectories: tuple[TrajectoryReplicateSummary, ...] = ()
    mmpbsa_replicates: tuple[MmpbsaReplicateSummary, ...] = ()
    clustering_runs: tuple[ClusteringRunSummary, ...] = ()


@dataclass(frozen=True, slots=True)
class SubstanceStateTreeSummary:
    """Read-only summary of a SubstanceState microstate (charge, Epik, topology, poses)."""

    state_hash: str
    state: str
    formal_charge: int
    isomeric_smiles: str
    forcefield: str | None = None
    charge_method: str | None = None
    has_topology: bool = False
    epik_target_ph: float | None = None
    epik_penalty: float | None = None
    epik_pop_pct: float | None = None
    pose_labels: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SubstanceTreeSummary:
    """Read-only summary of a Substance and its 3D microstates."""

    substance_id: int
    name: str
    inchikey: str
    smiles: str
    substance_type: str
    state: str
    states: tuple[SubstanceStateTreeSummary, ...] = ()


@dataclass(frozen=True, slots=True)
class LibraryDockingEvalSummary:
    """Per-run docking evaluation coverage for a screening Library."""

    run_name: str
    substance_count: int
    mode_count: int


@dataclass(frozen=True, slots=True)
class DockingRunFrameStat:
    """Per-frame docking breakdown inside a DockingRun."""

    frame_name: str
    substance_count: int
    mode_count: int


@dataclass(frozen=True, slots=True)
class SubstanceDockingCacheSummary:
    """Cached 3NF DockingPose summary grouped by (frame, engine, param_hash)."""

    frame_name: str
    engine: str
    param_hash_short: str
    mode_count: int
    best_vina_affinity: float
    best_insitu_rmsd: float | None


@dataclass(frozen=True, slots=True)
class SubstanceLineageSnapshot:
    """Targeted lineage snapshot for `sbdd tree --substance <name|inchikey>`."""

    substance: SubstanceTreeSummary
    library_names: tuple[str, ...]
    docking_entries: tuple[SubstanceDockingCacheSummary, ...]


@dataclass(frozen=True, slots=True)
class FrameTreeSummary:
    """Read-only summary of a ReceptorFrame and its structural heterogen poses."""

    frame_id: int
    name: str
    source_type: str
    state: str
    artifact_key: str
    structural_poses: tuple[PoseTreeSummary, ...]
    parent_frame_id: int | None = None
    membrane_preset: str | None = None
    membrane_chains: str | None = None
    membrane_topo: str | None = None


@dataclass(frozen=True, slots=True)
class TargetTreeSummary:
    """Read-only summary of a Target, its ReceptorFrames, and its Physical Systems."""

    target_id: int
    name: str
    has_reference_sequence: bool
    frames: tuple[FrameTreeSummary, ...]
    md_systems: tuple[MdSystemTreeSummary, ...] = ()
    membrane_preset: str | None = None
    membrane_chains: str | None = None
    membrane_topo: str | None = None


@dataclass(frozen=True, slots=True)
class LibraryTreeSummary:
    """Read-only summary of a screening Library with evaluation stats and optional expansion."""

    library_id: int
    name: str
    substance_count: int
    ready_count: int = 0
    raw_count: int = 0
    docking_evals: tuple[LibraryDockingEvalSummary, ...] = ()
    substances: tuple[SubstanceTreeSummary, ...] = ()


@dataclass(frozen=True, slots=True)
class DockingRunSummary:
    """Read-only summary of a DockingRun with per-frame breakdown."""

    run_id: int
    name: str
    mode: str
    pose_count: int
    frame_count: int = 0
    substance_count: int = 0
    frame_stats: tuple[DockingRunFrameStat, ...] = ()


@dataclass(frozen=True, slots=True)
class ProjectTreeSnapshot:
    """Complete read-only 3NF relational snapshot for `sbdd tree` and `sbdd status`."""

    targets: tuple[TargetTreeSummary, ...]
    libraries: tuple[LibraryTreeSummary, ...]
    docking_runs: tuple[DockingRunSummary, ...]
    total_substances: int
    total_substance_states: int
    total_md_systems: int
    total_artifacts: int
    structural_substances: tuple[SubstanceTreeSummary, ...] = ()


def upsert_config_snapshot(
    session: Session,
    *,
    stage: str,
    engine: str,
    param_hash: str,
    canonical_json: str,
) -> ConfigSnapshot:
    """Idempotently inserts or fetches an immutable ConfigSnapshot."""
    existing = session.scalar(
        select(ConfigSnapshot).where(
            ConfigSnapshot.stage == stage,
            ConfigSnapshot.engine == engine,
            ConfigSnapshot.param_hash == param_hash,
        )
    )
    if existing is not None:
        return existing

    snap = ConfigSnapshot(
        stage=stage,
        engine=engine,
        param_hash=param_hash,
        canonical_json=canonical_json,
    )
    session.add(snap)
    session.flush()
    return snap


def register_artifact(
    session: Session, ref: ArtifactRef, *, kind: str, overwrite: bool = False
) -> Artifact:
    """
    Idempotently registers an ArtifactRef in the DB.
    Raises DatabaseError if `ref.key` is already registered with a different SHA-256
    unless `overwrite=True` (explicit `--force` recomputation).
    """
    existing = session.scalar(select(Artifact).where(Artifact.key == ref.key))
    if existing is not None:
        if existing.sha256 != ref.sha256 or existing.size_bytes != ref.size_bytes:
            if not overwrite:
                raise DatabaseError(
                    f"Artifact key '{ref.key}' already registered with different digest "
                    f"(db={existing.sha256[:12]}, incoming={ref.sha256[:12]})"
                )
            existing.sha256 = ref.sha256
            existing.size_bytes = ref.size_bytes
            session.flush()
        return existing

    art = Artifact(
        key=ref.key,
        sha256=ref.sha256,
        size_bytes=ref.size_bytes,
        kind=kind,
    )
    session.add(art)
    session.flush()
    return art


def get_or_create_target(
    session: Session,
    *,
    name: str,
    reference_sequence: str | None = None,
    description: str | None = None,
    membrane_preset: str | None = None,
    membrane_chains: str | None = None,
    membrane_topo: str | None = None,
) -> Target:
    """Fetches or creates a biological Target by unique name."""
    existing = session.scalar(select(Target).where(Target.name == name))
    if existing is not None:
        changed = False
        if existing.reference_sequence is None and reference_sequence is not None:
            existing.reference_sequence = reference_sequence
            changed = True
        if membrane_preset is not None:
            existing.membrane_preset = membrane_preset
            existing.membrane_chains = membrane_chains
            existing.membrane_topo = membrane_topo
            changed = True
        if changed:
            session.flush()
        return existing
    target = Target(
        name=name,
        reference_sequence=reference_sequence,
        description=description,
        membrane_preset=membrane_preset,
        membrane_chains=membrane_chains,
        membrane_topo=membrane_topo,
    )
    session.add(target)
    session.flush()
    return target


def update_target_sequence(
    session: Session, *, name: str, reference_sequence: str
) -> bool:
    """Updates `reference_sequence` for an existing Target. Returns True if updated."""
    target = session.scalar(select(Target).where(Target.name == name))
    if target is None:
        return False
    target.reference_sequence = reference_sequence
    session.flush()
    return True


def upsert_receptor_frame(
    session: Session,
    *,
    target_id: int,
    name: str,
    source_type: str,
    state: str,
    artifact_key: str,
    membrane_preset: str | None = None,
    membrane_chains: str | None = None,
    membrane_topo: str | None = None,
) -> tuple[ReceptorFrame, bool]:
    """Creates or updates a ReceptorFrame by unique name. Returns `(frame, created)`."""
    existing = session.scalar(select(ReceptorFrame).where(ReceptorFrame.name == name))
    if existing is not None:
        existing.target_id = target_id
        existing.source_type = source_type
        existing.state = state
        existing.artifact_key = artifact_key
        existing.membrane_preset = membrane_preset
        existing.membrane_chains = membrane_chains
        existing.membrane_topo = membrane_topo
        session.flush()
        return existing, False

    frame = ReceptorFrame(
        target_id=target_id,
        name=name,
        source_type=source_type,
        state=state,
        artifact_key=artifact_key,
        membrane_preset=membrane_preset,
        membrane_chains=membrane_chains,
        membrane_topo=membrane_topo,
    )
    session.add(frame)
    session.flush()
    return frame, True


def get_receptor_frame_by_name(session: Session, name: str) -> ReceptorFrame:
    """Fetches a ReceptorFrame by unique name or raises DatabaseError."""
    frame = session.scalar(select(ReceptorFrame).where(ReceptorFrame.name == name))
    if frame is None:
        raise DatabaseError(f"ReceptorFrame '{name}' not found in project database.")
    return frame


def get_or_create_library(session: Session, name: str) -> Library:
    """Fetches or creates a named screening Library."""
    existing = session.scalar(select(Library).where(Library.name == name))
    if existing is not None:
        return existing
    lib = Library(name=name)
    session.add(lib)
    session.flush()
    return lib


def load_substance_name_to_inchikey(session: Session) -> dict[str, str]:
    """Returns `{substance_name: inchikey}` for O(1) stereochemical title collision checks."""
    rows = session.execute(select(Substance.name, Substance.inchikey)).all()
    return {str(r[0]): str(r[1]) for r in rows}


def upsert_substance(
    session: Session,
    *,
    inchikey: str,
    smiles: str,
    name: str,
    res_name: str,
    substance_type: str = "ligand",
    artifact_key: str | None = None,
    sdf_sha256: str | None = None,
) -> tuple[Substance, bool]:
    """Idempotently upserts a Substance by neutral Standard InChIKey. Returns `(sub, created)`."""
    sub = session.scalar(select(Substance).where(Substance.inchikey == inchikey))
    if sub is not None:
        return sub, False
    sub = Substance(
        inchikey=inchikey,
        smiles=smiles,
        name=name,
        res_name=res_name,
        substance_type=substance_type,
        artifact_key=artifact_key,
        sdf_sha256=sdf_sha256,
    )
    session.add(sub)
    session.flush()
    return sub, True


def upsert_substance_with_library(
    session: Session,
    *,
    inchikey: str,
    smiles: str,
    name: str,
    res_name: str,
    library_name: str,
    artifact_key: str | None = None,
    sdf_sha256: str | None = None,
) -> Substance:
    """
    Deduplicates Substance by neutral Standard InChIKey and attaches Many-to-Many
    membership to `library_name` without duplicating the chemical entity.
    """
    lib = get_or_create_library(session, library_name)
    sub, _ = upsert_substance(
        session,
        inchikey=inchikey,
        smiles=smiles,
        name=name,
        res_name=res_name,
        artifact_key=artifact_key,
        sdf_sha256=sdf_sha256,
    )
    link_exists = session.scalar(
        select(library_substances.c.library_id).where(
            library_substances.c.library_id == lib.id,
            library_substances.c.substance_id == sub.id,
        )
    )
    if link_exists is None:
        session.execute(
            insert(library_substances).values(
                library_id=lib.id,
                substance_id=sub.id,
            )
        )
        session.flush()
    return sub


def upsert_substance_state(
    session: Session,
    *,
    substance_id: int,
    state_hash: str,
    isomeric_smiles: str,
    formal_charge: int,
    state: str = "raw",
    sdf_artifact_key: str | None = None,
) -> SubstanceState:
    """Idempotently creates or updates a 3NF SubstanceState."""
    existing = session.scalar(
        select(SubstanceState).where(
            SubstanceState.substance_id == substance_id,
            SubstanceState.state_hash == state_hash,
        )
    )
    if existing is not None:
        if sdf_artifact_key is not None:
            existing.sdf_artifact_key = sdf_artifact_key
        existing.state = state
        session.flush()
        return existing

    row = SubstanceState(
        substance_id=substance_id,
        state_hash=state_hash,
        isomeric_smiles=isomeric_smiles,
        formal_charge=formal_charge,
        state=state,
        sdf_artifact_key=sdf_artifact_key,
    )
    session.add(row)
    session.flush()
    return row


def upsert_structural_pose(
    session: Session,
    *,
    substance_state_id: int,
    receptor_frame_id: int,
    name: str,
    role: str,
    res_name: str,
    chain_id: str | None,
    resnum: int | None,
    origin: str,
    artifact_key: str,
) -> StructuralPose:
    """Creates or updates an experimental StructuralPose with deterministic chain_id:resnum."""
    existing = session.scalar(select(StructuralPose).where(StructuralPose.name == name))
    if existing is not None:
        existing.substance_state_id = substance_state_id
        existing.receptor_frame_id = receptor_frame_id
        existing.role = role
        existing.res_name = res_name
        existing.chain_id = chain_id
        existing.resnum = resnum
        existing.origin = origin
        existing.artifact_key = artifact_key
        session.flush()
        return existing

    pose = StructuralPose(
        substance_state_id=substance_state_id,
        receptor_frame_id=receptor_frame_id,
        name=name,
        role=role,
        res_name=res_name,
        chain_id=chain_id,
        resnum=resnum,
        origin=origin,
        artifact_key=artifact_key,
    )
    session.add(pose)
    session.flush()
    return pose


def upsert_md_system_for_frame(
    session: Session,
    *,
    target_id: int,
    receptor_frame_id: int,
    name: str,
    ligand_state_id: int | None,
    cofactors: Sequence[StructuralPose],
    membrane: bool = False,
) -> MdSystem:
    """Creates or updates an initial raw MdSystem binding a ReceptorFrame, ligand, and cofactors/ions."""
    existing = session.scalar(select(MdSystem).where(MdSystem.name == name))
    if existing is not None:
        existing.target_id = target_id
        existing.receptor_frame_id = receptor_frame_id
        existing.ligand_state_id = ligand_state_id
        existing.state = "raw"
        existing.membrane = membrane
        session.flush()
        replace_md_system_cofactors(
            session, md_system_id=existing.id, cofactor_pose_ids=[c.id for c in cofactors]
        )
        return existing

    sys_row = MdSystem(
        target_id=target_id,
        receptor_frame_id=receptor_frame_id,
        ligand_state_id=ligand_state_id,
        name=name,
        state="raw",
        membrane=membrane,
    )
    session.add(sys_row)
    session.flush()
    replace_md_system_cofactors(
        session, md_system_id=sys_row.id, cofactor_pose_ids=[c.id for c in cofactors]
    )
    return sys_row


def replace_md_system_cofactors(
    session: Session,
    *,
    md_system_id: int,
    cofactor_pose_ids: Sequence[int],
) -> None:
    """Atomically replaces the M2M cofactor links for an MdSystem without ORM lazy loading."""
    session.execute(
        delete(md_system_cofactors).where(
            md_system_cofactors.c.md_system_id == md_system_id
        )
    )
    unique_ids = list(dict.fromkeys(int(pid) for pid in cofactor_pose_ids))
    if unique_ids:
        session.execute(
            insert(md_system_cofactors),
            [
                {"md_system_id": md_system_id, "structural_pose_id": pid}
                for pid in unique_ids
            ],
        )
    session.flush()


def query_library_substances(session: Session, library_name: str) -> list[Substance]:
    """Returns all Substance rows belonging to `library_name`, ordered by ID."""
    lib_id = session.scalar(select(Library.id).where(Library.name == library_name))
    if lib_id is None:
        raise DatabaseError(f"Library '{library_name}' not found in project database.")
    return list(
        session.scalars(
            select(Substance)
            .join(
                library_substances,
                library_substances.c.substance_id == Substance.id,
            )
            .where(library_substances.c.library_id == lib_id)
            .order_by(Substance.id.asc())
        ).all()
    )


def query_cached_docking_substance_ids(
    session: Session,
    *,
    receptor_frame_id: int,
    engine: str,
    param_hash: str,
) -> set[int]:
    """Returns substance IDs that already have cached DockingPose rows for (frame, engine, hash)."""
    stmt = (
        select(DockingPose.substance_id)
        .where(
            DockingPose.receptor_frame_id == receptor_frame_id,
            DockingPose.engine == engine,
            DockingPose.param_hash == param_hash,
        )
        .distinct()
    )
    return set(session.scalars(stmt).all())


def query_cached_docking_entries(
    session: Session,
    *,
    receptor_frame_id: int,
    engine: str,
    param_hash: str,
) -> list[tuple[int, int | None, str]]:
    """Returns `(substance_id, substance_state_id, artifact_key)` for cached poses."""
    stmt = select(
        DockingPose.substance_id,
        DockingPose.substance_state_id,
        DockingPose.artifact_key,
    ).where(
        DockingPose.receptor_frame_id == receptor_frame_id,
        DockingPose.engine == engine,
        DockingPose.param_hash == param_hash,
    )
    rows = session.execute(stmt).all()
    entries: list[tuple[int, int | None, str]] = []
    for r in rows:
        state_raw = r[1]
        entries.append(
            (int(r[0]), int(state_raw) if state_raw is not None else None, str(r[2]))
        )
    return entries


def query_docking_run_ranking(
    session: Session, docking_run_id: int
) -> list[DockingRankingRow]:
    """
    Returns poses attached to `docking_run_id` strictly ranked by physical energy
    (`vina_affinity` ascending, then `mode_index` ascending).
    """
    stmt = (
        select(
            Substance.id,
            Substance.inchikey,
            Substance.name,
            DockingPose.mode_index,
            DockingPose.vina_affinity,
            DockingPose.insitu_rmsd,
            DockingPose.artifact_key,
        )
        .join(DockingPose, DockingPose.substance_id == Substance.id)
        .join(DockingRunPose, DockingRunPose.docking_pose_id == DockingPose.id)
        .where(DockingRunPose.docking_run_id == docking_run_id)
        .order_by(DockingPose.vina_affinity.asc(), DockingPose.mode_index.asc())
    )
    rows = session.execute(stmt).all()
    result: list[DockingRankingRow] = []
    for r in rows:
        rmsd_raw = r[5]
        result.append(
            DockingRankingRow(
                substance_id=int(r[0]),
                inchikey=str(r[1]),
                substance_name=str(r[2]),
                mode_index=int(r[3]),
                vina_affinity=float(r[4]),
                insitu_rmsd=float(rmsd_raw) if rmsd_raw is not None else None,
                artifact_key=str(r[6]),
            )
        )
    return result


def get_next_chunk_index(
    session: Session, *, md_system_id: int, replicate: int
) -> int:
    """Returns next sequential 1-based chunk index for (md_system_id, replicate) with no upper limit."""
    max_idx = session.scalar(
        select(func.max(TrajectoryChunk.chunk_index)).where(
            TrajectoryChunk.md_system_id == md_system_id,
            TrajectoryChunk.replicate == replicate,
        )
    )
    return 1 if max_idx is None else int(max_idx) + 1


def create_docking_run(
    session: Session,
    *,
    name: str,
    mode: str,
    config_snapshot_id: int | None = None,
) -> DockingRun:
    """Creates a new DockingRun record."""
    run = DockingRun(name=name, mode=mode, config_snapshot_id=config_snapshot_id)
    session.add(run)
    session.flush()
    return run


def _build_substance_summary(
    session: Session, sub: Substance
) -> SubstanceTreeSummary:
    states = session.scalars(
        select(SubstanceState)
        .where(SubstanceState.substance_id == sub.id)
        .order_by(SubstanceState.state_hash.asc())
    ).all()
    state_summaries: list[SubstanceStateTreeSummary] = []
    for st in states:
        latest_row = session.execute(
            select(
                EpikRun.target_ph,
                EpikRunState.state_penalty,
                EpikRunState.population_pct,
            )
            .join(EpikRun, EpikRun.id == EpikRunState.epik_run_id)
            .where(EpikRunState.substance_state_id == st.id)
            .order_by(EpikRunState.id.desc())
            .limit(1)
        ).first()
        pose_rows = session.execute(
            select(
                StructuralPose.name,
                StructuralPose.origin,
                StructuralPose.state,
                ReceptorFrame.name,
            )
            .join(ReceptorFrame, ReceptorFrame.id == StructuralPose.receptor_frame_id)
            .where(StructuralPose.substance_state_id == st.id)
            .order_by(StructuralPose.name.asc())
        ).all()
        pose_labels = tuple(
            f"{p_name} ({p_origin}, state={p_state}) in {frame_name}"
            for p_name, p_origin, p_state, frame_name in pose_rows
        )
        state_summaries.append(
            SubstanceStateTreeSummary(
                state_hash=st.state_hash,
                state=st.state,
                formal_charge=st.formal_charge,
                isomeric_smiles=st.isomeric_smiles,
                forcefield=st.forcefield,
                charge_method=st.charge_method,
                has_topology=bool(st.mol2_artifact_key and st.frcmod_artifact_key),
                epik_target_ph=(
                    float(latest_row[0]) if latest_row is not None else None
                ),
                epik_penalty=(
                    float(latest_row[1]) if latest_row is not None else None
                ),
                epik_pop_pct=(
                    float(latest_row[2]) if latest_row is not None else None
                ),
                pose_labels=pose_labels,
            )
        )
    return SubstanceTreeSummary(
        substance_id=sub.id,
        name=sub.name,
        inchikey=sub.inchikey,
        smiles=sub.smiles,
        substance_type=sub.substance_type,
        state=sub.state,
        states=tuple(state_summaries),
    )


def _build_md_system_summary(
    session: Session, sys_obj: MdSystem
) -> MdSystemTreeSummary:
    ligand_desc: str | None = None
    if sys_obj.ligand_state_id is not None:
        lig_row = session.execute(
            select(
                Substance.name,
                SubstanceState.state_hash,
                SubstanceState.formal_charge,
            )
            .join(Substance, Substance.id == SubstanceState.substance_id)
            .where(SubstanceState.id == sys_obj.ligand_state_id)
        ).first()
        if lig_row is not None:
            sub_name, state_hash, formal_charge = lig_row
            q_str = f"q={formal_charge:+d}" if formal_charge != 0 else "neutral"
            ligand_desc = f"{sub_name} ({state_hash[:8]}, {q_str})"

    cofactor_names = tuple(
        session.scalars(
            select(StructuralPose.name)
            .join(
                md_system_cofactors,
                md_system_cofactors.c.structural_pose_id == StructuralPose.id,
            )
            .where(md_system_cofactors.c.md_system_id == sys_obj.id)
            .order_by(StructuralPose.name.asc())
        ).all()
    )

    chunks = session.scalars(
        select(TrajectoryChunk)
        .where(TrajectoryChunk.md_system_id == sys_obj.id)
        .order_by(TrajectoryChunk.replicate.asc(), TrajectoryChunk.chunk_index.asc())
    ).all()
    chunks_by_rep: dict[int, list[TrajectoryChunk]] = {}
    for ch in chunks:
        chunks_by_rep.setdefault(ch.replicate, []).append(ch)
    traj_summaries: list[TrajectoryReplicateSummary] = []
    for rep in sorted(chunks_by_rep):
        rep_chunks = chunks_by_rep[rep]
        total_ns = max((c.end_ns for c in rep_chunks), default=0.0)
        traj_summaries.append(
            TrajectoryReplicateSummary(
                replicate=rep,
                chunk_count=len(rep_chunks),
                total_ns=float(total_ns),
                latest_status=rep_chunks[-1].status,
            )
        )

    mmpbsa_rows = session.scalars(
        select(MmpbsaReplicate)
        .where(MmpbsaReplicate.md_system_id == sys_obj.id)
        .order_by(MmpbsaReplicate.replicate.asc())
    ).all()
    mmpbsa_summaries = tuple(
        MmpbsaReplicateSummary(
            replicate=m.replicate,
            delta_g_mean=float(m.delta_g_mean),
            delta_g_sem=float(m.delta_g_sem),
        )
        for m in mmpbsa_rows
    )

    clustering_rows = session.scalars(
        select(ClusteringRun)
        .options(selectinload(ClusteringRun.clusters))
        .where(ClusteringRun.md_system_id == sys_obj.id)
        .order_by(ClusteringRun.created_at.asc())
    ).all()
    clustering_summaries = tuple(
        ClusteringRunSummary(
            name=cr.name,
            algorithm=cr.algorithm,
            feature_group=cr.feature_group,
            align_group=cr.align_group,
            clusters=tuple(
                ClusterBasinSummary(
                    cluster_rank=cl.cluster_rank,
                    population_fraction=float(cl.population_fraction),
                    frame_count=cl.frame_count,
                    medoid_replicate=cl.medoid_replicate,
                    medoid_time_ns=float(cl.medoid_time_ns),
                )
                for cl in sorted(cr.clusters, key=lambda item: item.cluster_rank)
            ),
        )
        for cr in clustering_rows
    )

    frame_name = str(
        session.scalar(
            select(ReceptorFrame.name).where(
                ReceptorFrame.id == sys_obj.receptor_frame_id
            )
        )
        or ""
    )

    return MdSystemTreeSummary(
        system_id=sys_obj.id,
        name=sys_obj.name,
        state=sys_obj.state,
        frame_name=frame_name,
        ligand_desc=ligand_desc,
        cofactor_names=cofactor_names,
        membrane=bool(sys_obj.membrane),
        epik_state_penalty=sys_obj.epik_state_penalty,
        prime_mmgbsa_dg=sys_obj.prime_mmgbsa_dg,
        prime_lig_strain=sys_obj.prime_lig_strain,
        prime_total_dg=sys_obj.prime_total_dg,
        trajectories=tuple(traj_summaries),
        mmpbsa_replicates=mmpbsa_summaries,
        clustering_runs=clustering_summaries,
    )


def _build_docking_run_summaries(session: Session) -> tuple[DockingRunSummary, ...]:
    """Aggregates per-run and per-frame docking statistics in two SQL GROUP BY queries."""
    run_totals_stmt = (
        select(
            DockingRun.id,
            DockingRun.name,
            DockingRun.mode,
            func.count(DockingRunPose.docking_pose_id),
            func.count(func.distinct(DockingPose.receptor_frame_id)),
            func.count(func.distinct(DockingPose.substance_id)),
        )
        .outerjoin(DockingRunPose, DockingRunPose.docking_run_id == DockingRun.id)
        .outerjoin(DockingPose, DockingPose.id == DockingRunPose.docking_pose_id)
        .group_by(DockingRun.id, DockingRun.name, DockingRun.mode)
        .order_by(DockingRun.id.asc())
    )
    run_totals = session.execute(run_totals_stmt).all()
    if not run_totals:
        return ()

    frame_stats_stmt = (
        select(
            DockingRunPose.docking_run_id,
            ReceptorFrame.name,
            func.count(func.distinct(DockingPose.substance_id)),
            func.count(DockingPose.id),
        )
        .join(DockingPose, DockingPose.id == DockingRunPose.docking_pose_id)
        .join(ReceptorFrame, ReceptorFrame.id == DockingPose.receptor_frame_id)
        .group_by(DockingRunPose.docking_run_id, ReceptorFrame.name)
        .order_by(DockingRunPose.docking_run_id.asc(), ReceptorFrame.name.asc())
    )
    stats_by_run: dict[int, list[DockingRunFrameStat]] = {}
    for run_id, f_name, sub_cnt, mode_cnt in session.execute(frame_stats_stmt).all():
        stats_by_run.setdefault(int(run_id), []).append(
            DockingRunFrameStat(
                frame_name=str(f_name),
                substance_count=int(sub_cnt),
                mode_count=int(mode_cnt),
            )
        )

    return tuple(
        DockingRunSummary(
            run_id=int(run_id),
            name=str(run_name),
            mode=str(run_mode),
            pose_count=int(pose_cnt),
            frame_count=int(frame_cnt),
            substance_count=int(sub_cnt),
            frame_stats=tuple(stats_by_run.get(int(run_id), ())),
        )
        for run_id, run_name, run_mode, pose_cnt, frame_cnt, sub_cnt in run_totals
    )


def _query_library_state_counts(
    session: Session, library_ids: Sequence[int]
) -> dict[int, tuple[int, int, int]]:
    """Returns `{library_id: (total, ready, raw)}` via a single SQL GROUP BY query."""
    if not library_ids:
        return {}
    stmt = (
        select(
            library_substances.c.library_id,
            func.count(Substance.id),
            func.coalesce(func.sum(case((Substance.state == "ready", 1), else_=0)), 0),
            func.coalesce(func.sum(case((Substance.state == "raw", 1), else_=0)), 0),
        )
        .join(Substance, Substance.id == library_substances.c.substance_id)
        .where(library_substances.c.library_id.in_(library_ids))
        .group_by(library_substances.c.library_id)
    )
    return {
        int(lib_id): (int(tot), int(ready), int(raw))
        for lib_id, tot, ready, raw in session.execute(stmt).all()
    }


def _query_all_library_docking_evals(
    session: Session, library_ids: Sequence[int]
) -> dict[int, tuple[LibraryDockingEvalSummary, ...]]:
    """Aggregates docking evaluation counts across all selected libraries in one SQL query."""
    if not library_ids:
        return {}
    stmt = (
        select(
            library_substances.c.library_id,
            DockingRun.name,
            func.count(func.distinct(DockingPose.substance_id)),
            func.count(DockingPose.id),
        )
        .join(DockingRunPose, DockingRunPose.docking_run_id == DockingRun.id)
        .join(DockingPose, DockingPose.id == DockingRunPose.docking_pose_id)
        .join(
            library_substances,
            library_substances.c.substance_id == DockingPose.substance_id,
        )
        .where(library_substances.c.library_id.in_(library_ids))
        .group_by(library_substances.c.library_id, DockingRun.id, DockingRun.name)
        .order_by(library_substances.c.library_id.asc(), DockingRun.id.asc())
    )
    grouped: dict[int, list[LibraryDockingEvalSummary]] = {}
    for lib_id, run_name, sub_cnt, mode_cnt in session.execute(stmt).all():
        grouped.setdefault(int(lib_id), []).append(
            LibraryDockingEvalSummary(
                run_name=str(run_name),
                substance_count=int(sub_cnt),
                mode_count=int(mode_cnt),
            )
        )
    return {lib_id: tuple(items) for lib_id, items in grouped.items()}


def query_project_tree_snapshot(
    session: Session, *, library_filter: str | None = None
) -> ProjectTreeSnapshot:
    """Builds a complete read-only 3NF snapshot of targets, systems, libraries, and runs."""
    target_rows = session.scalars(
        select(Target)
        .options(
            selectinload(Target.frames)
            .selectinload(ReceptorFrame.structural_poses)
            .joinedload(StructuralPose.substance_state),
            selectinload(Target.md_systems),
        )
        .order_by(Target.name.asc())
    ).all()
    targets: list[TargetTreeSummary] = []
    for t in target_rows:
        frames: list[FrameTreeSummary] = []
        for f in sorted(t.frames, key=lambda item: item.name):
            poses = tuple(
                PoseTreeSummary(
                    pose_id=p.id,
                    name=p.name,
                    role=p.role,
                    res_name=p.res_name,
                    chain_id=p.chain_id,
                    resnum=p.resnum,
                    formal_charge=p.substance_state.formal_charge,
                )
                for p in sorted(f.structural_poses, key=lambda item: item.name)
            )
            frames.append(
                FrameTreeSummary(
                    frame_id=f.id,
                    name=f.name,
                    source_type=f.source_type,
                    state=f.state,
                    artifact_key=f.artifact_key,
                    structural_poses=poses,
                    parent_frame_id=f.parent_frame_id,
                    membrane_preset=f.membrane_preset,
                    membrane_chains=f.membrane_chains,
                    membrane_topo=f.membrane_topo,
                )
            )
        md_systems = tuple(
            _build_md_system_summary(session, s)
            for s in sorted(t.md_systems, key=lambda item: item.name)
        )
        targets.append(
            TargetTreeSummary(
                target_id=t.id,
                name=t.name,
                has_reference_sequence=bool(t.reference_sequence),
                frames=tuple(frames),
                md_systems=md_systems,
                membrane_preset=t.membrane_preset,
                membrane_chains=t.membrane_chains,
                membrane_topo=t.membrane_topo,
            )
        )

    clean_lib_filter = library_filter.strip() if library_filter else None
    lib_stmt = select(Library).order_by(Library.name.asc())
    if clean_lib_filter:
        lib_stmt = lib_stmt.where(Library.name == clean_lib_filter)
    lib_rows = session.scalars(lib_stmt).all()

    lib_ids = [lib.id for lib in lib_rows]
    counts_by_lib = _query_library_state_counts(session, lib_ids)
    evals_by_lib = _query_all_library_docking_evals(session, lib_ids)

    libraries: list[LibraryTreeSummary] = []
    for lib in lib_rows:
        total_cnt, ready_cnt, raw_cnt = counts_by_lib.get(lib.id, (0, 0, 0))
        should_expand = bool(clean_lib_filter) or (
            total_cnt <= AUTO_EXPAND_LIBRARY_MAX_SUBSTANCES
        )
        if should_expand:
            lib_sub_rows = session.scalars(
                select(Substance)
                .join(
                    library_substances,
                    library_substances.c.substance_id == Substance.id,
                )
                .where(library_substances.c.library_id == lib.id)
                .order_by(Substance.name.asc())
            ).all()
            expanded_subs = tuple(
                _build_substance_summary(session, s) for s in lib_sub_rows
            )
        else:
            expanded_subs = ()
        libraries.append(
            LibraryTreeSummary(
                library_id=lib.id,
                name=lib.name,
                substance_count=total_cnt,
                ready_count=ready_cnt,
                raw_count=raw_cnt,
                docking_evals=evals_by_lib.get(lib.id, ()),
                substances=expanded_subs,
            )
        )

    structural_sub_ids_stmt = (
        select(SubstanceState.substance_id)
        .join(StructuralPose, StructuralPose.substance_state_id == SubstanceState.id)
        .distinct()
    )
    structural_subs_rows = session.scalars(
        select(Substance)
        .where(Substance.id.in_(structural_sub_ids_stmt))
        .order_by(Substance.name.asc())
    ).all()
    structural_substances = tuple(
        _build_substance_summary(session, s) for s in structural_subs_rows
    )

    docking_runs = _build_docking_run_summaries(session)

    total_substances = int(session.scalar(select(func.count(Substance.id))) or 0)
    total_states = int(session.scalar(select(func.count(SubstanceState.id))) or 0)
    total_md_systems = int(session.scalar(select(func.count(MdSystem.id))) or 0)
    total_artifacts = int(session.scalar(select(func.count(Artifact.id))) or 0)

    return ProjectTreeSnapshot(
        targets=tuple(targets),
        libraries=tuple(libraries),
        docking_runs=docking_runs,
        total_substances=total_substances,
        total_substance_states=total_states,
        total_md_systems=total_md_systems,
        total_artifacts=total_artifacts,
        structural_substances=structural_substances,
    )


def query_substance_lineage(
    session: Session, query: str
) -> SubstanceLineageSnapshot | None:
    """Looks up a single Substance by exact name or InChIKey with full lineage and docking cache."""
    token = query.strip()
    if not token:
        return None
    sub = session.scalar(
        select(Substance).where(
            (Substance.name == token) | (Substance.inchikey == token)
        )
    )
    if sub is None:
        return None

    lib_names = tuple(
        session.scalars(
            select(Library.name)
            .join(
                library_substances,
                library_substances.c.library_id == Library.id,
            )
            .where(library_substances.c.substance_id == sub.id)
            .order_by(Library.name.asc())
        ).all()
    )
    d_poses = session.scalars(
        select(DockingPose)
        .options(joinedload(DockingPose.receptor_frame))
        .where(DockingPose.substance_id == sub.id)
        .order_by(
            DockingPose.receptor_frame_id.asc(),
            DockingPose.engine.asc(),
            DockingPose.param_hash.asc(),
            DockingPose.mode_index.asc(),
        )
    ).all()

    grouped: dict[tuple[str, str, str], list[DockingPose]] = {}
    for dp in d_poses:
        key = (dp.receptor_frame.name, dp.engine, dp.param_hash[:12])
        grouped.setdefault(key, []).append(dp)

    dock_entries: list[SubstanceDockingCacheSummary] = []
    for (f_name, eng, p_short), modes in grouped.items():
        best_mode = min(modes, key=lambda m: (m.vina_affinity, m.mode_index))
        rmsd_vals = [m.insitu_rmsd for m in modes if m.insitu_rmsd is not None]
        best_rmsd = min(rmsd_vals) if rmsd_vals else None
        dock_entries.append(
            SubstanceDockingCacheSummary(
                frame_name=f_name,
                engine=eng,
                param_hash_short=p_short,
                mode_count=len(modes),
                best_vina_affinity=float(best_mode.vina_affinity),
                best_insitu_rmsd=float(best_rmsd) if best_rmsd is not None else None,
            )
        )

    return SubstanceLineageSnapshot(
        substance=_build_substance_summary(session, sub),
        library_names=lib_names,
        docking_entries=tuple(dock_entries),
    )

def list_config_overrides(
    session: Session,
    *,
    scope_type: str,
    scope_id: int,
) -> list[ConfigOverride]:
    """Returns all DB config overrides for a specific (scope_type, scope_id) ordered by key."""
    return list(
        session.scalars(
            select(ConfigOverride)
            .where(
                ConfigOverride.scope_type == scope_type,
                ConfigOverride.scope_id == scope_id,
            )
            .order_by(ConfigOverride.dotted_key.asc())
        ).all()
    )


def upsert_config_override(
    session: Session,
    *,
    scope_type: str,
    scope_id: int,
    dotted_key: str,
    value_json: str,
) -> ConfigOverride:
    """Inserts or updates a single DB config override."""
    existing = session.scalar(
        select(ConfigOverride).where(
            ConfigOverride.scope_type == scope_type,
            ConfigOverride.scope_id == scope_id,
            ConfigOverride.dotted_key == dotted_key,
        )
    )
    if existing is not None:
        existing.value_json = value_json
        session.flush()
        return existing
    row = ConfigOverride(
        scope_type=scope_type,
        scope_id=scope_id,
        dotted_key=dotted_key,
        value_json=value_json,
    )
    session.add(row)
    session.flush()
    return row


def delete_config_override(
    session: Session,
    *,
    scope_type: str,
    scope_id: int,
    dotted_key: str,
) -> bool:
    """Deletes a single DB config override. Returns True if a row was removed."""
    existing = session.scalar(
        select(ConfigOverride).where(
            ConfigOverride.scope_type == scope_type,
            ConfigOverride.scope_id == scope_id,
            ConfigOverride.dotted_key == dotted_key,
        )
    )
    if existing is None:
        return False
    session.delete(existing)
    session.flush()
    return True
