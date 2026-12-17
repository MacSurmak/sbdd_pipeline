"""Pure SQLAlchemy 2.0 ORM repositories for SBDD v2 (zero raw SQL strings)."""

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from sbdd.db.models import (
    Artifact,
    ConfigOverride,
    ConfigSnapshot,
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
    TrajectoryChunk,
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


@dataclass(frozen=True, slots=True)
class FrameTreeSummary:
    """Read-only summary of a ReceptorFrame and its structural heterogen poses."""

    frame_id: int
    name: str
    source_type: str
    state: str
    artifact_key: str
    structural_poses: tuple[PoseTreeSummary, ...]
    membrane_preset: str | None = None
    membrane_chains: str | None = None
    membrane_topo: str | None = None


@dataclass(frozen=True, slots=True)
class TargetTreeSummary:
    """Read-only summary of a Target and its ReceptorFrames."""

    target_id: int
    name: str
    has_reference_sequence: bool
    frames: tuple[FrameTreeSummary, ...]
    membrane_preset: str | None = None
    membrane_chains: str | None = None
    membrane_topo: str | None = None


@dataclass(frozen=True, slots=True)
class LibraryTreeSummary:
    """Read-only summary of a screening Library."""

    library_id: int
    name: str
    substance_count: int


@dataclass(frozen=True, slots=True)
class DockingRunSummary:
    """Read-only summary of a DockingRun."""

    run_id: int
    name: str
    mode: str
    pose_count: int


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
    if lib not in sub.libraries:
        sub.libraries.append(lib)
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
        existing.cofactors = list(cofactors)
        session.flush()
        return existing

    sys_row = MdSystem(
        target_id=target_id,
        receptor_frame_id=receptor_frame_id,
        ligand_state_id=ligand_state_id,
        name=name,
        state="raw",
        membrane=membrane,
    )
    sys_row.cofactors = list(cofactors)
    session.add(sys_row)
    session.flush()
    return sys_row


def query_library_substances(session: Session, library_name: str) -> list[Substance]:
    """Returns all Substance rows belonging to `library_name`, ordered by ID."""
    lib = session.scalar(select(Library).where(Library.name == library_name))
    if lib is None:
        raise DatabaseError(f"Library '{library_name}' not found in project database.")
    return sorted(lib.substances, key=lambda s: s.id)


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


def query_project_tree_snapshot(session: Session) -> ProjectTreeSnapshot:
    """Builds a complete read-only 3NF snapshot of targets, frames, poses, libraries, and runs."""
    target_rows = session.scalars(select(Target).order_by(Target.name.asc())).all()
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
                    membrane_preset=f.membrane_preset,
                    membrane_chains=f.membrane_chains,
                    membrane_topo=f.membrane_topo,
                )
            )
        targets.append(
            TargetTreeSummary(
                target_id=t.id,
                name=t.name,
                has_reference_sequence=bool(t.reference_sequence),
                frames=tuple(frames),
                membrane_preset=t.membrane_preset,
                membrane_chains=t.membrane_chains,
                membrane_topo=t.membrane_topo,
            )
        )

    lib_rows = session.scalars(select(Library).order_by(Library.name.asc())).all()
    libraries = tuple(
        LibraryTreeSummary(
            library_id=lib.id,
            name=lib.name,
            substance_count=len(lib.substances),
        )
        for lib in lib_rows
    )

    run_rows = session.scalars(select(DockingRun).order_by(DockingRun.id.asc())).all()
    docking_runs = tuple(
        DockingRunSummary(
            run_id=r.id,
            name=r.name,
            mode=r.mode,
            pose_count=len(r.run_poses),
        )
        for r in run_rows
    )

    total_substances = int(session.scalar(select(func.count(Substance.id))) or 0)
    total_states = int(session.scalar(select(func.count(SubstanceState.id))) or 0)
    total_md_systems = int(session.scalar(select(func.count(MdSystem.id))) or 0)
    total_artifacts = int(session.scalar(select(func.count(Artifact.id))) or 0)

    return ProjectTreeSnapshot(
        targets=tuple(targets),
        libraries=libraries,
        docking_runs=docking_runs,
        total_substances=total_substances,
        total_substance_states=total_states,
        total_md_systems=total_md_systems,
        total_artifacts=total_artifacts,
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
