"""Pure SQLAlchemy 2.0 ORM repositories for SBDD v2 (zero raw SQL strings)."""

from dataclasses import dataclass
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from sbdd.db.models import (
    Artifact,
    ConfigSnapshot,
    DockingPose,
    DockingRun,
    DockingRunPose,
    Library,
    Substance,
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


def register_artifact(session: Session, ref: ArtifactRef, *, kind: str) -> Artifact:
    """
    Idempotently registers an ArtifactRef in the DB.
    Raises DatabaseError if `ref.key` is already registered with a different SHA-256.
    """
    existing = session.scalar(select(Artifact).where(Artifact.key == ref.key))
    if existing is not None:
        if existing.sha256 != ref.sha256 or existing.size_bytes != ref.size_bytes:
            raise DatabaseError(
                f"Artifact key '{ref.key}' already registered with different digest "
                f"(db={existing.sha256[:12]}, incoming={ref.sha256[:12]})"
            )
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


def get_or_create_library(session: Session, name: str) -> Library:
    """Fetches or creates a named screening Library."""
    existing = session.scalar(select(Library).where(Library.name == name))
    if existing is not None:
        return existing
    lib = Library(name=name)
    session.add(lib)
    session.flush()
    return lib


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
    sub = session.scalar(select(Substance).where(Substance.inchikey == inchikey))
    if sub is None:
        sub = Substance(
            inchikey=inchikey,
            smiles=smiles,
            name=name,
            res_name=res_name,
            artifact_key=artifact_key,
            sdf_sha256=sdf_sha256,
        )
        session.add(sub)
        session.flush()

    if lib not in sub.libraries:
        sub.libraries.append(lib)
        session.flush()
    return sub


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
        entries.append((int(r[0]), int(state_raw) if state_raw is not None else None, str(r[2])))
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
