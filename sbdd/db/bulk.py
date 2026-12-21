"""High-throughput SQLAlchemy 2.0 Core bulk operations for 3NF tables (SQLite & PostgreSQL)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final

from sqlalchemy import delete, insert, select, update
from sqlalchemy.orm import Session

from sbdd.db.models import (
    FORBIDDEN_SCRATCH_TOKENS,
    Artifact,
    DockingPose,
    DockingRunPose,
    Substance,
    SubstanceAdmet,
    SubstancePhyschem,
    SubstanceState,
    library_substances,
)
from sbdd.domain.chem.descriptors import (
    ADMET_AI_ALL_COLUMNS,
    PHYSCHEM_EXPORT_COLUMNS,
    PhyschemProfile,
    compute_heavy_atom_count,
    compute_ligand_efficiency,
)
from sbdd.db.repositories import get_or_create_library
from sbdd.domain.errors import DatabaseError
from sbdd.storage.protocol import ArtifactRef

SQLITE_IN_BATCH_SIZE: Final[int] = 400


@dataclass(frozen=True, slots=True)
class SubstanceBulkRow:
    """Validated payload for bulk importing/linking one unique chemical Substance."""

    inchikey: str
    smiles: str
    name: str
    res_name: str
    substance_type: str
    artifact_key: str
    sdf_sha256: str


@dataclass(frozen=True, slots=True)
class BulkLibraryUpsertStats:
    """Counts returned by `bulk_upsert_library_substances`."""

    imported_new: int
    linked_existing: int
    already_in_library: int


def _assert_permanent_artifact_key(key: str, label: str) -> None:
    """Enforces the non-scratch permanent path barrier on Core bulk writes."""
    for token in FORBIDDEN_SCRATCH_TOKENS:
        if token in key:
            raise DatabaseError(
                f"Scratch or traversal path rejected in {label}: {key!r}"
            )


def _chunk_ranges(total: int, *, size: int = SQLITE_IN_BATCH_SIZE) -> list[tuple[int, int]]:
    return [(i, min(i + size, total)) for i in range(0, total, size)]


def bulk_register_artifacts(
    session: Session,
    refs: Sequence[ArtifactRef],
    *,
    kind: str,
    overwrite: bool = False,
) -> int:
    """
    Bulk-registers ArtifactRef records using chunked SQLAlchemy Core queries.
    Preserves strict SHA-256 immutability unless `overwrite=True`.
    Returns the number of newly inserted artifact rows.
    """
    if not refs:
        return 0

    dedup_by_key: dict[str, ArtifactRef] = {}
    for ref in refs:
        _assert_permanent_artifact_key(ref.key, "Artifact.key")
        prev = dedup_by_key.get(ref.key)
        if prev is not None and (prev.sha256 != ref.sha256 or prev.size_bytes != ref.size_bytes):
            if not overwrite:
                raise DatabaseError(
                    f"Conflicting digests for artifact key '{ref.key}' within bulk batch"
                )
        dedup_by_key[ref.key] = ref

    all_keys = sorted(dedup_by_key)
    existing_map: dict[str, tuple[str, int]] = {}
    for lo, hi in _chunk_ranges(len(all_keys)):
        chunk = all_keys[lo:hi]
        rows = session.execute(
            select(Artifact.key, Artifact.sha256, Artifact.size_bytes).where(
                Artifact.key.in_(chunk)
            )
        ).all()
        for k, sha, sz in rows:
            existing_map[str(k)] = (str(sha), int(sz))

    now_dt = datetime.now(UTC)
    to_insert: list[dict[str, str | int | datetime]] = []
    to_update: list[ArtifactRef] = []

    for key in all_keys:
        ref = dedup_by_key[key]
        prev_db = existing_map.get(key)
        if prev_db is None:
            to_insert.append(
                {
                    "key": ref.key,
                    "sha256": ref.sha256,
                    "size_bytes": ref.size_bytes,
                    "kind": kind,
                    "created_at": now_dt,
                }
            )
        elif prev_db[0] != ref.sha256 or prev_db[1] != ref.size_bytes:
            if not overwrite:
                raise DatabaseError(
                    f"Artifact key '{ref.key}' already registered with different digest "
                    f"(db={prev_db[0][:12]}, incoming={ref.sha256[:12]})"
                )
            to_update.append(ref)

    for lo, hi in _chunk_ranges(len(to_insert)):
        chunk = to_insert[lo:hi]
        session.execute(insert(Artifact), chunk)

    for ref in to_update:
        session.execute(
            update(Artifact)
            .where(Artifact.key == ref.key)
            .values(sha256=ref.sha256, size_bytes=ref.size_bytes, kind=kind)
        )

    session.flush()
    return len(to_insert)


def _fetch_substance_ids_by_inchikey(
    session: Session, inchikeys: Sequence[str]
) -> dict[str, int]:
    result: dict[str, int] = {}
    for lo, hi in _chunk_ranges(len(inchikeys)):
        found = session.execute(
            select(Substance.id, Substance.inchikey).where(
                Substance.inchikey.in_(inchikeys[lo:hi])
            )
        ).all()
        for sub_id, ik in found:
            result[str(ik)] = int(sub_id)
    return result


def _upsert_substance_rows(
    session: Session,
    ordered_iks: Sequence[str],
    dedup_rows: dict[str, SubstanceBulkRow],
    existing_ik_to_id: dict[str, int],
    *,
    force: bool,
) -> list[str]:
    now_dt = datetime.now(UTC)
    new_payloads: list[dict[str, str | int | datetime]] = []
    new_iks: list[str] = []
    force_updates: list[tuple[int, SubstanceBulkRow]] = []

    for ik in ordered_iks:
        row = dedup_rows[ik]
        existing_id = existing_ik_to_id.get(ik)
        if existing_id is None:
            new_iks.append(ik)
            new_payloads.append(
                {
                    "inchikey": row.inchikey,
                    "smiles": row.smiles,
                    "name": row.name,
                    "res_name": row.res_name,
                    "substance_type": row.substance_type,
                    "state": "raw",
                    "artifact_key": row.artifact_key,
                    "sdf_sha256": row.sdf_sha256,
                    "created_at": now_dt,
                }
            )
        elif force:
            force_updates.append((existing_id, row))

    for lo, hi in _chunk_ranges(len(new_payloads)):
        session.execute(insert(Substance), new_payloads[lo:hi])

    for sub_id, row in force_updates:
        session.execute(
            update(Substance)
            .where(Substance.id == sub_id)
            .values(
                smiles=row.smiles,
                name=row.name,
                artifact_key=row.artifact_key,
                sdf_sha256=row.sdf_sha256,
            )
        )

    if new_iks:
        existing_ik_to_id.update(_fetch_substance_ids_by_inchikey(session, new_iks))
    return new_iks


def bulk_upsert_library_substances(
    session: Session,
    library_name: str,
    rows: Sequence[SubstanceBulkRow],
    *,
    force: bool = False,
) -> BulkLibraryUpsertStats:
    """
    Bulk-upserts deduplicated `Substance` rows and links them Many-to-Many to
    `Library(name=library_name)` in a single ACID transaction via SQLAlchemy Core.
    """
    if not rows:
        return BulkLibraryUpsertStats(
            imported_new=0, linked_existing=0, already_in_library=0
        )

    dedup_rows: dict[str, SubstanceBulkRow] = {}
    for row in rows:
        _assert_permanent_artifact_key(row.artifact_key, "Substance.artifact_key")
        if row.inchikey not in dedup_rows or force:
            dedup_rows[row.inchikey] = row

    lib = get_or_create_library(session, library_name)
    ordered_iks = list(dedup_rows)
    existing_ik_to_id = _fetch_substance_ids_by_inchikey(session, ordered_iks)
    existing_lib_sub_ids: set[int] = {
        int(r[0])
        for r in session.execute(
            select(library_substances.c.substance_id).where(
                library_substances.c.library_id == lib.id
            )
        ).all()
    }

    new_iks = _upsert_substance_rows(
        session, ordered_iks, dedup_rows, existing_ik_to_id, force=force
    )
    new_ik_set = set(new_iks)

    new_links: list[dict[str, int]] = []
    linked_existing = 0
    already_in_library = 0
    for ik in ordered_iks:
        sub_id = existing_ik_to_id[ik]
        if sub_id in existing_lib_sub_ids:
            already_in_library += 1
        else:
            new_links.append({"library_id": lib.id, "substance_id": sub_id})
            existing_lib_sub_ids.add(sub_id)
            if ik not in new_ik_set:
                linked_existing += 1

    for lo, hi in _chunk_ranges(len(new_links)):
        session.execute(insert(library_substances), new_links[lo:hi])

    session.flush()
    return BulkLibraryUpsertStats(
        imported_new=len(new_iks),
        linked_existing=linked_existing,
        already_in_library=already_in_library,
    )

def bulk_fetch_cached_docking_artifacts(
    session: Session,
    *,
    receptor_frame_id: int,
    engine: str,
    substance_ids: Sequence[int],
) -> dict[tuple[int, str], list[tuple[int, str]]]:
    """
    Fetches cached `(pose_id, artifact_key)` rows grouped by `(substance_id, param_hash)`
    for one `(receptor_frame_id, engine)` using chunked `IN (...)` queries safe beyond 999 items.
    """
    if not substance_ids:
        return {}

    unique_ids = sorted(set(substance_ids))
    grouped: dict[tuple[int, str], list[tuple[int, str]]] = {}
    for lo, hi in _chunk_ranges(len(unique_ids)):
        chunk = unique_ids[lo:hi]
        rows = session.execute(
            select(
                DockingPose.id,
                DockingPose.substance_id,
                DockingPose.param_hash,
                DockingPose.artifact_key,
            ).where(
                DockingPose.receptor_frame_id == receptor_frame_id,
                DockingPose.engine == engine,
                DockingPose.substance_id.in_(chunk),
            )
        ).all()
        for pose_id, sub_id, p_hash, art_key in rows:
            grouped.setdefault((int(sub_id), str(p_hash)), []).append(
                (int(pose_id), str(art_key))
            )
    return grouped


def bulk_link_docking_run_poses(
    session: Session,
    *,
    docking_run_id: int,
    pose_ids: Sequence[int],
) -> int:
    """
    Idempotently links `pose_ids` to `docking_run_id` via chunked Core queries.
    Returns the number of newly inserted `DockingRunPose` links.
    """
    if not pose_ids:
        return 0

    unique_pose_ids = sorted(set(pose_ids))
    existing_ids: set[int] = set()
    for lo, hi in _chunk_ranges(len(unique_pose_ids)):
        chunk = unique_pose_ids[lo:hi]
        rows = session.execute(
            select(DockingRunPose.docking_pose_id).where(
                DockingRunPose.docking_run_id == docking_run_id,
                DockingRunPose.docking_pose_id.in_(chunk),
            )
        ).all()
        for r in rows:
            existing_ids.add(int(r[0]))

    now_dt = datetime.now(UTC)
    to_insert = [
        {
            "docking_run_id": docking_run_id,
            "docking_pose_id": pid,
            "created_at": now_dt,
        }
        for pid in unique_pose_ids
        if pid not in existing_ids
    ]
    for lo, hi in _chunk_ranges(len(to_insert)):
        chunk = to_insert[lo:hi]
        session.execute(insert(DockingRunPose), chunk)
    if to_insert:
        session.flush()
    return len(to_insert)


@dataclass(frozen=True, slots=True)
class DockedPoseBulkRow:
    """Validated payload for bulk inserting/replacing one 3NF `DockingPose` row."""

    substance_id: int
    substance_state_id: int | None
    param_hash: str
    mode_index: int
    vina_affinity: float
    insitu_rmsd: float | None
    artifact_key: str
    ligand_efficiency: float | None = None


@dataclass(frozen=True, slots=True)
class SubstanceStateReadyRow:
    """Validated payload for bulk marking a prepared `SubstanceState` + parent `Substance` ready."""

    substance_id: int
    state_hash: str
    isomeric_smiles: str
    formal_charge: int
    sdf_artifact_key: str
    mae_artifact_key: str
    sdf_sha256: str


def _fetch_existing_docking_poses_map(
    session: Session,
    *,
    receptor_frame_id: int,
    engine: str,
    substance_ids: Sequence[int],
) -> tuple[
    dict[tuple[int, int | None, str, int], int],
    dict[tuple[int, str], list[int]],
]:
    by_unique: dict[tuple[int, int | None, str, int], int] = {}
    by_pair: dict[tuple[int, str], list[int]] = {}
    for lo, hi in _chunk_ranges(len(substance_ids)):
        chunk = substance_ids[lo:hi]
        found = session.execute(
            select(
                DockingPose.id,
                DockingPose.substance_id,
                DockingPose.substance_state_id,
                DockingPose.param_hash,
                DockingPose.mode_index,
            ).where(
                DockingPose.receptor_frame_id == receptor_frame_id,
                DockingPose.engine == engine,
                DockingPose.substance_id.in_(chunk),
            )
        ).all()
        for pid, sub_id, st_id, p_hash, mode_idx in found:
            pid_i = int(pid)
            sub_i = int(sub_id)
            st_opt = int(st_id) if st_id is not None else None
            p_str = str(p_hash)
            by_unique[(sub_i, st_opt, p_str, int(mode_idx))] = pid_i
            by_pair.setdefault((sub_i, p_str), []).append(pid_i)
    return by_unique, by_pair


def bulk_replace_docked_poses(
    session: Session,
    *,
    receptor_frame_id: int,
    engine: str,
    rows: Sequence[DockedPoseBulkRow],
    docking_run_id: int | None = None,
    force: bool = False,
) -> list[int]:
    """
    Bulk-inserts (or replaces when `force=True`) `DockingPose` rows for one
    `(receptor_frame_id, engine)` using chunked SQLAlchemy Core statements and
    optionally links all resulting pose IDs to `docking_run_id`.
    """
    if not rows:
        return []

    dedup: dict[tuple[int, int | None, str, int], DockedPoseBulkRow] = {}
    target_pairs: set[tuple[int, str]] = set()
    for row in rows:
        _assert_permanent_artifact_key(row.artifact_key, "DockingPose.artifact_key")
        key = (row.substance_id, row.substance_state_id, row.param_hash, row.mode_index)
        dedup[key] = row
        target_pairs.add((row.substance_id, row.param_hash))

    unique_sub_ids = sorted({sub_id for sub_id, _ in target_pairs})
    existing_by_unique, existing_by_pair = _fetch_existing_docking_poses_map(
        session,
        receptor_frame_id=receptor_frame_id,
        engine=engine,
        substance_ids=unique_sub_ids,
    )

    if force:
        stale_ids: list[int] = []
        for pair_key in target_pairs:
            stale_ids.extend(existing_by_pair.get(pair_key, ()))
        for lo, hi in _chunk_ranges(len(stale_ids)):
            session.execute(
                delete(DockingPose).where(DockingPose.id.in_(stale_ids[lo:hi]))
            )
        if stale_ids:
            session.flush()
        existing_by_unique = {}

    now_dt = datetime.now(UTC)
    to_insert: list[dict[str, str | int | float | datetime | None]] = []
    for ukey, row in dedup.items():
        if ukey in existing_by_unique:
            continue
        to_insert.append(
            {
                "receptor_frame_id": receptor_frame_id,
                "substance_id": row.substance_id,
                "substance_state_id": row.substance_state_id,
                "engine": engine,
                "param_hash": row.param_hash,
                "mode_index": row.mode_index,
                "vina_affinity": row.vina_affinity,
                "ligand_efficiency": row.ligand_efficiency,
                "insitu_rmsd": row.insitu_rmsd,
                "artifact_key": row.artifact_key,
                "created_at": now_dt,
            }
        )

    for lo, hi in _chunk_ranges(len(to_insert)):
        session.execute(insert(DockingPose), to_insert[lo:hi])
    if to_insert:
        session.flush()

    refreshed_by_unique, _ = _fetch_existing_docking_poses_map(
        session,
        receptor_frame_id=receptor_frame_id,
        engine=engine,
        substance_ids=unique_sub_ids,
    )
    resolved_ids = sorted(
        {refreshed_by_unique[ukey] for ukey in dedup if ukey in refreshed_by_unique}
    )
    if docking_run_id is not None and resolved_ids:
        bulk_link_docking_run_poses(
            session, docking_run_id=docking_run_id, pose_ids=resolved_ids
        )
    return resolved_ids


def bulk_mark_substances_ready(
    session: Session,
    rows: Sequence[SubstanceStateReadyRow],
) -> int:
    """
    Bulk-upserts prepared `SubstanceState` records (`state="ready"`) and marks
    their parent `Substance` rows ready via chunked SQLAlchemy Core queries.
    Returns the number of unique `Substance` rows marked ready.
    """
    if not rows:
        return 0

    dedup_states: dict[tuple[int, str], SubstanceStateReadyRow] = {}
    sub_updates: dict[int, tuple[str, str]] = {}
    for row in rows:
        _assert_permanent_artifact_key(row.sdf_artifact_key, "SubstanceState.sdf_artifact_key")
        _assert_permanent_artifact_key(row.mae_artifact_key, "SubstanceState.mae_artifact_key")
        dedup_states[(row.substance_id, row.state_hash)] = row
        sub_updates[row.substance_id] = (row.sdf_artifact_key, row.sdf_sha256)

    unique_sub_ids = sorted(sub_updates)
    existing_states: dict[tuple[int, str], int] = {}
    for lo, hi in _chunk_ranges(len(unique_sub_ids)):
        found = session.execute(
            select(
                SubstanceState.id,
                SubstanceState.substance_id,
                SubstanceState.state_hash,
            ).where(SubstanceState.substance_id.in_(unique_sub_ids[lo:hi]))
        ).all()
        for st_id, sub_id, st_hash in found:
            existing_states[(int(sub_id), str(st_hash))] = int(st_id)

    now_dt = datetime.now(UTC)
    to_insert: list[dict[str, str | int | datetime | None]] = []
    to_update: list[tuple[int, SubstanceStateReadyRow]] = []
    for skey, row in dedup_states.items():
        existing_id = existing_states.get(skey)
        if existing_id is None:
            to_insert.append(
                {
                    "substance_id": row.substance_id,
                    "state_hash": row.state_hash,
                    "isomeric_smiles": row.isomeric_smiles,
                    "formal_charge": row.formal_charge,
                    "state": "ready",
                    "sdf_artifact_key": row.sdf_artifact_key,
                    "mae_artifact_key": row.mae_artifact_key,
                    "created_at": now_dt,
                }
            )
        else:
            to_update.append((existing_id, row))

    for lo, hi in _chunk_ranges(len(to_insert)):
        session.execute(insert(SubstanceState), to_insert[lo:hi])

    for st_id, row in to_update:
        session.execute(
            update(SubstanceState)
            .where(SubstanceState.id == st_id)
            .values(
                isomeric_smiles=row.isomeric_smiles,
                formal_charge=row.formal_charge,
                state="ready",
                sdf_artifact_key=row.sdf_artifact_key,
                mae_artifact_key=row.mae_artifact_key,
            )
        )

    for sub_id, (sdf_key, sdf_sha) in sub_updates.items():
        session.execute(
            update(Substance)
            .where(Substance.id == sub_id)
            .values(
                artifact_key=sdf_key,
                sdf_sha256=sdf_sha,
                state="ready",
            )
        )

    session.flush()
    return len(sub_updates)


@dataclass(frozen=True, slots=True)
class SubstancePhyschemBulkRow:
    """Validated payload for bulk upserting one 3NF `SubstancePhyschem` row."""

    substance_id: int
    param_hash: str
    profile: PhyschemProfile


def bulk_upsert_substance_physchem(
    session: Session,
    rows: Sequence[SubstancePhyschemBulkRow],
    *,
    force: bool = False,
) -> int:
    """
    Bulk-inserts (or replaces when `force=True`) `SubstancePhyschem` rows via
    chunked SQLAlchemy Core queries. Returns the count of written rows.
    """
    if not rows:
        return 0

    dedup: dict[tuple[int, str], SubstancePhyschemBulkRow] = {}
    for row in rows:
        dedup[(row.substance_id, row.param_hash)] = row

    unique_sub_ids = sorted({sub_id for sub_id, _ in dedup})
    existing_ids: dict[tuple[int, str], int] = {}
    for lo, hi in _chunk_ranges(len(unique_sub_ids)):
        found = session.execute(
            select(
                SubstancePhyschem.id,
                SubstancePhyschem.substance_id,
                SubstancePhyschem.param_hash,
            ).where(SubstancePhyschem.substance_id.in_(unique_sub_ids[lo:hi]))
        ).all()
        for row_id, sub_id, p_hash in found:
            existing_ids[(int(sub_id), str(p_hash))] = int(row_id)

    now_dt = datetime.now(UTC)
    to_insert: list[dict[str, str | int | float | bool | datetime | None]] = []
    to_update: list[tuple[int, dict[str, str | int | float | bool | datetime | None]]] = []

    for key, row in dedup.items():
        payload: dict[str, str | int | float | bool | datetime | None] = {
            **row.profile.to_column_dict(),
            "computed_at": now_dt,
        }
        prev_id = existing_ids.get(key)
        if prev_id is None:
            payload["substance_id"] = row.substance_id
            payload["param_hash"] = row.param_hash
            to_insert.append(payload)
        elif force:
            to_update.append((prev_id, payload))

    for lo, hi in _chunk_ranges(len(to_insert)):
        session.execute(insert(SubstancePhyschem), to_insert[lo:hi])

    for row_id, payload in to_update:
        session.execute(
            update(SubstancePhyschem)
            .where(SubstancePhyschem.id == row_id)
            .values(**payload)
        )

    if to_insert or to_update:
        session.flush()
    return len(to_insert) + len(to_update)


@dataclass(frozen=True, slots=True)
class SubstanceAdmetBulkRow:
    """Validated payload for bulk upserting one 104-column 3NF `SubstanceAdmet` row."""

    substance_id: int
    engine: str
    model_version: str
    param_hash: str
    artifact_key: str | None
    values: Mapping[str, float]


def bulk_upsert_substance_admet(
    session: Session,
    rows: Sequence[SubstanceAdmetBulkRow],
    *,
    force: bool = False,
) -> int:
    """
    Bulk-inserts (or replaces when `force=True`) 104-column `SubstanceAdmet` rows
    via chunked SQLAlchemy Core statements. Returns the count of written rows.
    """
    if not rows:
        return 0

    sql_names = tuple(sql_col for _, sql_col in ADMET_AI_ALL_COLUMNS)
    dedup: dict[tuple[int, str, str, str], SubstanceAdmetBulkRow] = {}
    for row in rows:
        key = (row.substance_id, row.engine, row.model_version, row.param_hash)
        dedup[key] = row

    unique_sub_ids = sorted({k[0] for k in dedup})
    existing_ids: dict[tuple[int, str, str, str], int] = {}
    for lo, hi in _chunk_ranges(len(unique_sub_ids)):
        found = session.execute(
            select(
                SubstanceAdmet.id,
                SubstanceAdmet.substance_id,
                SubstanceAdmet.engine,
                SubstanceAdmet.model_version,
                SubstanceAdmet.param_hash,
            ).where(SubstanceAdmet.substance_id.in_(unique_sub_ids[lo:hi]))
        ).all()
        for row_id, sub_id, eng, ver, p_hash in found:
            existing_ids[(int(sub_id), str(eng), str(ver), str(p_hash))] = int(row_id)

    now_dt = datetime.now(UTC)
    to_insert: list[dict[str, str | int | float | datetime | None]] = []
    to_update: list[tuple[int, dict[str, str | int | float | datetime | None]]] = []

    for key, row in dedup.items():
        payload: dict[str, str | int | float | datetime | None] = {
            "artifact_key": row.artifact_key,
            "computed_at": now_dt,
        }
        for sql_col in sql_names:
            if sql_col not in row.values:
                raise ValueError(
                    f"SubstanceAdmetBulkRow for substance_id={row.substance_id} "
                    f"missing required endpoint column {sql_col!r}."
                )
            payload[sql_col] = float(row.values[sql_col])

        prev_id = existing_ids.get(key)
        if prev_id is None:
            payload["substance_id"] = row.substance_id
            payload["engine"] = row.engine
            payload["model_version"] = row.model_version
            payload["param_hash"] = row.param_hash
            to_insert.append(payload)
        elif force:
            to_update.append((prev_id, payload))

    for lo, hi in _chunk_ranges(len(to_insert)):
        session.execute(insert(SubstanceAdmet), to_insert[lo:hi])

    for row_id, payload in to_update:
        session.execute(
            update(SubstanceAdmet)
            .where(SubstanceAdmet.id == row_id)
            .values(**payload)
        )

    if to_insert or to_update:
        session.flush()
    return len(to_insert) + len(to_update)


def bulk_backfill_ligand_efficiency(
    session: Session,
    *,
    substance_ids: Sequence[int] | None = None,
) -> int:
    """
    Backfills `DockingPose.ligand_efficiency` for poses where it is NULL using
    stored `SubstancePhyschem.heavy_atoms` or RDKit heavy-atom counts from `Substance.smiles`.
    Returns the number of updated pose rows.
    """
    pose_stmt = select(
        DockingPose.id,
        DockingPose.substance_id,
        DockingPose.vina_affinity,
    ).where(DockingPose.ligand_efficiency.is_(None))
    if substance_ids is not None:
        unique_filter = sorted(set(substance_ids))
        if not unique_filter:
            return 0
        null_poses: list[tuple[int, int, float]] = []
        for lo, hi in _chunk_ranges(len(unique_filter)):
            chunk = unique_filter[lo:hi]
            found = session.execute(
                pose_stmt.where(DockingPose.substance_id.in_(chunk))
            ).all()
            null_poses.extend((int(pid), int(sid), float(aff)) for pid, sid, aff in found)
    else:
        found = session.execute(pose_stmt).all()
        null_poses = [(int(pid), int(sid), float(aff)) for pid, sid, aff in found]

    if not null_poses:
        return 0

    needed_sub_ids = sorted({sid for _, sid, _ in null_poses})
    heavy_by_sub: dict[int, int] = {}
    for lo, hi in _chunk_ranges(len(needed_sub_ids)):
        chunk = needed_sub_ids[lo:hi]
        phy_rows = session.execute(
            select(
                SubstancePhyschem.substance_id,
                SubstancePhyschem.heavy_atoms,
            )
            .where(SubstancePhyschem.substance_id.in_(chunk))
            .order_by(SubstancePhyschem.computed_at.desc())
        ).all()
        for sid, ha in phy_rows:
            heavy_by_sub.setdefault(int(sid), int(ha))

    missing_subs = [sid for sid in needed_sub_ids if sid not in heavy_by_sub]
    for lo, hi in _chunk_ranges(len(missing_subs)):
        chunk = missing_subs[lo:hi]
        sub_rows = session.execute(
            select(Substance.id, Substance.smiles).where(Substance.id.in_(chunk))
        ).all()
        for sid, smiles in sub_rows:
            heavy_by_sub[int(sid)] = compute_heavy_atom_count(str(smiles))

    updated = 0
    for pid, sid, aff in null_poses:
        ha = heavy_by_sub.get(sid)
        if ha is None or ha <= 0:
            continue
        le_val = compute_ligand_efficiency(aff, ha)
        session.execute(
            update(DockingPose)
            .where(DockingPose.id == pid)
            .values(ligand_efficiency=le_val)
        )
        updated += 1
    if updated:
        session.flush()
    return updated


def bulk_fetch_latest_physchem(
    session: Session,
    substance_ids: Sequence[int],
) -> dict[int, dict[str, float | int | bool | str | None]]:
    """Fetches latest `SubstancePhyschem` column dicts keyed by `substance_id`."""
    if not substance_ids:
        return {}
    unique_ids = sorted(set(substance_ids))
    result: dict[int, dict[str, float | int | bool | str | None]] = {}
    phy_cols = [getattr(SubstancePhyschem, name) for name in PHYSCHEM_EXPORT_COLUMNS]
    for lo, hi in _chunk_ranges(len(unique_ids)):
        chunk = unique_ids[lo:hi]
        rows = session.execute(
            select(SubstancePhyschem.substance_id, *phy_cols)
            .where(SubstancePhyschem.substance_id.in_(chunk))
            .order_by(SubstancePhyschem.computed_at.desc(), SubstancePhyschem.id.desc())
        ).all()
        for row in rows:
            sid = int(row[0])
            if sid in result:
                continue
            result[sid] = {
                col_name: row[idx + 1]
                for idx, col_name in enumerate(PHYSCHEM_EXPORT_COLUMNS)
            }
    return result


def bulk_fetch_latest_admet(
    session: Session,
    substance_ids: Sequence[int],
) -> dict[int, dict[str, float | None]]:
    """Fetches latest `SubstanceAdmet` 104-column float dicts keyed by `substance_id`."""
    if not substance_ids:
        return {}
    unique_ids = sorted(set(substance_ids))
    result: dict[int, dict[str, float | None]] = {}
    sql_names = [sql_col for _, sql_col in ADMET_AI_ALL_COLUMNS]
    admet_cols = [getattr(SubstanceAdmet, name) for name in sql_names]
    for lo, hi in _chunk_ranges(len(unique_ids)):
        chunk = unique_ids[lo:hi]
        rows = session.execute(
            select(SubstanceAdmet.substance_id, *admet_cols)
            .where(SubstanceAdmet.substance_id.in_(chunk))
            .order_by(SubstanceAdmet.computed_at.desc(), SubstanceAdmet.id.desc())
        ).all()
        for row in rows:
            sid = int(row[0])
            if sid in result:
                continue
            result[sid] = {
                sql_name: (float(row[idx + 1]) if row[idx + 1] is not None else None)
                for idx, sql_name in enumerate(sql_names)
            }
    return result
