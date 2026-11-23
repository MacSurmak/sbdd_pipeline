"""
=========================================================================================
MODULE: core.db.bulk
=========================================================================================
ARCHITECTURAL ROLE:
  High-throughput SQLite Core bulk repository for high-volume 3NF tables (`substances`,
  `library_substances`, `docked_poses`, `docking_run_poses`).

  Eliminates ORM hydration overhead and N+1 lazy queries on 10k-10M row workloads while
  preserving strict ACID transactions, 3NF foreign-key integrity, and the non-scratch
  permanent path barrier (`FORBIDDEN_SCRATCH_TOKENS`).
=========================================================================================
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final
from sqlalchemy.orm import Session
from core.runtime.executor import FORBIDDEN_SCRATCH_TOKENS

SQLITE_IN_BATCH_SIZE: Final[int] = 400
type SummaryRowDict = dict[str, float | int | str | None]


@dataclass(frozen=True)
class SubstanceUpsertRow:
    """Validated payload for bulk importing/linking one unique chemical Substance."""

    inchikey: str
    smiles: str
    name: str
    res_name: str
    substance_type: str
    path_sdf: str
    sdf_sha256: str


@dataclass(frozen=True)
class SubstanceReadyUpdate:
    """Validated payload for bulk marking a LigPrep-prepared Substance as ready."""

    name: str
    path_mae: str
    path_sdf: str
    sdf_sha256: str


@dataclass(frozen=True)
class DockedPoseInsertRow:
    """Validated payload for bulk inserting one cached DockedPose mode."""

    receptor_frame_id: int
    substance_id: int
    substance_state_id: int | None
    engine: str
    param_hash: str
    mode_index: int
    glide_score: float | None
    vina_affinity: float | None
    cnn_score: float | None
    cnn_affinity: float | None
    insitu_rmsd: float | None
    cross_engine_rmsd: float | None
    path_sdf: str


@dataclass(frozen=True)
class RunFrameEngineStats:
    """Aggregated pose and substance counts for one (DockingRun, ReceptorFrame)."""

    frame_name: str
    substance_count: int
    unidock_modes: int
    glide_modes: int


@dataclass(frozen=True)
class LibraryDockingSummary:
    """Aggregated docking coverage for one (Library, DockingRun) pair."""

    run_name: str
    substance_count: int
    mode_count: int


def _assert_permanent_db_path(path_value: str, label: str) -> None:
    """Enforces the non-scratch permanent path barrier on Core bulk writes."""
    for token in FORBIDDEN_SCRATCH_TOKENS:
        if token in path_value:
            raise ValueError(
                f"FATAL DB INTEGRITY VIOLATION: Ephemeral scratch path detected in {label}: "
                f"'{path_value}'! Only validated permanent project deliverables may be recorded."
            )


def _utc_now_str() -> str:
    """Returns canonical UTC timestamp matching SQLAlchemy DateTime storage format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")


def load_existing_substance_lookups(
    session: Session,
) -> tuple[dict[str, int], dict[str, str]]:
    """
    Preloads `{inchikey: id}` and `{name: inchikey}` in one SQL query for O(1)
    title collision resolution and deduplication during bulk library imports.
    """
    conn = session.connection()
    rows = conn.exec_driver_sql(
        "SELECT id, inchikey, name FROM substances"
    ).fetchall()
    ik_to_id: dict[str, int] = {}
    name_to_ik: dict[str, str] = {}
    for row_id, ik, nm in rows:
        ik_to_id[str(ik)] = int(row_id)
        name_to_ik[str(nm)] = str(ik)
    return ik_to_id, name_to_ik


def bulk_upsert_library_substances(
    session: Session,
    library_name: str,
    rows: Sequence[SubstanceUpsertRow],
    force: bool,
) -> tuple[int, int, int]:
    """
    Bulk-upserts deduplicated `Substance` records and links them Many-to-Many to
    `Library(name=library_name)` in a single ACID transaction.
    Returns `(imported_new, linked_existing, already_in_library)`.
    """
    if not rows:
        return 0, 0, 0

    now_str = _utc_now_str()
    conn = session.connection()
    conn.exec_driver_sql(
        "INSERT OR IGNORE INTO libraries (name, created_at) VALUES (?, ?)",
        (library_name, now_str),
    )
    lib_row = conn.exec_driver_sql(
        "SELECT id FROM libraries WHERE name = ?", (library_name,)
    ).fetchone()
    if lib_row is None:
        raise RuntimeError(f"FATAL: Failed to resolve Library '{library_name}' in DB!")
    lib_id = int(lib_row[0])

    existing_ik_to_id, _ = load_existing_substance_lookups(session)
    existing_lib_sub_ids: set[int] = {
        int(r[0])
        for r in conn.exec_driver_sql(
            "SELECT substance_id FROM library_substances WHERE library_id = ?",
            (lib_id,),
        ).fetchall()
    }

    insert_sub_params: list[tuple[str, str, str, str, str, str, str, str, str]] = []
    force_update_params: list[tuple[str, str, str, str, int]] = []
    seen_new_iks: set[str] = set()
    ordered_iks: list[str] = []

    for row in rows:
        _assert_permanent_db_path(row.path_sdf, f"Substance({row.name}).path_sdf")
        ordered_iks.append(row.inchikey)
        if row.inchikey in existing_ik_to_id:
            if force:
                force_update_params.append(
                    (
                        row.name,
                        row.smiles,
                        row.path_sdf,
                        row.sdf_sha256,
                        existing_ik_to_id[row.inchikey],
                    )
                )
        elif row.inchikey not in seen_new_iks:
            seen_new_iks.add(row.inchikey)
            insert_sub_params.append(
                (
                    row.inchikey,
                    row.smiles,
                    row.name,
                    row.res_name,
                    row.substance_type,
                    "raw",
                    row.path_sdf,
                    row.sdf_sha256,
                    now_str,
                )
            )

    if insert_sub_params:
        conn.exec_driver_sql(
            "INSERT INTO substances "
            "(inchikey, smiles, name, res_name, substance_type, state, path_sdf, sdf_sha256, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            insert_sub_params,
        )

    if force_update_params:
        conn.exec_driver_sql(
            "UPDATE substances SET name = ?, smiles = ?, path_sdf = ?, sdf_sha256 = ?, state = 'raw' "
            "WHERE id = ?",
            force_update_params,
        )

    all_ik_to_id, _ = load_existing_substance_lookups(session)
    link_params: list[tuple[int, int]] = []
    linked_existing = 0
    already_in_library = 0
    seen_in_this_call: set[int] = set()

    for ik in ordered_iks:
        sub_id = all_ik_to_id[ik]
        if sub_id in seen_in_this_call:
            already_in_library += 1
            continue
        seen_in_this_call.add(sub_id)
        if ik in seen_new_iks:
            link_params.append((lib_id, sub_id))
        elif sub_id not in existing_lib_sub_ids:
            link_params.append((lib_id, sub_id))
            existing_lib_sub_ids.add(sub_id)
            linked_existing += 1
        else:
            already_in_library += 1

    if link_params:
        conn.exec_driver_sql(
            "INSERT OR IGNORE INTO library_substances (library_id, substance_id) VALUES (?, ?)",
            link_params,
        )

    session.commit()
    return len(insert_sub_params), linked_existing, already_in_library


def bulk_mark_substances_ready(
    session: Session, updates: Sequence[SubstanceReadyUpdate]
) -> None:
    """Bulk-updates `path_mae`, `path_sdf`, `sdf_sha256`, and `state='ready'` after LigPrep."""
    if not updates:
        return
    params: list[tuple[str, str, str, str]] = []
    for item in updates:
        _assert_permanent_db_path(item.path_mae, f"Substance({item.name}).path_mae")
        _assert_permanent_db_path(item.path_sdf, f"Substance({item.name}).path_sdf")
        params.append((item.path_mae, item.path_sdf, item.sdf_sha256, item.name))
    conn = session.connection()
    conn.exec_driver_sql(
        "UPDATE substances SET path_mae = ?, path_sdf = ?, sdf_sha256 = ?, state = 'ready' "
        "WHERE name = ?",
        params,
    )


def bulk_backfill_substance_sha256(
    session: Session, sha_by_substance_id: Mapping[int, str]
) -> None:
    """Persists lazily computed `sdf_sha256` digests back to `substances` in one batch."""
    if not sha_by_substance_id:
        return
    conn = session.connection()
    conn.exec_driver_sql(
        "UPDATE substances SET sdf_sha256 = ? WHERE id = ?",
        [(digest, sub_id) for sub_id, digest in sha_by_substance_id.items()],
    )
    session.commit()


def bulk_fetch_cached_docking_pairs(
    session: Session,
    frame_ids: Sequence[int],
    engines: Sequence[str],
) -> dict[tuple[int, int, str, str], tuple[str, int]]:
    """
    Loads all cached `(receptor_frame_id, substance_id, engine, param_hash)` keys
    for the requested frames and engines in ONE SQL `GROUP BY` query, returning
    `(path_sdf, mode_count)` per cache key with zero ORM object hydration.
    """
    if not frame_ids or not engines:
        return {}
    conn = session.connection()
    f_placeholders = ", ".join("?" for _ in frame_ids)
    e_placeholders = ", ".join("?" for _ in engines)
    sql = (
        "SELECT receptor_frame_id, substance_id, engine, param_hash, MIN(path_sdf), COUNT(id) "
        f"FROM docked_poses WHERE receptor_frame_id IN ({f_placeholders}) "
        f"AND engine IN ({e_placeholders}) "
        "GROUP BY receptor_frame_id, substance_id, engine, param_hash"
    )
    rows = conn.exec_driver_sql(
        sql, tuple(int(fid) for fid in frame_ids) + tuple(str(e) for e in engines)
    ).fetchall()
    result: dict[tuple[int, int, str, str], tuple[str, int]] = {}
    for fid, sid, eng, phash, path_sdf, cnt in rows:
        result[(int(fid), int(sid), str(eng), str(phash))] = (str(path_sdf), int(cnt))
    return result


def bulk_fetch_pose_ids_for_keys(
    session: Session,
    cache_keys: Sequence[tuple[int, int, str, str]],
) -> list[int]:
    """
    Fetches all `DockedPose.id` integers matching the given
    `(receptor_frame_id, substance_id, engine, param_hash)` cache keys in chunked SQL queries.
    """
    if not cache_keys:
        return []
    conn = session.connection()
    by_frame_eng: dict[tuple[int, str], set[tuple[int, str]]] = {}
    for fid, sid, eng, phash in cache_keys:
        fe_key = (fid, eng)
        if fe_key not in by_frame_eng:
            by_frame_eng[fe_key] = set()
        by_frame_eng[fe_key].add((sid, phash))

    pose_ids: list[int] = []
    for (fid, eng), sub_hash_pairs in by_frame_eng.items():
        sub_ids = sorted({sid for sid, _ in sub_hash_pairs})
        for start in range(0, len(sub_ids), SQLITE_IN_BATCH_SIZE):
            batch = sub_ids[start : start + SQLITE_IN_BATCH_SIZE]
            placeholders = ", ".join("?" for _ in batch)
            rows = conn.exec_driver_sql(
                "SELECT id, substance_id, param_hash FROM docked_poses "
                f"WHERE receptor_frame_id = ? AND engine = ? AND substance_id IN ({placeholders})",
                (fid, eng, *batch),
            ).fetchall()
            for dp_id, sid, phash in rows:
                if (int(sid), str(phash)) in sub_hash_pairs:
                    pose_ids.append(int(dp_id))
    return pose_ids


def bulk_replace_docked_poses(
    session: Session,
    replace_keys: Sequence[tuple[int, int, str, str]],
    insert_rows: Sequence[DockedPoseInsertRow],
) -> list[int]:
    """
    Deletes any stale `docked_poses` rows for `replace_keys`, bulk-inserts all new
    `DockedPoseInsertRow` modes via `executemany`, and returns the new `DockedPose.id` list.
    """
    conn = session.connection()
    if replace_keys:
        conn.exec_driver_sql(
            "DELETE FROM docked_poses "
            "WHERE receptor_frame_id = ? AND substance_id = ? AND engine = ? AND param_hash = ?",
            list(replace_keys),
        )

    if not insert_rows:
        return []

    now_str = _utc_now_str()
    insert_params: list[
        tuple[
            int,
            int,
            int | None,
            str,
            str,
            int,
            float | None,
            float | None,
            float | None,
            float | None,
            float | None,
            float | None,
            str,
            str,
        ]
    ] = []
    inserted_keys_set: set[tuple[int, int, str, str]] = set()
    for row in insert_rows:
        _assert_permanent_db_path(row.path_sdf, "DockedPose.path_sdf")
        inserted_keys_set.add(
            (row.receptor_frame_id, row.substance_id, row.engine, row.param_hash)
        )
        insert_params.append(
            (
                row.receptor_frame_id,
                row.substance_id,
                row.substance_state_id,
                row.engine,
                row.param_hash,
                row.mode_index,
                row.glide_score,
                row.vina_affinity,
                row.cnn_score,
                row.cnn_affinity,
                row.insitu_rmsd,
                row.cross_engine_rmsd,
                row.path_sdf,
                now_str,
            )
        )

    conn.exec_driver_sql(
        "INSERT INTO docked_poses ("
        "receptor_frame_id, substance_id, substance_state_id, engine, param_hash, mode_index, "
        "glide_score, vina_affinity, cnn_score, cnn_affinity, insitu_rmsd, cross_engine_rmsd, "
        "path_sdf, created_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        insert_params,
    )
    return bulk_fetch_pose_ids_for_keys(session, sorted(inserted_keys_set))


def bulk_replace_docking_run_links(
    session: Session,
    run_name: str,
    mode: str,
    pose_ids: Sequence[int],
) -> int:
    """
    Replaces `DockingRun(name=run_name)` (without deleting cached `DockedPose` rows)
    and bulk-inserts all `docking_run_poses` M2M links in a single ACID commit.
    Returns the new `docking_runs.id`.
    """
    now_str = _utc_now_str()
    conn = session.connection()
    conn.exec_driver_sql("DELETE FROM docking_runs WHERE name = ?", (run_name,))
    conn.exec_driver_sql(
        "INSERT INTO docking_runs (name, mode, created_at) VALUES (?, ?, ?)",
        (run_name, mode, now_str),
    )
    run_row = conn.exec_driver_sql(
        "SELECT id FROM docking_runs WHERE name = ?", (run_name,)
    ).fetchone()
    if run_row is None:
        raise RuntimeError(f"FATAL: Failed to resolve DockingRun '{run_name}' in DB!")
    run_id = int(run_row[0])

    unique_ids = sorted(set(pose_ids))
    if unique_ids:
        conn.exec_driver_sql(
            "INSERT OR IGNORE INTO docking_run_poses (docking_run_id, docked_pose_id, created_at) "
            "VALUES (?, ?, ?)",
            [(run_id, dp_id, now_str) for dp_id in unique_ids],
        )
    session.commit()
    return run_id


def query_docking_run_tree_stats(
    session: Session,
) -> tuple[
    list[tuple[int, str, str]],
    dict[int, tuple[int, int, int]],
    dict[int, list[RunFrameEngineStats]],
]:
    """
    Computes complete `sbdd tree` docking run statistics in TWO pure SQL `GROUP BY`
    queries with zero ORM pose hydration (sub-second on 5M+ rows).
    Returns `(runs, run_totals, frame_breakdown)` where:
      - `runs`: `[(run_id, run_name, mode), ...]`
      - `run_totals[run_id]`: `(frame_count, substance_count, total_modes)`
      - `frame_breakdown[run_id]`: `[RunFrameEngineStats, ...]`
    """
    conn = session.connection()
    run_rows = conn.exec_driver_sql(
        "SELECT id, name, mode FROM docking_runs ORDER BY created_at"
    ).fetchall()
    runs: list[tuple[int, str, str]] = [
        (int(r[0]), str(r[1]), str(r[2])) for r in run_rows
    ]
    if not runs:
        return [], {}, {}

    totals_rows = conn.exec_driver_sql(
        "SELECT drp.docking_run_id, "
        "COUNT(DISTINCT dp.receptor_frame_id), "
        "COUNT(DISTINCT dp.substance_id), "
        "COUNT(dp.id) "
        "FROM docking_run_poses drp "
        "JOIN docked_poses dp ON dp.id = drp.docked_pose_id "
        "GROUP BY drp.docking_run_id"
    ).fetchall()
    run_totals: dict[int, tuple[int, int, int]] = {
        int(r[0]): (int(r[1]), int(r[2]), int(r[3])) for r in totals_rows
    }

    frame_rows = conn.exec_driver_sql(
        "SELECT drp.docking_run_id, rf.name, "
        "COUNT(DISTINCT dp.substance_id), "
        "SUM(CASE WHEN dp.engine = 'unidock' THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN dp.engine = 'glide' THEN 1 ELSE 0 END) "
        "FROM docking_run_poses drp "
        "JOIN docked_poses dp ON dp.id = drp.docked_pose_id "
        "JOIN receptor_frames rf ON rf.id = dp.receptor_frame_id "
        "GROUP BY drp.docking_run_id, rf.name "
        "ORDER BY drp.docking_run_id, rf.name"
    ).fetchall()
    frame_breakdown: dict[int, list[RunFrameEngineStats]] = {}
    for run_id_raw, f_name, sub_cnt, u_cnt, g_cnt in frame_rows:
        rid = int(run_id_raw)
        if rid not in frame_breakdown:
            frame_breakdown[rid] = []
        frame_breakdown[rid].append(
            RunFrameEngineStats(
                frame_name=str(f_name),
                substance_count=int(sub_cnt),
                unidock_modes=int(u_cnt),
                glide_modes=int(g_cnt),
            )
        )
    return runs, run_totals, frame_breakdown


def query_library_docking_summary(
    session: Session, library_ids: Sequence[int]
) -> dict[int, list[LibraryDockingSummary]]:
    """
    Aggregates `(run_name, distinct_substances, total_modes)` across all requested
    libraries in ONE SQL `GROUP BY` query instead of per-library N+1 queries.
    """
    if not library_ids:
        return {}
    conn = session.connection()
    placeholders = ", ".join("?" for _ in library_ids)
    rows = conn.exec_driver_sql(
        "SELECT ls.library_id, dr.name, COUNT(DISTINCT dp.substance_id), COUNT(dp.id) "
        "FROM library_substances ls "
        "JOIN docked_poses dp ON dp.substance_id = ls.substance_id "
        "JOIN docking_run_poses drp ON drp.docked_pose_id = dp.id "
        "JOIN docking_runs dr ON dr.id = drp.docking_run_id "
        f"WHERE ls.library_id IN ({placeholders}) "
        "GROUP BY ls.library_id, dr.name "
        "ORDER BY ls.library_id, dr.name",
        tuple(int(lid) for lid in library_ids),
    ).fetchall()
    summary: dict[int, list[LibraryDockingSummary]] = {}
    for lid_raw, run_name, sub_cnt, mode_cnt in rows:
        lid = int(lid_raw)
        if lid not in summary:
            summary[lid] = []
        summary[lid].append(
            LibraryDockingSummary(
                run_name=str(run_name),
                substance_count=int(sub_cnt),
                mode_count=int(mode_cnt),
            )
        )
    return summary


def query_run_best_mode_ranking_rows(
    session: Session, run_id: int
) -> tuple[list[SummaryRowDict], list[SummaryRowDict], int]:
    """
    Computes best-energy mode and mode count per `(ReceptorFrame, Substance, engine)`
    for `DockingRun(id=run_id)` directly inside SQLite via window functions (`ROW_NUMBER`),
    eliminating multi-million ORM object hydration during `ranking.csv` export.
    Returns `(raw_records, summary_rows, total_modes_saved)`.
    """
    conn = session.connection()
    total_row = conn.exec_driver_sql(
        "SELECT COUNT(*) FROM docking_run_poses WHERE docking_run_id = ?",
        (run_id,),
    ).fetchone()
    total_modes = int(total_row[0]) if total_row is not None else 0

    best_rows = conn.exec_driver_sql(
        "WITH run_poses AS ("
        "  SELECT dp.receptor_frame_id, dp.substance_id, dp.engine, dp.mode_index, "
        "         dp.glide_score, dp.vina_affinity, dp.cnn_score, dp.cnn_affinity, "
        "         dp.mmgbsa_dg_bind, dp.cross_engine_rmsd "
        "  FROM docking_run_poses drp "
        "  JOIN docked_poses dp ON dp.id = drp.docked_pose_id "
        "  WHERE drp.docking_run_id = ?"
        "), ranked AS ("
        "  SELECT receptor_frame_id, substance_id, engine, glide_score, vina_affinity, "
        "         cnn_score, cnn_affinity, mmgbsa_dg_bind, cross_engine_rmsd, "
        "         COUNT(*) OVER (PARTITION BY receptor_frame_id, substance_id, engine) AS mode_cnt, "
        "         ROW_NUMBER() OVER ("
        "           PARTITION BY receptor_frame_id, substance_id, engine "
        "           ORDER BY "
        "             CASE WHEN engine = 'glide' THEN COALESCE(glide_score, 1e9) "
        "                  ELSE COALESCE(vina_affinity, 1e9) END ASC, "
        "             mode_index ASC"
        "         ) AS rn "
        "  FROM run_poses"
        ") "
        "SELECT rf.name, s.name, r.engine, r.mode_cnt, r.glide_score, r.vina_affinity, "
        "       r.cnn_score, r.cnn_affinity, r.mmgbsa_dg_bind, r.cross_engine_rmsd "
        "FROM ranked r "
        "JOIN receptor_frames rf ON rf.id = r.receptor_frame_id "
        "JOIN substances s ON s.id = r.substance_id "
        "WHERE r.rn = 1 "
        "ORDER BY rf.name, s.name",
        (run_id,),
    ).fetchall()

    by_pair: dict[
        tuple[str, str],
        dict[
            str,
            tuple[
                int,
                float | None,
                float | None,
                float | None,
                float | None,
                float | None,
                float | None,
            ],
        ],
    ] = {}
    for (
        f_name,
        s_name,
        eng,
        m_cnt,
        g_sc,
        v_aff,
        c_sc,
        c_aff,
        mmg,
        x_rmsd,
    ) in best_rows:
        pair_key = (str(f_name), str(s_name))
        if pair_key not in by_pair:
            by_pair[pair_key] = {}
        by_pair[pair_key][str(eng)] = (
            int(m_cnt),
            float(g_sc) if g_sc is not None else None,
            float(v_aff) if v_aff is not None else None,
            float(c_sc) if c_sc is not None else None,
            float(c_aff) if c_aff is not None else None,
            float(mmg) if mmg is not None else None,
            float(x_rmsd) if x_rmsd is not None else None,
        )

    raw_records: list[SummaryRowDict] = []
    summary_rows: list[SummaryRowDict] = []
    for (f_name, s_name), eng_map in sorted(by_pair.items()):
        g_val = eng_map["glide"] if "glide" in eng_map else None
        u_val = eng_map["unidock"] if "unidock" in eng_map else None
        pair_rmsd = (
            g_val[6]
            if (g_val is not None and g_val[6] is not None)
            else (u_val[6] if u_val is not None else None)
        )
        raw_records.append(
            {
                "Title": s_name,
                "Receptor": f_name,
                "Frame": f_name,
                "Glide_Modes": g_val[0] if g_val is not None else 0,
                "UniDock_Modes": u_val[0] if u_val is not None else 0,
                "GlideScore": g_val[1] if g_val is not None else None,
                "Glide_CNNscore": g_val[3] if g_val is not None else None,
                "Glide_CNNaffinity": g_val[4] if g_val is not None else None,
                "Glide_MMGBSA": g_val[5] if g_val is not None else None,
                "UniDock_Vina": u_val[2] if u_val is not None else None,
                "UniDock_CNNscore": u_val[3] if u_val is not None else None,
                "UniDock_CNNaffinity": u_val[4] if u_val is not None else None,
                "UniDock_MMGBSA": u_val[5] if u_val is not None else None,
                "Pose_RMSD": pair_rmsd,
            }
        )
        summary_rows.append(
            {
                "frame": f_name,
                "title": s_name,
                "n_glide": g_val[0] if g_val is not None else 0,
                "n_unidock": u_val[0] if u_val is not None else 0,
                "g_score": g_val[1] if g_val is not None else None,
                "g_cnn_aff": g_val[4] if g_val is not None else None,
                "g_cnn_sc": g_val[3] if g_val is not None else None,
                "g_mmgbsa": g_val[5] if g_val is not None else None,
                "u_vina": u_val[2] if u_val is not None else None,
                "u_cnn_aff": u_val[4] if u_val is not None else None,
                "u_cnn_sc": u_val[3] if u_val is not None else None,
                "u_mmgbsa": u_val[5] if u_val is not None else None,
                "pair_rmsd": pair_rmsd,
            }
        )
    return raw_records, summary_rows, total_modes


def bulk_remove_library_substances(
    session: Session,
) -> tuple[int, int, int, int, list[str]]:
    """
    Removes all `Library` records, all matrix `DockingRun` records, all non-structural
    `Substance` records (not referenced by any `Pose`), and orphaned raw `SubstanceState`
    rows via bulk SQL `DELETE` (preserving crystal/medoid frames, native ligands, ORCA
    caches, and MD systems).
    Returns `(n_libs, n_subs, n_matrix_runs, n_pruned_states, deleted_inchikeys)`.
    """
    conn = session.connection()
    n_matrix_runs = int(
        conn.exec_driver_sql(
            "SELECT COUNT(*) FROM docking_runs WHERE mode = 'matrix'"
        ).scalar_one()
    )
    n_libs = int(
        conn.exec_driver_sql("SELECT COUNT(*) FROM libraries").scalar_one()
    )
    sub_rows = conn.exec_driver_sql(
        "SELECT id, inchikey FROM substances "
        "WHERE id NOT IN ("
        "  SELECT DISTINCT ss.substance_id "
        "  FROM substance_states ss "
        "  JOIN poses p ON p.substance_state_id = ss.id"
        ")"
    ).fetchall()
    deleted_inchikeys = [str(r[1]) for r in sub_rows]

    conn.exec_driver_sql("DELETE FROM docking_runs WHERE mode = 'matrix'")
    conn.exec_driver_sql("DELETE FROM libraries")
    if sub_rows:
        conn.exec_driver_sql(
            "DELETE FROM substances "
            "WHERE id NOT IN ("
            "  SELECT DISTINCT ss.substance_id "
            "  FROM substance_states ss "
            "  JOIN poses p ON p.substance_state_id = ss.id"
            ")"
        )
    conn.exec_driver_sql(
        "UPDATE docked_poses SET substance_state_id = NULL "
        "WHERE substance_state_id IN ("
        "  SELECT id FROM substance_states WHERE state = 'raw'"
        ")"
    )
    pruned_res = conn.exec_driver_sql(
        "DELETE FROM substance_states "
        "WHERE state = 'raw' "
        "AND id NOT IN (SELECT substance_state_id FROM poses WHERE substance_state_id IS NOT NULL) "
        "AND id NOT IN (SELECT substance_state_id FROM docked_poses WHERE substance_state_id IS NOT NULL)"
    )
    n_pruned = int(pruned_res.rowcount) if pruned_res.rowcount is not None else 0
    session.commit()
    return n_libs, len(deleted_inchikeys), n_matrix_runs, n_pruned, deleted_inchikeys
