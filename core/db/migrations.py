"""
=========================================================================================
MODULE: core.db.migrations
=========================================================================================
ARCHITECTURAL ROLE:
  Executes idempotent SQLite schema migrations (`migrate_schema`) and deterministic
  metadata backfills (`_backfill_substance_state_metadata`) within atomic transactions.

WHY THIS MODULE IS SEPARATED FROM `models.py`:
  Keeping DDL evolution and historical data backfills in a dedicated module prevents
  declarative ORM definitions from being cluttered with raw SQL `PRAGMA` and `ALTER TABLE`
  statements while ensuring existing project databases upgrade seamlessly without
  invalidating cached quantum chemistry (ORCA RESP) topologies or docking poses.
=========================================================================================
"""

from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Final
from sqlalchemy import Table
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import SQLAlchemyError
from core.db.models import (
    Base,
    ClusteringRun,
    DockedPose,
    DockingRun,
    DockingRunPose,
    EpikRun,
    EpikRunState,
    Library,
    MmpbsaRun,
    TrajectoryCluster,
    library_substances,
)

SCHEMA_VERSION: Final[int] = 9


def _backfill_substance_state_metadata(conn: Connection) -> None:
    """
    Deterministically populates `forcefield` and `charge_method` for pre-existing
    `ready` `SubstanceState` records whose columns are NULL after schema migration.
    """
    rows_to_backfill = conn.exec_driver_sql(
        "SELECT id, path_frcmod FROM substance_states "
        "WHERE state = 'ready' AND path_frcmod IS NOT NULL "
        "AND (forcefield IS NULL OR charge_method IS NULL)"
    ).fetchall()

    for st_id, frcmod_path_str in rows_to_backfill:
        frc_p = Path(str(frcmod_path_str))
        if not frc_p.exists():
            continue
        lines = frc_p.read_text(encoding="utf-8", errors="ignore").splitlines()
        header_line = lines[0].strip() if lines else ""
        if "OpenFF" in header_line:
            inferred_ff = (
                "openff-2.3.0"
                if "2.3.0" in header_line
                else (
                    "openff-2.2.1" if "2.2.1" in header_line else "openff-2.1.0"
                )
            )
            if "Method: RESP" in header_line:
                inferred_m = "resp"
            elif "Method: ASHGC" in header_line:
                inferred_m = "ashgc"
            else:
                inferred_m = "bcc"
        else:
            inferred_ff = "gaff2"
            has_resp_artifact = any(
                (frc_p.parent / fname).exists()
                for fname in os.listdir(frc_p.parent)
                if fname.endswith(("_opt.sdf", "_charges.crg"))
            )
            inferred_m = "resp" if has_resp_artifact else "bcc"

        conn.exec_driver_sql(
            "UPDATE substance_states SET forcefield = ?, charge_method = ? WHERE id = ?",
            (inferred_ff, inferred_m, int(st_id)),
        )


def _migrate_batch_id_to_libraries(conn: Connection) -> None:
    """
    Migrates legacy scalar `substances.batch_id` values (excluding the legacy
    'crystal_extract' sentinel) into 3NF `libraries` and `library_substances`,
    then drops `substances.batch_id`.
    """
    cursor_sub = conn.exec_driver_sql("PRAGMA table_info(substances)")
    existing_sub_cols = {row[1] for row in cursor_sub.fetchall()}
    if "batch_id" not in existing_sub_cols:
        return

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")
    legacy_rows = conn.exec_driver_sql(
        "SELECT id, batch_id FROM substances "
        "WHERE batch_id IS NOT NULL AND TRIM(batch_id) != '' "
        "AND TRIM(batch_id) != 'crystal_extract'"
    ).fetchall()

    lib_id_cache: dict[str, int] = {}
    for sub_id, raw_batch in legacy_rows:
        lib_name = str(raw_batch).strip()
        if lib_name not in lib_id_cache:
            ex_row = conn.exec_driver_sql(
                "SELECT id FROM libraries WHERE name = ?", (lib_name,)
            ).fetchone()
            if ex_row is not None:
                lib_id_cache[lib_name] = int(ex_row[0])
            else:
                conn.exec_driver_sql(
                    "INSERT INTO libraries (name, created_at) VALUES (?, ?)",
                    (lib_name, now_iso),
                )
                new_row = conn.exec_driver_sql(
                    "SELECT id FROM libraries WHERE name = ?", (lib_name,)
                ).fetchone()
                if new_row is None:
                    raise RuntimeError(
                        f"FATAL: Failed to create Library '{lib_name}' during migration!"
                    )
                lib_id_cache[lib_name] = int(new_row[0])
        conn.exec_driver_sql(
            "INSERT OR IGNORE INTO library_substances (library_id, substance_id) VALUES (?, ?)",
            (lib_id_cache[lib_name], int(sub_id)),
        )

    conn.exec_driver_sql("ALTER TABLE substances DROP COLUMN batch_id")


def _rebuild_docked_poses_table(
    engine: Engine, old_dp_col_names: set[str]
) -> None:
    """
    Rebuilds `docked_poses` into the 3NF `param_hash`-keyed cache schema and migrates
    any legacy `docking_run_id` links into `docking_run_poses`.
    """
    has_legacy_run_id = "docking_run_id" in old_dp_col_names
    has_param_hash = "param_hash" in old_dp_col_names
    target_cols = [c.name for c in DockedPose.__table__.columns]
    common_cols = [c for c in target_cols if c in old_dp_col_names]

    with engine.connect().execution_options(
        isolation_level="AUTOCOMMIT"
    ) as raw_conn:
        raw_conn.exec_driver_sql("PRAGMA foreign_keys=OFF")
        raw_conn.exec_driver_sql("PRAGMA legacy_alter_table=ON")
        in_tx = False
        try:
            raw_conn.exec_driver_sql("BEGIN IMMEDIATE")
            in_tx = True
            raw_conn.exec_driver_sql(
                "ALTER TABLE docked_poses RENAME TO _docked_poses_legacy"
            )
            Base.metadata.tables["docked_poses"].create(bind=raw_conn)

            if common_cols:
                insert_cols = list(common_cols)
                select_exprs = list(common_cols)
                if not has_param_hash:
                    insert_cols.append("param_hash")
                    if has_legacy_run_id:
                        select_exprs.append(
                            "'legacy_run_' || CAST(docking_run_id AS TEXT)"
                        )
                    else:
                        select_exprs.append("'legacy_unhashed'")
                raw_conn.exec_driver_sql(
                    f"INSERT INTO docked_poses ({', '.join(insert_cols)}) "
                    f"SELECT {', '.join(select_exprs)} FROM _docked_poses_legacy"
                )

            if has_legacy_run_id:
                now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")
                raw_conn.exec_driver_sql(
                    "INSERT OR IGNORE INTO docking_run_poses "
                    "(docking_run_id, docked_pose_id, created_at) "
                    "SELECT docking_run_id, id, COALESCE(created_at, ?) "
                    "FROM _docked_poses_legacy WHERE docking_run_id IS NOT NULL",
                    (now_iso,),
                )

            raw_conn.exec_driver_sql("DROP TABLE _docked_poses_legacy")
            raw_conn.exec_driver_sql("COMMIT")
            in_tx = False
        except SQLAlchemyError:
            if in_tx:
                raw_conn.exec_driver_sql("ROLLBACK")
            raise
        finally:
            raw_conn.exec_driver_sql("PRAGMA legacy_alter_table=OFF")
            raw_conn.exec_driver_sql("PRAGMA foreign_keys=ON")

        fk_issues = raw_conn.exec_driver_sql("PRAGMA foreign_key_check").fetchall()
        if fk_issues:
            raise RuntimeError(
                f"FATAL: Foreign key integrity violation after docked_poses migration: {fk_issues}"
            )


def migrate_schema(engine: Engine) -> None:
    """
    Deterministically updates existing SQLite tables to match the latest 3NF ORM model.
    Runs idempotently on database initialization within an atomic transaction.
    """
    with engine.begin() as conn:
        cursor = conn.exec_driver_sql("PRAGMA table_info(receptor_frames)")
        existing_cols = {row[1] for row in cursor.fetchall()}
        if existing_cols:
            new_columns = (
                (
                    "source_trajectory_id",
                    "INTEGER REFERENCES trajectories(id) ON DELETE SET NULL",
                ),
                ("feature_group", "VARCHAR(64)"),
                ("align_group", "VARCHAR(64)"),
                ("dim_reduction_method", "VARCHAR(16)"),
                ("cluster_rank", "INTEGER"),
                ("population", "FLOAT"),
                ("compactness_spread", "FLOAT"),
            )
            for col_name, col_def in new_columns:
                if col_name not in existing_cols:
                    conn.exec_driver_sql(
                        f"ALTER TABLE receptor_frames ADD COLUMN {col_name} {col_def}"
                    )

        cursor_sys = conn.exec_driver_sql("PRAGMA table_info(systems)")
        existing_sys_cols = {row[1] for row in cursor_sys.fetchall()}
        if existing_sys_cols:
            if "path_dry_prmtop" not in existing_sys_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE systems ADD COLUMN path_dry_prmtop VARCHAR"
                )
            for sys_float_col in (
                "epik_state_penalty",
                "prime_mmgbsa_dg",
                "prime_lig_strain",
                "prime_total_dg",
            ):
                if sys_float_col not in existing_sys_cols:
                    conn.exec_driver_sql(
                        f"ALTER TABLE systems ADD COLUMN {sys_float_col} FLOAT"
                    )

        cursor_st = conn.exec_driver_sql("PRAGMA table_info(substance_states)")
        existing_st_cols = {row[1] for row in cursor_st.fetchall()}
        if existing_st_cols:
            for col_name in ("path_sdf", "path_mol2", "path_frcmod"):
                if col_name not in existing_st_cols:
                    conn.exec_driver_sql(
                        f"ALTER TABLE substance_states ADD COLUMN {col_name} VARCHAR"
                    )
            if "forcefield" not in existing_st_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE substance_states ADD COLUMN forcefield VARCHAR(32)"
                )
            if "charge_method" not in existing_st_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE substance_states ADD COLUMN charge_method VARCHAR(32)"
                )
            for legacy_st_col in (
                "epik_state_penalty",
                "epik_population_pct",
                "epik_target_ph",
                "epik_ph_tolerance",
            ):
                if legacy_st_col in existing_st_cols:
                    conn.exec_driver_sql(
                        f"ALTER TABLE substance_states DROP COLUMN {legacy_st_col}"
                    )
            _backfill_substance_state_metadata(conn)

        cursor_mp = conn.exec_driver_sql("PRAGMA table_info(mmpbsa_runs)")
        existing_mp_cols = {row[1] for row in cursor_mp.fetchall()}
        if existing_mp_cols:
            for eq_col in ("delta_g_equilibrium_mean", "delta_g_equilibrium_sem"):
                if eq_col not in existing_mp_cols:
                    conn.exec_driver_sql(
                        f"ALTER TABLE mmpbsa_runs ADD COLUMN {eq_col} FLOAT"
                    )
            if "delta_g_boltzmann_total" in existing_mp_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE mmpbsa_runs DROP COLUMN delta_g_boltzmann_total"
                )

    target_tables: list[Table] = [
        t
        for t in (
            Library.__table__,
            library_substances,
            EpikRun.__table__,
            EpikRunState.__table__,
            ClusteringRun.__table__,
            TrajectoryCluster.__table__,
            MmpbsaRun.__table__,
            DockingRun.__table__,
            DockedPose.__table__,
            DockingRunPose.__table__,
        )
        if isinstance(t, Table)
    ]
    Base.metadata.create_all(engine, tables=target_tables)

    with engine.begin() as lib_conn:
        _migrate_batch_id_to_libraries(lib_conn)

    needs_dp_rebuild = False
    old_dp_col_names: set[str] = set()
    with engine.connect() as read_conn:
        dp_info = read_conn.exec_driver_sql("PRAGMA table_info(docked_poses)").fetchall()
        dp_notnull = {row[1]: row[3] for row in dp_info}
        old_dp_col_names = set(dp_notnull.keys())
        if (
            ("substance_state_id" in dp_notnull and dp_notnull["substance_state_id"] == 1)
            or "docking_run_id" in old_dp_col_names
            or (bool(old_dp_col_names) and "param_hash" not in old_dp_col_names)
        ):
            needs_dp_rebuild = True

    if needs_dp_rebuild:
        _rebuild_docked_poses_table(engine, old_dp_col_names)

    with engine.begin() as conn:
        cursor_c = conn.exec_driver_sql("PRAGMA table_info(clustering_runs)")
        existing_c_cols = {row[1] for row in cursor_c.fetchall()}
        if existing_c_cols:
            if "start_ns" not in existing_c_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE clustering_runs ADD COLUMN start_ns FLOAT DEFAULT 1.0"
                )
            if "sample_interval_ps" not in existing_c_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE clustering_runs ADD COLUMN sample_interval_ps FLOAT DEFAULT 500.0"
                )

        cursor_dp = conn.exec_driver_sql("PRAGMA table_info(docked_poses)")
        dp_cols = {row[1]: row[3] for row in cursor_dp.fetchall()}
        if "mol_block" in dp_cols:
            conn.exec_driver_sql("ALTER TABLE docked_poses DROP COLUMN mol_block")
        if dp_cols and "cnn_affinity" not in dp_cols:
            conn.exec_driver_sql(
                "ALTER TABLE docked_poses ADD COLUMN cnn_affinity FLOAT"
            )
        if "consensus_score" in dp_cols:
            conn.exec_driver_sql(
                "ALTER TABLE docked_poses DROP COLUMN consensus_score"
            )
        if dp_cols:
            conn.exec_driver_sql(
                "UPDATE docked_poses SET substance_state_id = NULL WHERE substance_state_id IN ("
                "SELECT id FROM substance_states WHERE state = 'raw' AND id NOT IN ("
                "SELECT substance_state_id FROM poses WHERE substance_state_id IS NOT NULL))"
            )
            conn.exec_driver_sql(
                "DELETE FROM substance_states WHERE state = 'raw' AND id NOT IN ("
                "SELECT substance_state_id FROM poses WHERE substance_state_id IS NOT NULL)"
            )
        cursor_st_post = conn.exec_driver_sql("PRAGMA table_info(substance_states)")
        if cursor_st_post.fetchall():
            idx_rows = conn.exec_driver_sql(
                "PRAGMA index_list(substance_states)"
            ).fetchall()
            has_unique_idx = False
            for idx_row in idx_rows:
                if int(idx_row[2]) == 1:
                    idx_cols = [
                        str(c[2])
                        for c in conn.exec_driver_sql(
                            f"PRAGMA index_info('{idx_row[1]}')"
                        ).fetchall()
                    ]
                    if idx_cols == ["substance_id", "state_hash"]:
                        has_unique_idx = True
                        break
            if not has_unique_idx:
                conn.exec_driver_sql(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_substance_state_hash "
                    "ON substance_states(substance_id, state_hash)"
                )
        sub_cols_v8 = {
            row[1]
            for row in conn.exec_driver_sql(
                "PRAGMA table_info(substances)"
            ).fetchall()
        }
        if sub_cols_v8 and "sdf_sha256" not in sub_cols_v8:
            conn.exec_driver_sql(
                "ALTER TABLE substances ADD COLUMN sdf_sha256 VARCHAR(64)"
            )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_lib_subs_sub "
            "ON library_substances (substance_id, library_id)"
        )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_dp_cache_cover "
            "ON docked_poses (receptor_frame_id, engine, param_hash, substance_id, mode_index)"
        )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_drp_pose "
            "ON docking_run_poses (docked_pose_id, docking_run_id)"
        )
        conn.exec_driver_sql(f"PRAGMA user_version = {SCHEMA_VERSION}")
