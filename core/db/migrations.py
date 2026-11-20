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
  invalidating cached quantum chemistry (ORCA RESP) topologies.
=========================================================================================
"""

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
    EpikRun,
    EpikRunState,
    MmpbsaRun,
    TrajectoryCluster,
)

SCHEMA_VERSION: Final[int] = 5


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

        cursor_sub = conn.exec_driver_sql("PRAGMA table_info(substances)")
        existing_sub_cols = {row[1] for row in cursor_sub.fetchall()}
        if existing_sub_cols and "batch_id" not in existing_sub_cols:
            conn.exec_driver_sql(
                "ALTER TABLE substances ADD COLUMN batch_id VARCHAR"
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

    target_tables: list[Table] = [
        t
        for t in (
            EpikRun.__table__,
            EpikRunState.__table__,
            ClusteringRun.__table__,
            TrajectoryCluster.__table__,
            MmpbsaRun.__table__,
            DockingRun.__table__,
            DockedPose.__table__,
        )
        if isinstance(t, Table)
    ]
    Base.metadata.create_all(engine, tables=target_tables)

    needs_dp_rebuild = False
    old_dp_col_names: set[str] = set()
    with engine.connect() as read_conn:
        dp_info = read_conn.exec_driver_sql("PRAGMA table_info(docked_poses)").fetchall()
        dp_notnull = {row[1]: row[3] for row in dp_info}
        old_dp_col_names = set(dp_notnull.keys())
        if "substance_state_id" in dp_notnull and dp_notnull["substance_state_id"] == 1:
            needs_dp_rebuild = True

    if needs_dp_rebuild:
        target_cols = [c.name for c in DockedPose.__table__.columns]
        common_cols = [c for c in target_cols if c in old_dp_col_names]
        cols_csv = ", ".join(common_cols)
        with engine.connect().execution_options(
            isolation_level="AUTOCOMMIT"
        ) as raw_conn:
            raw_conn.exec_driver_sql("PRAGMA foreign_keys=OFF")
            in_tx = False
            try:
                raw_conn.exec_driver_sql("BEGIN IMMEDIATE")
                in_tx = True
                raw_conn.exec_driver_sql(
                    "ALTER TABLE docked_poses RENAME TO _docked_poses_legacy"
                )
                DockedPose.__table__.create(bind=raw_conn)
                if common_cols:
                    raw_conn.exec_driver_sql(
                        f"INSERT INTO docked_poses ({cols_csv}) "
                        f"SELECT {cols_csv} FROM _docked_poses_legacy"
                    )
                raw_conn.exec_driver_sql("DROP TABLE _docked_poses_legacy")
                raw_conn.exec_driver_sql("COMMIT")
                in_tx = False
            except SQLAlchemyError:
                if in_tx:
                    raw_conn.exec_driver_sql("ROLLBACK")
                raise
            finally:
                raw_conn.exec_driver_sql("PRAGMA foreign_keys=ON")
            fk_issues = raw_conn.exec_driver_sql("PRAGMA foreign_key_check").fetchall()
            if fk_issues:
                raise RuntimeError(
                    f"FATAL: Foreign key integrity violation after docked_poses migration: {fk_issues}"
                )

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
        if dp_cols and "consensus_score" not in dp_cols:
            conn.exec_driver_sql(
                "ALTER TABLE docked_poses ADD COLUMN consensus_score FLOAT"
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
        conn.exec_driver_sql(f"PRAGMA user_version = {SCHEMA_VERSION}")
