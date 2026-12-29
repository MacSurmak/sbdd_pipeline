"""Database administration, health inspection, optimization, and cross-dialect migration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from sqlalchemy import func, inspect, select, text
from sqlalchemy.engine import Connection, Engine, make_url
from sqlalchemy.sql.schema import Table

from sbdd.db.migrations import SCHEMA_MIGRATIONS_TABLE, detect_schema_drift
from sbdd.db.models import Base
from sbdd.db.session import init_db_url, redact_db_url

DEFAULT_MIGRATE_BATCH_SIZE: Final[int] = 1000

# Canonical DAG copy order across all 25 3NF tables.
# Back-edges (`receptor_frames.parent_frame_id`, `receptor_frames.source_cluster_id`)
# are nulled on initial insert and patched after `trajectory_clusters` is populated,
# keeping active FK constraints enforced on both SQLite and PostgreSQL without superuser hacks.
_MIGRATION_TABLE_ORDER: Final[tuple[str, ...]] = (
    "artifacts",
    "config_snapshots",
    "config_overrides",
    "targets",
    "libraries",
    "substances",
    "library_substances",
    "substance_states",
    "substance_physchem",
    "substance_admet",
    "epik_runs",
    "epik_run_states",
    "receptor_frames",
    "structural_poses",
    "docking_runs",
    "docking_poses",
    "docking_run_poses",
    "md_systems",
    "md_system_cofactors",
    "system_restraints",
    "trajectory_chunks",
    "trajectory_replicates",
    "clustering_runs",
    "trajectory_clusters",
    "mmpbsa_replicates",
)


@dataclass(frozen=True, slots=True)
class TableCountRow:
    """Row count snapshot for a single 3NF table."""

    table_name: str
    row_count: int


@dataclass(frozen=True, slots=True)
class DatabaseStatusReport:
    """Health, dialect, schema drift, and row-count diagnostics for a project database."""

    dialect: str
    redacted_url: str
    size_bytes: int | None
    journal_mode: str | None
    foreign_keys_enabled: bool | None
    applied_migrations: int
    schema_drift: tuple[str, ...]
    table_counts: tuple[TableCountRow, ...]
    total_rows: int


@dataclass(frozen=True, slots=True)
class DatabaseOptimizeResult:
    """Outcome of running dialect-native maintenance (`optimize`, `ANALYZE`, optional `VACUUM`)."""

    dialect: str
    redacted_url: str
    operations: tuple[str, ...]
    size_before_bytes: int | None
    size_after_bytes: int | None


@dataclass(frozen=True, slots=True)
class DatabaseMigrationReport:
    """Verified outcome of transferring all 3NF tables to a target database URL."""

    source_url: str
    target_url: str
    tables_migrated: int
    rows_copied: int
    sequences_reset: int
    table_counts: tuple[TableCountRow, ...]


def _ordered_migration_tables() -> list[Table]:
    metadata_names = set(Base.metadata.tables.keys())
    order_names = set(_MIGRATION_TABLE_ORDER)
    if metadata_names != order_names:
        missing = sorted(metadata_names - order_names)
        extra = sorted(order_names - metadata_names)
        raise RuntimeError(
            f"Migration table order out of sync with Base.metadata: missing={missing}, extra={extra}"
        )
    return [Base.metadata.tables[name] for name in _MIGRATION_TABLE_ORDER]


def _measure_db_size_bytes(engine: Engine) -> int | None:
    url = make_url(engine.url.render_as_string(hide_password=False))
    if engine.dialect.name == "sqlite":
        if not url.database or url.database == ":memory:":
            return None
        db_file = Path(url.database)
        if not db_file.is_file():
            return None
        total = db_file.stat().st_size
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{db_file}{suffix}")
            if sidecar.is_file():
                total += sidecar.stat().st_size
        return total

    if engine.dialect.name == "postgresql":
        with engine.connect() as conn:
            val = conn.execute(text("SELECT pg_database_size(current_database())")).scalar()
            return int(val) if val is not None else None
    return None


def _count_table_rows(conn: Connection, table: Table) -> int:
    val = conn.execute(select(func.count()).select_from(table)).scalar()
    return int(val) if val is not None else 0


def inspect_database_status(engine: Engine) -> DatabaseStatusReport:
    """Collects dialect, storage size, SQLite PRAGMAs, schema drift, and 3NF table counts."""
    dialect = engine.dialect.name
    redacted = engine.url.render_as_string(hide_password=True)
    size_bytes = _measure_db_size_bytes(engine)
    drift = detect_schema_drift(engine)

    journal_mode: str | None = None
    fk_enabled: bool | None = None
    applied_migrations = 0
    counts: list[TableCountRow] = []

    insp = inspect(engine)
    existing_tables = set(insp.get_table_names())

    with engine.connect() as conn:
        if dialect == "sqlite":
            jm = conn.execute(text("PRAGMA journal_mode")).scalar()
            journal_mode = str(jm) if jm is not None else None
            fk = conn.execute(text("PRAGMA foreign_keys")).scalar()
            fk_enabled = bool(int(fk)) if fk is not None else None

        if SCHEMA_MIGRATIONS_TABLE in existing_tables:
            mig_count = conn.execute(
                text(f"SELECT COUNT(*) FROM {SCHEMA_MIGRATIONS_TABLE}")
            ).scalar()
            applied_migrations = int(mig_count) if mig_count is not None else 0

        for table in sorted(Base.metadata.tables.values(), key=lambda t: t.name):
            if table.name in existing_tables:
                counts.append(
                    TableCountRow(
                        table_name=table.name,
                        row_count=_count_table_rows(conn, table),
                    )
                )

    total_rows = sum(r.row_count for r in counts)
    return DatabaseStatusReport(
        dialect=dialect,
        redacted_url=redacted,
        size_bytes=size_bytes,
        journal_mode=journal_mode,
        foreign_keys_enabled=fk_enabled,
        applied_migrations=applied_migrations,
        schema_drift=drift,
        table_counts=tuple(counts),
        total_rows=total_rows,
    )


def optimize_database(
    engine: Engine,
    *,
    vacuum: bool = False,
) -> DatabaseOptimizeResult:
    """Runs dialect-appropriate statistics refresh, WAL checkpointing, and optional VACUUM."""
    dialect = engine.dialect.name
    redacted = engine.url.render_as_string(hide_password=True)
    size_before = _measure_db_size_bytes(engine)
    ops: list[str] = []

    if dialect == "sqlite":
        with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.execute(text("PRAGMA wal_checkpoint(TRUNCATE)"))
            ops.append("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.execute(text("PRAGMA optimize"))
            ops.append("PRAGMA optimize")
            conn.execute(text("ANALYZE"))
            ops.append("ANALYZE")
            if vacuum:
                conn.execute(text("VACUUM"))
                ops.append("VACUUM")
    elif dialect == "postgresql":
        with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            if vacuum:
                conn.execute(text("VACUUM ANALYZE"))
                ops.append("VACUUM ANALYZE")
            else:
                conn.execute(text("ANALYZE"))
                ops.append("ANALYZE")
    else:
        raise ValueError(f"Unsupported database dialect for optimize: {dialect!r}")

    size_after = _measure_db_size_bytes(engine)
    return DatabaseOptimizeResult(
        dialect=dialect,
        redacted_url=redacted,
        operations=tuple(ops),
        size_before_bytes=size_before,
        size_after_bytes=size_after,
    )


def _assert_target_empty(target_conn: Connection, tables: list[Table]) -> None:
    non_empty: list[str] = []
    for table in tables:
        cnt = _count_table_rows(target_conn, table)
        if cnt > 0:
            non_empty.append(f"{table.name} ({cnt} rows)")
    if non_empty:
        raise RuntimeError(
            "Refusing to migrate into a non-empty target database; existing data found in: "
            + ", ".join(non_empty[:5])
        )


def _reset_postgresql_sequences(target_conn: Connection, tables: list[Table]) -> int:
    reset_count = 0
    preparer = target_conn.dialect.identifier_preparer
    for table in tables:
        pk_cols = list(table.primary_key.columns)
        if len(pk_cols) != 1:
            continue
        pk_col = pk_cols[0]
        if pk_col.type.python_type is not int:
            continue
        seq_name = target_conn.execute(
            text("SELECT pg_get_serial_sequence(:tbl, :col)"),
            {"tbl": table.name, "col": pk_col.name},
        ).scalar()
        if not seq_name:
            continue
        quoted_tbl = preparer.quote(table.name)
        quoted_col = preparer.quote(pk_col.name)
        target_conn.execute(
            text(
                f"SELECT setval(:seq, COALESCE((SELECT MAX({quoted_col}) FROM {quoted_tbl}), 1), "
                f"(SELECT MAX({quoted_col}) FROM {quoted_tbl}) IS NOT NULL)"
            ),
            {"seq": str(seq_name)},
        )
        reset_count += 1
    return reset_count


def _copy_table_rows(
    src_conn: Connection,
    dst_conn: Connection,
    table: Table,
    *,
    batch_size: int,
    deferred_frame_links: list[tuple[int, int | None, int | None]],
) -> int:
    result = src_conn.execute(select(table))
    table_rows = 0
    is_frames = table.name == "receptor_frames"
    while True:
        chunk = result.mappings().fetchmany(batch_size)
        if not chunk:
            break
        payload = [dict(row) for row in chunk]
        if is_frames:
            for item in payload:
                parent_id = item.get("parent_frame_id")
                cluster_id = item.get("source_cluster_id")
                if parent_id is not None or cluster_id is not None:
                    deferred_frame_links.append(
                        (
                            int(item["id"]),
                            int(parent_id) if parent_id is not None else None,
                            int(cluster_id) if cluster_id is not None else None,
                        )
                    )
                    item["parent_frame_id"] = None
                    item["source_cluster_id"] = None
        dst_conn.execute(table.insert(), payload)
        table_rows += len(payload)
    return table_rows


def _patch_deferred_frame_links(
    dst_conn: Connection,
    deferred_frame_links: list[tuple[int, int | None, int | None]],
) -> None:
    if not deferred_frame_links:
        return
    rf_table = Base.metadata.tables["receptor_frames"]
    for frame_id, parent_id, cluster_id in deferred_frame_links:
        dst_conn.execute(
            rf_table.update()
            .where(rf_table.c.id == frame_id)
            .values(parent_frame_id=parent_id, source_cluster_id=cluster_id)
        )


def migrate_database(
    source_url: str,
    target_url: str,
    *,
    batch_size: int = DEFAULT_MIGRATE_BATCH_SIZE,
) -> DatabaseMigrationReport:
    """
    Atomically migrates all 3NF tables from `source_url` to `target_url` in strict DAG FK
    order (with 2-phase back-edge patching for cyclic frame/cluster links), resets
    PostgreSQL identity sequences, and verifies exact per-table row parity.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if source_url.strip() == target_url.strip():
        raise ValueError("Source and target database URLs must be different.")

    ordered_tables = _ordered_migration_tables()
    src_engine, _ = init_db_url(source_url, create_if_missing=False)
    dst_engine, _ = init_db_url(target_url, create_if_missing=True)
    try:
        copied_counts: list[TableCountRow] = []
        total_copied = 0
        sequences_reset = 0
        deferred_frame_links: list[tuple[int, int | None, int | None]] = []

        with src_engine.connect() as src_conn, dst_engine.begin() as dst_conn:
            _assert_target_empty(dst_conn, ordered_tables)

            for table in ordered_tables:
                table_rows = _copy_table_rows(
                    src_conn,
                    dst_conn,
                    table,
                    batch_size=batch_size,
                    deferred_frame_links=deferred_frame_links,
                )
                src_count = _count_table_rows(src_conn, table)
                dst_count = _count_table_rows(dst_conn, table)
                if src_count != dst_count or dst_count != table_rows:
                    raise RuntimeError(
                        f"Migration parity check failed on table '{table.name}': "
                        f"source={src_count}, copied={table_rows}, target={dst_count}"
                    )
                copied_counts.append(
                    TableCountRow(table_name=table.name, row_count=dst_count)
                )
                total_copied += dst_count

            _patch_deferred_frame_links(dst_conn, deferred_frame_links)

            if dst_engine.dialect.name == "postgresql":
                sequences_reset = _reset_postgresql_sequences(dst_conn, ordered_tables)

        return DatabaseMigrationReport(
            source_url=redact_db_url(source_url),
            target_url=redact_db_url(target_url),
            tables_migrated=len(copied_counts),
            rows_copied=total_copied,
            sequences_reset=sequences_reset,
            table_counts=tuple(copied_counts),
        )
    finally:
        src_engine.dispose()
        dst_engine.dispose()


__all__ = [
    "DEFAULT_MIGRATE_BATCH_SIZE",
    "DatabaseMigrationReport",
    "DatabaseOptimizeResult",
    "DatabaseStatusReport",
    "TableCountRow",
    "inspect_database_status",
    "migrate_database",
    "optimize_database",
]
