"""Dialect-agnostic incremental SQLAlchemy 2.0 schema migration runner."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Final
import sqlalchemy as sa
from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.sql.schema import ColumnDefault, DefaultClause, Table

from sbdd.db.models import Base

SCHEMA_MIGRATIONS_TABLE: Final[str] = "schema_migrations"


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_migrations_table(conn: Connection) -> None:
    conn.execute(
        text(
            f"CREATE TABLE IF NOT EXISTS {SCHEMA_MIGRATIONS_TABLE} ("
            "id TEXT PRIMARY KEY, "
            "applied_at TEXT NOT NULL)"
        )
    )


def _format_scalar_default(value: str | int | float | bool) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return str(value)
    escaped = value.replace("'", "''")
    return f"'{escaped}'"


def _build_add_column_sql(engine: Engine, table: Table, col_name: str) -> str:
    col = table.c[col_name]
    preparer = engine.dialect.identifier_preparer
    quoted_table = preparer.quote(table.name)
    quoted_col = preparer.quote(col.name)
    compiled_type = col.type.compile(dialect=engine.dialect)

    default_clause = ""
    if isinstance(col.server_default, DefaultClause):
        raw_srv = col.server_default.arg
        if isinstance(raw_srv, sa.TextClause):
            default_clause = f" DEFAULT {raw_srv.text}"
        elif isinstance(raw_srv, str):
            default_clause = f" DEFAULT {raw_srv}"
    elif isinstance(col.default, ColumnDefault) and col.default.is_scalar:
        raw_val = col.default.arg
        if isinstance(raw_val, (bool, int, float, str)):
            default_clause = f" DEFAULT {_format_scalar_default(raw_val)}"

    if not col.nullable and not default_clause:
        raise RuntimeError(
            f"Schema drift on '{table.name}.{col.name}': non-nullable column has no "
            "scalar/server default and cannot be auto-migrated safely."
        )

    null_clause = "" if col.nullable else " NOT NULL"
    return (
        f"ALTER TABLE {quoted_table} ADD COLUMN "
        f"{quoted_col} {compiled_type}{null_clause}{default_clause}"
    )


def detect_schema_drift(engine: Engine) -> tuple[str, ...]:
    """Returns missing tables or columns relative to SQLAlchemy `Base.metadata`."""
    insp = inspect(engine)
    existing_tables = set(insp.get_table_names())
    drift: list[str] = []
    for table in sorted(Base.metadata.tables.values(), key=lambda t: t.name):
        if table.name not in existing_tables:
            drift.append(f"missing_table:{table.name}")
            continue
        live_cols = {str(col_info["name"]) for col_info in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name not in live_cols:
                drift.append(f"missing_column:{table.name}.{col.name}")
        live_indexes = {
            str(idx_info["name"])
            for idx_info in insp.get_indexes(table.name)
            if idx_info.get("name")
        }
        for idx in sorted(table.indexes, key=lambda x: str(x.name)):
            if idx.name and idx.name not in live_indexes:
                drift.append(f"missing_index:{table.name}.{idx.name}")
    return tuple(drift)


def run_migrations(engine: Engine) -> tuple[str, ...]:
    """
    Applies idempotent schema migrations:
      1. Creates any missing ORM tables via `Base.metadata.create_all`.
      2. Ensures `schema_migrations` audit table exists.
      3. Adds any missing additive (nullable or scalar-defaulted) columns via
         dialect-safe `ALTER TABLE ... ADD COLUMN` and records each migration ID.
      4. Fails loudly if a missing column is non-nullable without a safe default.
    """
    Base.metadata.create_all(engine)

    insp = inspect(engine)
    pending_ddls: list[tuple[str, str]] = []
    pending_indexes: list[tuple[str, sa.Index]] = []
    for table in sorted(Base.metadata.tables.values(), key=lambda t: t.name):
        live_cols = {str(col_info["name"]) for col_info in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name not in live_cols:
                mig_id = f"add_col:{table.name}.{col.name}"
                ddl = _build_add_column_sql(engine, table, col.name)
                pending_ddls.append((mig_id, ddl))
        live_indexes = {
            str(idx_info["name"])
            for idx_info in insp.get_indexes(table.name)
            if idx_info.get("name")
        }
        for idx in sorted(table.indexes, key=lambda x: str(x.name)):
            if idx.name and idx.name not in live_indexes:
                pending_indexes.append((f"add_idx:{table.name}.{idx.name}", idx))

    applied: list[str] = []
    record_sql = (
        text(
            f"INSERT OR REPLACE INTO {SCHEMA_MIGRATIONS_TABLE} (id, applied_at) "
            "VALUES (:mig_id, :applied_at)"
        )
        if engine.dialect.name == "sqlite"
        else text(
            f"INSERT INTO {SCHEMA_MIGRATIONS_TABLE} (id, applied_at) "
            "VALUES (:mig_id, :applied_at) "
            "ON CONFLICT (id) DO UPDATE SET applied_at = EXCLUDED.applied_at"
        )
    )
    with engine.begin() as conn:
        _ensure_migrations_table(conn)
        for mig_id, ddl in pending_ddls:
            conn.execute(text(ddl))
            conn.execute(record_sql, {"mig_id": mig_id, "applied_at": _utc_iso()})
            applied.append(mig_id)
        for mig_id, idx in pending_indexes:
            idx.create(bind=conn, checkfirst=True)
            conn.execute(record_sql, {"mig_id": mig_id, "applied_at": _utc_iso()})
            applied.append(mig_id)
    return tuple(applied)
