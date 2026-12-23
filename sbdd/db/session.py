"""Database engine creation, SQLite WAL / PostgreSQL pooling, and session lifecycle."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
from typing import Final, TypeAlias

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import ConnectionPoolEntry
import yaml

from sbdd.db.migrations import run_migrations

DbSession: TypeAlias = Session

FRAMEWORK_DIR: Final[Path] = Path(__file__).resolve().parent.parent.parent
DB_URL_ENV_VAR: Final[str] = "SBDD_DB_URL"
DEFAULT_PROJECT_DB_FILENAME: Final[str] = "sbdd_state.db"
DEFAULT_PROJECT_CONFIG_FILENAME: Final[str] = "project.yaml"
SQLITE_TIMEOUT_SECONDS: Final[float] = 30.0
SQLITE_CACHE_SIZE_KIB: Final[int] = -262144
SQLITE_MMAP_SIZE_BYTES: Final[int] = 2_147_418_112
SQLITE_ANALYSIS_LIMIT: Final[int] = 1000
PG_POOL_SIZE: Final[int] = 10
PG_MAX_OVERFLOW: Final[int] = 20
PG_POOL_RECYCLE_SECONDS: Final[int] = 1800


def _configure_sqlite_connection(
    dbapi_connection: sqlite3.Connection,
    _connection_record: ConnectionPoolEntry,
) -> None:
    """Enforces 3NF foreign keys and WAL Single-Writer tuning strictly on SQLite."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA busy_timeout=30000")
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA temp_store=MEMORY")
    cursor.execute(f"PRAGMA cache_size={SQLITE_CACHE_SIZE_KIB}")
    cursor.execute(f"PRAGMA mmap_size={SQLITE_MMAP_SIZE_BYTES}")
    cursor.execute(f"PRAGMA analysis_limit={SQLITE_ANALYSIS_LIMIT}")
    cursor.close()


def _optimize_sqlite_on_close(
    dbapi_connection: sqlite3.Connection,
    _connection_record: ConnectionPoolEntry,
) -> None:
    """Runs lightweight SQLite planner statistics refresh (`PRAGMA optimize`) on close."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA optimize")
    cursor.close()


def redact_db_url(db_url: str) -> str:
    """Masks any embedded password in a SQLAlchemy URL for safe logging and CLI output."""
    return make_url(db_url).render_as_string(hide_password=True)


def _read_project_yaml_db_url(project_dir: Path) -> str | None:
    cfg_path = project_dir / DEFAULT_PROJECT_CONFIG_FILENAME
    if not cfg_path.is_file():
        return None
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None
    val = raw.get("db_url")
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def _validate_supported_db_url(raw_url: str, *, source: str) -> str:
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError(f"Database URL from {source} must be non-empty.")
    if not cleaned.startswith(("sqlite:", "postgresql://", "postgresql+")):
        raise ValueError(
            f"Unsupported database URL scheme from {source}: expected 'sqlite:...' or 'postgresql[+driver]://...'"
        )
    return cleaned


def resolve_project_db_url(
    project_dir: Path,
    *,
    explicit_db_url: str | None = None,
) -> str:
    """
    Resolves the active SQLAlchemy database URL for a project directory:
      1. Explicit `explicit_db_url` argument
      2. `SBDD_DB_URL` environment variable (recommended for PostgreSQL credentials)
      3. `db_url` key in `<project_dir>/project.yaml`
      4. Default local SQLite file `sqlite:///<project_dir>/sbdd_state.db`
    """
    if explicit_db_url is not None and explicit_db_url.strip():
        return _validate_supported_db_url(explicit_db_url, source="explicit_db_url")
    if DB_URL_ENV_VAR in os.environ and os.environ[DB_URL_ENV_VAR].strip():
        return _validate_supported_db_url(os.environ[DB_URL_ENV_VAR], source=DB_URL_ENV_VAR)

    resolved_dir = project_dir.expanduser().resolve()
    yaml_url = _read_project_yaml_db_url(resolved_dir)
    if yaml_url is not None:
        return _validate_supported_db_url(yaml_url, source="project.yaml:db_url")
    return f"sqlite:///{resolved_dir / DEFAULT_PROJECT_DB_FILENAME}"


def create_db_engine(db_url: str) -> Engine:
    """Creates a dialect-agnostic SQLAlchemy 2.0 Engine (SQLite WAL or PostgreSQL)."""
    is_sqlite = db_url.startswith("sqlite:")
    if is_sqlite:
        engine = create_engine(db_url, connect_args={"timeout": SQLITE_TIMEOUT_SECONDS})
        event.listen(engine, "connect", _configure_sqlite_connection)
        event.listen(engine, "close", _optimize_sqlite_on_close)
        return engine
    return create_engine(
        db_url,
        pool_pre_ping=True,
        pool_size=PG_POOL_SIZE,
        max_overflow=PG_MAX_OVERFLOW,
        pool_recycle=PG_POOL_RECYCLE_SECONDS,
    )


def init_db_url(
    db_url: str,
    *,
    create_if_missing: bool = False,
) -> tuple[Engine, sessionmaker[Session]]:
    """
    Opens or initializes a database from a SQLAlchemy URL (SQLite or PostgreSQL).
    For file-backed SQLite URLs, enforces Codebase Immutability and No Ghost DBs.
    """
    parsed = make_url(db_url)
    effective_url = db_url
    if parsed.drivername.startswith("sqlite") and parsed.database and parsed.database != ":memory:":
        resolved_db = Path(parsed.database).expanduser().resolve()
        if resolved_db.is_relative_to(FRAMEWORK_DIR.resolve()):
            raise PermissionError(
                f"Refusing to create or open database inside pipeline codebase: {resolved_db}"
            )
        if not create_if_missing and not resolved_db.exists():
            raise FileNotFoundError(
                f"Project database not found at {resolved_db}; run project init first"
            )
        if create_if_missing:
            resolved_db.parent.mkdir(parents=True, exist_ok=True)
        effective_url = f"sqlite:///{resolved_db}"

    engine = create_db_engine(effective_url)
    run_migrations(engine)

    factory: sessionmaker[Session] = sessionmaker(
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
        bind=engine,
    )
    return engine, factory


def init_project_db(
    db_path: Path, *, create_if_missing: bool = False
) -> tuple[Engine, sessionmaker[Session]]:
    """
    Opens or initializes a project SQLite database with two non-negotiable guards:
      1. Codebase Immutability: refuses to create/open DB inside FRAMEWORK_DIR.
      2. No Ghost DBs: raises FileNotFoundError if absent when create_if_missing=False.
    Applies idempotent incremental schema migrations automatically on open/create.
    """
    resolved_db = db_path.expanduser().resolve()
    return init_db_url(f"sqlite:///{resolved_db}", create_if_missing=create_if_missing)


def open_project_db(
    project_dir: Path,
    *,
    create_if_missing: bool = False,
    db_url: str | None = None,
) -> tuple[Engine, sessionmaker[Session]]:
    """Canonical project database opener supporting SQLite WAL and PostgreSQL via `db_url`."""
    resolved_url = resolve_project_db_url(project_dir, explicit_db_url=db_url)
    return init_db_url(resolved_url, create_if_missing=create_if_missing)


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    """Transactional session context manager: commits on clean exit, rolls back on error."""
    session = factory()
    try:
        yield session
        session.commit()
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def project_session(
    project_dir: Path,
    *,
    create_if_missing: bool = False,
    db_url: str | None = None,
) -> Iterator[DbSession]:
    """Opens a project DB, yields a transactional session, and always disposes the engine."""
    engine, factory = open_project_db(
        project_dir,
        create_if_missing=create_if_missing,
        db_url=db_url,
    )
    try:
        with session_scope(factory) as session:
            yield session
    finally:
        engine.dispose()
