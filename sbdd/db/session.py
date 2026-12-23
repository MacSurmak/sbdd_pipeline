"""Database engine creation, SQLite WAL Single-Writer PRAGMAs, and session lifecycle."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Final, TypeAlias

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import ConnectionPoolEntry

from sbdd.db.migrations import run_migrations

DbSession: TypeAlias = Session

FRAMEWORK_DIR: Final[Path] = Path(__file__).resolve().parent.parent.parent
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

    engine = create_db_engine(f"sqlite:///{resolved_db}")
    run_migrations(engine)

    factory: sessionmaker[Session] = sessionmaker(
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
        bind=engine,
    )
    return engine, factory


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
