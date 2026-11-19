"""
=========================================================================================
MODULE: core.db.session
=========================================================================================
ARCHITECTURAL ROLE & IMMUTABLE MONOLITH GUARD:
  Manages SQLite database connections and enforces two non-negotiable platform laws:
    1. Codebase Immutability: The framework source directory (`/shared/sbdd_pipeline`)
       is an immutable monolith. Any attempt to create or open `sbdd_state.db` inside
       `FRAMEWORK_DIR` immediately raises `PermissionError`.
    2. No Ghost Databases: Read/execution commands call `get_session()`, which invokes
       `init_db(db_path=None, create_if_missing=False)`. If `sbdd_state.db` does not
       exist in the current workspace, execution aborts immediately with `FileNotFoundError`.
=========================================================================================
"""

from pathlib import Path
from typing import Final
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from core.db.migrations import SCHEMA_VERSION, migrate_schema
from core.db.models import Base

FRAMEWORK_DIR: Final[Path] = Path(__file__).resolve().parent.parent.parent


def init_db(db_path: Path | None, create_if_missing: bool) -> Session:
    """
    Initializes a SQLAlchemy session connected to the project's 3NF SQLite database.
    `create_if_missing=True` is permitted exclusively during `sbdd init`.
    """
    resolved_db = (
        (Path.cwd() / "sbdd_state.db").resolve()
        if db_path is None
        else Path(db_path).resolve()
    )

    if resolved_db.parent.resolve() == FRAMEWORK_DIR.resolve():
        raise PermissionError(
            f"FATAL: Attempted to create or access database inside pipeline codebase: {resolved_db}!\n"
            f"The framework repository at {FRAMEWORK_DIR} is an immutable monolith. "
            f"All SBDD projects must be initialized and executed in dedicated project directories."
        )

    if not create_if_missing and not resolved_db.exists():
        raise FileNotFoundError(
            f"FATAL: Project database not found at {resolved_db}!\n"
            f"Current working directory '{Path.cwd()}' is not an initialized SBDD project. "
            f"Run 'sbdd init' to initialize a project workspace first."
        )

    engine = create_engine(
        f"sqlite:///{resolved_db}", connect_args={"timeout": 30.0}
    )
    if create_if_missing:
        Base.metadata.create_all(engine)
        migrate_schema(engine)
    else:
        with engine.connect() as ver_conn:
            row = ver_conn.exec_driver_sql("PRAGMA user_version").fetchone()
            cur_ver = int(row[0]) if row is not None else 0
        if cur_ver < SCHEMA_VERSION:
            migrate_schema(engine)

    session_factory = sessionmaker(
        autocommit=False, autoflush=False, expire_on_commit=False, bind=engine
    )
    return session_factory()


def get_session() -> Session:
    """
    Returns an active SQLAlchemy session for an existing project database.
    Crashes immediately if `sbdd_state.db` does not exist in the current workspace.
    """
    return init_db(db_path=None, create_if_missing=False)
