"""Combat unit tests for incremental SQLAlchemy 2.0 DB schema migrations."""

from __future__ import annotations

from pathlib import Path
import pytest
from sqlalchemy import inspect, text

from sbdd.cli.doctor import _check_project_db_schema
from sbdd.db import (
    SCHEMA_MIGRATIONS_TABLE,
    Target,
    create_db_engine,
    detect_schema_drift,
    init_project_db,
    run_migrations,
    session_scope,
)


def test_fresh_db_has_zero_schema_drift(tmp_path: Path) -> None:
    db_path = tmp_path / "project.db"
    engine, _ = init_project_db(db_path, create_if_missing=True)
    try:
        assert detect_schema_drift(engine) == ()
        assert SCHEMA_MIGRATIONS_TABLE in inspect(engine).get_table_names()
        assert run_migrations(engine) == ()
    finally:
        engine.dispose()


def test_incremental_migration_adds_missing_nullable_column_and_preserves_rows(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy.db"
    engine = create_db_engine(f"sqlite:///{db_path}")
    try:
        # Simulate an older schema where `targets` lacks `reference_sequence` and `description`.
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE targets ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "name VARCHAR(128) NOT NULL UNIQUE, "
                    "created_at DATETIME NOT NULL)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO targets (name, created_at) "
                    "VALUES ('26IX', '2026-01-01 00:00:00')"
                )
            )

        drift_before = detect_schema_drift(engine)
        assert "missing_column:targets.reference_sequence" in drift_before
        assert "missing_column:targets.description" in drift_before

        applied = run_migrations(engine)
        assert "add_col:targets.reference_sequence" in applied
        assert "add_col:targets.description" in applied
        assert detect_schema_drift(engine) == ()

        # Re-running migrations is strictly idempotent.
        assert run_migrations(engine) == ()

        # Existing data is preserved and queryable through the ORM.
        with engine.connect() as conn:
            rows = conn.execute(
                text(f"SELECT id FROM {SCHEMA_MIGRATIONS_TABLE}")
            ).fetchall()
            mig_ids = {str(r[0]) for r in rows}
            assert "add_col:targets.reference_sequence" in mig_ids
            assert "add_col:targets.description" in mig_ids
    finally:
        engine.dispose()

    # Opening via init_project_db works cleanly and reads the preserved target row.
    engine2, factory = init_project_db(db_path, create_if_missing=False)
    try:
        with session_scope(factory) as session:
            target = session.query(Target).filter_by(name="26IX").one()
            assert target.reference_sequence is None
            assert target.description is None
    finally:
        engine2.dispose()


def test_non_nullable_column_without_default_fails_fast(tmp_path: Path) -> None:
    db_path = tmp_path / "broken.db"
    engine = create_db_engine(f"sqlite:///{db_path}")
    try:
        # Simulate `targets` missing non-nullable `name` (which has no scalar default).
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE targets ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "created_at DATETIME NOT NULL)"
                )
            )
        with pytest.raises(RuntimeError, match=r"targets\.name"):
            run_migrations(engine)
    finally:
        engine.dispose()


def test_doctor_detects_clean_and_drifted_project_db(tmp_path: Path) -> None:
    assert _check_project_db_schema(tmp_path) is None

    db_path = tmp_path / "sbdd_state.db"
    engine, _ = init_project_db(db_path, create_if_missing=True)
    engine.dispose()
    # Orphan sbdd_state.db without project.yaml (e.g. legacy file in $HOME) must be ignored.
    assert _check_project_db_schema(tmp_path) is None

    (tmp_path / "project.yaml").write_text("project_name: demo\n", encoding="utf-8")
    clean_chk = _check_project_db_schema(tmp_path)
    assert clean_chk is not None
    assert clean_chk.passed is True

    drift_dir = tmp_path / "drifted"
    drift_dir.mkdir()
    (drift_dir / "project.yaml").write_text("project_name: drifted\n", encoding="utf-8")
    drift_engine = create_db_engine(f"sqlite:///{drift_dir / 'sbdd_state.db'}")
    try:
        with drift_engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE targets ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "name VARCHAR(128) NOT NULL UNIQUE, "
                    "created_at DATETIME NOT NULL)"
                )
            )
    finally:
        drift_engine.dispose()

    drift_chk = _check_project_db_schema(drift_dir)
    assert drift_chk is not None
    assert drift_chk.passed is False
    assert "missing_column:targets.reference_sequence" in drift_chk.detail
