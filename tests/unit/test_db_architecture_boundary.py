"""Permanent AST architectural boundary tests enforcing DB layer isolation."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parent.parent.parent
SBDD_ROOT: Path = REPO_ROOT / "sbdd"


def _find_imports_matching(py_file: Path, prefixes: tuple[str, ...]) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(
                    alias.name == pref or alias.name.startswith(f"{pref}.")
                    for pref in prefixes
                ):
                    hits.append(f"L{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            if any(
                node.module == pref or node.module.startswith(f"{pref}.")
                for pref in prefixes
            ):
                hits.append(f"L{node.lineno}: from {node.module} import ...")
    return hits


def test_zero_sqlalchemy_imports_outside_sbdd_db() -> None:
    """Enforces strict layer boundary: zero `import sqlalchemy` anywhere in `sbdd/` outside `sbdd/db/`."""
    violations: list[str] = []
    for py_file in sorted(SBDD_ROOT.rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        if rel.startswith("sbdd/db/"):
            continue
        hits = _find_imports_matching(py_file, ("sqlalchemy",))
        for hit in hits:
            violations.append(f"{rel}: {hit}")

    assert not violations, (
        "SQLAlchemy imports leaked outside sbdd/db/:\n" + "\n".join(violations)
    )


def test_all_orm_relationships_enforce_lazy_raise() -> None:
    """Enforces N+1 safety: every ORM `relationship(...)` in `sbdd/db/models.py` must set `lazy='raise'`."""
    models_path = SBDD_ROOT / "db" / "models.py"
    tree = ast.parse(models_path.read_text(encoding="utf-8"), filename=str(models_path))
    violations: list[str] = []
    relationship_count = 0

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func_name = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
        )
        if func_name != "relationship":
            continue
        relationship_count += 1
        lazy_kw = next((kw for kw in node.keywords if kw.arg == "lazy"), None)
        if (
            lazy_kw is None
            or not isinstance(lazy_kw.value, ast.Constant)
            or lazy_kw.value.value != "raise"
        ):
            violations.append(f"sbdd/db/models.py:L{node.lineno}: missing lazy='raise'")

    assert relationship_count > 0, "Expected ORM relationships in sbdd/db/models.py"
    assert not violations, (
        "ORM relationships without lazy='raise':\n" + "\n".join(violations)
    )


def test_domain_layer_has_zero_db_or_orchestration_imports() -> None:
    """Enforces acyclic clean-architecture DAG: `sbdd/domain/` never imports db, cli, engines, or orchestration."""
    forbidden = ("sbdd.db", "sbdd.cli", "sbdd.engines", "sbdd.orchestration")
    violations: list[str] = []
    for py_file in sorted((SBDD_ROOT / "domain").rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        for hit in _find_imports_matching(py_file, forbidden):
            violations.append(f"{rel}: {hit}")

    assert not violations, (
        "sbdd/domain/ layer boundary violated:\n" + "\n".join(violations)
    )
