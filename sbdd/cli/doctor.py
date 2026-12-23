"""Cluster readiness self-check (`sbdd doctor`) for v2 runtime verification."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import shutil
import sys
from typing import Final
from rich.console import Console
from rich.table import Table

from sbdd.config import ConfigRepository, PipelineConfig
from sbdd.db import create_db_engine, detect_schema_drift, redact_db_url, resolve_project_db_url

_MIN_PYTHON_MINOR: Final[int] = 14
_SLURM_BINARIES: Final[tuple[str, ...]] = ("sbatch", "squeue", "scancel")
_PROJECT_YAML_FILENAME: Final[str] = "project.yaml"


@dataclass(frozen=True, slots=True)
class DoctorCheck:
    """Result of a single runtime readiness check."""

    name: str
    passed: bool
    detail: str


def _check_python_version() -> DoctorCheck:
    major, minor, micro = sys.version_info[:3]
    ok = (major, minor) >= (3, _MIN_PYTHON_MINOR)
    return DoctorCheck(
        name="python_runtime",
        passed=ok,
        detail=f"{major}.{minor}.{micro} (requires >=3.{_MIN_PYTHON_MINOR})",
    )


def _check_storage(cfg: PipelineConfig) -> DoctorCheck:
    if cfg.storage.backend == "nfs":
        assert cfg.storage.nfs_root is not None
        root = cfg.storage.nfs_root
        if not root.is_dir():
            return DoctorCheck(
                name="artifact_store",
                passed=False,
                detail=f"MISSING directory: {root}",
            )
        writable = os.access(root, os.R_OK | os.W_OK | os.X_OK)
        if not writable:
            return DoctorCheck(
                name="artifact_store",
                passed=False,
                detail=f"NOT WRITABLE by uid={os.getuid()}: {root}",
            )
        return DoctorCheck(
            name="artifact_store",
            passed=True,
            detail=f"nfs://{root} (rwx ok)",
        )
    detail = f"s3://{cfg.storage.s3_bucket} ({cfg.storage.s3_endpoint})"
    return DoctorCheck(name="artifact_store", passed=True, detail=detail)


def _check_binary_or_path(
    name: str, raw_target: str, *, require_executable: bool = True
) -> DoctorCheck:
    path = Path(raw_target)
    if path.is_absolute():
        if not path.exists():
            return DoctorCheck(name=name, passed=False, detail=f"MISSING: {path}")
        if require_executable and not os.access(path, os.X_OK):
            return DoctorCheck(
                name=name, passed=False, detail=f"NOT EXECUTABLE: {path}"
            )
        if not require_executable and not os.access(path, os.R_OK):
            return DoctorCheck(
                name=name, passed=False, detail=f"NOT READABLE: {path}"
            )
        return DoctorCheck(name=name, passed=True, detail=str(path))
    resolved = shutil.which(raw_target)
    return DoctorCheck(
        name=name,
        passed=resolved is not None,
        detail=resolved if resolved is not None else f"NOT ON PATH: {raw_target}",
    )


def _check_python_package(name: str, module_name: str) -> DoctorCheck:
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        return DoctorCheck(
            name=name,
            passed=False,
            detail=f"NOT IMPORTABLE: {module_name} (expected in sbdd_cluster_env)",
        )
    origin = spec.origin if spec.origin is not None else module_name
    return DoctorCheck(name=name, passed=True, detail=origin)


def _check_project_db_schema(project_dir: Path) -> DoctorCheck | None:
    project_yaml = (project_dir / _PROJECT_YAML_FILENAME).resolve()
    if not project_yaml.is_file():
        return None
    db_url = resolve_project_db_url(project_dir)
    if db_url.startswith("sqlite:///"):
        db_file = Path(db_url.removeprefix("sqlite:///"))
        if not db_file.is_file():
            return None
    redacted = redact_db_url(db_url)
    engine = create_db_engine(db_url)
    try:
        drift = detect_schema_drift(engine)
    finally:
        engine.dispose()
    if not drift:
        return DoctorCheck(
            name="project_db_schema",
            passed=True,
            detail=f"{redacted} (schema up to date)",
        )
    return DoctorCheck(
        name="project_db_schema",
        passed=False,
        detail=f"{redacted} drift: {', '.join(drift)}",
    )


def collect_doctor_checks(
    config_path: Path | None = None,
    *,
    project_dir: Path | None = None,
) -> list[DoctorCheck]:
    """Runs all cluster, environment, and optional local project DB schema checks."""
    checks: list[DoctorCheck] = [_check_python_version()]
    resolved_cfg_path = ConfigRepository.resolve_pipeline_config_path(config_path)
    if not resolved_cfg_path.is_file():
        checks.append(
            DoctorCheck(
                name="pipeline_config",
                passed=False,
                detail=f"MISSING: {resolved_cfg_path}",
            )
        )
        return checks

    cfg = ConfigRepository.load_pipeline_config(path=resolved_cfg_path)
    checks.append(
        DoctorCheck(
            name="pipeline_config",
            passed=True,
            detail=(
                f"cluster={cfg.cluster_name} backend={cfg.storage.backend} "
                f"partition={cfg.slurm.partition} max_jobs={cfg.slurm.max_concurrent_jobs}"
            ),
        )
    )
    checks.append(_check_storage(cfg))

    for slurm_bin in _SLURM_BINARIES:
        checks.append(_check_binary_or_path(name=f"slurm:{slurm_bin}", raw_target=slurm_bin))

    checks.append(
        _check_binary_or_path(name="tool:gromacs_bin", raw_target=cfg.tools.gromacs_bin)
    )
    checks.append(
        _check_binary_or_path(name="tool:unidock_bin", raw_target=cfg.tools.unidock_bin)
    )
    checks.append(
        _check_binary_or_path(name="tool:orca_bin", raw_target=cfg.tools.orca_bin)
    )
    checks.append(
        _check_binary_or_path(
            name="tool:schrodinger_bin", raw_target=cfg.tools.schrodinger_bin
        )
    )
    if cfg.tools.schrodinger_sif is not None:
        checks.append(
            _check_binary_or_path(
                name="tool:schrodinger_sif",
                raw_target=str(cfg.tools.schrodinger_sif),
                require_executable=False,
            )
        )

    checks.append(_check_python_package(name="pkg:admet_ai", module_name="admet_ai"))
    db_check = _check_project_db_schema(
        project_dir if project_dir is not None else Path.cwd()
    )
    if db_check is not None:
        checks.append(db_check)
    return checks


def run_doctor(
    config_path: Path | None = None,
    console: Console | None = None,
    *,
    project_dir: Path | None = None,
) -> int:
    """Prints a Rich readiness table and returns 0 if all checks pass, else 1."""
    out = console if console is not None else Console()
    checks = collect_doctor_checks(config_path=config_path, project_dir=project_dir)

    table = Table(title="SBDD v2 Runtime Doctor", show_header=True)
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Detail")

    all_passed = True
    for item in checks:
        status = "[bold green]PASS[/bold green]" if item.passed else "[bold red]FAIL[/bold red]"
        if not item.passed:
            all_passed = False
        table.add_row(item.name, status, item.detail)

    out.print(table)
    return 0 if all_passed else 1
