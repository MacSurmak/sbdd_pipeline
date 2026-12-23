"""3NF project management services: `sbdd rm`, `sbdd clean`, and live Slurm `squeue` status."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess

from sbdd.config import ConfigRepository
from sbdd.db import (
    delete_named_entity_cascade,
    init_project_db,
    purge_all_libraries_and_unprotected,
    session_scope,
)
from sbdd.orchestration.import_service import (
    PROJECT_CONFIG_FILENAME,
    PROJECT_DB_FILENAME,
)
from sbdd.storage import ArtifactStore

SLURM_LOGS_DIRNAME: str = "slurm_logs"
_PREP_MANIFEST_FILENAME: str = "prep_manifest.json"
_DOCKING_MANIFEST_FILENAME: str = "docking_manifest.json"


@dataclass(frozen=True, slots=True)
class EntityRemovalResult:
    """Outcome of deleting a single named 3NF entity via `sbdd rm <name>`."""

    entity_type: str
    name: str
    detail: str
    deleted: bool


@dataclass(frozen=True, slots=True)
class LibraryPurgeResult:
    """Outcome of purging all screening libraries and non-structural substances."""

    removed_libraries: int
    removed_substances: int
    removed_screening_runs: int
    pruned_states: int


@dataclass(frozen=True, slots=True)
class ProjectCleanResult:
    """Outcome of `sbdd clean` across local project scratch and ArtifactStore `_runs/`."""

    removed_local_paths: tuple[str, ...]
    removed_store_keys: int


@dataclass(frozen=True, slots=True)
class SlurmQueueStatus:
    """Snapshot of live Slurm queue output for `sbdd status`."""

    available: bool
    output: str
    error: str | None = None


def remove_entity(project_dir: Path, name: str) -> EntityRemovalResult:
    """Cascades deletion of a single named 3NF entity from the project database."""
    token = name.strip()
    if not token:
        raise ValueError("Entity name must be non-empty.")

    resolved_dir = project_dir.expanduser().resolve()
    _, factory = init_project_db(resolved_dir / PROJECT_DB_FILENAME, create_if_missing=False)
    with session_scope(factory) as session:
        entity_type, detail, deleted = delete_named_entity_cascade(session, token)
    return EntityRemovalResult(
        entity_type=entity_type,
        name=token,
        detail=detail,
        deleted=deleted,
    )


def remove_all_libraries(project_dir: Path) -> LibraryPurgeResult:
    """
    Removes all screening Libraries, screening DockingRuns, and non-structural Substances
    while strictly preserving crystal/medoid receptors, native ligands, ready parameterized
    states (mol2+frcmod), and MD Systems.
    """
    resolved_dir = project_dir.expanduser().resolve()
    _, factory = init_project_db(resolved_dir / PROJECT_DB_FILENAME, create_if_missing=False)
    with session_scope(factory) as session:
        n_libs, n_subs, n_runs, n_pruned = purge_all_libraries_and_unprotected(session)

    return LibraryPurgeResult(
        removed_libraries=n_libs,
        removed_substances=n_subs,
        removed_screening_runs=n_runs,
        pruned_states=n_pruned,
    )


def clean_project_scratch(
    project_dir: Path,
    *,
    store: ArtifactStore | None = None,
) -> ProjectCleanResult:
    """
    Cleans transient local manifests, Slurm log directories, `.tmp` scratch files,
    and ephemeral `_runs/{project_id}/` keys from ArtifactStore while preserving all
    canonical 3NF artifacts (`receptors/`, `ligands/`, `prep/`, `docking/cache/`).
    """
    resolved_dir = project_dir.expanduser().resolve()
    removed_local: list[str] = []

    for fname in (_PREP_MANIFEST_FILENAME, _DOCKING_MANIFEST_FILENAME):
        candidate = resolved_dir / fname
        if candidate.is_file():
            candidate.unlink()
            removed_local.append(fname)

    logs_dir = resolved_dir / SLURM_LOGS_DIRNAME
    if logs_dir.is_dir():
        shutil.rmtree(logs_dir)
        removed_local.append(f"{SLURM_LOGS_DIRNAME}/")

    for entry in sorted(resolved_dir.iterdir()):
        if entry.is_file() and entry.suffix == ".tmp":
            entry.unlink()
            removed_local.append(entry.name)

    removed_store_keys = 0
    cfg_path = resolved_dir / PROJECT_CONFIG_FILENAME
    if store is not None and cfg_path.is_file():
        proj_cfg = ConfigRepository.load_project_config(cfg_path)
        run_prefix = f"_runs/{proj_cfg.project_id}/"
        for key in store.list_keys(prefix=run_prefix):
            if store.delete(key):
                removed_store_keys += 1

    return ProjectCleanResult(
        removed_local_paths=tuple(removed_local),
        removed_store_keys=removed_store_keys,
    )


def query_slurm_queue(
    *,
    squeue_bin: str = "squeue",
    timeout_s: int = 15,
) -> SlurmQueueStatus:
    """Queries live Slurm `squeue` status gracefully without failing on non-Slurm hosts."""
    resolved_bin = shutil.which(squeue_bin)
    if resolved_bin is None:
        return SlurmQueueStatus(
            available=False,
            output="",
            error=f"squeue binary not found on this host ({squeue_bin})",
        )

    res = subprocess.run(
        [resolved_bin, "-o", "%.10i %.10P %.26j %.10u %.2t %.10M %.6D %R"],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        timeout=timeout_s,
        check=False,
    )
    if res.returncode != 0:
        stderr_txt = res.stderr.strip()
        err = stderr_txt if stderr_txt else f"squeue exited with code {res.returncode}"
        return SlurmQueueStatus(available=False, output="", error=err)
    return SlurmQueueStatus(available=True, output=res.stdout.rstrip())
