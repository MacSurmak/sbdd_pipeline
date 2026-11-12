"""
=========================================================================================
MODULE: core.runtime.executor
=========================================================================================
ARCHITECTURAL ROLE & PROCESS ISOLATION CONTRACT:
  Centralizes all external binary execution (`run_isolated_cmd`), container wrapper
  resolution (`resolve_container_binary`), node-local scratch resolution
  (`resolve_node_scratch_dir`), and permanent storage path assertions
  (`assert_permanent_path`).

WHY THIS MODULE EXISTS:
  Previously, 7 different worker scripts implemented their own `run_cmd` / `run_gmx`
  wrappers around `subprocess.run`, and multiple modules duplicated `FORBIDDEN_SCRATCH_TOKENS`
  and `$SLURM_TMPDIR` checks. Consolidating them here guarantees:
    1. Every external binary invocation explicitly passes an isolated environment
       dictionary (`env`), a hard execution timeout (`timeout_s`), and `check=False`
       followed by deterministic exit-code inspection.
    2. Any non-zero exit code immediately prints the exact command, exit status,
       STDOUT, and STDERR to `sys.stderr` and terminates the worker (Fail-Fast Law).
    3. Ephemeral scratch paths (`/work/`, `.nextflow`, `/tmp/`, `slurm_tmp`) are
       mathematically blocked from entering permanent project deliverables or SQLite.
=========================================================================================
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Final

# Ephemeral path tokens that are strictly forbidden inside SQLite 3NF records
# and published project deliverables.
FORBIDDEN_SCRATCH_TOKENS: Final[tuple[str, ...]] = (
    "/work/",
    ".nextflow",
    "/tmp/",
    "slurm_tmp",
    "nfs_scratch",
    "nxf.",
)


def assert_permanent_path(path: Path | str, context: str) -> Path:
    """
    Absolute assertion barrier preventing ephemeral Nextflow or Slurm scratch paths
    from entering the CLI runtime, manifests, or SQLite 3NF database.
    """
    resolved = Path(path).resolve()
    p_str = str(resolved)
    for token in FORBIDDEN_SCRATCH_TOKENS:
        if token in p_str:
            raise ValueError(
                f"FATAL SCRATCH LEAKAGE DETECTED in {context}: '{p_str}' contains forbidden ephemeral token '{token}'! "
                "Only validated, permanent deliverables located in project storage may be persisted."
            )
    return resolved


def resolve_node_scratch_dir() -> Path:
    """
    Resolves the compute node's local scratch directory (`$SLURM_TMPDIR` when scheduled
    under Slurm, or `/tmp` in local mode) so heavy intermediate I/O never hits `/shared` NFS.
    """
    if "SLURM_TMPDIR" in os.environ and os.environ["SLURM_TMPDIR"].strip():
        scratch_p = Path(os.environ["SLURM_TMPDIR"].strip()).resolve()
        scratch_p.mkdir(parents=True, exist_ok=True)
        return scratch_p
    return Path("/tmp")


def resolve_container_binary(
    binary_name: str, container_fallback_path: str
) -> str:
    """
    Deterministically resolves a CLI binary or `/opt/containers/bin/<tool>` wrapper,
    raising `FileNotFoundError` immediately if neither exists.
    """
    found = shutil.which(binary_name)
    if found is not None:
        return found
    fallback_p = Path(container_fallback_path)
    if fallback_p.exists() and os.access(fallback_p, os.X_OK):
        return str(fallback_p)
    raise FileNotFoundError(
        f"FATAL: Required binary '{binary_name}' not found in PATH or at '{container_fallback_path}'!"
    )


def run_isolated_cmd(
    cmd: list[str],
    desc: str,
    timeout_s: int,
    env: dict[str, str] | None,
    input_text: str | None,
) -> subprocess.CompletedProcess[str]:
    """
    Executes an external binary command with strict environment and timeout isolation.
    Terminates immediately with full diagnostic STDOUT/STDERR if the process exits non-zero.
    """
    effective_env = env if env is not None else os.environ.copy()
    print(f"[{desc}] Exec: {' '.join(cmd)}", flush=True)
    res = subprocess.run(
        cmd,
        input=input_text,
        capture_output=True,
        text=True,
        env=effective_env,
        timeout=timeout_s,
        check=False,
    )
    if res.returncode != 0:
        print(
            f"FATAL: {desc} failed with exit code {res.returncode}!\n"
            f"Command: {' '.join(cmd)}\n"
            f"--- STDOUT ---\n{res.stdout}\n"
            f"--- STDERR ---\n{res.stderr}",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(res.returncode)
    return res
