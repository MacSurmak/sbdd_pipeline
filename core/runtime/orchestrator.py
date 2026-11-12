"""
=========================================================================================
MODULE: core.runtime.orchestrator
=========================================================================================
ARCHITECTURAL ROLE & PLAN-AND-RECEIPT LIFECYCLE:
  Manages the execution boundary between the Python CLI on the master node and the
  Nextflow DSL2 orchestrator dispatching jobs to Slurm GPU/CPU nodes.

KEY ARCHITECTURAL INVARIANTS:
  1. Scratch Isolation (`/shared/work/<project>`): Nextflow's `.nextflow` cache and `work/`
     staging directories are strictly isolated inside `/shared/work/<project_name>`,
     leaving the project deliverable directory clean of intermediate clutter.
  2. Per-Entrypoint Session Resumption: `_resolve_entrypoint_session_id` inspects
     `.nextflow/history` for the most recent UUID of the specific `--entry <workflow>`
     so that running `sbdd dock` after `sbdd prep` never invalidates `prep`'s cache.
=========================================================================================
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Final
from rich.console import Console
from core.db.session import FRAMEWORK_DIR

type ConfigValue = (
    str | int | float | bool | None | list[ConfigValue] | dict[str, ConfigValue]
)
type ConfigDict = dict[str, ConfigValue]

console: Final[Console] = Console()


def clean_shared_scratch(workdir: str, verbose: bool) -> None:
    """Safely purges the project's ephemeral Nextflow scratch workspace on `/shared/work`."""
    scratch_dir = Path(workdir)
    if scratch_dir.exists():
        if verbose:
            console.print(
                f"[yellow]Cleaning temporary files in {scratch_dir}...[/yellow]"
            )
        shutil.rmtree(scratch_dir)
        if verbose:
            console.print(f"[green]Successfully cleaned {scratch_dir}[/green]")
    elif verbose:
        console.print(f"[dim]No scratch directory found at {scratch_dir}[/dim]")


def _resolve_entrypoint_session_id(
    scratch_base: Path, entrypoint: str
) -> str | None:
    """
    Finds the most recent Nextflow session UUID for a specific `--entry <workflow>`
    in `.nextflow/history` so independent subcommands never clobber each other's `-resume` state.
    """
    history_file = scratch_base / ".nextflow" / "history"
    if not history_file.exists():
        return None
    target_token = f"--entry {entrypoint}"
    lines = history_file.read_text(encoding="utf-8", errors="ignore").splitlines()
    for line in reversed(lines):
        parts = line.split("\t")
        if len(parts) >= 7 and target_token in parts[6]:
            session_id = parts[5].strip()
            if (
                session_id
                and (scratch_base / ".nextflow" / "cache" / session_id).exists()
            ):
                return session_id
    return None


def execute_nextflow(
    entrypoint: str,
    extra_args: list[str],
    project_dir: Path,
    profile: str,
    resume: bool,
    auto_clean: bool,
    configs: ConfigDict | None,
) -> int:
    """
    Invokes the Nextflow DSL2 orchestrator from the immutable `FRAMEWORK_DIR` source tree
    with isolated `NXF_HOME` and `NXF_WORK` environment variables.
    """
    target_main = FRAMEWORK_DIR / "main.nf"

    project_name = project_dir.name
    if "--project_name" in extra_args:
        idx = extra_args.index("--project_name")
        if idx + 1 < len(extra_args):
            project_name = extra_args[idx + 1]

    default_scratch = f"/shared/work/{project_name}"
    scratch_base_str = default_scratch
    if (
        configs is not None
        and "project" in configs
        and isinstance(configs["project"], dict)
    ):
        proj_cfg = configs["project"]
        if (
            "workdir" in proj_cfg
            and proj_cfg["workdir"] is not None
            and str(proj_cfg["workdir"]).strip()
        ):
            scratch_base_str = str(proj_cfg["workdir"]).strip()

    scratch_base = Path(scratch_base_str)
    scratch_nxf_home = scratch_base / ".nextflow"
    scratch_work = scratch_base / "work"
    scratch_nxf_home.mkdir(parents=True, exist_ok=True)
    scratch_work.mkdir(parents=True, exist_ok=True)

    reports_dir = project_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    log_file = reports_dir / f"nextflow_{entrypoint}.log"

    env = os.environ.copy()
    env["NXF_HOME"] = str(scratch_nxf_home.resolve())
    env["NXF_WORK"] = str(scratch_work.resolve())

    cmd = [
        "nextflow",
        "-log",
        str(log_file.resolve()),
        "run",
        str(target_main.resolve()),
        "-work-dir",
        str(scratch_work.resolve()),
        "-profile",
        profile,
        "--entry",
        entrypoint,
    ]

    if resume:
        session_uuid = _resolve_entrypoint_session_id(scratch_base, entrypoint)
        if session_uuid:
            cmd.extend(["-resume", session_uuid])
        else:
            cmd.append("-resume")

    cmd.extend(extra_args)

    console.rule(
        f"[bold cyan]Nextflow Orchestrator: {entrypoint.upper()} ({profile.upper()})[/bold cyan]"
    )
    console.print(f"[dim]Project Scratch: {scratch_base}[/dim]")
    console.print(f"[dim]Deliverables:    {project_dir.resolve()}[/dim]")
    console.print(f"[bold blue]Command:[/bold blue] {' '.join(cmd)}\n")

    res = subprocess.run(
        cmd,
        cwd=scratch_base,
        env=env,
        timeout=864000,
        check=False,
    )
    ret = res.returncode

    if ret == 0:
        console.print(
            f"\n[bold green]✓ Subworkflow '{entrypoint}' finished successfully![/bold green]"
        )
        if auto_clean:
            clean_shared_scratch(str(scratch_base), verbose=True)
        return 0

    console.print(f"\n[bold red]✗ Nextflow failed with exit code {ret}[/bold red]")

    failed_dirs: list[str] = []
    if log_file.exists():
        log_text = log_file.read_text(encoding="utf-8", errors="ignore")
        for m in re.findall(r"Work dir:\s*\n\s*(\S+)", log_text):
            clean_dir = m.strip()
            if clean_dir and clean_dir not in failed_dirs:
                failed_dirs.append(clean_dir)

    target_scope = (
        ", ".join(failed_dirs)
        if (failed_dirs and len(failed_dirs) <= 2)
        else (
            f"{failed_dirs[0]} (and {len(failed_dirs) - 1} more)"
            if failed_dirs
            else str(scratch_work)
        )
    )

    console.print(
        f"[dim]Note: Task working directory ({target_scope}) contains strictly Nextflow orchestration\n"
        f"      metadata and scripts (.command.sh, .command.run, .command.err, .command.log).\n"
        f"      Intermediate calculation files and logs NEVER reside here;\n"
        f"      computations execute exclusively in node-local scratch ($SLURM_TMPDIR) and are purged upon exit.[/dim]"
    )
    console.print(
        f"[yellow]Scratch directory {scratch_base} preserved for '-resume'.[/yellow]"
    )
    return ret
