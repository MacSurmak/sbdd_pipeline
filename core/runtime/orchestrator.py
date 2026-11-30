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

import json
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

PLAN_FLAG_KEYS: Final[tuple[str, ...]] = (
    "plan",
    "states_plan",
    "heal_plan",
    "dock_plan",
    "redock_plan",
    "rescore_plan",
    "param_plan",
    "md_plan",
    "clean_plan",
    "metrics_plan",
    "cluster_plan",
    "extract_medoids_plan",
    "mmpbsa_plan",
)

STRING_PARAM_KEYS: Final[frozenset[str]] = frozenset(
    {
        "entry",
        "project_name",
        "outdir",
        "queue",
        "dock_run_name",
        "native_ligand",
        "benchmark_ligands",
        *PLAN_FLAG_KEYS,
    }
)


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


def _coerce_param_scalar(raw_val: str) -> str | int | float | bool:
    """Deterministically coerces CLI string tokens into typed JSON scalars for `-params-file`."""
    s = raw_val.strip()
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    unsigned = s[1:] if s.startswith("-") else s
    if unsigned.isdigit():
        return int(s)
    parts = unsigned.split(".")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return float(s)
    return s


def _materialize_params_file(
    entrypoint: str, extra_args: list[str], project_dir: Path
) -> Path:
    """
    Consolidates all orchestration routing (`entry`, `project_name`, `outdir`, `queue`)
    and Slurm hardware resource limits directly into the JSON plan file so Nextflow is
    invoked with `-params-file <plan.json>` and zero `--flag` CLI arguments.
    """
    parsed_params: ConfigDict = {"entry": entrypoint}
    i = 0
    while i < len(extra_args):
        token = extra_args[i]
        if token.startswith("--") and (i + 1) < len(extra_args):
            key = token[2:]
            raw_arg = extra_args[i + 1]
            parsed_params[key] = (
                raw_arg if key in STRING_PARAM_KEYS else _coerce_param_scalar(raw_arg)
            )
            i += 2
        else:
            i += 1

    target_plan_path: Path | None = None
    for pk in PLAN_FLAG_KEYS:
        if pk in parsed_params and isinstance(parsed_params[pk], str):
            cand = Path(str(parsed_params[pk])).resolve()
            if cand.exists():
                target_plan_path = cand
                break

    if target_plan_path is None:
        params_out_path = (project_dir / f"{entrypoint}.nf_params.json").resolve()
        params_out_path.write_text(
            json.dumps(parsed_params, indent=2), encoding="utf-8"
        )
        return params_out_path

    existing_raw = json.loads(target_plan_path.read_text(encoding="utf-8"))
    if isinstance(existing_raw, dict):
        merged_payload: ConfigDict = {}
        for k, v in existing_raw.items():
            merged_payload[k] = v
        for k, v in parsed_params.items():
            merged_payload[k] = v
    elif isinstance(existing_raw, list):
        merged_payload = dict(parsed_params)
        merged_payload["items"] = existing_raw
    else:
        raise ValueError(
            f"FATAL: Plan JSON {target_plan_path} must be a JSON object or array!"
        )

    params_out_path = target_plan_path.with_name(
        f"{target_plan_path.stem}.nf_params.json"
    ).resolve()
    params_out_path.write_text(
        json.dumps(merged_payload, indent=2), encoding="utf-8"
    )
    return params_out_path


def _resolve_entrypoint_session_id(
    scratch_base: Path, entrypoint: str, plan_name: str
) -> str | None:
    """
    Finds the most recent Nextflow session UUID for a specific plan or entrypoint
    in `.nextflow/history` so independent subcommands never clobber each other's `-resume` state.
    """
    history_file = scratch_base / ".nextflow" / "history"
    if not history_file.exists():
        return None
    plan_pat = re.compile(rf"(?:^|[/\\\s]){re.escape(plan_name)}(?:\s|$)")
    entry_pat = re.compile(rf"(?:^|\s)--entry\s+{re.escape(entrypoint)}(?:\s|$)")
    use_legacy_entry = not plan_name.endswith(".nf_params.json")
    lines = history_file.read_text(encoding="utf-8", errors="ignore").splitlines()
    for line in reversed(lines):
        parts = line.split("\t")
        if len(parts) >= 7 and (
            plan_pat.search(parts[6]) is not None
            or (use_legacy_entry and entry_pat.search(parts[6]) is not None)
        ):
            session_id = parts[5].strip()
            if (
                session_id
                and (scratch_base / ".nextflow" / "cache" / session_id).exists()
            ):
                return session_id
    return None


def _configure_nextflow_env(scratch_nxf_home: Path, env: dict[str, str]) -> None:
    """
    Configures isolated offline Nextflow runtime environment from local `~/.nextflow`,
    suppresses default/Tower plugin downloads, and forces JVM `FORK` launch mode.
    """
    home_nxf = Path.home() / ".nextflow"
    for subdir in ("framework", "plugins"):
        src = home_nxf / subdir
        dst = scratch_nxf_home / subdir
        if not src.exists() or dst.is_symlink():
            continue
        if dst.exists():
            if dst.is_dir() and any(dst.iterdir()):
                continue
            shutil.rmtree(dst)
        dst.symlink_to(src)

    plugins_src = home_nxf / "plugins"
    if plugins_src.exists():
        env["NXF_PLUGINS_DIR"] = str(plugins_src.resolve())

    env["NXF_PLUGINS_DEFAULT"] = "false"
    env["NXF_DISABLE_CHECK_LATEST"] = "true"
    for tower_key in (
        "TOWER_ACCESS_TOKEN",
        "TOWER_WORKSPACE_ID",
        "TOWER_API_ENDPOINT",
        "NXF_TOWER_ACCESS_TOKEN",
    ):
        env.pop(tower_key, None)

    fw_dir = scratch_nxf_home / "framework"
    if fw_dir.exists() and any(fw_dir.iterdir()):
        env["NXF_OFFLINE"] = "true"

    nxf_opts = env["NXF_OPTS"].strip() if "NXF_OPTS" in env else ""
    fork_flag = "-Djdk.lang.Process.launchMechanism=FORK"
    if fork_flag not in nxf_opts:
        env["NXF_OPTS"] = f"{nxf_opts} {fork_flag}".strip()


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
    using `-params-file <plan.json>` with zero `--flag` CLI arguments.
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

    params_file = _materialize_params_file(entrypoint, extra_args, project_dir)

    env = os.environ.copy()
    env["NXF_HOME"] = str(scratch_nxf_home.resolve())
    env["NXF_WORK"] = str(scratch_work.resolve())
    _configure_nextflow_env(scratch_nxf_home, env)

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
        "-params-file",
        str(params_file.resolve()),
    ]

    if resume:
        session_uuid = _resolve_entrypoint_session_id(
            scratch_base, entrypoint, params_file.name
        )
        if session_uuid:
            cmd.extend(["-resume", session_uuid])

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
