"""
File: cli/commands/project.py
Description: Project initialization, monitoring, and cleaning utilities.
"""

import os
from pathlib import Path
import random
import shutil
import string
import subprocess
import sys
from typing import Final
from rich.console import Console
from core.config import EXPECTED_CONFIG_FILES, load_project_configs
from core.db import FRAMEWORK_DIR, init_db
from core.runtime.orchestrator import clean_shared_scratch
from workers.gromacs.mdp import generate_mdp_protocol

console: Final[Console] = Console()


def run_init(
    directory: str, name: str | None, force: bool
) -> None:
    target_dir = Path(directory).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    config_dir = target_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)

    project_name = name
    if not project_name:
        suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=6))
        project_name = f"SBDD_{suffix}"

    src_configs = FRAMEWORK_DIR / "assets" / "configs"
    if src_configs.exists():
        for cfg_name in EXPECTED_CONFIG_FILES:
            f = src_configs / cfg_name
            if not f.exists():
                continue
            dest = config_dir / f.name
            if not dest.exists() or force:
                if f.name == "project.yaml":
                    content = f.read_text(encoding="utf-8")
                    content = content.replace(
                        'name: "SBDD_Project"', f'name: "{project_name}"'
                    )
                    dest.write_text(content, encoding="utf-8")
                else:
                    shutil.copy(f, dest)

    init_db(db_path=target_dir / "sbdd_state.db", create_if_missing=True)

    console.print(
        f"[bold green]✓ Project '{project_name}' initialized at: {target_dir}[/bold green]"
    )
    console.print(f"[cyan]Configurations created in:[/cyan] {config_dir}")
    console.print("\n[bold]Next steps:[/bold]")
    console.print(
        "  1. Copy your structures (.cif or .pdb) into the project directory."
    )
    console.print("  2. Edit configs/manifest.yaml to describe your targets.")
    console.print("  3. Review configurations (e.g., md.yaml, gnina.yaml).")
    console.print(
        "  4. Run [bold cyan]sbdd prep[/bold cyan] to standardize the structures!\n"
    )


def run_status() -> None:
    console.rule("[bold cyan]Cluster & Slurm Status[/bold cyan]")
    res = subprocess.run(
        ["squeue", "-o", "%.10i %.10P %.26j %.10u %.2t %.10M %.6D %R"],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        timeout=30,
        check=False,
    )
    if res.returncode == 0:
        console.print(res.stdout)
    else:
        console.print(f"[red]Could not query Slurm squeue: {res.stderr}[/red]")

    log_f = Path.cwd() / ".nextflow.log"
    if log_f.exists():
        console.rule("[bold cyan]Recent Nextflow Activity[/bold cyan]")
        tail = subprocess.run(
            ["tail", "-n", "15", str(log_f)],
            capture_output=True,
            text=True,
            env=os.environ.copy(),
            timeout=30,
            check=False,
        )
        console.print(tail.stdout)


def run_md_init() -> None:
    cwd = Path.cwd()
    configs = load_project_configs(cwd)
    md_dir = cwd / "configs" / "md_protocol"
    md_dir.mkdir(parents=True, exist_ok=True)

    mem_cfg = (
        configs["membrane"]
        if ("membrane" in configs and isinstance(configs["membrane"], dict))
        else {}
    )
    is_mem = bool(mem_cfg["enabled"]) if "enabled" in mem_cfg else False
    tpl_dir = FRAMEWORK_DIR / "assets" / "mdp"

    if (
        "md_simulation" not in configs
        or not isinstance(configs["md_simulation"], dict)
    ):
        console.print(
            "[bold red]FATAL: Missing 'md_simulation' section in configs/md.yaml![/bold red]"
        )
        sys.exit(1)
    md_cfg = configs["md_simulation"]
    if (
        "production" not in md_cfg
        or not isinstance(md_cfg["production"], dict)
    ):
        console.print(
            "[bold red]FATAL: Missing 'md_simulation.production' section in configs/md.yaml![/bold red]"
        )
        sys.exit(1)
    prod = md_cfg["production"]
    if "temperature" not in prod or prod["temperature"] is None:
        console.print(
            "[bold red]FATAL: Missing 'md_simulation.production.temperature' in configs/md.yaml![/bold red]"
        )
        sys.exit(1)
    temp_val = prod["temperature"]

    sys_build = (
        md_cfg["system_build"]
        if ("system_build" in md_cfg and isinstance(md_cfg["system_build"], dict))
        else {}
    )
    for req_sys_key in ("hmr", "hmr_mass", "disp_corr", "restraint_forces"):
        if req_sys_key not in sys_build or sys_build[req_sys_key] is None:
            console.print(
                f"[bold red]FATAL: Missing 'md_simulation.system_build.{req_sys_key}' in configs/md.yaml![/bold red]"
            )
            sys.exit(1)

    rf_raw = sys_build["restraint_forces"]
    if not isinstance(rf_raw, list) or not rf_raw:
        console.print(
            "[bold red]FATAL: 'md_simulation.system_build.restraint_forces' must be a non-empty list in configs/md.yaml![/bold red]"
        )
        sys.exit(1)
    restraint_forces = [int(float(str(x))) for x in rf_raw]

    for req_prod_key in (
        "chunk_size_ns",
        "dt_ps",
        "lincs_order",
        "lincs_iter",
        "nstlist",
        "verlet_buffer_tolerance",
        "tau_t",
        "compressibility",
        "tau_p",
        "restraints_fc",
    ):
        if req_prod_key not in prod or prod[req_prod_key] is None:
            raise ValueError(
                f"FATAL: Missing 'md_simulation.production.{req_prod_key}' in configs/md.yaml!"
            )

    nstlist_val = int(str(prod["nstlist"]))
    if nstlist_val <= 0:
        raise ValueError(
            "FATAL: 'md_simulation.production.nstlist' must be a positive integer!"
        )

    if float(str(prod["dt_ps"])) > 0.0025 and not bool(sys_build["hmr"]):
        raise ValueError(
            "FATAL: Timestep dt_ps > 0.0025 ps requires 'md_simulation.system_build.hmr: true' in configs/md.yaml!"
        )

    prod_fc_str = str(prod["restraints_fc"])
    generate_mdp_protocol(
        templates_dir=tpl_dir,
        outdir=md_dir,
        is_membrane=is_mem,
        temperature=float(str(temp_val)),
        chunk_ns=float(str(prod["chunk_size_ns"])),
        dt_ps=str(prod["dt_ps"]),
        nstlist=nstlist_val,
        verlet_buffer_tol=str(prod["verlet_buffer_tolerance"]),
        tau_t=str(prod["tau_t"]),
        compressibility_val=str(prod["compressibility"]),
        tau_p=str(prod["tau_p"]),
        disp_corr_val=str(sys_build["disp_corr"]),
        lincs_order=int(str(prod["lincs_order"])),
        lincs_iter=int(str(prod["lincs_iter"])),
        restraint_forces=restraint_forces,
        prod_restraints_fc=prod_fc_str,
    )

    console.print(
        f"[bold green]✓ MD Protocol initialized from assets/mdp into {md_dir}[/bold green]"
    )
    console.print(
        "[dim]You can now edit the generated .mdp files or reorder protocol.txt before running MD.[/dim]"
    )


def run_clean() -> None:
    cwd = Path.cwd()
    configs = load_project_configs(cwd)
    if (
        "project" not in configs
        or not isinstance(configs["project"], dict)
        or "name" not in configs["project"]
        or not configs["project"]["name"]
    ):
        raise ValueError("FATAL: 'project.name' is required in configs/project.yaml!")
    proj_cfg = configs["project"]
    proj_name = str(proj_cfg["name"])
    workdir = (
        str(proj_cfg["workdir"])
        if ("workdir" in proj_cfg and proj_cfg["workdir"])
        else f"/shared/work/{proj_name}"
    )
    clean_shared_scratch(workdir, verbose=True)
