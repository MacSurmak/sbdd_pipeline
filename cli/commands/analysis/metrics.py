"""
=========================================================================================
MODULE: cli.commands.analysis.metrics
=========================================================================================
ARCHITECTURAL ROLE:
  CLI handler for `sbdd traj-metrics`. Dispatches RMSD, RMSF, and protein-ligand
  contact calculations on cleaned trajectories using an embedded JSON configuration
  plan and renders the summary via `cli.views.tables.render_md_metrics_table`.
=========================================================================================
"""

import json
from pathlib import Path
import sys
from typing import Final
from rich.console import Console
from cli.views.tables import render_md_metrics_table
from core.config import build_nextflow_args, load_project_configs
from core.config.schemas.analysis import build_metrics_config_dict
from core.db import get_session, query_trajectories
from core.runtime.orchestrator import execute_nextflow

console: Final[Console] = Console()


def run_metrics(
    systems: list[str] | None,
    target: str | None,
    traj_names: list[str] | None,
    urgent: bool,
    local: bool,
    resume: bool,
) -> None:
    """Calculates RMSD (Protein, Ligand, and Cofactors), RMSF, and Contacts on cleaned trajectories."""
    cwd = Path.cwd()
    session = get_session()
    trajs = query_trajectories(
        session, systems, target, traj_names, target_status="cleaned"
    )

    if not trajs:
        console.print(
            "[yellow]No cleaned trajectories found to analyze. Run 'sbdd traj-clean' first![/yellow]"
        )
        session.close()
        return

    plan_items: list[dict[str, str | int | list[str]]] = []
    for t in trajs:
        if not t.path_clean_xtc:
            continue

        clean_path = Path(t.path_clean_xtc)
        clean_dir = clean_path.parent
        ref_pdb = clean_dir / "complex_ref.pdb"

        if not ref_pdb.exists():
            session.close()
            console.print(
                f"[bold red]FATAL: Required topology {ref_pdb} does not exist! Run 'sbdd traj-clean'.[/bold red]"
            )
            sys.exit(1)

        sys_obj = t.system
        lig_code = (
            sys_obj.pose.substance.name
            if (sys_obj.pose and sys_obj.pose.substance)
            else ""
        )
        cofactors = [c.substance.name for c in sys_obj.cofactors if c.substance]
        metrics_dir = clean_dir.parent / "metrics"

        plan_items.append(
            {
                "name": t.name,
                "rec_id": sys_obj.name,
                "rep": t.replicate,
                "clean_xtc": str(clean_path.resolve()),
                "ref_pdb": str(ref_pdb.resolve()),
                "ligand": lig_code,
                "cofactors": cofactors,
                "metrics_dir": str(metrics_dir.resolve()),
            }
        )

    configs = load_project_configs(cwd)
    plan_payload = {
        "config": build_metrics_config_dict(configs),
        "items": plan_items,
    }
    plan_file = cwd / "metrics_plan.json"
    plan_file.write_text(json.dumps(plan_payload, indent=2), encoding="utf-8")

    console.print(
        f"[bold cyan]Computing metrics for {len(trajs)} clean trajectory(ies)...[/bold cyan]"
    )

    nf_args = build_nextflow_args(configs, cwd, entrypoint="md-analyze")
    nf_args.extend(["--metrics_plan", str(plan_file.resolve())])
    if urgent:
        nf_args.extend(["--queue", "urgent"])

    profile_name = "local" if local else "slurm"
    ret_code = execute_nextflow(
        "md-analyze",
        nf_args,
        cwd,
        profile=profile_name,
        resume=resume,
        auto_clean=False,
        configs=configs,
    )
    if ret_code != 0:
        session.close()
        console.print("[bold red]Nextflow metrics calculation failed.[/bold red]")
        sys.exit(ret_code)

    render_md_metrics_table(plan_items, cwd)
    session.close()
