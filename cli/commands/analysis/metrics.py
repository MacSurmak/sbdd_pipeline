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
        session, systems, target, traj_names, target_statuses=("cleaned",)
    )

    if not trajs:
        console.print(
            "[yellow]No cleaned trajectories found to analyze. Run 'sbdd traj-clean' first![/yellow]"
        )
        session.close()
        return

    plan_items: list[dict[str, str | int | list[str]]] = []
    for t in trajs:
        if t.path_clean_xtc is None or t.path_ref_pdb is None:
            session.close()
            raise FileNotFoundError(
                f"FATAL: Cleaned trajectory '{t.name}' is missing path_clean_xtc or path_ref_pdb in 3NF DB!"
            )

        clean_path = Path(str(t.path_clean_xtc)).resolve()
        ref_pdb = Path(str(t.path_ref_pdb)).resolve()
        if not clean_path.exists() or not ref_pdb.exists():
            session.close()
            raise FileNotFoundError(
                f"FATAL: Required deliverables missing for '{t.name}': {clean_path}, {ref_pdb}! Run 'sbdd traj-clean'."
            )

        sys_obj = t.system
        lig_code = str(sys_obj.pose.res_name) if sys_obj.pose else ""
        cofactors = [str(c.res_name) for c in sys_obj.cofactors]
        metrics_dir = clean_path.parent.parent / "metrics"

        plan_items.append(
            {
                "name": str(t.name),
                "rec_id": str(sys_obj.name),
                "rep": int(str(t.replicate)),
                "clean_xtc": str(clean_path),
                "ref_pdb": str(ref_pdb),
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
        raise RuntimeError(
            f"FATAL: Nextflow metrics calculation failed with exit code {ret_code}."
        )

    render_md_metrics_table(plan_items, cwd)
    session.close()
