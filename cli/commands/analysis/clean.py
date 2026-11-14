"""
=========================================================================================
MODULE: cli.commands.analysis.clean
=========================================================================================
ARCHITECTURAL ROLE:
  CLI handlers for trajectory PBC repair & solvent stripping (`sbdd traj-clean`),
  trajectory quality-control status flagging (`sbdd traj-flag`), and standalone
  trajectory analysis (`sbdd md-analyze`).
=========================================================================================
"""

import json
import math
from pathlib import Path
import sys
from typing import Final
from rich.console import Console
from core.config import build_nextflow_args, load_project_configs
from core.config.schemas.analysis import build_clean_config_dict
from core.db import Trajectory, get_session, query_trajectories
from core.runtime.orchestrator import execute_nextflow

console: Final[Console] = Console()


def run_clean_traj(
    systems: list[str] | None,
    target: str | None,
    traj_names: list[str] | None,
    urgent: bool,
    local: bool,
    resume: bool,
) -> None:
    """
    Cleans raw trajectories (PBC whole -> center -> rot+trans fit -> solvent strip)
    inside node-local `$SLURM_TMPDIR` without duplicating raw files on `/shared`.
    """
    cwd = Path.cwd()
    session = get_session()
    configs = load_project_configs(cwd)
    req_status = "raw" if resume else ""
    trajs = query_trajectories(
        session, systems, target, traj_names, target_status=req_status
    )

    if not trajs:
        console.print(
            "[bold green]✓ All trajectories are already cleaned! Nothing to do.[/bold green]"
        )
        session.close()
        return

    clean_cfg = build_clean_config_dict(configs)
    chunk_ns = float(str(clean_cfg["chunk_size_ns"]))

    plan_items = []
    for t in trajs:
        raw_dir = Path(t.raw_dir).resolve()
        expected_chunks = max(1, int(math.ceil(t.length_ns / chunk_ns)))
        chunks = [raw_dir / f"md_{i}.xtc" for i in range(1, expected_chunks + 1)]

        clean_dir = raw_dir.parent / "clean"
        lig_code = t.system.pose.res_name if (t.system and t.system.pose) else ""
        if (
            not t.system
            or not t.system.path_dry_prmtop
            or not Path(t.system.path_dry_prmtop).exists()
        ):
            session.close()
            raise FileNotFoundError(
                f"FATAL: System '{t.system.name if t.system else t.name}' is missing dry topology (path_dry_prmtop)! "
                "Run 'sbdd md-setup --force' to generate topological metadata."
            )
        dry_top_str = str(Path(t.system.path_dry_prmtop).resolve())
        plan_items.append(
            {
                "name": t.name,
                "rec_id": t.system.name,
                "rep": t.replicate,
                "xtcs": [str(c.resolve()) for c in chunks],
                "tpr": str(Path(t.path_tpr).resolve()),
                "dry_top": dry_top_str,
                "ligand": lig_code,
                "clean_dir": str(clean_dir.resolve()),
            }
        )

    plan_payload = {
        "config": clean_cfg,
        "items": plan_items,
    }
    plan_file = cwd / "clean_plan.json"
    plan_file.write_text(json.dumps(plan_payload, indent=2), encoding="utf-8")

    console.print(
        f"[bold cyan]Cleaning {len(trajs)} trajectory(ies) (Stream merge in worker scratch -> Fit -> Strip)...[/bold cyan]"
    )
    nf_args = build_nextflow_args(configs, cwd, entrypoint="md-analyze")
    nf_args.extend(["--clean_plan", str(plan_file.resolve())])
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
        console.print("[bold red]Nextflow trajectory cleaning failed.[/bold red]")
        sys.exit(ret_code)

    for item in plan_items:
        clean_dir = Path(str(item["clean_dir"]))
        clean_xtc = clean_dir / "trajectory_clean.xtc"
        ref_struct = clean_dir / "complex_ref.pdb"

        if clean_xtc.exists() and ref_struct.exists():
            t_obj = (
                session.query(Trajectory).filter_by(name=str(item["name"])).first()
            )
            if t_obj:
                t_obj.path_clean_xtc = str(clean_xtc.resolve())
                t_obj.path_ref_pdb = str(ref_struct.resolve())
                t_obj.status = "cleaned"

    session.commit()
    session.close()

    console.print(
        f"\n[bold green]✓ Successfully cleaned {len(trajs)} trajectory(ies) without raw file duplication![/bold green]"
    )


def run_flag_traj(
    trajectory: str,
    status: str,
    disable: bool,
    enable: bool,
) -> None:
    """Marks a trajectory as drifted, disabled, or cleaned to control inclusion in analysis."""
    session = get_session()
    t_obj = session.query(Trajectory).filter_by(name=trajectory).first()

    if not t_obj:
        console.print(
            f"[bold red]FATAL: Trajectory '{trajectory}' not found in database.[/bold red]"
        )
        session.close()
        sys.exit(1)

    new_status = status
    if disable:
        new_status = "disabled"
    elif enable:
        new_status = "cleaned" if t_obj.path_clean_xtc else "raw"

    old_status = t_obj.status
    t_obj.status = new_status
    session.commit()
    session.close()

    console.print(
        f"[bold green]✓ Updated trajectory '{trajectory}': status '{old_status}' -> '{new_status}'[/bold green]"
    )
    if new_status in ("drifted", "disabled"):
        console.print(
            "[yellow]Trajectory is now excluded from clustering. 'sbdd md' will detect missing replicates.[/yellow]"
        )


def run_md_analyze(
    traj: str | None,
    tpr: str | None,
    topol: str | None,
    ndx: str | None,
    urgent: bool,
    local: bool,
    resume: bool,
    clean_scratch: bool,
) -> None:
    """Runs standalone trajectory PBC fix, metrics, and MM-PBSA."""
    cwd = Path.cwd()
    configs = load_project_configs(cwd)
    nf_args = build_nextflow_args(configs, cwd, entrypoint="md-analyze")

    if traj:
        nf_args.extend(["--traj", str(Path(traj).resolve())])
    if tpr:
        nf_args.extend(["--tpr", str(Path(tpr).resolve())])
    if topol:
        nf_args.extend(["--topol", str(Path(topol).resolve())])
    if ndx:
        nf_args.extend(["--ndx", str(Path(ndx).resolve())])
    if urgent:
        nf_args.extend(["--queue", "urgent"])

    profile_name = "local" if local else "slurm"
    ret_code = execute_nextflow(
        "md-analyze",
        nf_args,
        cwd,
        profile=profile_name,
        resume=resume,
        auto_clean=clean_scratch,
        configs=configs,
    )
    if ret_code != 0:
        console.print("[bold red]Nextflow md-analyze failed.[/bold red]")
        sys.exit(ret_code)
