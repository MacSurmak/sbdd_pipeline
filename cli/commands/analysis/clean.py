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
from typing import Final
from rich.console import Console
from core.config import build_nextflow_args, load_project_configs
from core.config.schemas.analysis import build_clean_config_dict
from core.db import Trajectory, get_session, query_trajectories
from core.runtime.executor import assert_permanent_path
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
    Synchronizes SQLite strictly from `clean_receipt.tsv` (Plan & Receipt protocol).
    """
    cwd = Path.cwd()
    session = get_session()
    configs = load_project_configs(cwd)
    req_statuses: tuple[str, ...] = ("raw",) if resume else ("raw", "cleaned")
    trajs = query_trajectories(
        session, systems, target, traj_names, target_statuses=req_statuses
    )

    if not trajs:
        console.print(
            "[bold green]✓ All trajectories are already cleaned! Nothing to do.[/bold green]"
        )
        session.close()
        return

    clean_cfg = build_clean_config_dict(configs)
    chunk_ns = float(str(clean_cfg["chunk_size_ns"]))

    plan_items: list[dict[str, str | int | list[str]]] = []
    expected_names: set[str] = set()
    for t in trajs:
        raw_dir = Path(str(t.raw_dir)).resolve()
        expected_chunks = max(1, int(math.ceil(float(str(t.length_ns)) / chunk_ns)))
        chunks = [raw_dir / f"md_{i}.xtc" for i in range(1, expected_chunks + 1)]

        clean_dir = raw_dir.parent / "clean"
        lig_code = str(t.system.pose.res_name) if (t.system and t.system.pose) else ""
        if (
            not t.system
            or not t.system.path_dry_prmtop
            or not Path(str(t.system.path_dry_prmtop)).exists()
        ):
            session.close()
            raise FileNotFoundError(
                f"FATAL: System '{t.system.name if t.system else t.name}' is missing dry topology (path_dry_prmtop)! "
                "Run 'sbdd md-setup --force' to generate topological metadata."
            )
        dry_top_str = str(Path(str(t.system.path_dry_prmtop)).resolve())
        t_name_str = str(t.name)
        expected_names.add(t_name_str)
        plan_items.append(
            {
                "name": t_name_str,
                "rec_id": str(t.system.name),
                "rep": int(str(t.replicate)),
                "xtcs": [str(c.resolve()) for c in chunks],
                "tpr": str(Path(str(t.path_tpr)).resolve()),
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

    receipt_file = cwd / "clean_receipt.tsv"
    receipt_file.unlink(missing_ok=True)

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
        raise RuntimeError(
            f"FATAL: Nextflow trajectory cleaning failed with exit code {ret_code}."
        )

    if not receipt_file.exists() or receipt_file.stat().st_size == 0:
        session.close()
        raise FileNotFoundError(
            f"FATAL: Execution receipt {receipt_file} was not emitted by Nextflow!"
        )

    updated_names: set[str] = set()
    for raw_line in receipt_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) != 4:
            session.close()
            raise ValueError(
                f"FATAL: Corrupted line in {receipt_file} (expected 4 columns): '{line}'"
            )
        t_name, r_xtc, r_pdb, r_ndx = parts
        clean_xtc = assert_permanent_path(r_xtc, f"Cleaned XTC {t_name}")
        ref_struct = assert_permanent_path(r_pdb, f"Reference PDB {t_name}")
        clean_ndx = assert_permanent_path(r_ndx, f"Clean NDX {t_name}")
        for deliverable in (clean_xtc, ref_struct, clean_ndx):
            if not deliverable.exists() or deliverable.stat().st_size == 0:
                session.close()
                raise FileNotFoundError(
                    f"FATAL: Published cleaning deliverable missing or empty for '{t_name}': {deliverable}"
                )

        t_obj = session.query(Trajectory).filter_by(name=t_name).first()
        if not t_obj:
            session.close()
            raise KeyError(
                f"FATAL: Trajectory '{t_name}' from {receipt_file} not found in SQLite database!"
            )
        setattr(t_obj, "path_clean_xtc", str(clean_xtc))
        setattr(t_obj, "path_ref_pdb", str(ref_struct))
        setattr(t_obj, "status", "cleaned")
        updated_names.add(t_name)

    missing_names = sorted(expected_names - updated_names)
    if missing_names:
        session.close()
        raise RuntimeError(
            f"FATAL: {len(missing_names)} planned trajectory(ies) missing from {receipt_file}: {missing_names}"
        )

    session.commit()
    session.close()

    console.print(
        f"\n[bold green]✓ Successfully cleaned {len(updated_names)} trajectory(ies) without raw file duplication![/bold green]"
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
        session.close()
        raise ValueError(
            f"FATAL: Trajectory '{trajectory}' not found in database."
        )

    new_status = status
    if disable:
        new_status = "disabled"
    elif enable:
        new_status = "cleaned" if t_obj.path_clean_xtc is not None else "raw"

    old_status = str(t_obj.status)
    setattr(t_obj, "status", new_status)
    session.commit()
    session.close()

    console.print(
        f"[bold green]✓ Updated trajectory '{trajectory}': status '{old_status}' -> '{new_status}'[/bold green]"
    )
    if new_status in ("drifted", "disabled"):
        console.print(
            "[yellow]Trajectory is now excluded from clustering. 'sbdd md' will detect missing replicates.[/yellow]"
        )
