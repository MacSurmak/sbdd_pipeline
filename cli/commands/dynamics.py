"""
File: cli/commands/dynamics.py
Description: CLI handler for 'sbdd md' using clean 3NF database schema.
Executes chunked MD and guarantees atomic registration of Trajectory records.
"""

import json
from pathlib import Path
import sys
from typing import Final
from rich.console import Console
from core.config import build_nextflow_args, load_project_configs, require_section
from core.config.schemas.md import build_dynamics_config_dict
from core.db import System, Target, Trajectory, get_session
from core.runtime.executor import assert_permanent_path
from core.runtime.grompp import parse_maxwarn_spec, print_grompp_audit_jsonl
from core.runtime.orchestrator import execute_nextflow

console: Final[Console] = Console()


def run_dynamics(
    systems: list[str] | None,
    target: str | None,
    urgent: bool,
    local: bool,
    resume: bool,
    maxwarn: str | None,
) -> None:
    """Executes chunked MD and guarantees atomic registration of Trajectory records."""
    cwd = Path.cwd()
    session = get_session()
    configs = load_project_configs(cwd)

    # 1. Resolve Systems needing simulation and calculate required top-up replicates
    md_cfg = require_section(configs, "md_simulation", "md.yaml")
    prod_cfg = require_section(md_cfg, "production", "md.yaml")
    for req_k in ("replicates", "total_time_ns"):
        if req_k not in prod_cfg or prod_cfg[req_k] is None:
            session.close()
            raise KeyError(
                f"FATAL: Missing required MD configuration parameter 'md_simulation.production.{req_k}' in md.yaml!"
            )
    reps_target = int(str(prod_cfg["replicates"]))
    total_duration_ns = float(str(prod_cfg["total_time_ns"]))

    query = session.query(System).filter_by(state="ready")
    if systems:
        query = query.filter(System.name.in_(systems))
    elif target:
        target_obj = session.query(Target).filter_by(name=target).first()
        if not target_obj:
            console.print(f"[bold red]FATAL: Target '{target}' not found.[/bold red]")
            sys.exit(1)
        query = query.filter_by(target_id=target_obj.id)

    candidate_systems = query.all()

    # Determine systems with missing active replicates (active = raw or cleaned)
    plan_list = []
    systems_to_run = []

    for s in candidate_systems:
        existing_trajs = session.query(Trajectory).filter_by(system_id=s.id).all()

        # Identify active existing replicates strictly from 3NF status column
        valid_reps = {
            t.replicate
            for t in existing_trajs
            if t.status in ["raw", "cleaned"]
        }

        # Calculate exact non-colliding replicate IDs needed to reach target
        missing_reps = [r for r in range(1, reps_target + 1) if r not in valid_reps]
        if not missing_reps:
            continue

        # Strict 3NF Fail-Fast: Dynamics requires fully parametrized topology
        if not s.path_gro or not s.path_top or not s.path_ndx:
            raise ValueError(
                f"FATAL: System '{s.name}' does not have prepared topology paths registered in 3NF database! "
                f"Entity must be parametrized cleanly via 'sbdd md-setup' before launching dynamics."
            )

        p_gro = Path(s.path_gro).resolve()
        p_top = Path(s.path_top).resolve()
        p_ndx = Path(s.path_ndx).resolve()

        for p in (p_gro, p_top, p_ndx):
            if not p.exists():
                raise FileNotFoundError(f"FATAL: Topology file missing on disk: {p}")

        # Strict Single Source of Truth: resolve all restraint files directly from DB
        env = s.environment_dict
        posre_files = (
            [str(x) for x in env["posre_files"]]
            if ("posre_files" in env and isinstance(env["posre_files"], list))
            else []
        )
        if not posre_files:
            raise ValueError(
                f"FATAL: No position restraint files found in DB for system '{s.name}'. "
                f"Was it setup with an older pipeline version?"
            )

        for f in posre_files:
            if not Path(f).exists():
                raise FileNotFoundError(
                    f"FATAL: Registered position restraint missing on disk: {f}"
                )

        systems_to_run.append((s, missing_reps))
        plan_list.append(
            {
                "id": s.name,
                "gro": str(p_gro),
                "top": str(p_top),
                "ndx": str(p_ndx),
                "posre_files": posre_files,
                "reps_to_run": missing_reps,
            }
        )

    if not plan_list:
        if candidate_systems:
            console.print(
                f"[bold green]✓ All {len(candidate_systems)} ready System(s) already have {reps_target} active replicates. Nothing to do![/bold green]"
            )
        else:
            console.print(
                "[yellow]No ready Systems found to simulate. Run 'sbdd prep' first.[/yellow]"
            )
        session.close()
        return

    total_missing_dispatched = sum(len(item["reps_to_run"]) for item in plan_list)
    max_reps_dispatch = max(len(item["reps_to_run"]) for item in plan_list)
    console.print(
        f"[bold cyan]Dispatching simulation to replenish replicates (Target: {reps_target}, Missing: {total_missing_dispatched})...[/bold cyan]"
    )

    # 2. Check MD protocol (Strict Fail-Fast: Zero Auto-Init)
    protocol_dir = cwd / "configs" / "md_protocol"
    protocol_file = protocol_dir / "protocol.txt"
    if not protocol_file.exists():
        session.close()
        raise FileNotFoundError(
            f"FATAL: MD protocol playlist not found at {protocol_file}. "
            "You must explicitly run 'sbdd md-init' to configure your simulation protocol before launching dynamics."
        )

    expected_dispatches: dict[tuple[str, int], int] = {
        (sys_obj.name, rep_idx): sys_obj.id
        for sys_obj, missing_reps in systems_to_run
        for rep_idx in missing_reps
    }
    session.close()

    valid_sys_names = {str(item["id"]) for item in plan_list}
    maxwarn_map = parse_maxwarn_spec(maxwarn, valid_sys_names)
    for item in plan_list:
        sys_id = str(item["id"])
        item["maxwarn"] = maxwarn_map[sys_id] if sys_id in maxwarn_map else 0

    if maxwarn_map:
        pairs = ", ".join(f"{k}={v}" for k, v in sorted(maxwarn_map.items()))
        console.print(
            f"[bold yellow]⚠ Explicit grompp --maxwarn overrides active: {pairs} "
            f"(all other systems strictly maxwarn=0)[/bold yellow]"
        )

    md_plan_payload = {
        "config": build_dynamics_config_dict(configs, cwd, max_reps_dispatch),
        "systems": plan_list,
    }
    plan_file = cwd / "md_plan.json"
    with open(plan_file, "w", encoding="utf-8") as f:
        json.dump(md_plan_payload, f, indent=2)

    receipt_file = cwd / "dynamics_receipt.tsv"
    receipt_file.unlink(missing_ok=True)
    grompp_audit_file = cwd / "grompp_audit.jsonl"
    grompp_audit_file.unlink(missing_ok=True)

    console.print(
        f"[bold cyan]Dispatched MD for {len(plan_list)} System(s): {[s['id'] for s in plan_list]}[/bold cyan]"
    )

    nf_args = build_nextflow_args(configs, cwd, entrypoint="dynamics")
    nf_args.extend(["--md_plan", str(plan_file.resolve())])

    if urgent:
        nf_args.extend(["--queue", "urgent"])

    profile_name = "local" if local else "slurm"

    ret_code = execute_nextflow(
        "dynamics",
        nf_args,
        cwd,
        profile=profile_name,
        resume=resume,
        auto_clean=False,
        configs=configs,
    )

    print_grompp_audit_jsonl(grompp_audit_file, console)

    if ret_code != 0:
        raise RuntimeError(
            f"FATAL: Nextflow MD simulation failed with exit code {ret_code}."
        )

    if not receipt_file.exists() or receipt_file.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Execution receipt {receipt_file} was not emitted by Nextflow!"
        )

    # 4. Atomic Registration of Trajectories strictly from dynamics_receipt.tsv
    session_post = get_session()
    registered_pairs: set[tuple[str, int]] = set()
    for raw_line in receipt_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) != 5:
            session_post.close()
            raise ValueError(
                f"FATAL: Corrupted line in {receipt_file} (expected 5 columns): '{line}'"
            )
        r_sys_name, r_rep_str, r_raw_dir, r_tpr, r_chunk1 = parts
        rep_idx = int(r_rep_str)
        pair_key = (r_sys_name, rep_idx)
        if pair_key not in expected_dispatches:
            session_post.close()
            raise KeyError(
                f"FATAL: Unexpected (system, replicate)={pair_key} in {receipt_file}!"
            )

        raw_dir_p = assert_permanent_path(r_raw_dir, f"MD Raw Dir {r_sys_name}_rep{rep_idx}")
        tpr_path = assert_permanent_path(r_tpr, f"MD TPR {r_sys_name}_rep{rep_idx}")
        first_chunk = assert_permanent_path(r_chunk1, f"MD Chunk1 {r_sys_name}_rep{rep_idx}")
        if not first_chunk.exists() or not tpr_path.exists():
            session_post.close()
            raise FileNotFoundError(
                f"FATAL: Published trajectory artifacts missing for {r_sys_name} replicate {rep_idx}: "
                f"{tpr_path}, {first_chunk}"
            )

        traj_name = f"{r_sys_name}_rep{rep_idx}"
        ex_t = session_post.query(Trajectory).filter_by(name=traj_name).first()
        if ex_t:
            ex_t.replicate = rep_idx
            ex_t.length_ns = total_duration_ns
            ex_t.raw_dir = str(raw_dir_p)
            ex_t.path_tpr = str(tpr_path)
            ex_t.path_clean_xtc = None
            ex_t.path_ref_pdb = None
            ex_t.status = "raw"
        else:
            new_traj = Trajectory(
                system_id=expected_dispatches[pair_key],
                name=traj_name,
                replicate=rep_idx,
                length_ns=total_duration_ns,
                raw_dir=str(raw_dir_p),
                path_tpr=str(tpr_path),
                status="raw",
            )
            session_post.add(new_traj)
        registered_pairs.add(pair_key)

    missing_pairs = sorted(set(expected_dispatches.keys()) - registered_pairs)
    if missing_pairs:
        session_post.close()
        raise RuntimeError(
            f"FATAL: {len(missing_pairs)} dispatched MD replicate(s) missing from {receipt_file}: {missing_pairs}"
        )

    registered_trajs = len(registered_pairs)
    session_post.commit()
    session_post.close()

    console.print(
        f"\n[bold green]✓ MD simulation completed! Registered {registered_trajs} Trajectory record(s) in DB.[/bold green]"
    )
    console.print(
        "[dim]Run 'sbdd traj-clean' to strip solvent and fix PBC for downstream analysis.[/dim]"
    )
