"""
File: cli/commands/rescore.py
Description: CLI handler for 'sbdd rescore': standalone Prime MM-GBSA and Consensus rescoring.
"""

import csv
import json
import sys
from pathlib import Path
from typing import Final
from rich.console import Console
import pandas as pd
from cli.views.tables import render_rescore_table
from core.config import load_project_configs
from core.config.schemas.docking import build_rescore_config_dict
from core.db import (
    DockedPose,
    DockingRun,
    ReceptorFrame,
    Substance,
    System,
    get_session,
)
from core.runtime.orchestrator import execute_nextflow

console: Final[Console] = Console()


def run_rescore(
    run_name: str | None,
    use_whitelist: bool,
    urgent: bool,
    local: bool,
    resume: bool,
) -> None:
    """Runs Prime MM-GBSA rescoring across all frames and engines of a designated DockingRun."""
    cwd = Path.cwd()
    session = get_session()

    if run_name and run_name.strip():
        dock_run = session.query(DockingRun).filter_by(name=run_name.strip()).first()
        if not dock_run:
            session.close()
            raise ValueError(
                f"FATAL: DockingRun '{run_name}' was not found in SQLite 3NF database!"
            )
    else:
        dock_run = (
            session.query(DockingRun).order_by(DockingRun.created_at.desc()).first()
        )
        if not dock_run:
            session.close()
            raise ValueError(
                "FATAL: No DockingRun records found in database! Run 'sbdd dock' or 'sbdd redock' first."
            )

    console.print(
        f"[bold cyan]Targeting DockingRun: '{dock_run.name}' (mode: {dock_run.mode})[/bold cyan]"
    )

    configs = load_project_configs(cwd)
    rescore_cfg = build_rescore_config_dict(configs)

    frame_ids = sorted(list({dp.receptor_frame_id for dp in dock_run.docked_poses}))
    if not frame_ids:
        session.close()
        raise ValueError(
            f"FATAL: DockingRun '{dock_run.name}' contains zero DockedPose records!"
        )

    tasks: list[dict[str, str]] = []
    dock_summary_files: set[str] = set()

    for dp in dock_run.docked_poses:
        p_sdf = Path(dp.path_sdf).resolve()
        if not p_sdf.exists():
            session.close()
            raise FileNotFoundError(
                f"FATAL: Registered DockedPose SDF missing on disk: {p_sdf}"
            )
        dock_summary_files.add(str(p_sdf))

    top_n_str = str(rescore_cfg["top_n"]).lower()
    ranking_csv_f = cwd / "reports" / "ranking.csv"
    whitelist_rows: list[dict[str, str]] = []

    if top_n_str != "all" and ranking_csv_f.exists():
        df_rank = pd.read_csv(ranking_csv_f)
        top_k = int(top_n_str)
        df_top = df_rank.head(top_k)
        for _, r in df_top.iterrows():
            t_title = (
                str(r["Title"]).strip()
                if "Title" in r and not pd.isna(r["Title"])
                else ""
            )
            t_frame = (
                str(r["Receptor"]).strip()
                if "Receptor" in r and not pd.isna(r["Receptor"])
                else (
                    str(r["Frame"]).strip()
                    if "Frame" in r and not pd.isna(r["Frame"])
                    else ""
                )
            )
            if t_title:
                whitelist_rows.append({"Title": t_title, "Frame": t_frame})

    whitelist_csv = cwd / "rescore_whitelist.csv"
    if whitelist_rows:
        with open(whitelist_csv, "w", encoding="utf-8", newline="") as wf:
            w = csv.DictWriter(wf, fieldnames=["Title", "Frame"])
            w.writeheader()
            w.writerows(whitelist_rows)

    for f_id in frame_ids:
        frame = session.query(ReceptorFrame).filter(ReceptorFrame.id == f_id).one()
        frame_poses = [
            dp for dp in dock_run.docked_poses if dp.receptor_frame_id == frame.id
        ]
        if not frame_poses:
            continue

        frame_dir = Path(frame_poses[0].path_sdf).resolve().parent
        rec_mae = (
            Path(frame.path_mae).resolve()
            if frame.path_mae
            else Path("NO_RECEPTOR")
        )

        pv_file = frame_dir / f"{frame.name}_dock_pv.maegz"
        if not pv_file.exists():
            pv_file = frame_dir / f"{frame.name}_dock_pv.mae"
        if not pv_file.exists():
            pv_file = frame_dir / f"{frame.name}_unidock_rescored.sdf"
        if not pv_file.exists():
            pv_file = frame_dir / f"{frame.name}_unidock_dock.sdf"
        if not pv_file.exists():
            pv_file = frame_dir / f"{frame.name}_dock.sdf"

        if not pv_file.exists() or pv_file.stat().st_size == 0:
            session.close()
            raise FileNotFoundError(
                f"FATAL: No valid docking poses deliverable found for frame '{frame.name}' in {frame_dir}!"
            )

        tasks.append(
            {
                "name": frame.name,
                "frame_name": frame.name,
                "poses_path": str(pv_file.resolve()),
                "receptor_mae": str(rec_mae.resolve()) if rec_mae.exists() else "",
            }
        )

        glide_csv = frame_dir / f"{frame.name}_dock.csv"
        if glide_csv.exists():
            dock_summary_files.add(str(glide_csv))

        if dock_run.mode == "self":
            for eng in ("glide", "unidock"):
                rmsd_csv = frame_dir / f"{frame.name}_{eng}_rmsd.csv"
                if rmsd_csv.exists():
                    dock_summary_files.add(str(rmsd_csv))

    native_ligand_name = ""
    for s in session.query(System).all():
        if s.pose and s.pose.origin == "crystal" and s.pose.substance:
            native_ligand_name = s.pose.substance.name
            break

    dock_plan_file = cwd / "dock_plan.json"
    if dock_plan_file.exists():
        dock_summary_files.add(str(dock_plan_file.resolve()))

    plan = {
        "config": rescore_cfg,
        "use_whitelist": bool(whitelist_rows and use_whitelist),
        "whitelist_path": (
            str(whitelist_csv.resolve()) if (whitelist_rows and use_whitelist) else ""
        ),
        "dock_summary_files": sorted(list(dock_summary_files)),
        "tasks": tasks,
    }

    plan_file = cwd / "rescore_plan.json"
    with open(plan_file, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)

    console.print(
        f"[bold cyan]Generated rescore_plan.json for DockingRun '{dock_run.name}' ({len(tasks)} frame(s), top_n: {rescore_cfg['top_n']})...[/bold cyan]"
    )

    nf_args = [
        "--rescore_plan",
        str(plan_file.resolve()),
        "--native_ligand",
        native_ligand_name,
    ]
    if urgent:
        nf_args.extend(["--queue", "urgent"])

    profile_name = "local" if local else "slurm"

    ret_code = execute_nextflow(
        "rescore",
        nf_args,
        cwd,
        profile=profile_name,
        resume=resume,
        auto_clean=False,
        configs=configs,
    )

    if ret_code != 0:
        session.close()
        console.print("[bold red]Nextflow MM-GBSA rescoring failed.[/bold red]")
        sys.exit(ret_code)

    receipt_file = cwd / "rescore_receipt.tsv"
    if not receipt_file.exists() or receipt_file.stat().st_size == 0:
        session.close()
        raise FileNotFoundError(
            f"FATAL: Execution receipt {receipt_file} was not generated by orchestrator. "
            "Database update aborted."
        )

    res_csv = cwd / "reports" / "ranking.csv"
    if not res_csv.exists() or res_csv.stat().st_size == 0:
        session.close()
        raise FileNotFoundError(
            f"FATAL: Consolidated ranking {res_csv} is missing. Process aborted."
        )

    with open(res_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_title = row.get("Title")
            raw_frame = (
                row.get("Receptor")
                if row.get("Receptor") is not None
                else row.get("Frame")
            )
            title = raw_title.strip() if raw_title else ""
            frame_name = raw_frame.strip() if raw_frame else ""
            if not title or not frame_name:
                continue

            mmgbsa_raw = row.get("MMGBSA")
            strain_raw = row.get("Lig_Strain")
            ult_raw = row.get("Ultimate_Score")

            mmgbsa_val = (
                float(mmgbsa_raw)
                if (mmgbsa_raw and mmgbsa_raw.lower() != "nan")
                else None
            )
            strain_val = (
                float(strain_raw)
                if (strain_raw and strain_raw.lower() != "nan")
                else None
            )
            ult_val = float(ult_raw) if (ult_raw and ult_raw.lower() != "nan") else None

            r_frame = session.query(ReceptorFrame).filter_by(name=frame_name).first()
            sub_obj = session.query(Substance).filter_by(name=title).first()
            if r_frame and sub_obj:
                matched_dps = (
                    session.query(DockedPose)
                    .filter_by(
                        docking_run_id=dock_run.id,
                        receptor_frame_id=r_frame.id,
                        substance_id=sub_obj.id,
                    )
                    .all()
                )
                for dp in matched_dps:
                    if mmgbsa_val is not None:
                        dp.mmgbsa_dg_bind = mmgbsa_val
                    if strain_val is not None:
                        dp.lig_strain_energy = strain_val
                    if ult_val is not None:
                        dp.consensus_score = ult_val

    session.commit()
    session.close()

    render_rescore_table(res_csv)
    console.print(
        "\n[bold green]✓ Prime MM-GBSA rescoring completed and synchronized with SQLite database![/bold green]\n"
    )
