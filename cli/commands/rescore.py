"""
=========================================================================================
MODULE: cli.commands.rescore
=========================================================================================
ARCHITECTURAL ROLE & 3NF SSOT INVARIANTS:
  Orchestrates universal Prime MM-GBSA rescoring across any 3NF `DockingRun` (`matrix`
  screening or `self` redocking) and any sampling engine (`unidock`, `glide`, or both):
    1. Queries `DockedPose` entities directly from the 3NF SQLite database (Law I.4:
       never guesses filenames or scans directories on disk).
    2. Ranks substances per receptor frame according to `rescore.ranking_metric` from
       `configs/project.yaml`, selects the top `rescore.top_n` substances, and collects
       either the best pose per engine (`poses_per_substance == "best"`) or all modes
       per engine (`poses_per_substance == "all"`).
    3. Writes a deterministic per-frame JSON specification (`<frame>_rescore_spec.json`)
       mapping each `DockedPose.id` surrogate primary key to its exact `(substance_name,
       mode_index, source_sdf)` and holo receptor components (`receptor_mae` + structural
       `cofactor_maes`).
    4. Dispatches Nextflow via `-params-file rescore_plan.json` (zero CLI flags).
    5. Parses `rescore_receipt.tsv` and updates `DockedPose.mmgbsa_dg_bind` and
       `DockedPose.lig_strain_energy` bijectively by surrogate primary key `DockedPose.id`.
=========================================================================================
"""

import csv
import json
import math
from pathlib import Path
import sys
from typing import Final
from rich.console import Console
from cli.views.tables import render_rescore_table
from core.config import build_nextflow_args, load_project_configs
from core.config.schemas.docking import build_rescore_config_dict
from core.db import (
    DockedPose,
    DockingRun,
    ReceptorFrame,
    get_session,
    resolve_frame_structural_poses,
)
from core.runtime.executor import assert_permanent_path
from core.runtime.orchestrator import execute_nextflow

console: Final[Console] = Console()


def _score_pose_for_ranking(dp: DockedPose, metric: str) -> float:
    """
    Computes a unified ascending sort key (lower is better) for a `DockedPose` record
    according to `rescore.ranking_metric`.
    """
    if metric == "ultimate_score":
        if dp.consensus_score is not None and math.isfinite(dp.consensus_score):
            return -float(dp.consensus_score)
        if dp.insitu_rmsd is not None and math.isfinite(dp.insitu_rmsd):
            return float(dp.insitu_rmsd)
        if dp.vina_affinity is not None and math.isfinite(dp.vina_affinity):
            return float(dp.vina_affinity)
        if dp.glide_score is not None and math.isfinite(dp.glide_score):
            return float(dp.glide_score)
        return float("inf")
    if metric == "unidock_vina":
        return (
            float(dp.vina_affinity)
            if (dp.vina_affinity is not None and math.isfinite(dp.vina_affinity))
            else float("inf")
        )
    if metric == "glide":
        return (
            float(dp.glide_score)
            if (dp.glide_score is not None and math.isfinite(dp.glide_score))
            else float("inf")
        )
    if metric == "cnn_affinity":
        return (
            -float(dp.cnn_affinity)
            if (dp.cnn_affinity is not None and math.isfinite(dp.cnn_affinity))
            else float("inf")
        )
    if metric == "cnn_score":
        return (
            -float(dp.cnn_score)
            if (dp.cnn_score is not None and math.isfinite(dp.cnn_score))
            else float("inf")
        )
    return float("inf")


def _select_frame_poses_for_rescore(
    frame_poses: list[DockedPose],
    top_n_str: str,
    poses_per_substance: str,
    metric: str,
) -> list[DockedPose]:
    """
    Groups `frame_poses` by `substance_id`, ranks substances by `metric`, selects the
    top `top_n` substances, and returns either the best mode per engine (`best`) or all
    modes per engine (`all`).
    """
    by_sub: dict[int, list[DockedPose]] = {}
    for dp in frame_poses:
        if dp.substance_id not in by_sub:
            by_sub[dp.substance_id] = []
        by_sub[dp.substance_id].append(dp)

    sub_best_score: list[tuple[float, int]] = []
    for sub_id, dp_list in by_sub.items():
        best_sc = min(_score_pose_for_ranking(dp, metric) for dp in dp_list)
        sub_best_score.append((best_sc, sub_id))

    sub_best_score.sort(key=lambda x: (x[0], x[1]))
    if top_n_str != "all":
        top_k = int(top_n_str)
        selected_sub_ids = [sub_id for _, sub_id in sub_best_score[:top_k]]
    else:
        selected_sub_ids = [sub_id for _, sub_id in sub_best_score]

    selected_poses: list[DockedPose] = []
    for sub_id in selected_sub_ids:
        dp_list = by_sub[sub_id]
        by_engine: dict[str, list[DockedPose]] = {}
        for dp in dp_list:
            if dp.engine not in by_engine:
                by_engine[dp.engine] = []
            by_engine[dp.engine].append(dp)

        for eng in sorted(by_engine.keys()):
            eng_poses = sorted(by_engine[eng], key=lambda p: p.mode_index)
            if poses_per_substance == "best":
                best_p = min(
                    eng_poses,
                    key=lambda p: (_score_pose_for_ranking(p, metric), p.mode_index),
                )
                selected_poses.append(best_p)
            else:
                selected_poses.extend(eng_poses)

    return selected_poses


def _parse_prime_row_float(row: dict[str, str], keys: tuple[str, ...]) -> float | None:
    for k in keys:
        if k in row and row[k] is not None:
            s = str(row[k]).strip()
            if s and s.lower() != "nan":
                return float(s)
    return None


def run_rescore(
    run_name: str | None,
    _use_whitelist: bool,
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
            avail = [r.name for r in session.query(DockingRun).all()]
            session.close()
            raise ValueError(
                f"FATAL: DockingRun '{run_name}' not found in SQLite 3NF database! Available runs: {avail}"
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

    configs = load_project_configs(cwd)
    rescore_cfg = build_rescore_config_dict(configs)

    top_n_str = str(rescore_cfg["top_n"]).lower()
    pps_str = str(rescore_cfg["poses_per_substance"]).lower()
    metric_str = str(rescore_cfg["ranking_metric"]).lower()
    batch_sz = int(str(rescore_cfg["batch_size"]))

    frame_ids = sorted(list({dp.receptor_frame_id for dp in dock_run.docked_poses}))
    if not frame_ids:
        session.close()
        raise ValueError(
            f"FATAL: DockingRun '{dock_run.name}' contains zero DockedPose records!"
        )

    specs_dir = cwd / "docking" / dock_run.name / "rescore_specs"
    specs_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[dict[str, str]] = []
    total_selected_poses = 0

    for f_id in frame_ids:
        frame = session.query(ReceptorFrame).filter(ReceptorFrame.id == f_id).one()
        if not frame.path_mae or not Path(frame.path_mae).exists():
            session.close()
            raise FileNotFoundError(
                f"FATAL: Prepared receptor MAE missing in 3NF DB for frame '{frame.name}': {frame.path_mae}"
            )

        _, cof_poses = resolve_frame_structural_poses(session, frame)
        cof_maes: list[str] = []
        for cp in cof_poses:
            if not cp.path_mae or not Path(cp.path_mae).exists():
                session.close()
                raise FileNotFoundError(
                    f"FATAL: Structural cofactor/ion MAE missing for pose '{cp.name}': {cp.path_mae}"
                )
            cof_maes.append(str(Path(cp.path_mae).resolve()))

        frame_poses = [
            dp for dp in dock_run.docked_poses if dp.receptor_frame_id == frame.id
        ]
        selected_dps = _select_frame_poses_for_rescore(
            frame_poses=frame_poses,
            top_n_str=top_n_str,
            poses_per_substance=pps_str,
            metric=metric_str,
        )
        if not selected_dps:
            continue

        poses_spec_entries = []
        for dp in selected_dps:
            sdf_p = Path(dp.path_sdf).resolve()
            if not sdf_p.exists() or sdf_p.stat().st_size == 0:
                session.close()
                raise FileNotFoundError(
                    f"FATAL: DockedPose #{dp.id} SDF file missing on disk: {sdf_p}"
                )
            poses_spec_entries.append(
                {
                    "docked_pose_id": int(dp.id),
                    "substance_name": str(dp.substance.name),
                    "engine": str(dp.engine),
                    "mode_index": int(dp.mode_index),
                    "source_sdf": str(sdf_p),
                }
            )

        spec_payload = {
            "frame_name": frame.name,
            "receptor_mae": str(Path(frame.path_mae).resolve()),
            "cofactor_maes": cof_maes,
            "batch_size": batch_sz,
            "poses": poses_spec_entries,
        }
        spec_file = specs_dir / f"{frame.name}_rescore_spec.json"
        spec_file.write_text(json.dumps(spec_payload, indent=2), encoding="utf-8")

        tasks.append(
            {
                "name": frame.name,
                "spec_json": str(spec_file.resolve()),
            }
        )
        total_selected_poses += len(poses_spec_entries)

    if not tasks:
        session.close()
        raise ValueError(
            f"FATAL: Zero poses selected for rescoring in DockingRun '{dock_run.name}'!"
        )

    plan = {
        "dock_run_name": dock_run.name,
        "config": rescore_cfg,
        "tasks": tasks,
    }
    plan_file = cwd / "rescore_plan.json"
    plan_file.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    (cwd / "rescore_receipt.tsv").unlink(missing_ok=True)

    console.print(
        f"[bold cyan]Targeting DockingRun '{dock_run.name}': selected {total_selected_poses} pose(s) across {len(tasks)} frame(s) "
        f"(top_n={top_n_str}, poses_per_substance={pps_str}, metric={metric_str}, batch_size={batch_sz}).[/bold cyan]"
    )

    nf_args = build_nextflow_args(configs, cwd, entrypoint="rescore")
    nf_args.extend(["--rescore_plan", str(plan_file.resolve())])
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
            f"FATAL: Execution receipt {receipt_file} was not generated by orchestrator!"
        )

    updated_poses_count = 0
    for raw_line in receipt_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        csv_path = assert_permanent_path(parts[1], "Prime MM-GBSA Merged CSV")
        if not csv_path.exists() or csv_path.stat().st_size == 0:
            session.close()
            raise FileNotFoundError(
                f"FATAL: Published Prime MM-GBSA CSV missing or empty: {csv_path}"
            )

        with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw_t = (
                    row["title"]
                    if ("title" in row and row["title"])
                    else (row["Title"] if ("Title" in row and row["Title"]) else "")
                )
                if "__dpid_" not in raw_t:
                    continue
                dpid_str = raw_t.rsplit("__dpid_", 1)[1].strip()
                if not dpid_str.isdigit():
                    continue
                dp_id = int(dpid_str)
                dp_obj = (
                    session.query(DockedPose).filter(DockedPose.id == dp_id).first()
                )
                if not dp_obj:
                    continue

                dg_val = _parse_prime_row_float(
                    row, ("r_psp_MMGBSA_dG_Bind", "MMGBSA dG Bind")
                )
                strain_val = _parse_prime_row_float(
                    row, ("r_psp_Lig_Strain_Energy", "Lig Strain Energy")
                )
                if dg_val is not None:
                    dp_obj.mmgbsa_dg_bind = round(dg_val, 3)
                    updated_poses_count += 1
                if strain_val is not None:
                    dp_obj.lig_strain_energy = round(strain_val, 3)

    session.commit()

    # Export updated post-rescore summary CSV for table display and reporting
    reports_dir = cwd / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    res_csv = reports_dir / "ranking.csv"

    rescored_dps = [
        dp for dp in dock_run.docked_poses if dp.mmgbsa_dg_bind is not None
    ]
    rescored_dps.sort(key=lambda p: float(p.mmgbsa_dg_bind))

    with open(res_csv, "w", encoding="utf-8", newline="") as out_f:
        fieldnames = [
            "Receptor",
            "Frame",
            "Title",
            "Engine",
            "Mode",
            "GlideScore",
            "UniDock_Vina",
            "Glide_CNNaffinity",
            "UniDock_CNNaffinity",
            "MMGBSA",
            "Lig_Strain",
            "InSitu_RMSD_Glide_A",
            "InSitu_RMSD_UniDock_A",
        ]
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        writer.writeheader()
        for dp in rescored_dps:
            f_name = dp.receptor_frame.name
            s_name = dp.substance.name
            is_g = dp.engine == "glide"
            writer.writerow(
                {
                    "Receptor": f_name,
                    "Frame": f_name,
                    "Title": f"{s_name} ({dp.engine} #{dp.mode_index})",
                    "Engine": dp.engine,
                    "Mode": str(dp.mode_index),
                    "GlideScore": (
                        f"{dp.glide_score:.3f}"
                        if dp.glide_score is not None
                        else ""
                    ),
                    "UniDock_Vina": (
                        f"{dp.vina_affinity:.3f}"
                        if dp.vina_affinity is not None
                        else ""
                    ),
                    "Glide_CNNaffinity": (
                        f"{dp.cnn_affinity:.3f}"
                        if (is_g and dp.cnn_affinity is not None)
                        else ""
                    ),
                    "UniDock_CNNaffinity": (
                        f"{dp.cnn_affinity:.3f}"
                        if (not is_g and dp.cnn_affinity is not None)
                        else ""
                    ),
                    "MMGBSA": (
                        f"{dp.mmgbsa_dg_bind:.2f}"
                        if dp.mmgbsa_dg_bind is not None
                        else ""
                    ),
                    "Lig_Strain": (
                        f"{dp.lig_strain_energy:.2f}"
                        if dp.lig_strain_energy is not None
                        else ""
                    ),
                    "InSitu_RMSD_Glide_A": (
                        f"{dp.insitu_rmsd:.2f}"
                        if (is_g and dp.insitu_rmsd is not None)
                        else ""
                    ),
                    "InSitu_RMSD_UniDock_A": (
                        f"{dp.insitu_rmsd:.2f}"
                        if (not is_g and dp.insitu_rmsd is not None)
                        else ""
                    ),
                }
            )

    session.close()
    render_rescore_table(res_csv)
    console.print(
        f"\n[bold green]✓ Prime MM-GBSA rescoring completed! Updated {updated_poses_count} DockedPose record(s) in 3NF SQLite database.[/bold green]\n"
    )
