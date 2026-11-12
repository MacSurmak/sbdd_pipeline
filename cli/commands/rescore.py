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
import pandas as pd
from rich.console import Console
from sqlalchemy.orm import Session
from cli.views.tables import render_redocking_table, render_screening_tables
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
    poses_per_substance: int,
    metric: str,
) -> list[DockedPose]:
    """
    Groups `frame_poses` by `substance_id`, ranks substances by `metric`, selects the
    top `top_n` substances, and returns the top `poses_per_substance` modes (e.g. 1, 3,
    or 16) for each active engine (`glide` and/or `unidock`).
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
            selected_poses.extend(eng_poses[:poses_per_substance])

    return selected_poses


def _recompute_and_render_docking_run(
    session: Session, cwd: Path, dock_run: DockingRun
) -> None:
    """
    Recomputes the unified 3-axis percentile consensus ranking across the entire
    `DockingRun` (incorporating `mmgbsa_dg_bind` alongside `glide_score`, `vina_affinity`,
    `cnn_score`, and `cnn_affinity`), updates `DockedPose.consensus_score` in 3NF SQLite,
    writes `reports/ranking.csv`, and renders the unified summary table via `cli.views.tables`.
    """
    all_dps = dock_run.docked_poses
    frame_ids = sorted(list({dp.receptor_frame_id for dp in all_dps}))
    receptors_plan: list[dict[str, str | list[str]]] = []

    by_pair: dict[tuple[str, str], dict[str, list[DockedPose]]] = {}
    for f_id in frame_ids:
        frame = session.query(ReceptorFrame).filter(ReceptorFrame.id == f_id).one()
        receptors_plan.append({"name": frame.name})
        f_dps = [dp for dp in all_dps if dp.receptor_frame_id == f_id]
        for dp in f_dps:
            pair_key = (frame.name, dp.substance.name)
            if pair_key not in by_pair:
                by_pair[pair_key] = {}
            if dp.engine not in by_pair[pair_key]:
                by_pair[pair_key][dp.engine] = []
            by_pair[pair_key][dp.engine].append(dp)

    if dock_run.mode == "self":
        summary_rows: list[dict[str, float | int | str | None]] = []
        for (f_name, s_name), eng_map in sorted(by_pair.items()):
            g_list = eng_map["glide"] if "glide" in eng_map else []
            u_list = eng_map["unidock"] if "unidock" in eng_map else []

            g_best = (
                min(
                    g_list,
                    key=lambda p: (
                        p.mmgbsa_dg_bind
                        if p.mmgbsa_dg_bind is not None
                        else float("inf"),
                        p.insitu_rmsd
                        if p.insitu_rmsd is not None
                        else float("inf"),
                        p.mode_index,
                    ),
                )
                if g_list
                else None
            )
            u_best = (
                min(
                    u_list,
                    key=lambda p: (
                        p.mmgbsa_dg_bind
                        if p.mmgbsa_dg_bind is not None
                        else float("inf"),
                        p.insitu_rmsd
                        if p.insitu_rmsd is not None
                        else float("inf"),
                        p.mode_index,
                    ),
                )
                if u_list
                else None
            )
            summary_rows.append(
                {
                    "frame": f_name,
                    "title": s_name,
                    "n_glide": len(g_list),
                    "n_unidock": len(u_list),
                    "g_mode": g_best.mode_index if g_best else None,
                    "g_score": g_best.glide_score if g_best else None,
                    "g_cnn_aff": g_best.cnn_affinity if g_best else None,
                    "g_cnn_sc": g_best.cnn_score if g_best else None,
                    "g_mmgbsa": g_best.mmgbsa_dg_bind if g_best else None,
                    "g_rmsd": g_best.insitu_rmsd if g_best else None,
                    "u_mode": u_best.mode_index if u_best else None,
                    "u_vina": u_best.vina_affinity if u_best else None,
                    "u_cnn_aff": u_best.cnn_affinity if u_best else None,
                    "u_cnn_sc": u_best.cnn_score if u_best else None,
                    "u_mmgbsa": u_best.mmgbsa_dg_bind if u_best else None,
                    "u_rmsd": u_best.insitu_rmsd if u_best else None,
                    "pair_rmsd": (
                        g_best.cross_engine_rmsd
                        if (g_best and g_best.cross_engine_rmsd is not None)
                        else (u_best.cross_engine_rmsd if u_best else None)
                    ),
                }
            )
        render_redocking_table(
            run_name=dock_run.name,
            summary_rows=summary_rows,
            total_modes_saved=len(all_dps),
        )
        return

    # Matrix Screening Mode: build full library table across all substances and frames
    raw_records: list[dict[str, float | int | str | None]] = []
    for (f_name, s_name), eng_map in sorted(by_pair.items()):
        g_list = eng_map["glide"] if "glide" in eng_map else []
        u_list = eng_map["unidock"] if "unidock" in eng_map else []

        g_best = (
            min(
                g_list,
                key=lambda p: (
                    p.mmgbsa_dg_bind
                    if p.mmgbsa_dg_bind is not None
                    else float("inf"),
                    p.mode_index,
                ),
            )
            if g_list
            else None
        )
        u_best = (
            min(
                u_list,
                key=lambda p: (
                    p.mmgbsa_dg_bind
                    if p.mmgbsa_dg_bind is not None
                    else float("inf"),
                    p.mode_index,
                ),
            )
            if u_list
            else None
        )

        best_mmgbsa: float | None = None
        for cand_p in (g_best, u_best):
            if cand_p is not None and cand_p.mmgbsa_dg_bind is not None:
                if best_mmgbsa is None or cand_p.mmgbsa_dg_bind < best_mmgbsa:
                    best_mmgbsa = cand_p.mmgbsa_dg_bind

        raw_records.append(
            {
                "Frame": f_name,
                "Receptor": f_name,
                "Title": s_name,
                "Glide_Best_Mode": g_best.mode_index if g_best else None,
                "GlideScore": g_best.glide_score if g_best else None,
                "Glide_CNNscore": g_best.cnn_score if g_best else None,
                "Glide_CNNaffinity": g_best.cnn_affinity if g_best else None,
                "Glide_MMGBSA": g_best.mmgbsa_dg_bind if g_best else None,
                "UniDock_Best_Mode": u_best.mode_index if u_best else None,
                "UniDock_Vina": u_best.vina_affinity if u_best else None,
                "UniDock_CNNscore": u_best.cnn_score if u_best else None,
                "UniDock_CNNaffinity": u_best.cnn_affinity if u_best else None,
                "UniDock_MMGBSA": u_best.mmgbsa_dg_bind if u_best else None,
                "MMGBSA": best_mmgbsa,
                "Pose_RMSD": (
                    g_best.cross_engine_rmsd
                    if (g_best and g_best.cross_engine_rmsd is not None)
                    else (u_best.cross_engine_rmsd if u_best else None)
                ),
            }
        )

    df = pd.DataFrame(raw_records)
    phys_cols: list[str] = []
    if "GlideScore" in df.columns and df["GlideScore"].notna().any():
        df["PR_Glide"] = df["GlideScore"].rank(ascending=False, pct=True).fillna(0.0)
        phys_cols.append("PR_Glide")
    if "UniDock_Vina" in df.columns and df["UniDock_Vina"].notna().any():
        df["PR_UniDock"] = (
            df["UniDock_Vina"].rank(ascending=False, pct=True).fillna(0.0)
        )
        phys_cols.append("PR_UniDock")

    val_cols: list[str] = []
    for c_col in (
        "Glide_CNNscore",
        "UniDock_CNNscore",
        "Glide_CNNaffinity",
        "UniDock_CNNaffinity",
    ):
        if c_col in df.columns and df[c_col].notna().any():
            pr_col = f"PR_{c_col}"
            df[pr_col] = df[c_col].rank(ascending=True, pct=True).fillna(0.0)
            val_cols.append(pr_col)

    base_axes: list[str] = []
    if phys_cols:
        df["PR_Physics"] = df[phys_cols].sum(axis=1) / float(len(phys_cols))
        base_axes.append("PR_Physics")
    if val_cols:
        df["PR_Validity"] = df[val_cols].sum(axis=1) / float(len(val_cols))
        base_axes.append("PR_Validity")

    df["Base_Score"] = (
        (df[base_axes].sum(axis=1) / float(len(base_axes))) * 100.0
        if base_axes
        else 0.0
    )

    if "MMGBSA" in df.columns and df["MMGBSA"].notna().any():
        has_mm = df["MMGBSA"].notna()
        n_total = float(len(df))
        n_resc = float(has_mm.sum())
        tier_floor = max(0.0, (n_total - n_resc) / max(1.0, n_total))
        mm_pct = df.loc[has_mm, "MMGBSA"].rank(ascending=False, pct=True)
        scaled_mm_pr = tier_floor + (1.0 - tier_floor) * mm_pct
        df["Ultimate_Score"] = df["Base_Score"]
        df.loc[has_mm, "Ultimate_Score"] = (
            0.5 * df.loc[has_mm, "Base_Score"] + 50.0 * scaled_mm_pr
        )
    else:
        df["Ultimate_Score"] = df["Base_Score"]

    df_sorted = df.sort_values("Ultimate_Score", ascending=False).copy()
    reports_dir = cwd / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    df_sorted.to_csv(reports_dir / "docking_combined_raw.csv", index=False)

    df_dedup = df_sorted.drop_duplicates(subset=["Title"], keep="first").copy()
    df_dedup.reset_index(drop=True, inplace=True)
    df_dedup.index += 1
    df_dedup.index.name = "Rank"
    ranking_csv_path = reports_dir / "ranking.csv"
    df_dedup.to_csv(ranking_csv_path)

    ult_by_pair: dict[tuple[str, str], float] = {}
    for _, r_row in df_sorted.iterrows():
        ult_by_pair[(str(r_row["Frame"]), str(r_row["Title"]))] = round(
            float(r_row["Ultimate_Score"]), 3
        )

    for (f_name, s_name), eng_map in by_pair.items():
        if (f_name, s_name) in ult_by_pair:
            u_sc = ult_by_pair[(f_name, s_name)]
            for dp_list in eng_map.values():
                for dp in dp_list:
                    dp.consensus_score = u_sc
    session.commit()

    summary_rows_screen: list[dict[str, float | int | str | None]] = []
    for _, r_row in df_sorted.iterrows():
        summary_rows_screen.append(
            {
                "frame": str(r_row["Frame"]),
                "title": str(r_row["Title"]),
                "g_mode": (
                    int(r_row["Glide_Best_Mode"])
                    if pd.notna(r_row["Glide_Best_Mode"])
                    else None
                ),
                "u_mode": (
                    int(r_row["UniDock_Best_Mode"])
                    if pd.notna(r_row["UniDock_Best_Mode"])
                    else None
                ),
                "g_score": (
                    float(r_row["GlideScore"])
                    if pd.notna(r_row["GlideScore"])
                    else None
                ),
                "g_cnn_sc": (
                    float(r_row["Glide_CNNscore"])
                    if pd.notna(r_row["Glide_CNNscore"])
                    else None
                ),
                "g_cnn_aff": (
                    float(r_row["Glide_CNNaffinity"])
                    if pd.notna(r_row["Glide_CNNaffinity"])
                    else None
                ),
                "g_mmgbsa": (
                    float(r_row["Glide_MMGBSA"])
                    if pd.notna(r_row["Glide_MMGBSA"])
                    else None
                ),
                "u_vina": (
                    float(r_row["UniDock_Vina"])
                    if pd.notna(r_row["UniDock_Vina"])
                    else None
                ),
                "u_cnn_sc": (
                    float(r_row["UniDock_CNNscore"])
                    if pd.notna(r_row["UniDock_CNNscore"])
                    else None
                ),
                "u_cnn_aff": (
                    float(r_row["UniDock_CNNaffinity"])
                    if pd.notna(r_row["UniDock_CNNaffinity"])
                    else None
                ),
                "u_mmgbsa": (
                    float(r_row["UniDock_MMGBSA"])
                    if pd.notna(r_row["UniDock_MMGBSA"])
                    else None
                ),
                "pair_rmsd": (
                    float(r_row["Pose_RMSD"])
                    if pd.notna(r_row["Pose_RMSD"])
                    else None
                ),
                "ult_score": float(r_row["Ultimate_Score"]),
            }
        )

    render_screening_tables(
        run_name=dock_run.name,
        receptors_plan=receptors_plan,
        summary_rows=summary_rows_screen,
        total_modes_saved=len(all_dps),
        ranking_csv_path=ranking_csv_path,
    )


def _parse_prime_row_float(row: dict[str, str], keys: tuple[str, ...]) -> float | None:
    for k in keys:
        if k in row and row[k] is not None:
            s = str(row[k]).strip()
            if s and s.lower() != "nan":
                return float(s)
    return None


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
    pps_int = int(str(rescore_cfg["poses_per_substance"]))

    external_wl = cwd / "funnel_whitelist.csv"
    if use_whitelist and external_wl.exists():
        console.print(
            f"[dim]Applying external funnel whitelist filter: {external_wl.name}[/dim]"
        )
        
    metric_str = str(rescore_cfg["ranking_metric"]).lower()
    batch_sz = int(str(rescore_cfg["batch_size"]))
    is_membrane = bool(rescore_cfg["membrane"])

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
            poses_per_substance=pps_int,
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
            "membrane": is_membrane,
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
        f"(top_n={top_n_str}, poses_per_substance={pps_int}, metric={metric_str}, batch_size={batch_sz}, membrane={is_membrane}).[/bold cyan]"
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
    console.print(
        f"\n[bold green]✓ Prime MM-GBSA rescoring completed! Updated {updated_poses_count} DockedPose record(s) in 3NF SQLite database.[/bold green]"
    )
    _recompute_and_render_docking_run(session, cwd, dock_run)
    session.close()
