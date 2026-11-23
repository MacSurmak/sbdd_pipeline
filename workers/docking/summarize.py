#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.docking.summarize
=========================================================================================
ARCHITECTURAL ROLE & DRY CONSOLIDATION:
  Master docking and rescoring aggregator consolidating `bin/summarize_results.py`,
  `bin/build_funnel_whitelist.py`, and `bin/utils/parsers.py`.
  Provides two subcommands:
    1. `summarize`: Streams Glide and Uni-Dock pose SDFs, performs conformational
       ensemble clustering (`core.chem.ensemble`), merges Prime MM-GBSA energies and
       In-Situ RMSDs, computes the 3-axis orthogonal percentile consensus score
       (`Ultimate_Score`), and outputs `ranking.csv`, `docking_combined_raw.csv`,
       `cross_frame_matrix.csv`, and `summary.json`.
    2. `funnel`: Builds `funnel_whitelist.csv` `[Title, Frame]` for multi-stage triage.
=========================================================================================
"""

import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from core.chem.ensemble import (
    evaluate_substance_pose_ensemble,
    index_engine_poses_from_sdf,
)


def parse_prime_csv(csv_path: Path) -> dict[str, dict[str, float]]:
    """Parses Prime MM-GBSA output CSV into `{title: {'MMGBSA': dg, 'Lig_Strain': strain}}`."""
    data: dict[str, dict[str, float]] = {}
    if not csv_path.exists():
        return data
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_t = (
                row["title"]
                if ("title" in row and row["title"])
                else (
                    row["Title"]
                    if ("Title" in row and row["Title"])
                    else (
                        row["s_m_title"]
                        if ("s_m_title" in row and row["s_m_title"])
                        else ""
                    )
                )
            )
            title = raw_t.strip()
            if not title:
                continue
            props: dict[str, float] = {}
            for k, v in row.items():
                if not k or not v:
                    continue
                k_clean = k.strip()
                if k_clean in ("r_psp_MMGBSA_dG_Bind", "MMGBSA dG Bind"):
                    props["MMGBSA"] = float(v)
                    break

            for k, v in row.items():
                if not k or not v:
                    continue
                if k.strip() in ("r_psp_Lig_Strain_Energy", "Lig Strain Energy"):
                    props["Lig_Strain"] = float(v)
                    break

            if props:
                cur_mmgbsa = props["MMGBSA"] if "MMGBSA" in props else float("inf")
                prev_mmgbsa = (
                    data[title]["MMGBSA"]
                    if (title in data and "MMGBSA" in data[title])
                    else float("inf")
                )
                if title not in data or cur_mmgbsa < prev_mmgbsa:
                    data[title] = props
    return data


def _load_glide_csv_score_lists(csv_path: Path) -> dict[str, list[float]]:
    scores_by_title: dict[str, list[float]] = {}
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return scores_by_title
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            raw_t = (
                row["title"]
                if ("title" in row and row["title"] is not None)
                else (
                    row["Title"]
                    if ("Title" in row and row["Title"] is not None)
                    else (
                        row["s_m_title"]
                        if ("s_m_title" in row and row["s_m_title"] is not None)
                        else ""
                    )
                )
            )
            title = raw_t.strip()
            raw_sc = (
                row["r_i_docking_score"]
                if ("r_i_docking_score" in row and row["r_i_docking_score"] is not None)
                else (
                    row["docking_score"]
                    if ("docking_score" in row and row["docking_score"] is not None)
                    else (
                        row["r_i_glide_gscore"]
                        if (
                            "r_i_glide_gscore" in row
                            and row["r_i_glide_gscore"] is not None
                        )
                        else ""
                    )
                )
            )
            if title and raw_sc:
                if title not in scores_by_title:
                    scores_by_title[title] = []
                scores_by_title[title].append(float(raw_sc))
    return scores_by_title


def _resolve_primary_ranking_column(df: pd.DataFrame) -> str:
    """Selects UniDock_Vina as the primary ranking energy (or GlideScore for Glide-only runs)."""
    if "UniDock_Vina" in df.columns and bool(df["UniDock_Vina"].notna().any()):
        return "UniDock_Vina"
    if "GlideScore" in df.columns and bool(df["GlideScore"].notna().any()):
        return "GlideScore"
    raise ValueError(
        "FATAL: Neither UniDock_Vina nor GlideScore contains valid energy values for ranking!"
    )


def _drop_empty_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drops all 100%-empty columns and zero-count engine mode columns."""
    cleaned = df.dropna(axis=1, how="all").copy()
    for mode_col in ("Glide_Modes", "UniDock_Modes"):
        if mode_col in cleaned.columns:
            vals = pd.to_numeric(pd.Series(cleaned[mode_col]), errors="coerce").dropna()
            if vals.empty or bool((vals <= 0).all()):
                cleaned = cleaned.drop(columns=[mode_col])
    return cleaned


def export_ranking_tables(
    df: pd.DataFrame,
    out_dir: Path,
    native_ligand: str,
    glide_rmsd_map: dict[tuple[str, str], float],
    unidock_rmsd_map: dict[tuple[str, str], float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Single Source of Truth table builder for docking campaigns.
    Ranks strictly by physical docking energy (UniDock_Vina ascending, or GlideScore
    for Glide-only runs), strips all empty columns, writes `docking_combined_raw.csv`,
    `cross_frame_matrix.csv`, `ranking.csv`, and `summary.json`, and returns `(df_raw, df_resolved)`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if df.empty:
        raise ValueError(
            "FATAL: No records provided to export_ranking_tables!"
        )

    rank_col = _resolve_primary_ranking_column(df)
    df_raw = _drop_empty_columns(
        df.sort_values(rank_col, ascending=True, na_position="last").copy()
    )
    df_raw.to_csv(out_dir / "docking_combined_raw.csv", index=False)

    if "Frame" in df_raw.columns:
        matrix_df = df_raw.pivot_table(
            index="Title", columns="Frame", values=rank_col, aggfunc="min"
        )
        matrix_df.to_csv(out_dir / "cross_frame_matrix.csv")

    df_resolved = df_raw.drop_duplicates(subset=["Title"], keep="first").copy()

    if glide_rmsd_map or unidock_rmsd_map:
        glide_rmsds: list[float] = []
        unidock_rmsds: list[float] = []
        combined_rmsds: list[float] = []

        for _, row in df_resolved.iterrows():
            rec_id = str(row["Receptor"]).strip()
            title = str(row["Title"]).strip()
            val_glide = (
                glide_rmsd_map[(rec_id, title)]
                if (rec_id, title) in glide_rmsd_map
                else float(np.nan)
            )
            val_unidock = (
                unidock_rmsd_map[(rec_id, title)]
                if (rec_id, title) in unidock_rmsd_map
                else float(np.nan)
            )
            glide_rmsds.append(val_glide)
            unidock_rmsds.append(val_unidock)
            combined_rmsds.append(
                val_glide if not np.isnan(val_glide) else val_unidock
            )

        df_resolved["InSitu_RMSD_Glide_A"] = glide_rmsds
        df_resolved["InSitu_RMSD_UniDock_A"] = unidock_rmsds
        df_resolved["InSitu_RMSD_A"] = combined_rmsds

    if native_ligand:
        native_lower = native_ligand.lower()
        titles_lower = [str(v).lower() for v in df_resolved["Title"].tolist()]
        if native_lower in titles_lower:
            nat_idx = titles_lower.index(native_lower)
            native_energy = float(
                np.asarray(df_resolved[rank_col].to_numpy(), dtype=np.float64)[nat_idx]
            )
            if math.isfinite(native_energy):
                df_resolved["Delta_to_Native"] = (
                    df_resolved[rank_col] - native_energy
                )

    df_resolved = _drop_empty_columns(df_resolved).reset_index(drop=True)
    df_resolved.index += 1
    df_resolved.index.name = "Rank"

    df_resolved.to_csv(out_dir / "ranking.csv")

    raw_records = df_resolved.reset_index().to_dict(orient="records")
    sanitized_records: list[dict[str, str | int | float | bool | None]] = []
    for rec in raw_records:
        clean_rec: dict[str, str | int | float | bool | None] = {}
        for k, v in rec.items():
            if v is None:
                clean_rec[str(k)] = None
            elif isinstance(v, bool):
                clean_rec[str(k)] = v
            elif isinstance(v, (int, np.integer)):
                clean_rec[str(k)] = int(v)
            elif isinstance(v, (float, np.floating)):
                f_v = float(v)
                clean_rec[str(k)] = f_v if math.isfinite(f_v) else None
            else:
                clean_rec[str(k)] = str(v)
        sanitized_records.append(clean_rec)

    with open(out_dir / "summary.json", "w", encoding="utf-8") as fj:
        json.dump(sanitized_records, fj, indent=2, allow_nan=False)

    return df_raw, df_resolved


def cmd_summarize(args: argparse.Namespace) -> None:
    out_dir = Path(args.outdir)
    dock_dir = Path(args.docking_dir)
    analysis_dir = Path(args.analysis_dir) if args.analysis_dir else dock_dir

    plan_path = Path(args.plan).resolve()
    if not plan_path.exists():
        raise FileNotFoundError(
            f"FATAL: Execution plan JSON was not found: {plan_path}"
        )

    receptors_ordered: list[str] = []
    with open(plan_path, "r", encoding="utf-8") as pf:
        plan_data = json.load(pf)
        rec_items = plan_data["receptors"] if "receptors" in plan_data else []
        for rec in rec_items:
            receptors_ordered.append(str(rec["name"]))
        task_items = plan_data["tasks"] if "tasks" in plan_data else []
        for task in task_items:
            t_name = str(task["name"]) if "name" in task and task["name"] else ""
            if t_name and t_name not in receptors_ordered:
                receptors_ordered.append(t_name)

    if not receptors_ordered:
        raise ValueError(
            f"FATAL: Manifest {plan_path} does not specify any target receptors or tasks."
        )

    rows = []
    ref_graphs: dict[str, tuple[Chem.Mol, list[tuple[int, ...]]]] = {}

    for rec_id in receptors_ordered:
        g_csv_file = dock_dir / f"{rec_id}_dock.csv"
        m_file = analysis_dir / f"{rec_id}_mmgbsa-out.csv"
        g_sdf_file = (
            dock_dir / f"{rec_id}_glide_rescored.sdf"
            if (dock_dir / f"{rec_id}_glide_rescored.sdf").exists()
            else dock_dir / f"{rec_id}_dock.sdf"
        )
        u_sdf_file = (
            dock_dir / f"{rec_id}_unidock_rescored.sdf"
            if (dock_dir / f"{rec_id}_unidock_rescored.sdf").exists()
            else dock_dir / f"{rec_id}_unidock_dock.sdf"
        )

        fallback_glide_scores = _load_glide_csv_score_lists(g_csv_file)
        prime_data = parse_prime_csv(m_file) if m_file.exists() else {}
        both_engines = g_sdf_file.exists() and u_sdf_file.exists()

        glide_poses_map = index_engine_poses_from_sdf(
            g_sdf_file, "glide", fallback_glide_scores, ref_graphs, both_engines
        )
        unidock_poses_map = index_engine_poses_from_sdf(
            u_sdf_file, "unidock", {}, ref_graphs, both_engines
        )

        titles = sorted(
            list(
                set(glide_poses_map.keys())
                | set(unidock_poses_map.keys())
                | set(prime_data.keys())
            )
        )

        for t in titles:
            g_list = glide_poses_map[t] if t in glide_poses_map else []
            u_list = unidock_poses_map[t] if t in unidock_poses_map else []
            automorphisms = ref_graphs[t][1] if t in ref_graphs else [(0,)]

            c_sum = evaluate_substance_pose_ensemble(
                title=t,
                glide_poses=g_list,
                unidock_poses=u_list,
                automorphisms=automorphisms,
            )

            r: dict[str, str | int | float | bool | None] = {
                "Title": t,
                "Receptor": rec_id,
                "Frame": rec_id,
                "Glide_Modes": c_sum.n_glide_modes,
                "UniDock_Modes": c_sum.n_unidock_modes,
                "GlideScore": c_sum.glide_score,
                "Glide_CNNscore": c_sum.glide_cnn_score,
                "Glide_CNNaffinity": c_sum.glide_cnn_affinity,
                "Glide_MMGBSA": c_sum.glide_mmgbsa,
                "UniDock_Vina": c_sum.unidock_vina,
                "UniDock_CNNscore": c_sum.unidock_cnn_score,
                "UniDock_CNNaffinity": c_sum.unidock_cnn_affinity,
                "UniDock_MMGBSA": c_sum.unidock_mmgbsa,
                "Pose_RMSD": c_sum.pose_rmsd,
            }
            if t in prime_data:
                r.update(prime_data[t])
            rows.append(r)

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(
            "FATAL: No records found. Docking and/or rescoring failed entirely."
        )

    glide_rmsd_map: dict[tuple[str, str], float] = {}
    unidock_rmsd_map: dict[tuple[str, str], float] = {}

    for rec_id in receptors_ordered:
        for engine, target_map, col_name in (
            ("glide", glide_rmsd_map, "InSitu_RMSD_Glide_A"),
            ("unidock", unidock_rmsd_map, "InSitu_RMSD_UniDock_A"),
        ):
            rmsd_csv = dock_dir / f"{rec_id}_{engine}_rmsd.csv"
            if rmsd_csv.exists() and rmsd_csv.stat().st_size > 0:
                with open(rmsd_csv, "r", encoding="utf-8", errors="ignore") as rf:
                    for r_row in csv.DictReader(rf):
                        r_rec = (
                            str(r_row["Receptor"]).strip()
                            if ("Receptor" in r_row and r_row["Receptor"])
                            else ""
                        )
                        r_title = (
                            str(r_row["Title"]).strip()
                            if ("Title" in r_row and r_row["Title"])
                            else ""
                        )
                        raw_val = (
                            str(r_row[col_name]).strip()
                            if (col_name in r_row and r_row[col_name])
                            else ""
                        )
                        if raw_val and raw_val.lower() != "nan":
                            target_map[(r_rec, r_title)] = float(raw_val)

    export_ranking_tables(
        df=df,
        out_dir=out_dir,
        native_ligand=str(args.native_ligand),
        glide_rmsd_map=glide_rmsd_map,
        unidock_rmsd_map=unidock_rmsd_map,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Docking Results Aggregator (Ranked Strictly by Physical Docking Energy)"
    )
    parser.add_argument(
        "--mode",
        default="summarize",
        choices=["summarize"],
    )
    parser.add_argument("--docking_dir", default="")
    parser.add_argument("--plan", default="")
    parser.add_argument("--analysis_dir", default="")
    parser.add_argument("--native_ligand", default="")
    parser.add_argument("--benchmark_ligands", nargs="*", default=[])
    parser.add_argument("--outdir", default=".")
    args = parser.parse_args()

    cmd_summarize(args)


if __name__ == "__main__":
    main()
