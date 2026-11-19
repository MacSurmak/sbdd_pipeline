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
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
from rdkit import Chem
from core.chem.ensemble import (
    evaluate_substance_pose_ensemble,
    index_engine_poses_from_sdf,
)
from core.chem.formats.sdf import extract_mol_title


def parse_glide_csv(csv_path: Path) -> Dict[str, Dict[str, float]]:
    """Parses Glide docking CSV into `{title: {'GlideScore': best, 'Glide_Modes': count}}`."""
    data: Dict[str, Dict[str, float]] = {}
    counts: Dict[str, int] = {}
    if not csv_path.exists():
        return data
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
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
            if not title:
                continue

            score: float | None = None
            for k in ("r_i_docking_score", "docking_score", "r_i_glide_gscore", "gscore"):
                if k in row and row[k]:
                    score = float(row[k])
                    break
            if score is not None:
                counts[title] = (counts[title] + 1) if title in counts else 1
                if title not in data or score < data[title]["GlideScore"]:
                    data[title] = {
                        "GlideScore": score,
                        "Glide_Modes": float(counts[title]),
                    }
                else:
                    data[title]["Glide_Modes"] = float(counts[title])
    return data


def parse_prime_csv(csv_path: Path) -> Dict[str, Dict[str, float]]:
    """Parses Prime MM-GBSA output CSV into `{title: {'MMGBSA': dg, 'Lig_Strain': strain}}`."""
    data: Dict[str, Dict[str, float]] = {}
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
            props: Dict[str, float] = {}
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


def parse_gnina_sdf(sdf_path: Path, prefix: str) -> Dict[str, Dict[str, float]]:
    """Parses docked or GNINA-rescored SDF files by best native physical energy."""
    data: Dict[str, Dict[str, float]] = {}
    best_native_energy: Dict[str, float] = {}
    mode_counts: Dict[str, int] = {}
    if not sdf_path or not sdf_path.exists():
        return data

    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
    for idx, mol in enumerate(suppl, start=1):
        if mol is None:
            raise ValueError(
                f"FATAL: Corrupted molecule record at index {idx} in {sdf_path}"
            )
        title = extract_mol_title(mol)
        props: Dict[str, float] = {}
        native_glide: float | None = None
        native_vina: float | None = None

        for prop_name in mol.GetPropNames():
            tag_clean = prop_name.strip().lower()
            raw_val = mol.GetProp(prop_name).strip()
            if not raw_val or raw_val.lower() == "nan":
                continue

            if tag_clean in ("r_i_docking_score", "docking_score", "r_i_glide_gscore"):
                native_glide = float(raw_val)
            elif tag_clean == "unidock_vina_score":
                native_vina = float(raw_val.split()[0])
                props[f"{prefix}Vina"] = native_vina
            elif tag_clean in (
                "cnnscore",
                "cnnaffinity",
                "minimizedaffinity",
                "affinity",
            ):
                val = float(raw_val.split()[0])
                if tag_clean == "cnnscore":
                    props[f"{prefix}CNNscore"] = val
                elif tag_clean == "cnnaffinity":
                    props[f"{prefix}CNNaffinity"] = val
                elif tag_clean in ("minimizedaffinity", "affinity"):
                    if f"{prefix}Vina" not in props:
                        props[f"{prefix}Vina"] = val
                    if native_vina is None:
                        native_vina = val

        if props and title:
            mode_counts[title] = (mode_counts[title] + 1) if title in mode_counts else 1
            primary_e = (
                native_glide
                if native_glide is not None
                else (native_vina if native_vina is not None else float("inf"))
            )
            prev_best = (
                best_native_energy[title]
                if title in best_native_energy
                else float("inf")
            )
            if title not in data or primary_e < prev_best:
                best_native_energy[title] = primary_e
                props[f"{prefix}Modes"] = float(mode_counts[title])
                data[title] = props
            else:
                data[title][f"{prefix}Modes"] = float(mode_counts[title])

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


def calculate_consensus_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes `Ultimate_Score` (0-100) strictly from physical energy percentile ranks
    (`UniDock_Vina`, `GlideScore`, `MMGBSA`). `CNNscore`, `CNNaffinity`, and `Pose_RMSD`
    are preserved in the table purely as informational columns and never distort
    `Ultimate_Score`.
    """
    pr_cols: list[str] = []

    for col_name, pr_name in (
        ("GlideScore", "PR_Glide"),
        ("UniDock_Vina", "PR_UniDock"),
        ("Glide_MMGBSA", "PR_Glide_MMGBSA"),
        ("UniDock_MMGBSA", "PR_UniDock_MMGBSA"),
    ):
        if col_name in df.columns and df[col_name].notna().any():
            df[pr_name] = df[col_name].rank(ascending=False, pct=True)
            pr_cols.append(pr_name)

    if (
        "PR_Glide_MMGBSA" not in pr_cols
        and "PR_UniDock_MMGBSA" not in pr_cols
        and "MMGBSA" in df.columns
        and df["MMGBSA"].notna().any()
    ):
        df["PR_MMGBSA"] = df["MMGBSA"].rank(ascending=False, pct=True)
        pr_cols.append("PR_MMGBSA")

    if not pr_cols:
        df["Ultimate_Score"] = 0.0
        return df

    df["Ultimate_Score"] = df[pr_cols].mean(axis=1, skipna=True) * 100.0
    return df


def export_ranking_tables(
    df: pd.DataFrame,
    out_dir: Path,
    native_ligand: str,
    glide_rmsd_map: dict[tuple[str, str], float],
    unidock_rmsd_map: dict[tuple[str, str], float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Single Source of Truth table builder for both `sbdd dock` and `sbdd rescore`.
    Computes `Ultimate_Score`, writes `docking_combined_raw.csv`, `cross_frame_matrix.csv`,
    `ranking.csv`, `consensus_ranking.csv`, and `summary.json`, and returns `(df_raw, df_resolved)`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if df.empty:
        raise ValueError(
            "FATAL: No records provided to export_ranking_tables!"
        )

    df_scored = calculate_consensus_score(df.copy())
    df_raw = df_scored.sort_values("Ultimate_Score", ascending=False).copy()
    df_raw.to_csv(out_dir / "docking_combined_raw.csv", index=False)

    if "Ultimate_Score" in df_scored.columns and "Frame" in df_scored.columns:
        matrix_df = df_scored.pivot_table(
            index="Title", columns="Frame", values="Ultimate_Score", aggfunc="max"
        )
        matrix_df.to_csv(out_dir / "cross_frame_matrix.csv")

    df_resolved = (
        df_scored.sort_values("Ultimate_Score", ascending=False)
        .drop_duplicates(subset=["Title"], keep="first")
        .copy()
    )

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
            native_score = float(
                np.asarray(df_resolved["Ultimate_Score"].to_numpy(), dtype=np.float64)[
                    nat_idx
                ]
            )
            df_resolved["Delta_to_Native"] = (
                df_resolved["Ultimate_Score"] - native_score
            )

    df_resolved = df_resolved.reset_index(drop=True)
    df_resolved.index += 1
    df_resolved.index.name = "Rank"

    df_resolved.to_csv(out_dir / "consensus_ranking.csv")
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
                "Glide_Best_Mode": c_sum.glide_best_mode,
                "UniDock_Best_Mode": c_sum.unidock_best_mode,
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


def cmd_funnel(args: argparse.Namespace) -> None:
    glide_by_frame: dict[str, list[Path]] = defaultdict(list)
    for f_str in args.glide_csvs:
        p = Path(f_str)
        frame_id = p.stem.replace("_dock", "")
        glide_by_frame[frame_id].append(p)

    gnina_by_frame: dict[str, list[Path]] = defaultdict(list)
    for f_str in args.gnina_sdfs:
        p = Path(f_str)
        frame_id = (
            p.stem.replace("_glide_rescored", "")
            .replace("_unidock_rescored", "")
            .replace("_rescored", "")
        )
        gnina_by_frame[frame_id].append(p)

    all_data: list[dict[str, str | float | None]] = []
    for frame_id, g_csv_list in glide_by_frame.items():
        glide_data: dict[str, dict[str, float]] = {}
        for g_csv in g_csv_list:
            glide_data.update(parse_glide_csv(g_csv))

        resc_data: dict[str, dict[str, float]] = {}
        resc_files = gnina_by_frame[frame_id] if frame_id in gnina_by_frame else []
        for resc_sdf in resc_files:
            resc_data.update(parse_gnina_sdf(resc_sdf, prefix="Resc_"))

        for title, scores in glide_data.items():
            resc_aff: float | None = None
            if title in resc_data and "Resc_CNNaffinity" in resc_data[title]:
                resc_aff = resc_data[title]["Resc_CNNaffinity"]
            all_data.append(
                {
                    "Title": title,
                    "Frame": frame_id,
                    "GlideScore": scores["GlideScore"],
                    "Resc_CNNaffinity": resc_aff,
                }
            )

    df = pd.DataFrame(all_data)
    if df.empty:
        raise ValueError("FATAL: No docking data available to build funnel whitelist.")

    df["PR_Glide"] = df["GlideScore"].rank(ascending=False, pct=True)
    if df["Resc_CNNaffinity"].notna().any():
        df["PR_CNN"] = (
            df["Resc_CNNaffinity"].rank(ascending=True, pct=True).fillna(df["PR_Glide"])
        )
        df["Triage_Score"] = (df["PR_Glide"] + df["PR_CNN"]) / 2.0
    else:
        df["Triage_Score"] = df["PR_Glide"]

    triage_records = df.sort_values("Triage_Score", ascending=False).to_dict(
        orient="records"
    )
    best_by_title: dict[str, float] = {}
    all_titles: set[str] = set()
    for rec in triage_records:
        t_str = str(rec["Title"])
        sc_val = float(rec["Triage_Score"])
        all_titles.add(t_str)
        if t_str not in best_by_title or sc_val > best_by_title[t_str]:
            best_by_title[t_str] = sc_val

    scores_arr = np.asarray(list(best_by_title.values()), dtype=np.float64)
    threshold = float(np.quantile(scores_arr, 1.0 - float(args.percentile_cutoff)))
    passing_score = {t for t, sc in best_by_title.items() if sc >= threshold}
    forced_set = set(args.benchmark_ligands) if args.benchmark_ligands else set()
    if args.native_ligand:
        forced_set.add(args.native_ligand)
        for t in all_titles:
            if args.native_ligand.lower() == t.lower():
                forced_set.add(t)

    kept_ligands = passing_score | (forced_set & all_titles)
    top_k = int(args.top_k_frames)
    kept_counts: dict[str, int] = {}
    wl_rows: list[dict[str, str]] = []
    for rec in triage_records:
        t_str = str(rec["Title"])
        if t_str not in kept_ligands:
            continue
        cur_c = kept_counts[t_str] if t_str in kept_counts else 0
        if cur_c < top_k:
            wl_rows.append({"Title": t_str, "Frame": str(rec["Frame"])})
            kept_counts[t_str] = cur_c + 1

    pd.DataFrame(wl_rows, columns=["Title", "Frame"]).to_csv(
        Path(args.output), index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Docking & Rescoring Consensus Aggregator"
    )
    parser.add_argument(
        "--mode",
        default="summarize",
        choices=["summarize", "funnel"],
    )
    parser.add_argument("--docking_dir", default="")
    parser.add_argument("--plan", default="")
    parser.add_argument("--analysis_dir", default="")
    parser.add_argument("--native_ligand", default="")
    parser.add_argument("--benchmark_ligands", nargs="*", default=[])
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--glide_csvs", nargs="*", default=[])
    parser.add_argument("--gnina_sdfs", nargs="*", default=[])
    parser.add_argument("--top_k_frames", type=int, default=3)
    parser.add_argument("--percentile_cutoff", type=float, default=0.50)
    parser.add_argument("--output", default="funnel_whitelist.csv")
    args = parser.parse_args()

    if args.mode == "funnel":
        cmd_funnel(args)
    else:
        cmd_summarize(args)


if __name__ == "__main__":
    main()
