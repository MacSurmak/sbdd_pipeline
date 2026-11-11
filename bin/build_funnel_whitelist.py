#!/usr/bin/env python3
"""
bin/build_funnel_whitelist.py
Aggregates Glide and GNINA Rescore data to triage candidates using consensus (Physics + AI),
matching the exact logic from the original SBDD pipeline.
Outputs funnel_whitelist.csv with [Title, Frame].
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
from typing import Final
import pandas as pd

SCRIPT_DIR: Final[Path] = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from utils.parsers import parse_glide_csv, parse_gnina_sdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Build screening funnel whitelist")
    parser.add_argument(
        "--glide_csvs", nargs="+", default=[], help="Glide docking CSV files"
    )
    parser.add_argument(
        "--gnina_sdfs", nargs="+", default=[], help="GNINA rescore SDF files"
    )
    parser.add_argument(
        "--top_k_frames", type=int, default=3, help="Max frames per ligand"
    )
    parser.add_argument(
        "--percentile_cutoff",
        type=float,
        default=0.50,
        help="Fraction of top ligands (e.g. 0.50)",
    )
    parser.add_argument(
        "--benchmark_ligands",
        nargs="*",
        default=[],
        help="Benchmark/control ligands to always preserve",
    )
    parser.add_argument(
        "--native_ligand",
        default="",
        help="Native ligand residue name or title to always preserve",
    )
    parser.add_argument("--output", required=True, help="Output whitelist CSV path")
    args = parser.parse_args()

    glide_by_frame: dict[str, list[Path]] = defaultdict(list)
    for f in args.glide_csvs:
        p = Path(f)
        frame_id = p.stem.replace("_dock", "")
        glide_by_frame[frame_id].append(p)

    gnina_by_frame: dict[str, list[Path]] = defaultdict(list)
    for f in args.gnina_sdfs:
        p = Path(f)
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
            entry: dict[str, str | float | None] = {
                "Title": title,
                "Frame": frame_id,
                "GlideScore": scores["GlideScore"],
                "Resc_CNNaffinity": resc_aff,
            }
            all_data.append(entry)

    df = pd.DataFrame(all_data)
    out_csv = Path(args.output)
    if df.empty:
        raise ValueError("FATAL: No docking data available to build funnel whitelist.")

    # 1. Percentile Ranks (Glide lower is better, CNN higher is better)
    df["PR_Glide"] = df["GlideScore"].rank(ascending=False, pct=True)
    if df["Resc_CNNaffinity"].notna().any():
        df["PR_CNN"] = (
            df["Resc_CNNaffinity"].rank(ascending=True, pct=True).fillna(df["PR_Glide"])
        )
        df["Triage_Score"] = (df["PR_Glide"] + df["PR_CNN"]) / 2.0
    else:
        df["Triage_Score"] = df["PR_Glide"]

    # 2. Cutoff top percentile (e.g. top 50%) and unconditionally keep benchmark controls and native ligand
    best_triage = df.groupby("Title")["Triage_Score"].max()
    threshold = best_triage.quantile(1.0 - args.percentile_cutoff)
    passing_score = set(best_triage[best_triage >= threshold].index)
    forced_set = set(args.benchmark_ligands) if args.benchmark_ligands else set()
    if args.native_ligand:
        forced_set.add(args.native_ligand)
        for t in df["Title"]:
            if args.native_ligand.lower() == t.lower():
                forced_set.add(t)

    kept_ligands = passing_score | (forced_set & set(df["Title"]))

    df_filtered = df[df["Title"].isin(kept_ligands)]

    # 3. Top K frames per ligand
    whitelist = (
        df_filtered.sort_values("Triage_Score", ascending=False)
        .groupby("Title")
        .head(args.top_k_frames)
    )

    whitelist[["Title", "Frame"]].to_csv(out_csv, index=False)
    print(
        f"Screening Funnel: Retained {len(kept_ligands)}/{len(best_triage)} ligands across {len(whitelist)} tasks -> {out_csv}"
    )


if __name__ == "__main__":
    main()
