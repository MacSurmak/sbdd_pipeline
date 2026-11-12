#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.schrodinger.prime_mmgbsa
=========================================================================================
ARCHITECTURAL ROLE & DRY CONSOLIDATION:
  Unified Prime MM-GBSA free-energy rescoring and Pose Viewer filtering worker executed
  inside the Schrödinger Apptainer container (`/opt/containers/bin/schrodinger`).
  Consolidates `bin/filter_pv.py` and `cmd_prime_mmgbsa` from `bin/wrap_schrodinger.py`.
=========================================================================================
"""

import argparse
import csv
from pathlib import Path
import sys
from typing import Final
from schrodinger import structure

SCRIPT_DIR: Final[Path] = Path(__file__).resolve().parent
PROJECT_ROOT: Final[Path] = SCRIPT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from workers.schrodinger.common import (
    distill_schrodinger_errors,
    get_tool,
    resolve_schrodinger_jobdb_env,
    run_schrodinger_cmd,
)


def cmd_filter_pv(args: argparse.Namespace) -> None:
    allowed_titles: set[str] = set()
    if args.whitelist and Path(args.whitelist).exists():
        with open(args.whitelist, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                f_name = (
                    str(row["Frame"]).strip()
                    if "Frame" in row
                    else (str(row["Receptor"]).strip() if "Receptor" in row else "")
                )
                if not f_name or f_name == str(args.frame).strip():
                    if "Title" in row and row["Title"]:
                        allowed_titles.add(str(row["Title"]).strip())

    receptor = None
    if args.receptor and Path(args.receptor).exists():
        receptor = structure.StructureReader.read(args.receptor)
        receptor.property["b_glide_receptor"] = 1

    whitelisted_poses = []
    pose_counts: dict[str, int] = {}

    with structure.StructureReader(args.input) as reader:
        for i, st in enumerate(reader):
            is_rec_prop = (
                "b_glide_receptor" in st.property
                and st.property["b_glide_receptor"] == 1
            )
            if receptor is None and i == 0 and (is_rec_prop or st.atom_total > 500):
                receptor = st.copy()
                receptor.property["b_glide_receptor"] = 1
                continue

            title = (
                str(st.property["s_m_title"]).strip()
                if (
                    "s_m_title" in st.property
                    and st.property["s_m_title"] is not None
                )
                else (str(st.title).strip() if st.title else "")
            )
            cur_count = pose_counts[title] if title in pose_counts else 0
            if (not allowed_titles or title in allowed_titles) and cur_count < int(args.max_poses):
                whitelisted_poses.append(st.copy())
                pose_counts[title] = cur_count + 1

    if not whitelisted_poses:
        print(
            f"FATAL: Frame {args.frame}: No matching poses found in {args.input}.",
            file=sys.stderr,
        )
        sys.exit(1)

    if receptor is None:
        raise ValueError(
            f"FATAL: Frame {args.frame}: Receptor structure could not be identified! "
            "Pass an explicit --receptor <receptor.mae> argument."
        )

    receptor.property["b_glide_receptor"] = 1

    if args.output:
        with structure.StructureWriter(args.output) as writer:
            if receptor is not None:
                writer.append(receptor)
            for p in whitelisted_poses:
                writer.append(p)

    if args.out_prefix:
        b_size = int(args.batch_size)
        for chunk_idx, i in enumerate(range(0, len(whitelisted_poses), b_size)):
            chunk = whitelisted_poses[i : i + b_size]
            chunk_file = f"{args.out_prefix}_c{chunk_idx}.maegz"
            with structure.StructureWriter(chunk_file) as writer:
                if receptor is not None:
                    writer.append(receptor)
                for p in chunk:
                    writer.append(p)


def cmd_prime_mmgbsa(args: argparse.Namespace) -> None:
    env = resolve_schrodinger_jobdb_env()
    job_name = f"{args.job_id}_mmgbsa"

    cmd = get_tool("prime_mmgbsa") + [
        "-job_type",
        str(args.job_type),
        "-csv_output",
        "yes",
        "-out_type",
        "PV",
        "-jobname",
        job_name,
        "-HOST",
        "localhost",
        "-NJOBS",
        "1",
        "-OVERWRITE",
        "-WAIT",
    ]
    if args.membrane:
        cmd.append("-membrane")
    cmd.append(str(args.pv_maegz))

    run_schrodinger_cmd(cmd, env=env, job_name=job_name)

    canonical_csv = Path(f"{args.job_id}_mmgbsa-out.csv")
    canonical_mae = Path(f"{args.job_id}_mmgbsa-out.maegz")

    gen_csv_1 = Path(f"{job_name}-out.csv")
    gen_csv_2 = Path(f"{job_name}.csv")
    if not canonical_csv.exists():
        if gen_csv_1.exists():
            gen_csv_1.rename(canonical_csv)
        elif gen_csv_2.exists():
            gen_csv_2.rename(canonical_csv)

    gen_mae_1 = Path(f"{job_name}-out.maegz")
    gen_mae_2 = Path(f"{job_name}.maegz")
    if not canonical_mae.exists():
        if gen_mae_1.exists():
            gen_mae_1.rename(canonical_mae)
        elif gen_mae_2.exists():
            gen_mae_2.rename(canonical_mae)

    if not canonical_csv.exists() or not canonical_mae.exists():
        distilled = distill_schrodinger_errors(job_name, "")
        print(
            f"FATAL: Prime MM-GBSA failed to generate deliverables for '{args.job_id}'!\n"
            f"Root Cause: {distilled}",
            file=sys.stderr,
        )
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Schrödinger Prime MM-GBSA Worker")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    p_flt = subparsers.add_parser("filter_pv")
    p_flt.add_argument("--input", required=True)
    p_flt.add_argument("--receptor", default="")
    p_flt.add_argument("--whitelist", default="")
    p_flt.add_argument("--frame", required=True)
    p_flt.add_argument("--max_poses", type=int, default=1)
    p_flt.add_argument("--out_prefix", default="")
    p_flt.add_argument("--batch_size", type=int, default=25)
    p_flt.add_argument("--output", default="")

    p_prm = subparsers.add_parser("prime_mmgbsa")
    p_prm.add_argument("--pv_maegz", required=True)
    p_prm.add_argument("--job_type", required=True)
    p_prm.add_argument("--job_id", required=True)
    p_prm.add_argument("--membrane", action="store_true")

    args = parser.parse_args()
    if args.subcommand == "filter_pv":
        cmd_filter_pv(args)
    elif args.subcommand == "prime_mmgbsa":
        cmd_prime_mmgbsa(args)


if __name__ == "__main__":
    main()
