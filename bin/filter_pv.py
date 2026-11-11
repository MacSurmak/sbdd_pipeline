"""
Worker script executed via $SCHRODINGER/run python3.
Filters a Pose Viewer file, keeping only ligands explicitly present in the whitelist for a given frame.
Supports splitting the filtered poses into chunks of N poses, each with the receptor prepended,
enabling massive distributed Prime MM-GBSA across cluster nodes.
"""

import argparse
import sys
import csv
from schrodinger import structure


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter Pose Viewer file by whitelist and optionally chunk"
    )
    parser.add_argument("--input", required=True, help="Input _pv.maegz file")
    parser.add_argument("--whitelist", required=True, help="Path to whitelist.csv")
    parser.add_argument("--frame", required=True, help="Current frame ID")
    parser.add_argument(
        "--max_poses", type=int, default=1, help="Maximum poses per ligand for MM-GBSA"
    )
    parser.add_argument(
        "--out_prefix",
        default="",
        help="Prefix for chunked outputs, e.g. frame_filtered",
    )
    parser.add_argument(
        "--batch_size",
        "--chunk_size",
        dest="batch_size",
        type=int,
        default=25,
        help="Poses per chunk",
    )
    parser.add_argument(
        "--output", default="", help="Optional single output _pv.maegz file"
    )
    args = parser.parse_args()

    allowed_titles = set()
    with open(args.whitelist, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            f_clean = str(row["Frame"]).strip()
            req_clean = str(args.frame).strip()
            if f_clean == req_clean:
                allowed_titles.add(row["Title"].strip())

    receptor = None
    whitelisted_poses = []
    pose_counts = {}

    with structure.StructureReader(args.input) as reader:
        for i, st in enumerate(reader):
            if i == 0:
                receptor = st.copy()
                continue

            title = (
                str(st.property["s_m_title"]).strip()
                if (
                    "s_m_title" in st.property
                    and st.property["s_m_title"] is not None
                )
                else (str(st.title).strip() if st.title else "")
            )
            is_match = title in allowed_titles
            cur_count = pose_counts[title] if title in pose_counts else 0
            if is_match and cur_count < args.max_poses:
                whitelisted_poses.append(st.copy())
                pose_counts[title] = cur_count + 1

    if not whitelisted_poses:
        print(
            f"FATAL: Frame {args.frame}: No whitelisted poses found. Filter returned empty result.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(
        f"Frame {args.frame}: Identified receptor and {len(whitelisted_poses)} whitelisted poses."
    )

    # 1. Single file output if requested
    if args.output:
        with structure.StructureWriter(args.output) as writer:
            if receptor:
                writer.append(receptor)
            for p in whitelisted_poses:
                writer.append(p)
        print(f"Wrote single filtered PV to {args.output}")

    # Ensure receptor is explicitly flagged as glide receptor for Prime
    if receptor:
        receptor.property["b_glide_receptor"] = 1

    # 2. Chunked output if out_prefix specified
    if args.out_prefix:
        if not whitelisted_poses:
            print(
                f"Frame {args.frame}: No whitelisted poses found. Skipping chunk generation."
            )
        else:
            chunk_idx = 0
            for i in range(0, len(whitelisted_poses), args.batch_size):
                chunk = whitelisted_poses[i : i + args.batch_size]
                chunk_file = f"{args.out_prefix}_c{chunk_idx}.maegz"
                with structure.StructureWriter(chunk_file) as writer:
                    if receptor:
                        writer.append(receptor)
                    for p in chunk:
                        writer.append(p)
                print(
                    f"Wrote chunk {chunk_idx}: receptor + {len(chunk)} poses -> {chunk_file}"
                )
                chunk_idx += 1


if __name__ == "__main__":
    main()
