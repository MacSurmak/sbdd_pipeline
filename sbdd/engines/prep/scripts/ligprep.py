#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.schrodinger.ligprep
=========================================================================================
ARCHITECTURAL ROLE & STEREOCHEMICAL INVARIANT:
  Executes high-throughput batch ligand preparation (`ligprep -g -epik`) inside the
  Schrödinger Apptainer container.
  The `-g` flag strictly preserves all specified covalent stereocenters (R/S and E/Z
  double bonds) from the input structure, while `-epik` samples physiological protonation
  microstates and tautomers around `target_ph +/- ph_tolerance`.
=========================================================================================
"""

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Final
from schrodinger import structure

SCRIPT_DIR: Final[Path] = Path(__file__).resolve().parent
PROJECT_ROOT: Final[Path] = SCRIPT_DIR.parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sbdd.engines.prep.scripts.common import (
    collect_scratch_logs,
    get_tool,
    reorder_structure_for_update_groups,
    resolve_schrodinger_jobdb_env,
    run_schrodinger_cmd,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Schrödinger LigPrep Batch Worker")
    parser.add_argument("--spec_json", required=True)
    parser.add_argument("--in_sdfs", nargs="+", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--out_receipt", default="batch_prep_receipt.tsv")
    parser.add_argument("--target_ph", required=True)
    parser.add_argument("--ph_tolerance", required=True)
    parser.add_argument("--ff_version", required=True)
    parser.add_argument("--max_states", required=True)
    args = parser.parse_args()

    env = resolve_schrodinger_jobdb_env()
    spec_path = Path(args.spec_json).resolve()
    if not spec_path.exists():
        raise FileNotFoundError(f"FATAL: Batch spec JSON not found: {spec_path}")

    items = json.loads(spec_path.read_text(encoding="utf-8"))
    if len(items) != len(args.in_sdfs):
        raise ValueError(
            f"FATAL: Mismatch between spec_json items ({len(items)}) and staged input files ({len(args.in_sdfs)})!"
        )

    batch_in_sdf = Path("batch_input.sdf")
    with structure.StructureWriter(str(batch_in_sdf)) as writer:
        for item, sdf_file in zip(items, args.in_sdfs):
            st = structure.StructureReader.read(str(sdf_file))
            st.title = str(item["name"])
            st.property["s_m_title"] = str(item["name"])
            writer.append(st)

    batch_out_maegz = Path("batch_out.maegz")
    res = run_schrodinger_cmd(
        get_tool("ligprep")
        + [
            "-isd",
            str(batch_in_sdf),
            "-omae",
            str(batch_out_maegz),
            "-g",
            "-epik",
            "-ph",
            str(args.target_ph),
            "-pht",
            str(args.ph_tolerance),
            "-s",
            str(args.max_states),
            "-bff",
            str(args.ff_version),
            "-NOJOBID",
        ],
        env=env,
        job_name="batch_out",
    )

    if not batch_out_maegz.exists() or batch_out_maegz.stat().st_size == 0:
        print(
            f"FATAL: Ligprep batch output missing or empty!\n"
            f"--- LIGPREP STDOUT ---\n{res.stdout}\n"
            f"--- LIGPREP STDERR ---\n{res.stderr}\n"
            f"{collect_scratch_logs()}",
            file=sys.stderr,
        )
        sys.exit(1)

    grouped_sts: dict[str, list[structure.Structure]] = {}
    with structure.StructureReader(str(batch_out_maegz)) as reader:
        for st in reader:
            t_name = (
                str(st.property["s_m_title"]).strip()
                if (
                    "s_m_title" in st.property
                    and st.property["s_m_title"] is not None
                )
                else (str(st.title).strip() if st.title else "")
            )
            if t_name:
                if t_name not in grouped_sts:
                    grouped_sts[t_name] = []
                grouped_sts[t_name].append(
                    reorder_structure_for_update_groups(st.copy())
                )

    receipt_lines: list[str] = []
    outdir_abs = Path(args.outdir).resolve()
    for item in items:
        sub_name = str(item["name"])
        inchikey = str(item["inchikey"])
        st_list = grouped_sts[sub_name] if sub_name in grouped_sts else []
        if not st_list:
            print(
                f"FATAL: LigPrep produced 0 conformers for substance '{sub_name}' ({inchikey})!\n"
                f"{collect_scratch_logs()}",
                file=sys.stderr,
            )
            sys.exit(1)

        safe_sub_name = re.sub(r"[^A-Za-z0-9._-]+", "_", sub_name).strip("_")
        if not safe_sub_name:
            safe_sub_name = inchikey[:14]
        rel_dir = Path("substances") / inchikey[:2] / inchikey
        rel_dir.mkdir(parents=True, exist_ok=True)
        out_mae = rel_dir / f"{safe_sub_name}_conformers.maegz"
        out_sdf = rel_dir / f"{safe_sub_name}_conformers.sdf"

        with (
            structure.StructureWriter(str(out_mae)) as w_mae,
            structure.StructureWriter(str(out_sdf)) as w_sdf,
        ):
            for st in st_list:
                w_mae.append(st)
                w_sdf.append(st)

        abs_mae = outdir_abs / out_mae
        abs_sdf = outdir_abs / out_sdf
        receipt_lines.append(f"{sub_name}\t{abs_mae}\t{abs_sdf}")

    Path(args.out_receipt).write_text(
        "\n".join(receipt_lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
