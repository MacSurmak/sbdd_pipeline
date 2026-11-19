#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.schrodinger.glide
=========================================================================================
ARCHITECTURAL ROLE & DRY CONSOLIDATION:
  Unified Glide receptor-grid and pose-sampling worker executed inside the Schrödinger
  Apptainer container (`/opt/containers/bin/schrodinger`).
  Consolidates 5 formerly fragmented scripts into subcommands:
    1. `assemble_mae`: Merges apo receptor MAE with structural cofactor/ion MAEs.
    2. `gridgen`: Computes reference ligand centroid and builds Glide `grid.zip`.
    3. `glide_dock`: Executes Glide SP/XP/HTVS docking in isolated `$SCHRODINGER_JOBDB`
       and exports docked ligand poses to `.sdf`.
    4. `merge_pv`: Merges chunked Pose Viewer (`_pv.maegz`), `.csv`, and `.sdf` outputs
       while preserving the holo receptor strictly once at index 0.
    5. `pv_to_sdf`: Extracts ligand poses from a Pose Viewer file into a V2000 `.sdf`.
=========================================================================================
"""

import argparse
import csv
import os
from pathlib import Path
import sys
from typing import Final
from rdkit import Chem, RDLogger
from schrodinger import structure

SCRIPT_DIR: Final[Path] = Path(__file__).resolve().parent
PROJECT_ROOT: Final[Path] = SCRIPT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from workers.schrodinger.common import (
    get_tool,
    resolve_schrodinger_jobdb_env,
    run_schrodinger_cmd,
)


def cmd_assemble_mae(args: argparse.Namespace) -> None:
    st = structure.StructureReader.read(args.rec_mae)
    for het_path in args.hetero_maes:
        het_st = structure.StructureReader.read(het_path)
        st.extend(het_st)
    st.write(args.out_mae)


def cmd_gridgen(args: argparse.Namespace) -> None:
    env = resolve_schrodinger_jobdb_env()
    st = structure.StructureReader.read(args.ref_lig_mae)
    if st.atom_total == 0:
        raise ValueError("FATAL: Empty reference ligand in gridgen!")
    cx = sum(a.x for a in st.atom) / st.atom_total
    cy = sum(a.y for a in st.atom) / st.atom_total
    cz = sum(a.z for a in st.atom) / st.atom_total

    with open("gridgen.in", "w", encoding="utf-8") as f:
        f.write(f"GRIDFILE {args.out_zip}\n")
        f.write(f"RECEP_FILE {args.receptor_mae}\n")
        f.write(f"GRID_CENTER {cx:.4f}, {cy:.4f}, {cz:.4f}\n")
        f.write(f"INNERBOX {args.inner_box}\n")
        f.write(f"OUTERBOX {args.outer_box}\n")
        f.write(f"FORCEFIELD {args.forcefield}\n")
        f.write(f"RECEP_VSCALE {args.recep_vscale}\n")
        f.write(f"RECEP_CCUT {args.recep_ccut}\n")

    run_schrodinger_cmd(
        get_tool("glide") + ["gridgen.in", "-OVERWRITE", "-NOJOBID"],
        env=env,
        job_name="gridgen",
    )


def cmd_glide_dock(args: argparse.Namespace) -> None:
    env = resolve_schrodinger_jobdb_env()
    postdock_val = (
        "yes" if str(args.postdock).lower() in ("true", "yes", "1") else "no"
    )
    epik_val = (
        "yes" if str(args.epik_penalties).lower() in ("true", "yes", "1") else "no"
    )
    with open("dock.in", "w", encoding="utf-8") as f:
        f.write(f"GRIDFILE {args.grid_zip}\n")
        f.write(f"LIGANDFILE {args.ligands_mae}\n")
        f.write(f"PRECISION {args.precision}\n")
        f.write(f"POSES_PER_LIG {args.poses_per_lig}\n")
        f.write(
            f"POSTDOCK {postdock_val}\nEPIK_PENALTIES {epik_val}\nSAMPLE_RINGS yes\nWRITE_CSV yes\n"
        )
        f.write(f"FORCEFIELD {args.forcefield}\n")
        f.write(f"LIG_VSCALE {args.lig_vscale}\nLIG_CCUT {args.lig_ccut}\n")

    run_schrodinger_cmd(
        get_tool("glide") + ["dock.in", "-OVERWRITE", "-NOJOBID"],
        env=env,
        job_name="dock",
    )

    if Path("dock_pv.maegz").exists():
        Path("dock_pv.maegz").rename(args.out_pv)
    if Path("dock.csv").exists():
        Path("dock.csv").rename(args.out_csv)

    if Path(args.out_pv).exists():
        with (
            structure.StructureReader(args.out_pv) as reader,
            structure.StructureWriter(args.out_sdf) as writer,
        ):
            for i, st in enumerate(reader):
                is_rec_prop = (
                    "b_glide_receptor" in st.property
                    and st.property["b_glide_receptor"] == 1
                )
                if i == 0 and (is_rec_prop or st.atom_total > 500):
                    continue
                writer.append(st)


def cmd_merge_pv(args: argparse.Namespace) -> None:
    receptor_written = False
    pv_files = sorted(args.pv_files)

    with structure.StructureWriter(args.out_pv) as writer:
        for pv_file in pv_files:
            pv_path = Path(pv_file).resolve()
            if not pv_path.exists() or pv_path.stat().st_size == 0:
                raise FileNotFoundError(
                    f"FATAL: PV chunk file is missing or empty: {pv_path}"
                )
            with structure.StructureReader(str(pv_path)) as reader:
                for idx, st in enumerate(reader):
                    if idx == 0:
                        if not receptor_written:
                            st.property["b_glide_receptor"] = 1
                            writer.append(st)
                            receptor_written = True
                        continue
                    writer.append(st)

    if args.out_sdf and args.sdf_files:
        with open(args.out_sdf, "w", encoding="utf-8") as out_sdf_f:
            for sdf_file in sorted(args.sdf_files):
                p = Path(sdf_file)
                if not p.exists() or p.stat().st_size == 0:
                    raise FileNotFoundError(
                        f"FATAL: SDF chunk file is missing or empty: {sdf_file}"
                    )
                out_sdf_f.write(p.read_text(encoding="utf-8", errors="ignore"))

    if args.out_csv and args.csv_files:
        header: list[str] | None = None
        rows: list[list[str]] = []
        for csv_file in sorted(args.csv_files):
            p = Path(csv_file)
            if not p.exists() or p.stat().st_size == 0:
                raise FileNotFoundError(
                    f"FATAL: CSV chunk file is missing or empty: {csv_file}"
                )
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                r = csv.reader(f)
                for r_idx, row in enumerate(r):
                    if r_idx == 0:
                        if header is None:
                            header = row
                    else:
                        rows.append(row)

        with open(args.out_csv, "w", encoding="utf-8", newline="") as out_csv_f:
            w = csv.writer(out_csv_f)
            if header:
                w.writerow(header)
            w.writerows(rows)


def cmd_pv_to_sdf(args: argparse.Namespace) -> None:
    with (
        structure.StructureReader(args.pv) as reader,
        structure.StructureWriter(args.sdf) as writer,
    ):
        for i, st in enumerate(reader):
            is_rec_prop = (
                "b_glide_receptor" in st.property
                and st.property["b_glide_receptor"] == 1
            )
            if i == 0 and (is_rec_prop or st.atom_total > 500):
                continue
            writer.append(st)

    RDLogger.DisableLog("rdApp.*")
    suppl = Chem.SDMolSupplier(args.sdf, removeHs=False, sanitize=False)
    tmp_sdf = f"{args.sdf}.tmp"
    with Chem.SDWriter(tmp_sdf) as w:
        w.SetForceV3000(False)
        for idx, m in enumerate(suppl, start=1):
            if m is None:
                raise ValueError(
                    f"FATAL: Corrupted molecule record at index {idx} in {args.sdf}!"
                )
            w.write(m)
    os.replace(tmp_sdf, args.sdf)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Schrödinger Glide Worker")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    p_asm = subparsers.add_parser("assemble_mae")
    p_asm.add_argument("--rec_mae", required=True)
    p_asm.add_argument("--hetero_maes", nargs="*", default=[])
    p_asm.add_argument("--out_mae", required=True)

    p_grid = subparsers.add_parser("gridgen")
    p_grid.add_argument("--receptor_mae", required=True)
    p_grid.add_argument("--ref_lig_mae", required=True)
    p_grid.add_argument("--inner_box", required=True)
    p_grid.add_argument("--outer_box", required=True)
    p_grid.add_argument("--forcefield", required=True)
    p_grid.add_argument("--recep_vscale", required=True)
    p_grid.add_argument("--recep_ccut", required=True)
    p_grid.add_argument("--out_zip", required=True)

    p_dock = subparsers.add_parser("glide_dock")
    p_dock.add_argument("--grid_zip", required=True)
    p_dock.add_argument("--ligands_mae", required=True)
    p_dock.add_argument("--precision", required=True)
    p_dock.add_argument("--poses_per_lig", required=True)
    p_dock.add_argument("--forcefield", required=True)
    p_dock.add_argument("--epik_penalties", required=True)
    p_dock.add_argument("--postdock", required=True)
    p_dock.add_argument("--lig_vscale", required=True)
    p_dock.add_argument("--lig_ccut", required=True)
    p_dock.add_argument("--out_pv", required=True)
    p_dock.add_argument("--out_csv", required=True)
    p_dock.add_argument("--out_sdf", required=True)

    p_mpv = subparsers.add_parser("merge_pv")
    p_mpv.add_argument("--pv_files", nargs="+", required=True)
    p_mpv.add_argument("--csv_files", nargs="*", default=[])
    p_mpv.add_argument("--sdf_files", nargs="*", default=[])
    p_mpv.add_argument("--out_pv", required=True)
    p_mpv.add_argument("--out_csv", default="")
    p_mpv.add_argument("--out_sdf", default="")

    p_p2s = subparsers.add_parser("pv_to_sdf")
    p_p2s.add_argument("--pv", required=True)
    p_p2s.add_argument("--sdf", required=True)
    p_p2s.add_argument("--max_poses", type=int, default=10)

    args = parser.parse_args()
    if args.subcommand == "assemble_mae":
        cmd_assemble_mae(args)
    elif args.subcommand == "gridgen":
        cmd_gridgen(args)
    elif args.subcommand == "glide_dock":
        cmd_glide_dock(args)
    elif args.subcommand == "merge_pv":
        cmd_merge_pv(args)
    elif args.subcommand == "pv_to_sdf":
        cmd_pv_to_sdf(args)


if __name__ == "__main__":
    main()
