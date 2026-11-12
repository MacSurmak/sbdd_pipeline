#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.gromacs.trjconv
=========================================================================================
ARCHITECTURAL ROLE & ZERO-DUPLICATION LAW:
  Concatenates raw production MD trajectory chunks (`md_1.xtc`..`md_N.xtc`), repairs
  periodic boundary conditions (`-pbc whole` -> `-center -pbc mol -ur compact`),
  performs rotational+translational fitting (`-fit rot+trans`), and strips bulk solvent
  and membrane lipids in a single streaming pipeline inside node-local `$SLURM_TMPDIR`.
  Only the lightweight dry complex trajectory (`trajectory_clean.xtc`), reference PDB
  (`complex_ref.pdb`), and MM-PBSA index (`complex_clean.ndx`) are published to `/shared`.
=========================================================================================
"""

import argparse
from pathlib import Path
import parmed as pmd
from core.runtime.executor import resolve_container_binary, run_isolated_cmd
from workers.gromacs.ndx_posre import add_mmpbsa_groups, ensure_complex_ndx_group


def _run_gmx(cmd: list[str], input_str: str | None) -> None:
    run_isolated_cmd(
        cmd,
        desc="GROMACS trjconv/make_ndx",
        timeout_s=7200,
        env=None,
        input_text=input_str,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream-clean GROMACS trajectory chunks in node-local scratch"
    )
    parser.add_argument("--xtcs", nargs="+", required=True)
    parser.add_argument("--tpr", required=True)
    parser.add_argument("--pbc_center", required=True)
    parser.add_argument("--pbc_extract", required=True)
    parser.add_argument("--out_xtc", required=True)
    parser.add_argument("--out_pdb", required=True)
    parser.add_argument("--out_ndx", default="")
    parser.add_argument("--ligand", default="")
    parser.add_argument("--dry_top", default="")
    parser.add_argument("--water_names", required=True)
    parser.add_argument("--ion_names", required=True)
    parser.add_argument("--lipid_names", required=True)
    args = parser.parse_args()

    gmx_bin = resolve_container_binary("gmx", "/opt/containers/bin/gmx")
    tgt = args.xtcs[0]
    if len(args.xtcs) > 1:
        _run_gmx(
            [gmx_bin, "trjcat", "-f"]
            + list(args.xtcs)
            + ["-o", "scratch_concat.xtc", "-cat"],
            input_str=None,
        )
        tgt = "scratch_concat.xtc"

    _run_gmx(
        [gmx_bin, "make_ndx", "-f", str(args.tpr), "-o", "index.ndx"],
        input_str="q\n",
    )
    dry_top_raw = str(args.dry_top).strip() if args.dry_top else ""
    dry_top_p = (
        Path(dry_top_raw).resolve()
        if (dry_top_raw and dry_top_raw != "NO_DRY_TOP")
        else None
    )
    ensure_complex_ndx_group(
        ndx_path=Path("index.ndx"),
        water_names=str(args.water_names),
        ion_names=str(args.ion_names),
        lipid_names=str(args.lipid_names),
        dry_top_path=dry_top_p,
    )
    _run_gmx(
        [
            gmx_bin,
            "trjconv",
            "-s",
            str(args.tpr),
            "-f",
            tgt,
            "-o",
            "pbc_whole.xtc",
            "-pbc",
            "whole",
        ],
        input_str="0\n",
    )
    _run_gmx(
        [
            gmx_bin,
            "trjconv",
            "-s",
            str(args.tpr),
            "-f",
            "pbc_whole.xtc",
            "-n",
            "index.ndx",
            "-o",
            "pbc_centered.xtc",
            "-center",
            "-pbc",
            "mol",
            "-ur",
            "compact",
        ],
        input_str=f"{args.pbc_center}\n{args.pbc_extract}\n",
    )
    _run_gmx(
        [
            gmx_bin,
            "trjconv",
            "-s",
            str(args.tpr),
            "-f",
            "pbc_centered.xtc",
            "-n",
            "index.ndx",
            "-o",
            str(args.out_xtc),
            "-fit",
            "rot+trans",
        ],
        input_str=f"Protein\n{args.pbc_extract}\n",
    )
    _run_gmx(
        [
            gmx_bin,
            "trjconv",
            "-s",
            str(args.tpr),
            "-f",
            str(args.out_xtc),
            "-n",
            "index.ndx",
            "-o",
            "frame0_clean.gro",
            "-dump",
            "0",
        ],
        input_str=f"{args.pbc_extract}\n",
    )

    has_valid_dry_top = False
    if dry_top_p is not None and dry_top_p.exists() and dry_top_p.stat().st_size > 0:
        dry_struct = pmd.load_file(str(dry_top_p))
        gro_struct = pmd.load_file("frame0_clean.gro")
        if len(dry_struct.atoms) == len(gro_struct.atoms):
            dry_struct.coordinates = gro_struct.coordinates
            dry_struct.save(str(args.out_pdb), overwrite=True)
            has_valid_dry_top = True

    if not has_valid_dry_top:
        _run_gmx(
            [
                gmx_bin,
                "trjconv",
                "-s",
                str(args.tpr),
                "-f",
                str(args.out_xtc),
                "-n",
                "index.ndx",
                "-o",
                str(args.out_pdb),
                "-dump",
                "0",
            ],
            input_str=f"{args.pbc_extract}\n",
        )

    frame0_path = Path("frame0_clean.gro")
    if frame0_path.exists():
        frame0_path.unlink()

    if args.out_ndx:
        _run_gmx(
            [gmx_bin, "make_ndx", "-f", str(args.out_pdb), "-o", str(args.out_ndx)],
            input_str="q\n",
        )
        if args.ligand:
            add_mmpbsa_groups(
                ndx_path=Path(args.out_ndx),
                pdb_path=Path(args.out_pdb),
                ligand_name=str(args.ligand),
            )

    for tmp in ("pbc_whole.xtc", "pbc_centered.xtc", "scratch_concat.xtc"):
        if Path(tmp).exists():
            Path(tmp).unlink()


if __name__ == "__main__":
    main()
