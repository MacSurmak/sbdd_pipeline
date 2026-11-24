#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.membrane.packmol
=========================================================================================
ARCHITECTURAL ROLE:
  Assembles an explicit asymmetric or symmetric lipid bilayer around a PPM-oriented
  protein-ligand complex using AmberTools `packmol-memgen`.
=========================================================================================
"""

import argparse
import os
from pathlib import Path
from core.runtime.executor import run_isolated_cmd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Assemble explicit lipid bilayer via packmol-memgen"
    )
    parser.add_argument("--pdb", required=True)
    parser.add_argument("--upper_lipids", required=True)
    parser.add_argument("--upper_ratio", required=True)
    parser.add_argument("--lower_lipids", required=True)
    parser.add_argument("--lower_ratio", required=True)
    parser.add_argument("--lipid_pad", required=True)
    parser.add_argument("--wat_pad", required=True)
    parser.add_argument("--nloop", required=True)
    parser.add_argument("--nloop_all", required=True)
    parser.add_argument("--salt_conc", required=True)
    parser.add_argument("--out_id", required=True)
    args = parser.parse_args()

    cmd = [
        "packmol-memgen",
        "--pdb",
        str(args.pdb),
        "--lipids",
        f"{args.upper_lipids}//{args.lower_lipids}",
        "--ratio",
        f"{args.upper_ratio}//{args.lower_ratio}",
        "--preoriented",
        "--dist",
        str(args.lipid_pad),
        "--dist_wat",
        str(args.wat_pad),
        "--nloop",
        str(args.nloop),
        "--nloop_all",
        str(args.nloop_all),
        "--salt",
        "--salt_c",
        "K+",
        "--saltcon",
        str(args.salt_conc),
        "--notprotonate",
        "-o",
        f"{args.out_id}_mem_complex",
    ]
    cache_root = (Path.cwd() / ".packmol_cache").resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    exec_env = os.environ.copy()
    exec_env["NUMBA_CACHE_DIR"] = str(cache_root)
    exec_env["XDG_CACHE_HOME"] = str(cache_root)
    exec_env["HOME"] = str(cache_root)
    run_isolated_cmd(
        cmd,
        desc="Packmol-Memgen Lipid Bilayer Packing",
        timeout_s=7200,
        env=exec_env,
        input_text=None,
    )

    pdb1 = Path(f"{args.out_id}_mem_complex.pdb")
    pdb2 = Path(f"{args.out_id}_mem_complex_mempack.pdb")
    if pdb2.exists():
        pdb2.rename(pdb1)
    if not pdb1.exists() or pdb1.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Packmol-Memgen failed to generate output PDB: {pdb1}"
        )


if __name__ == "__main__":
    main()
