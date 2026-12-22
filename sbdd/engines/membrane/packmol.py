#!/usr/bin/env python3
"""
=========================================================================================
MODULE: sbdd.engines.membrane.packmol
=========================================================================================
ARCHITECTURAL ROLE:
  Assembles an explicit asymmetric or symmetric lipid bilayer around a PPM-oriented
  protein-ligand complex using AmberTools `packmol-memgen`.
=========================================================================================
"""

import argparse
import os
from pathlib import Path
from typing import Final

from sbdd.orchestration.contracts import CommandSpec
from sbdd.orchestration.runner import ProcessRunner, resolve_binary

_PACKMOL_TIMEOUT_S: Final[int] = 7200
_DEFAULT_CONTAINERS_BIN_DIR: Final[Path] = Path("/opt/containers/bin")


def _resolve_packmol_binary(
    binary_name: str,
    *,
    containers_bin_dir: Path = _DEFAULT_CONTAINERS_BIN_DIR,
) -> str:
    """Resolves packmol-memgen with container-first precedence for bare executable names."""
    if "/" not in binary_name and os.sep not in binary_name:
        container_candidate = containers_bin_dir.expanduser().resolve() / binary_name
        if (
            container_candidate.exists()
            and container_candidate.is_file()
            and os.access(container_candidate, os.X_OK)
        ):
            return str(container_candidate)
    return str(resolve_binary(binary_name, containers_bin_dir=containers_bin_dir))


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

    cmd = (
        _resolve_packmol_binary("packmol-memgen"),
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
    )
    cache_root = (Path.cwd() / ".packmol_cache").resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    env_overrides = {
        "NUMBA_CACHE_DIR": str(cache_root),
        "XDG_CACHE_HOME": str(cache_root),
        "HOME": str(cache_root),
    }
    ProcessRunner().run(
        CommandSpec(
            argv=cmd,
            timeout_seconds=_PACKMOL_TIMEOUT_S,
            env_overrides=env_overrides,
        ),
        cwd=Path.cwd(),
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
