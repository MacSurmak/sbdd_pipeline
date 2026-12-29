#!/usr/bin/env python3
"""
=========================================================================================
MODULE: sbdd.engines.gromacs.trjconv
=========================================================================================
ARCHITECTURAL ROLE & ZERO-DUPLICATION LAW:
  Concatenates raw production MD trajectory chunks (`md_1.xtc`..`md_N.xtc`), repairs
  periodic boundary conditions (`-pbc whole` -> `-center -pbc mol -ur compact`),
  performs rotational+translational fitting (`-fit rot+trans`), and strips bulk solvent
  and membrane lipids in a single streaming pipeline inside node-local `$SLURM_TMPDIR`.
  Only the lightweight dry complex trajectory (`trajectory_clean.xtc`), reference PDB
  (`complex_ref.pdb`), and MM-PBSA index (`complex_clean.ndx`) are published to storage.
=========================================================================================
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
from pathlib import Path
from typing import Final

from sbdd.engines.gromacs.ndx_posre import add_mmpbsa_groups, ensure_complex_ndx_group
from sbdd.orchestration.contracts import CommandSpec
from sbdd.orchestration.runner import ProcessRunner

_TRJCONV_TIMEOUT_S: Final[int] = 7200


@dataclass(frozen=True)
class TrjconvRequest:
    """Validated parameters for single-pass GROMACS trajectory cleaning in scratch."""

    xtcs: tuple[Path, ...]
    tpr: Path
    pbc_center: str
    pbc_extract: str
    out_xtc: Path
    out_pdb: Path
    dry_top: Path
    out_ndx: Path | None = None
    ligand: str = ""
    gmx_bin: str = "gmx"


def _run_gmx(
    runner: ProcessRunner,
    cmd: list[str],
    *,
    cwd: Path,
    stdin_text: str | None,
) -> None:
    spec = CommandSpec(argv=tuple(cmd), timeout_seconds=_TRJCONV_TIMEOUT_S)
    res = runner.run(spec, cwd=cwd, stdin_text=stdin_text)
    if res.returncode != 0:
        raise RuntimeError(
            f"GROMACS trjconv/make_ndx failed with rc={res.returncode}: {res.stderr.strip()}"
        )


def _write_dry_reference_pdb(dry_top_p: Path, frame0_gro: Path, out_pdb: Path, tpr: Path) -> None:
    if not dry_top_p.exists() or dry_top_p.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Dry topology file missing or empty: {dry_top_p}"
        )
    pmd = importlib.import_module("parmed")
    dry_struct = pmd.load_file(str(dry_top_p))
    gro_struct = pmd.load_file(str(frame0_gro))
    if len(dry_struct.atoms) != len(gro_struct.atoms):
        raise ValueError(
            f"FATAL: Atom count mismatch between dry topology ({len(dry_struct.atoms)}) "
            f"and extracted COMPLEX ({len(gro_struct.atoms)}) in {tpr}!"
        )
    dry_struct.coordinates = gro_struct.coordinates
    dry_struct.save(str(out_pdb), overwrite=True)


def run_trjconv(
    req: TrjconvRequest,
    *,
    work_dir: Path | None = None,
    runner: ProcessRunner | None = None,
) -> Path:
    """Executes streaming trjcat -> make_ndx -> pbc whole -> center/mol -> rot+trans fit -> dry PDB/NDX."""
    if not req.xtcs:
        raise ValueError("FATAL: At least one input XTC trajectory chunk is required.")
    cwd = (work_dir if work_dir is not None else Path.cwd()).resolve()
    proc = runner if runner is not None else ProcessRunner()

    gmx_bin = req.gmx_bin
    tgt = str(req.xtcs[0])
    if len(req.xtcs) > 1:
        _run_gmx(
            proc,
            [gmx_bin, "trjcat", "-f", *[str(x) for x in req.xtcs], "-o", "scratch_concat.xtc"],
            cwd=cwd,
            stdin_text=None,
        )
        tgt = "scratch_concat.xtc"

    ndx_path = cwd / "index.ndx"
    _run_gmx(
        proc,
        [gmx_bin, "make_ndx", "-f", str(req.tpr), "-o", str(ndx_path)],
        cwd=cwd,
        stdin_text="q\n",
    )

    dry_top_p = req.dry_top.resolve()
    if str(req.dry_top).strip() in ("", "NO_DRY_TOP"):
        raise ValueError(
            "FATAL: --dry_top (complex_dry.prmtop) is required for topological [ COMPLEX ] extraction!"
        )
    ensure_complex_ndx_group(ndx_path=ndx_path, dry_top_path=dry_top_p)

    _run_gmx(
        proc,
        [gmx_bin, "trjconv", "-s", str(req.tpr), "-f", tgt, "-o", "pbc_whole.xtc", "-pbc", "whole"],
        cwd=cwd,
        stdin_text="0\n",
    )
    _run_gmx(
        proc,
        [
            gmx_bin,
            "trjconv",
            "-s",
            str(req.tpr),
            "-f",
            "pbc_whole.xtc",
            "-n",
            str(ndx_path),
            "-o",
            "pbc_centered.xtc",
            "-center",
            "-pbc",
            "mol",
            "-ur",
            "compact",
        ],
        cwd=cwd,
        stdin_text=f"{req.pbc_center}\n{req.pbc_extract}\n",
    )

    out_xtc = req.out_xtc if req.out_xtc.is_absolute() else (cwd / req.out_xtc)
    out_pdb = req.out_pdb if req.out_pdb.is_absolute() else (cwd / req.out_pdb)

    _run_gmx(
        proc,
        [
            gmx_bin,
            "trjconv",
            "-s",
            str(req.tpr),
            "-f",
            "pbc_centered.xtc",
            "-n",
            str(ndx_path),
            "-o",
            str(out_xtc),
            "-fit",
            "rot+trans",
        ],
        cwd=cwd,
        stdin_text=f"Protein\n{req.pbc_extract}\n",
    )
    frame0_path = cwd / "frame0_clean.gro"
    _run_gmx(
        proc,
        [
            gmx_bin,
            "trjconv",
            "-s",
            str(req.tpr),
            "-f",
            str(out_xtc),
            "-n",
            str(ndx_path),
            "-o",
            str(frame0_path),
            "-dump",
            "0",
        ],
        cwd=cwd,
        stdin_text=f"{req.pbc_extract}\n",
    )

    _write_dry_reference_pdb(dry_top_p, frame0_path, out_pdb, req.tpr)
    if frame0_path.exists():
        frame0_path.unlink()

    if req.out_ndx is not None:
        out_ndx = req.out_ndx if req.out_ndx.is_absolute() else (cwd / req.out_ndx)
        _run_gmx(
            proc,
            [gmx_bin, "make_ndx", "-f", str(out_pdb), "-o", str(out_ndx)],
            cwd=cwd,
            stdin_text="q\n",
        )
        if req.ligand.strip():
            add_mmpbsa_groups(
                ndx_path=out_ndx,
                pdb_path=out_pdb,
                ligand_name=req.ligand.strip(),
            )

    for tmp_name in ("pbc_whole.xtc", "pbc_centered.xtc", "scratch_concat.xtc"):
        tmp_p = cwd / tmp_name
        if tmp_p.exists():
            tmp_p.unlink()

    return out_xtc


def main() -> None:
    """CLI entrypoint invoked by NodeRunner via `python -m sbdd.engines.gromacs.trjconv`."""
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
    parser.add_argument("--dry_top", required=True)
    parser.add_argument("--gmx_bin", default="gmx")
    args = parser.parse_args()

    out_ndx = Path(args.out_ndx) if str(args.out_ndx).strip() else None
    req = TrjconvRequest(
        xtcs=tuple(Path(x) for x in args.xtcs),
        tpr=Path(args.tpr),
        pbc_center=str(args.pbc_center),
        pbc_extract=str(args.pbc_extract),
        out_xtc=Path(args.out_xtc),
        out_pdb=Path(args.out_pdb),
        dry_top=Path(args.dry_top),
        out_ndx=out_ndx,
        ligand=str(args.ligand),
        gmx_bin=str(args.gmx_bin),
    )
    run_trjconv(req)


if __name__ == "__main__":
    main()
