#!/usr/bin/env python3
"""
=========================================================================================
MODULE: sbdd.engines.param.orca
=========================================================================================
ARCHITECTURAL ROLE & DRY CONSOLIDATION:
  Unified quantum chemistry driver for ORCA 6 calculations, replacing the formerly
  duplicated `bin/orca_opt.py` and `bin/orca_esp.py` scripts.

SUPPORTED MODES:
  1. `opt`: Geometry relaxation (xTB2 pre-optimization or B3LYP-D4/def2-SVP refinement).
     Verifies normal termination, extracts optimized Cartesian coordinates from
     `orca_opt.xyz`, and updates the 3D conformer in the output V2000 SDF.
  2. `esp`: Single-point gas-phase Merz-Kollman electrostatic potential evaluation
     (HF/6-31G* TightSCF) for RESP charge fitting.

PROCESS & MPI ISOLATION:
  Prepares OpenMPI/PRRTE environment variables under Slurm cgroups and executes the
  containerized `/opt/containers/bin/orca` wrapper with a hard timeout and strict
  verification of the `"ORCA TERMINATED NORMALLY"` sentinel.
=========================================================================================
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Final
from rdkit import Chem

from sbdd.config.pipeline import ToolRuntimeConfig
from sbdd.domain.chem.sdf import read_first_sdf_mol, write_v2000_sdf
from sbdd.orchestration.runner import resolve_binary

_DEFAULT_CONTAINERS_BIN_DIR: Final[Path] = Path(
    ToolRuntimeConfig().schrodinger_bin
).parent
_MIN_XYZ_LINES: Final[int] = 3
_MIN_XYZ_FIELDS: Final[int] = 4


def setup_orca_environment(nprocs: int) -> dict[str, str]:
    """Prepares execution environment for OpenMPI/PRRTE under Slurm cgroups."""
    env = os.environ.copy()
    cpus_per_task = (
        env["SLURM_CPUS_PER_TASK"]
        if ("SLURM_CPUS_PER_TASK" in env and env["SLURM_CPUS_PER_TASK"].strip())
        else str(nprocs)
    )
    env["SLURM_TASKS_PER_NODE"] = str(cpus_per_task)
    env["SLURM_NTASKS"] = str(cpus_per_task)
    env["SLURM_NPROCS"] = str(cpus_per_task)

    env["PRTE_MCA_rmaps_default_mapping_policy"] = ":oversubscribe"
    env["OMPI_MCA_rmaps_base_oversubscribe"] = "1"
    env["OMPI_MCA_hwloc_base_binding_policy"] = "none"
    env["OMPI_MCA_btl"] = "^openib"
    return env


def _resolve_orca_binary(orca_bin: str, containers_bin_dir: Path) -> str:
    """Resolves ORCA wrapper with container-first precedence for bare names."""
    if "/" not in orca_bin and os.sep not in orca_bin:
        container_candidate = containers_bin_dir.expanduser().resolve() / orca_bin
        if (
            container_candidate.exists()
            and container_candidate.is_file()
            and os.access(container_candidate, os.X_OK)
        ):
            return str(container_candidate)
    return str(resolve_binary(orca_bin, containers_bin_dir=containers_bin_dir))


def execute_orca_job(
    inp_file: Path,
    out_file: Path,
    nprocs: int,
    *,
    orca_bin: str = "orca",
) -> None:
    """Executes ORCA binary with strict process isolation and normal termination check."""
    resolved_orca = _resolve_orca_binary(orca_bin, _DEFAULT_CONTAINERS_BIN_DIR)
    env = setup_orca_environment(nprocs)

    print(f"Exec: {resolved_orca} {inp_file.name}", flush=True)
    res = subprocess.run(
        [resolved_orca, inp_file.name],
        cwd=inp_file.parent,
        capture_output=True,
        text=True,
        env=env,
        timeout=86400,
        check=False,
    )
    combined_out = (res.stdout if res.stdout else "") + (
        res.stderr if res.stderr else ""
    )
    out_file.write_text(combined_out, encoding="utf-8")
    if combined_out:
        print(combined_out, end="", flush=True)

    if not out_file.exists() or out_file.stat().st_size == 0:
        raise RuntimeError(f"FATAL: ORCA failed to produce output log: {out_file}")

    log_content = out_file.read_text(encoding="utf-8", errors="ignore")
    if res.returncode != 0 or "ORCA TERMINATED NORMALLY" not in log_content:
        tail_lines = "\n".join(log_content.splitlines()[-40:])
        raise RuntimeError(
            f"FATAL: ORCA calculation terminated abnormally (exit code {res.returncode})!\n"
            f"--- TAIL OF {out_file.name} ---\n{tail_lines}"
        )


def _resolve_multiplicity(
    mult_arg: int | None, metadata_json_arg: str | None
) -> int:
    if mult_arg is not None:
        return int(mult_arg)
    if not metadata_json_arg:
        raise ValueError(
            "FATAL: Either --mult or --metadata_json must be provided to ORCA driver!"
        )
    meta_p = Path(metadata_json_arg).resolve()
    if not meta_p.exists():
        raise FileNotFoundError(f"FATAL: Metadata JSON not found: {meta_p}")
    return int(json.loads(meta_p.read_text(encoding="utf-8"))["spin_multiplicity"])


def _format_orca_input(
    template_path: Path,
    atoms_data: list[tuple[str, float, float, float]],
    nprocs: int,
    maxcore_mb: int,
    charge: int,
    mult: int,
) -> str:
    if not template_path.exists() or template_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: ORCA template file does not exist or is empty: {template_path}"
        )
    coord_block = "\n".join(
        f"  {elem:<3s} {x:12.6f} {y:12.6f} {z:12.6f}"
        for elem, x, y, z in atoms_data
    )
    tmpl_text = template_path.read_text(encoding="utf-8")
    return (
        tmpl_text.replace("{NPROCS}", str(nprocs))
        .replace("{MAXCORE}", str(maxcore_mb))
        .replace("{CHARGE}", str(charge))
        .replace("{MULT}", str(mult))
        .replace("{COORDINATES}", coord_block)
    )


def _parse_xyz_coords(xyz_path: Path) -> list[tuple[str, float, float, float]]:
    """Parses standard XYZ coordinates preserving empty or '#'-prefixed line 2 comments."""
    raw_lines = xyz_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if len(raw_lines) < _MIN_XYZ_LINES:
        raise ValueError(f"FATAL: Truncated XYZ file (< 3 lines): {xyz_path}")
    count_str = raw_lines[0].strip()
    if not count_str.isdigit():
        raise ValueError(
            f"FATAL: Invalid atom count header '{count_str}' in XYZ file: {xyz_path}"
        )
    expected_n = int(count_str)
    coord_lines = [line.strip() for line in raw_lines[2:] if line.strip()]
    if len(coord_lines) != expected_n:
        raise ValueError(
            f"FATAL: XYZ atom count mismatch in {xyz_path}: header declares {expected_n}, found {len(coord_lines)}!"
        )
    parsed: list[tuple[str, float, float, float]] = []
    for idx, line in enumerate(coord_lines, start=1):
        parts = line.split()
        if len(parts) < _MIN_XYZ_FIELDS:
            raise ValueError(
                f"FATAL: Malformed coordinate line {idx} in {xyz_path}: '{line}'"
            )
        parsed.append((parts[0], float(parts[1]), float(parts[2]), float(parts[3])))
    return parsed


def _extract_atoms_from_input(
    in_path: Path,
) -> tuple[list[tuple[str, float, float, float]], Chem.Mol | None]:
    if not in_path.exists() or in_path.stat().st_size == 0:
        raise FileNotFoundError(f"FATAL: Input structure not found or empty: {in_path}")

    atoms_data: list[tuple[str, float, float, float]] = []
    if in_path.suffix.lower() == ".sdf":
        mol_rdkit = read_first_sdf_mol(in_path, sanitize=False)
        conf = mol_rdkit.GetConformer()
        for idx in range(mol_rdkit.GetNumAtoms()):
            pos = conf.GetAtomPosition(idx)
            elem = mol_rdkit.GetAtomWithIdx(idx).GetSymbol()
            atoms_data.append((elem, float(pos.x), float(pos.y), float(pos.z)))
        return atoms_data, mol_rdkit

    if in_path.suffix.lower() == ".xyz":
        return _parse_xyz_coords(in_path), None

    raise ValueError(f"FATAL: Unsupported input format for ORCA: {in_path.suffix}")


def cmd_opt(args: argparse.Namespace) -> None:
    in_path = Path(args.input).resolve()
    tmpl_path = Path(args.template).resolve()
    mult_val = _resolve_multiplicity(args.mult, args.metadata_json)
    atoms_data, mol_rdkit = _extract_atoms_from_input(in_path)

    inp_content = _format_orca_input(
        tmpl_path,
        atoms_data,
        int(args.nprocs),
        int(args.maxcore_mb),
        int(args.charge),
        mult_val,
    )
    inp_file = Path("orca_opt.inp")
    inp_file.write_text(inp_content, encoding="utf-8")
    out_file = Path(args.out_log).resolve()

    execute_orca_job(inp_file, out_file, int(args.nprocs), orca_bin=args.orca_bin)

    orca_xyz = Path("orca_opt.xyz")
    if not orca_xyz.exists() or orca_xyz.stat().st_size == 0:
        raise FileNotFoundError(
            "FATAL: ORCA completed but 'orca_opt.xyz' was not generated! "
            "Optimization did not converge."
        )

    opt_coords = _parse_xyz_coords(orca_xyz)
    if len(opt_coords) != len(atoms_data):
        raise ValueError(
            f"FATAL: Optimized atom count ({len(opt_coords)}) does not match input ({len(atoms_data)})!"
        )

    if args.out_xyz:
        shutil.copy2(orca_xyz, Path(args.out_xyz).resolve())

    if args.out_sdf:
        if mol_rdkit is None:
            raise ValueError(
                "FATAL: Cannot export SDF deliverable when input was pure XYZ."
            )
        conf = mol_rdkit.GetConformer()
        for idx, (_elem, x_val, y_val, z_val) in enumerate(opt_coords):
            conf.SetAtomPosition(idx, (x_val, y_val, z_val))
        write_v2000_sdf(Path(args.out_sdf).resolve(), [mol_rdkit])

    print(
        f"✓ Successfully converged ORCA optimization ({tmpl_path.stem}): {len(opt_coords)} atoms.",
        flush=True,
    )


def cmd_esp(args: argparse.Namespace) -> None:
    in_path = Path(args.sdf).resolve()
    tmpl_path = Path(args.template).resolve()
    mult_val = _resolve_multiplicity(args.mult, args.metadata_json)
    atoms_data, _ = _extract_atoms_from_input(in_path)

    inp_content = _format_orca_input(
        tmpl_path,
        atoms_data,
        int(args.nprocs),
        int(args.maxcore_mb),
        int(args.charge),
        mult_val,
    )
    inp_file = Path("orca_esp.inp")
    inp_file.write_text(inp_content, encoding="utf-8")
    out_file = Path(args.out_log).resolve()

    execute_orca_job(inp_file, out_file, int(args.nprocs), orca_bin=args.orca_bin)
    print(
        f"✓ Successfully calculated ORCA ESP grid ({tmpl_path.stem}): {out_file.name}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified ORCA Quantum Chemistry Driver (Geometry Opt & ESP)"
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    p_opt = subparsers.add_parser("opt")
    p_opt.add_argument("--template", required=True)
    p_opt.add_argument("--input", required=True)
    p_opt.add_argument("--charge", required=True, type=int)
    p_opt.add_argument("--mult", type=int, default=None)
    p_opt.add_argument("--metadata_json", default=None)
    p_opt.add_argument("--nprocs", type=int, required=True)
    p_opt.add_argument("--maxcore_mb", type=int, required=True)
    p_opt.add_argument("--out_xyz", default="")
    p_opt.add_argument("--out_sdf", default="")
    p_opt.add_argument("--out_log", default="orca_opt.out")
    p_opt.add_argument("--orca_bin", default="orca")

    p_esp = subparsers.add_parser("esp")
    p_esp.add_argument("--template", required=True)
    p_esp.add_argument("--sdf", required=True)
    p_esp.add_argument("--charge", required=True, type=int)
    p_esp.add_argument("--mult", type=int, default=None)
    p_esp.add_argument("--metadata_json", default=None)
    p_esp.add_argument("--nprocs", type=int, required=True)
    p_esp.add_argument("--maxcore_mb", type=int, required=True)
    p_esp.add_argument("--out_log", default="orca_esp.out")
    p_esp.add_argument("--orca_bin", default="orca")

    args = parser.parse_args()
    if args.subcommand == "opt":
        cmd_opt(args)
    elif args.subcommand == "esp":
        cmd_esp(args)


if __name__ == "__main__":
    main()
