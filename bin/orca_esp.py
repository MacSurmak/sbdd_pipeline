#!/usr/bin/env python3
"""
bin/orca_esp.py
Atomic ORCA Electrostatic Potential (ESP) single-point calculation driver.
Evaluates canonical Merz-Kollman grid in vacuum with TightSCF.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from rdkit import Chem


def setup_orca_environment(nprocs: int) -> dict[str, str]:
    """Prepares execution environment for OpenMPI/PRRTE under Slurm cgroups."""
    env = os.environ.copy()
    cpus_per_task = (
        env["SLURM_CPUS_PER_TASK"]
        if (
            "SLURM_CPUS_PER_TASK" in env
            and env["SLURM_CPUS_PER_TASK"].strip()
        )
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


def run_orca(inp_file: Path, out_file: Path, nprocs: int) -> None:
    """Executes ORCA single-point calculation with strict process isolation."""
    which_orca = shutil.which("orca")
    orca_bin = which_orca if which_orca is not None else "/opt/containers/bin/orca"
    env = setup_orca_environment(nprocs)

    print(
        f"Exec: {orca_bin} {inp_file.name}",
        flush=True,
    )
    res = subprocess.run(
        [orca_bin, inp_file.name],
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
            f"FATAL: ORCA ESP calculation terminated abnormally (exit code {res.returncode})!\n"
            f"--- TAIL OF {out_file.name} ---\n{tail_lines}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ORCA Single-Point ESP Driver via Archetype Template"
    )
    parser.add_argument(
        "--template", required=True, help="Path to ORCA .inp template file"
    )
    parser.add_argument("--sdf", required=True, help="Input relaxed molecule structure")
    parser.add_argument("--charge", required=True, type=int, help="Net formal charge")
    parser.add_argument("--mult", type=int, default=None, help="Spin multiplicity")
    parser.add_argument(
        "--metadata_json",
        default=None,
        help="Path to metadata.json containing spin_multiplicity",
    )
    parser.add_argument("--nprocs", type=int, required=True, help="Number of CPU cores")
    parser.add_argument(
        "--maxcore_mb", type=int, required=True, help="Per-core RAM allocation in MB"
    )
    parser.add_argument(
        "--out_log", default="orca_esp.out", help="Output execution log"
    )
    args = parser.parse_args()

    in_path = Path(args.sdf).resolve()
    if not in_path.exists() or in_path.stat().st_size == 0:
        raise FileNotFoundError(f"FATAL: Input SDF deliverable not found: {in_path}")

    tmpl_path = Path(args.template).resolve()
    if not tmpl_path.exists() or tmpl_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: ORCA template file does not exist or is empty: {tmpl_path}"
        )

    mult_val = args.mult
    if mult_val is None:
        if not args.metadata_json:
            raise ValueError(
                "FATAL: Either --mult or --metadata_json must be provided to orca_esp.py!"
            )
        meta_p = Path(args.metadata_json).resolve()
        if not meta_p.exists():
            raise FileNotFoundError(f"FATAL: Metadata JSON not found: {meta_p}")
        mult_val = int(
            json.loads(meta_p.read_text(encoding="utf-8"))["spin_multiplicity"]
        )

    suppl = Chem.SDMolSupplier(str(in_path), removeHs=False, sanitize=False)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        raise ValueError(
            f"FATAL: Could not read valid molecular structure from {in_path}"
        )

    conf = mol.GetConformer()
    n_atoms = mol.GetNumAtoms()

    coord_block = "\n".join(
        f"  {mol.GetAtomWithIdx(idx).GetSymbol():<3s} {conf.GetAtomPosition(idx).x:12.6f} {conf.GetAtomPosition(idx).y:12.6f} {conf.GetAtomPosition(idx).z:12.6f}"
        for idx in range(n_atoms)
    )
    tmpl_text = tmpl_path.read_text(encoding="utf-8")
    inp_content = (
        tmpl_text.replace("{NPROCS}", str(args.nprocs))
        .replace("{MAXCORE}", str(args.maxcore_mb))
        .replace("{CHARGE}", str(args.charge))
        .replace("{MULT}", str(mult_val))
        .replace("{COORDINATES}", coord_block)
    )

    inp_file = Path("orca_esp.inp")
    inp_file.write_text(inp_content, encoding="utf-8")
    out_file = Path(args.out_log).resolve()

    run_orca(inp_file, out_file, args.nprocs)
    print(
        f"✓ Successfully calculated ORCA ESP grid ({tmpl_path.stem}): {out_file.name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
