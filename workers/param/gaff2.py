#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.param.gaff2
=========================================================================================
ARCHITECTURAL ROLE & DRY CONSOLIDATION:
  Unified GAFF / GAFF2 parameter builder using AmberTools `antechamber` and `parmchk2`.
  Consolidates the formerly separate `bin/build_gaff2_topology.py` and `cmd_antechamber`
  from `bin/wrap_amber.py` into a single deterministic worker supporting:
    1. `--charge_method rc`: External quantum RESP charges (`--charges <.crg>`).
    2. `--charge_method bcc`: Semi-empirical AM1-BCC (`--scfconv`, `--grms_tol`).
=========================================================================================
"""

import argparse
from pathlib import Path
from core.chem.constants import format_pdb_resname
from core.chem.formats.sdf import read_first_sdf_mol, write_v2000_sdf
from core.runtime.executor import run_isolated_cmd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build GAFF/GAFF2 mol2 and frcmod topology via Antechamber and Parmchk2"
    )
    parser.add_argument(
        "--sdf", required=True, help="Input canonical reference 3D structure"
    )
    parser.add_argument(
        "--charge_method",
        required=True,
        choices=["rc", "bcc"],
        help="Charge assignment method: 'rc' (external .crg) or 'bcc' (AM1-BCC)",
    )
    parser.add_argument(
        "--charges",
        default="",
        help="Vector file of external atomic charges (.crg) when charge_method='rc'",
    )
    parser.add_argument("--charge", required=True, type=int, help="Net formal charge")
    parser.add_argument("--res_name", required=True, help="Residue name (3-4 chars)")
    parser.add_argument(
        "--forcefield",
        required=True,
        choices=["gaff", "gaff2"],
        help="Target force field (gaff or gaff2)",
    )
    parser.add_argument(
        "--scfconv", default="1.d-10", help="SQM SCF convergence for AM1-BCC"
    )
    parser.add_argument(
        "--grms_tol", default="0.0005", help="SQM gradient RMS tolerance for AM1-BCC"
    )
    parser.add_argument("--out_mol2", required=True, help="Output mol2 file")
    parser.add_argument("--out_frcmod", required=True, help="Output frcmod file")
    args = parser.parse_args()

    sdf_path = Path(args.sdf).resolve()
    mol = read_first_sdf_mol(sdf_path, sanitize=(args.charge_method == "bcc"))
    res_clean = format_pdb_resname(args.res_name)

    clean_v2000_sdf = Path("ligand_v2000.sdf")
    write_v2000_sdf(clean_v2000_sdf, [mol])

    ante_cmd = [
        "antechamber",
        "-i",
        str(clean_v2000_sdf),
        "-fi",
        "sdf",
        "-o",
        str(args.out_mol2),
        "-fo",
        "mol2",
        "-at",
        str(args.forcefield),
        "-rn",
        res_clean,
        "-nc",
        str(args.charge),
        "-dr",
        "no",
    ]

    if args.charge_method == "rc":
        if not args.charges:
            raise ValueError(
                "FATAL: --charges (.crg) is required when --charge_method='rc'!"
            )
        charges_path = Path(args.charges).resolve()
        if not charges_path.exists() or charges_path.stat().st_size == 0:
            raise FileNotFoundError(
                f"FATAL: External charges file not found or empty: {charges_path}"
            )
        ante_cmd.extend(["-c", "rc", "-cf", str(charges_path)])
    else:
        scfconv = str(args.scfconv).strip()
        grms_tol = str(args.grms_tol).strip()
        if not scfconv or not grms_tol:
            raise ValueError(
                "FATAL: --scfconv and --grms_tol must be non-empty for AM1-BCC!"
            )
        ante_cmd.extend(
            [
                "-c",
                "bcc",
                "-ek",
                f"qm_theory='AM1', grms_tol={grms_tol}, scfconv={scfconv}, ndiis_attempts=700",
            ]
        )

    run_isolated_cmd(
        ante_cmd,
        desc=f"Antechamber {args.forcefield.upper()} ({args.charge_method.upper()})",
        timeout_s=3600,
        env=None,
        input_text=None,
    )

    run_isolated_cmd(
        [
            "parmchk2",
            "-i",
            str(args.out_mol2),
            "-f",
            "mol2",
            "-o",
            str(args.out_frcmod),
            "-s",
            "2",
        ],
        desc="Parmchk2 Parameter File Generation",
        timeout_s=1800,
        env=None,
        input_text=None,
    )

    out_mol2_path = Path(args.out_mol2)
    out_frcmod_path = Path(args.out_frcmod)
    if not out_mol2_path.exists() or out_mol2_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Antechamber failed to produce output mol2: {args.out_mol2}"
        )
    if not out_frcmod_path.exists() or out_frcmod_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Parmchk2 failed to produce output frcmod: {args.out_frcmod}"
        )

    print(
        f"✓ Successfully generated {args.forcefield.upper()} topology: {out_mol2_path.name} and {out_frcmod_path.name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
