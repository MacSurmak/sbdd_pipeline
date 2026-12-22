#!/usr/bin/env python3
"""
=========================================================================================
MODULE: sbdd.engines.param.gaff2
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
from typing import Final
from rdkit import Chem

from sbdd.domain.chem.constants import deduce_atom_element, format_pdb_resname
from sbdd.domain.chem.sdf import read_first_sdf_mol, write_v2000_sdf
from sbdd.orchestration.contracts import CommandSpec
from sbdd.orchestration.runner import ProcessRunner

_MIN_MOL2_ATOM_FIELDS: Final[int] = 9
_ANTECHAMBER_TIMEOUT_S: Final[int] = 3600
_PARMCHK2_TIMEOUT_S: Final[int] = 1800


def _sync_mol2_atom_names_to_pdb(mol2_path: Path, mol: Chem.Mol) -> None:
    """
    Synchronizes @<TRIPOS>ATOM names in antechamber mol2 output to canonical RDKit
    MolToPDBBlock atom names so halogen/atom casing (e.g. CL1 vs Cl1) matches tLEaP PDBs.
    """
    canonical_names = [
        line[12:16].strip()
        for line in Chem.MolToPDBBlock(mol).splitlines()
        if line.startswith(("ATOM", "HETATM"))
    ]
    if len(canonical_names) != mol.GetNumAtoms():
        raise ValueError(
            f"FATAL: Canonical PDB atom name count ({len(canonical_names)}) "
            f"differs from molecule atom count ({mol.GetNumAtoms()})!"
        )

    lines = mol2_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out_lines: list[str] = []
    in_atom_sec = False
    atom_idx = 0

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("@<TRIPOS>"):
            in_atom_sec = stripped == "@<TRIPOS>ATOM"
            out_lines.append(line)
            continue
        if in_atom_sec and stripped:
            parts = stripped.split()
            if len(parts) < _MIN_MOL2_ATOM_FIELDS or not parts[0].isdigit():
                raise ValueError(
                    f"FATAL: Malformed @<TRIPOS>ATOM record in {mol2_path}: '{line}'"
                )
            if atom_idx >= len(canonical_names):
                raise ValueError(
                    f"FATAL: mol2 {mol2_path} contains more atoms than input SDF ({len(canonical_names)})!"
                )
            old_elem = deduce_atom_element(parts[1], "", True).upper()
            expected_elem = mol.GetAtomWithIdx(atom_idx).GetSymbol().upper()
            if old_elem != expected_elem:
                raise ValueError(
                    f"FATAL: Element mismatch at atom {atom_idx + 1} during mol2 name sync: "
                    f"mol2='{parts[1]}' ({old_elem}) vs SDF='{expected_elem}'!"
                )
            new_name = canonical_names[atom_idx]
            out_lines.append(
                f"{int(parts[0]):>7d} {new_name:<8s} {float(parts[2]):>10.4f} "
                f"{float(parts[3]):>10.4f} {float(parts[4]):>10.4f} "
                f"{parts[5]:<5s} {int(parts[6]):>4d} {parts[7]:<4s} {float(parts[8]):>10.6f}"
            )
            atom_idx += 1
        else:
            out_lines.append(line)

    if atom_idx != len(canonical_names):
        raise ValueError(
            f"FATAL: Synchronized {atom_idx} atoms in {mol2_path}, expected {len(canonical_names)}!"
        )
    mol2_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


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

    runner = ProcessRunner()
    runner.run(
        CommandSpec(argv=tuple(ante_cmd), timeout_seconds=_ANTECHAMBER_TIMEOUT_S),
        cwd=Path.cwd(),
    )

    _sync_mol2_atom_names_to_pdb(Path(args.out_mol2).resolve(), mol)

    parmchk_s = "1" if args.forcefield == "gaff" else "2"
    runner.run(
        CommandSpec(
            argv=(
                "parmchk2",
                "-i",
                str(args.out_mol2),
                "-f",
                "mol2",
                "-o",
                str(args.out_frcmod),
                "-s",
                parmchk_s,
            ),
            timeout_seconds=_PARMCHK2_TIMEOUT_S,
        ),
        cwd=Path.cwd(),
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
