#!/usr/bin/env python3
"""
=========================================================================================
MODULE: sbdd.engines.param.validate
=========================================================================================
ARCHITECTURAL ROLE:
  Pre-flight physical geometry validator and spin-multiplicity calculator for small
  molecules prior to quantum mechanical (ORCA) or GNN parametrization.

FAIL-FAST INVARIANTS:
  1. Rejects any structure lacking explicit hydrogens (protonation must be established
     at target pH by PrepWizard or LigPrep beforehand).
  2. Rejects degenerate `(0, 0, 0)` coordinates.
  3. Rejects severe interatomic steric clashes (`d < 0.6 A`) or severed X-H bonds (`d > 1.8 A`).
=========================================================================================
"""

import argparse
import json
import math
from pathlib import Path
from typing import Final
from rdkit import Chem

from sbdd.domain.chem.sdf import read_first_sdf_mol, write_v2000_sdf

_ORIGIN_TOLERANCE_A: Final[float] = 1e-4
_MIN_BOND_DISTANCE_A: Final[float] = 0.6
_MAX_HYDROGEN_BOND_A: Final[float] = 1.8


def validate_geometry(mol: Chem.Mol, mol_id: str, source_path: Path) -> None:
    """Enforces physical sanity checks on 3D coordinates and covalent bond lengths."""
    has_hydrogens = any(a.GetAtomicNum() == 1 for a in mol.GetAtoms())
    if not has_hydrogens:
        raise ValueError(
            f"FATAL: Molecule '{mol_id}' in {source_path} has no explicit hydrogens! "
            "Quantum parametrization requires a fully protonated 3D structure."
        )

    conf = mol.GetConformer()
    for idx, atom in enumerate(mol.GetAtoms()):
        pos = conf.GetAtomPosition(idx)
        if (
            abs(pos.x) < _ORIGIN_TOLERANCE_A
            and abs(pos.y) < _ORIGIN_TOLERANCE_A
            and abs(pos.z) < _ORIGIN_TOLERANCE_A
        ):
            raise ValueError(
                f"FATAL: Atom {atom.GetSymbol()}{idx + 1} in molecule '{mol_id}' has degenerate "
                f"coordinates (0, 0, 0) in {source_path}."
            )

    for bond in mol.GetBonds():
        a1 = bond.GetBeginAtom()
        a2 = bond.GetEndAtom()
        p1 = conf.GetAtomPosition(a1.GetIdx())
        p2 = conf.GetAtomPosition(a2.GetIdx())
        dist = math.sqrt(
            (p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 + (p1.z - p2.z) ** 2
        )
        if dist < _MIN_BOND_DISTANCE_A:
            raise ValueError(
                f"FATAL: Unphysical steric clash between {a1.GetSymbol()}{a1.GetIdx() + 1} and "
                f"{a2.GetSymbol()}{a2.GetIdx() + 1}: {dist:.3f} A < 0.6 A in {source_path}"
            )
        if (a1.GetAtomicNum() == 1 or a2.GetAtomicNum() == 1) and (
            dist > _MAX_HYDROGEN_BOND_A
        ):
            raise ValueError(
                f"FATAL: Severed hydrogen bond between {a1.GetSymbol()}{a1.GetIdx() + 1} and "
                f"{a2.GetSymbol()}{a2.GetIdx() + 1}: {dist:.3f} A > 1.8 A in {source_path}"
            )


def calculate_spin_multiplicity(mol: Chem.Mol, formal_charge: int) -> int:
    """Calculates deterministic spin multiplicity (2S + 1) based on total valence electrons."""
    total_protons = sum(atom.GetAtomicNum() for atom in mol.GetAtoms())
    total_electrons = total_protons - formal_charge
    return 2 if (total_electrons % 2 != 0) else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate molecular 3D geometry and determine spin multiplicity"
    )
    parser.add_argument("--sdf", required=True, help="Input SDF structure")
    parser.add_argument("--mol_id", required=True, help="Molecule identifier")
    parser.add_argument("--charge", required=True, type=int, help="Net formal charge")
    parser.add_argument("--out_sdf", required=True, help="Validated output SDF")
    parser.add_argument(
        "--out_json", required=True, help="Output metadata JSON deliverable"
    )
    args = parser.parse_args()

    sdf_path = Path(args.sdf).resolve()
    mol = read_first_sdf_mol(sdf_path, sanitize=True)

    validate_geometry(mol, args.mol_id, sdf_path)
    mult = calculate_spin_multiplicity(mol, args.charge)

    mol.SetProp("SpinMultiplicity", str(mult))
    mol.SetProp("FormalCharge", str(args.charge))
    mol.SetProp("_Name", args.mol_id)

    write_v2000_sdf(Path(args.out_sdf).resolve(), [mol])

    metadata = {
        "mol_id": args.mol_id,
        "num_atoms": mol.GetNumAtoms(),
        "num_heavy_atoms": mol.GetNumHeavyAtoms(),
        "formal_charge": args.charge,
        "spin_multiplicity": mult,
    }

    out_json_path = Path(args.out_json).resolve()
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(
        f"✓ Validated ligand geometry for '{args.mol_id}' (Atoms: {mol.GetNumAtoms()}, Multiplicity: {mult})",
        flush=True,
    )


if __name__ == "__main__":
    main()
