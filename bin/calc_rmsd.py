"""
bin/calc_rmsd.py
Calculates exact symmetry-aware, in-situ heavy-atom RMSD between reference ligand
and docked poses.
Single deterministic implementation via topological graph isomorphism and symmetry
automorphism permutation. Strictly invariant to atom ordering, file format differences,
and bond-type assignments.
"""

import argparse
import csv
import logging
import math
from pathlib import Path
import sys
from typing import Final
from rdkit import Chem

FRAMEWORK_DIR: Final[Path] = Path(__file__).resolve().parent.parent
if str(FRAMEWORK_DIR) not in sys.path:
    sys.path.insert(0, str(FRAMEWORK_DIR))

from cli.core.chem import compute_symmetry_rmsd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def _clean_heavy_mol(m: Chem.Mol) -> Chem.Mol:
    if m is None:
        raise ValueError("FATAL: _clean_heavy_mol received None molecule!")
    for atom in m.GetAtoms():
        if atom.GetAtomicNum() == 7 and atom.GetFormalCharge() == 0:
            if len(atom.GetBonds()) == 4 and all(
                b.GetBondType() == Chem.BondType.SINGLE for b in atom.GetBonds()
            ):
                atom.SetFormalCharge(1)
        elif atom.GetAtomicNum() == 8 and atom.GetFormalCharge() == 0:
            if (
                len(atom.GetBonds()) == 1
                and atom.GetBonds()[0].GetBondType() == Chem.BondType.SINGLE
            ):
                nbr = atom.GetNeighbors()[0]
                if nbr.GetAtomicNum() == 6:
                    has_carbonyl = any(
                        b.GetBondType() == Chem.BondType.DOUBLE
                        and b.GetOtherAtom(nbr).GetAtomicNum() == 8
                        for b in nbr.GetBonds()
                    )
                    if has_carbonyl:
                        atom.SetFormalCharge(-1)

    m_heavy = Chem.RemoveHs(m, sanitize=False)
    for atom in m_heavy.GetAtoms():
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(False)

    Chem.SanitizeMol(m_heavy)
    return m_heavy


def read_heavy_atoms_mol(path: Path) -> list[Chem.Mol]:
    """Reads 3D structures from SDF/PDB and returns list of heavy-atom molecules."""
    raw_mols: list[Chem.Mol] = []
    if path.suffix.lower() == ".sdf":
        suppl = Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False)
        for idx, m in enumerate(suppl, start=1):
            if m is None:
                raise ValueError(
                    f"FATAL: Molecule at index {idx} in {path.name} could not be read."
                )
            raw_mols.append(_clean_heavy_mol(m))
    elif path.suffix.lower() == ".pdb":
        m = Chem.MolFromPDBFile(str(path), sanitize=False, removeHs=False)
        if m is None:
            raise ValueError(f"FATAL: Failed to parse PDB molecule from {path.name}")
        raw_mols.append(_clean_heavy_mol(m))
    else:
        raise ValueError(f"Unsupported molecule format: {path.suffix}")

    clean_mols = []
    for m in raw_mols:
        # Ignore protein or solvent residue artifacts
        if m.GetNumAtoms() > 200:
            continue
        if m.GetNumAtoms() > 0:
            clean_mols.append(m)

    return clean_mols


def calculate_pair_rmsd(m_ref: Chem.Mol, m_dock: Chem.Mol) -> float:
    """
    Computes exact in-situ Cartesian RMSD across all symmetry automorphisms.
    Delegates strictly to canonical Single Source of Truth chem engine in cli.core.chem.
    """
    return compute_symmetry_rmsd(m_ref, m_dock)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate In-Situ Heavy-Atom RMSD")
    parser.add_argument(
        "--reference", required=True, help="Path to reference ligand (.sdf or .pdb)"
    )
    parser.add_argument(
        "--poses", required=True, help="Path to docked ligand poses (.sdf)"
    )
    parser.add_argument("--receptor", default="", help="Receptor name")
    parser.add_argument("--title", default="", help="Ligand title")
    parser.add_argument(
        "--engine",
        default="generic",
        choices=["glide", "unidock", "gnina", "generic"],
        help="Docking engine name",
    )
    parser.add_argument("--output", required=True, help="Path to output CSV")
    args = parser.parse_args()

    ref_path = Path(args.reference).resolve()
    poses_path = Path(args.poses).resolve()
    out_path = Path(args.output).resolve()

    if not ref_path.exists():
        raise FileNotFoundError(f"Reference file does not exist: {ref_path}")
    if not poses_path.exists():
        raise FileNotFoundError(f"Docked poses file does not exist: {poses_path}")

    ref_mols = read_heavy_atoms_mol(ref_path)
    if not ref_mols:
        raise ValueError(f"Could not read reference molecule from {ref_path}")
    m_ref = ref_mols[0]

    docked_mols = read_heavy_atoms_mol(poses_path)
    if not docked_mols:
        raise ValueError(f"Could not read docked poses from {poses_path}")

    matched_title = args.title
    best_rmsd = float("inf")

    # Evaluate all docked poses and find the minimum in-situ RMSD
    for m_dock in docked_mols:
        if not matched_title and m_dock.HasProp("_Name"):
            matched_title = m_dock.GetProp("_Name").strip()

        # Strict Fail-Fast: Any topological deviation or missing atom MUST crash the process
        rmsd_val = calculate_pair_rmsd(m_ref, m_dock)
        if rmsd_val < best_rmsd:
            best_rmsd = rmsd_val

    if math.isinf(best_rmsd):
        raise ValueError(
            f"FATAL: No poses could be evaluated in {poses_path.name} against {ref_path.name}"
        )

    val = round(best_rmsd, 3)
    engine_col = (
        "InSitu_RMSD_Glide_A"
        if args.engine == "glide"
        else (
            "InSitu_RMSD_UniDock_A"
            if args.engine in ("unidock", "gnina")
            else "InSitu_RMSD_A"
        )
    )

    final_title = matched_title if matched_title else args.title
    if not final_title:
        raise ValueError(
            "FATAL: Ligand title could not be resolved from file properties or CLI arguments."
        )

    row = {
        "Receptor": args.receptor,
        "Title": final_title,
        engine_col: val,
        "InSitu_RMSD_A": val,
        "RMSD_Heavy": val,
    }

    fieldnames = ["Receptor", "Title", engine_col, "InSitu_RMSD_A", "RMSD_Heavy"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)

    logging.info(f"Calculated in-situ RMSD ({args.engine}): {val} Å -> {out_path}")


if __name__ == "__main__":
    main()
