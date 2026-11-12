"""
=========================================================================================
MODULE: core.chem.formats.pdbqt
=========================================================================================
ARCHITECTURAL ROLE:
  Encapsulates all AutoDock4 / Vina / Uni-Dock PDBQT format conversions:
    1. Rigid holo receptor PDB -> PDBQT conversion (`convert_receptor_pdb_to_pdbqt`),
       which preserves PrepWizard protonation states, histidine tautomers, cofactors,
       and metal ions while stripping only non-polar carbon-bound hydrogens.
    2. Flexible ligand RDKit Mol -> PDBQT torsion-tree construction via Meeko
       (`convert_prepared_mol_to_pdbqt`).
    3. Coordinate extraction from PDBQT ATOM/HETATM blocks (`parse_pdbqt_atom_coords`).
=========================================================================================
"""

from pathlib import Path
from typing import Sequence
from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem
from core.chem.formats.sdf import extract_mol_title


def convert_receptor_pdb_to_pdbqt(
    pdb_path: str | Path, out_pdbqt: str | Path
) -> None:
    """
    Single Source of Truth (SSOT) rigid receptor converter from PrepWizard-prepared PDB
    to AutoDock4 PDBQT. Strictly preserves PrepWizard protonation states, histidine
    tautomers, cofactors, and metal ions. Strips only non-polar hydrogens (bonded to
    carbon) as required by Vina/Uni-Dock united-atom potentials and assigns exact
    AutoDock4 atom types in columns 78-79.
    """
    in_p = Path(pdb_path).resolve()
    out_p = Path(out_pdbqt).resolve()
    if not in_p.exists() or in_p.stat().st_size == 0:
        raise FileNotFoundError(f"FATAL: Input receptor PDB missing or empty: {in_p}")

    mol = Chem.MolFromPDBFile(str(in_p), removeHs=False, sanitize=False)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"FATAL: RDKit failed to parse receptor PDB: {in_p}")
    mol.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(mol)
    Chem.SetAromaticity(mol)

    raw_atom_lines = [
        line
        for line in in_p.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.startswith(("ATOM  ", "HETATM"))
    ]
    if len(raw_atom_lines) != mol.GetNumAtoms():
        raise ValueError(
            f"FATAL: Atom count mismatch in {in_p.name}: PDB has {len(raw_atom_lines)} ATOM/HETATM lines, "
            f"RDKit parsed {mol.GetNumAtoms()} atoms!"
        )

    out_lines: list[str] = []
    for idx, atom in enumerate(mol.GetAtoms()):
        line = raw_atom_lines[idx]
        elem = atom.GetSymbol().strip().upper()
        nbrs = atom.GetNeighbors()

        if elem == "H":
            if not nbrs or nbrs[0].GetSymbol().strip().upper() == "C":
                continue
            ad4_type = "HD"
        elif elem == "C":
            ad4_type = "A" if atom.GetIsAromatic() else "C"
        elif elem == "N":
            num_h = sum(1 for n in nbrs if n.GetSymbol().strip().upper() == "H")
            if num_h == 0 and len(nbrs) <= 2:
                ad4_type = "NA"
            else:
                ad4_type = "N"
        elif elem == "O":
            ad4_type = "OA"
        elif elem == "S":
            ad4_type = "SA"
        elif elem in {"P", "F", "B", "I"}:
            ad4_type = elem
        elif elem in {"CL", "BR", "MG", "ZN", "MN", "FE", "CA", "CU", "NA", "K"}:
            ad4_type = elem.capitalize() if elem in {"CL", "BR"} else elem
        else:
            ad4_type = elem[:2]

        base_cols = line[:54].ljust(54)
        pdbqt_line = f"{base_cols}  1.00  0.00    +0.000 {ad4_type:<2s}"
        out_lines.append(pdbqt_line)

    if not out_lines:
        raise ValueError(f"FATAL: Zero receptor atoms written to {out_p}!")

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def convert_prepared_mol_to_pdbqt(mol: Chem.Mol, out_pdbqt: str | Path) -> int:
    """
    Translates a fully prepared, protonated LigPrep molecule into an AutoDock PDBQT file
    with a complete torsion tree (ROOT/BRANCH/TORSDOF) using Meeko.
    Preserves exact 3D coordinates, formal charges, and polar hydrogens without distortion.
    Returns the integer count of active rotatable bonds (torsions).
    """
    out_path = Path(out_pdbqt).resolve()
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(
            "FATAL: Invalid or empty Chem.Mol provided to convert_prepared_mol_to_pdbqt!"
        )

    preparator = MoleculePreparation(
        merge_these_atom_types=["H"],
        hydrate=False,
        flexible_amides=False,
        rigid_macrocycles=True,
        min_ring_size=7,
        max_ring_size=33,
    )

    mol_copy = Chem.Mol(mol)
    mol_copy.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol_copy)

    mol_title = extract_mol_title(mol)
    mol_name = mol_title if mol_title else "mol"

    setups = preparator.prepare(mol_copy)
    if not setups:
        raise RuntimeError(f"FATAL: Meeko returned empty setup list for '{mol_name}'!")
    setup = setups[0]

    pdbqt_str, is_ok, error_msg = PDBQTWriterLegacy.write_string(setup)
    if not is_ok or not pdbqt_str:
        raise RuntimeError(
            f"FATAL: Meeko failed to generate valid PDBQT for '{mol_name}': {error_msg}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(pdbqt_str, encoding="utf-8")

    n_torsions = 0
    for line in pdbqt_str.splitlines():
        if line.startswith("TORSDOF"):
            parts = line.split()
            if len(parts) >= 2:
                n_torsions = int(parts[1])
            break
    return n_torsions


def parse_pdbqt_atom_coords(
    lines: Sequence[str],
) -> list[tuple[float, float, float]]:
    """Extracts 3D Cartesian coordinates (x, y, z) from PDBQT ATOM/HETATM records."""
    coords: list[tuple[float, float, float]] = []
    for line in lines:
        if line.startswith(("ATOM  ", "HETATM")):
            x = float(line[30:38].strip())
            y = float(line[38:46].strip())
            z = float(line[46:54].strip())
            coords.append((x, y, z))
    return coords
