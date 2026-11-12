#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.docking.rmsd_box
=========================================================================================
ARCHITECTURAL ROLE & DRY CONSOLIDATION:
  Consolidates pocket geometry visualization (`generate_box`) and symmetry-aware
  In-Situ heavy-atom RMSD evaluation (`calc_rmsd`), delegating all mathematical
  operations to `core.chem.box` and `core.chem.isomorphism`.
=========================================================================================
"""

import argparse
import csv
import math
from pathlib import Path
from rdkit import Chem
from core.chem.box import cgo_box_lines, compute_autobox_geometry, parse_box_dims
from core.chem.isomorphism import compute_symmetry_rmsd


def _clean_heavy_mol(m: Chem.Mol) -> Chem.Mol:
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


def _read_heavy_atoms_mols(path: Path) -> list[Chem.Mol]:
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

    return [
        m for m in raw_mols if 0 < m.GetNumAtoms() <= 200
    ]


def cmd_calc_rmsd(args: argparse.Namespace) -> None:
    ref_path = Path(args.reference).resolve()
    poses_path = Path(args.poses).resolve()
    out_path = Path(args.output).resolve()

    ref_mols = _read_heavy_atoms_mols(ref_path)
    if not ref_mols:
        raise ValueError(f"Could not read reference molecule from {ref_path}")
    m_ref = ref_mols[0]

    docked_mols = _read_heavy_atoms_mols(poses_path)
    if not docked_mols:
        raise ValueError(f"Could not read docked poses from {poses_path}")

    matched_title = args.title
    best_rmsd = float("inf")

    for m_dock in docked_mols:
        if not matched_title and m_dock.HasProp("_Name"):
            matched_title = m_dock.GetProp("_Name").strip()
        rmsd_val = compute_symmetry_rmsd(m_ref, m_dock)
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


def cmd_generate_box(args: argparse.Namespace) -> None:
    ref_p = Path(args.reference).resolve()
    auto_pad = float(args.autobox_add)
    geom = compute_autobox_geometry(ref_p, auto_pad)

    cx, cy, cz = geom["centroid"]
    gn_min_x, gn_max_x, gn_min_y, gn_max_y, gn_min_z, gn_max_z = geom["autobox_bounds"]

    inner_w, inner_h, inner_d = parse_box_dims(args.inner_box)
    outer_w, outer_h, outer_d = parse_box_dims(args.outer_box)

    go_min_x, go_max_x = cx - outer_w / 2.0, cx + outer_w / 2.0
    go_min_y, go_max_y = cy - outer_h / 2.0, cy + outer_h / 2.0
    go_min_z, go_max_z = cz - outer_d / 2.0, cz + outer_d / 2.0

    gi_min_x, gi_max_x = cx - inner_w / 2.0, cx + inner_w / 2.0
    gi_min_y, gi_max_y = cy - inner_h / 2.0, cy + inner_h / 2.0
    gi_min_z, gi_max_z = cz - inner_d / 2.0, cz + inner_d / 2.0

    pml_content = f"""# PyMOL Docking Grid & Autobox Visualization
# Receptor: {args.receptor_name}
# Centroid: ({cx:.3f}, {cy:.3f}, {cz:.3f})

python
from pymol.cgo import *
from pymol import cmd

outer_cgo = {cgo_box_lines(go_min_x, go_max_x, go_min_y, go_max_y, go_min_z, go_max_z, 0.2, 0.8, 1.0)}
cmd.load_cgo(outer_cgo, "{args.receptor_name}_glide_outer_box")

inner_cgo = {cgo_box_lines(gi_min_x, gi_max_x, gi_min_y, gi_max_y, gi_min_z, gi_max_z, 0.2, 1.0, 0.3)}
cmd.load_cgo(inner_cgo, "{args.receptor_name}_glide_inner_box")

autobox_cgo = {cgo_box_lines(gn_min_x, gn_max_x, gn_min_y, gn_max_y, gn_min_z, gn_max_z, 1.0, 0.6, 0.1)}
cmd.load_cgo(autobox_cgo, "{args.receptor_name}_autobox")

cmd.pseudoatom("{args.receptor_name}_docking_center", pos=[{cx:.3f}, {cy:.3f}, {cz:.3f}])
cmd.show("spheres", "{args.receptor_name}_docking_center")
cmd.set("sphere_scale", 0.5, "{args.receptor_name}_docking_center")
cmd.color("yellow", "{args.receptor_name}_docking_center")

cmd.zoom("{args.receptor_name}_glide_outer_box", buffer=5.0)
python end
"""

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(pml_content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="In-Situ Heavy-Atom RMSD & PyMOL Docking Box Generator"
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    p_rmsd = subparsers.add_parser("calc_rmsd")
    p_rmsd.add_argument("--reference", required=True)
    p_rmsd.add_argument("--poses", required=True)
    p_rmsd.add_argument("--receptor", default="")
    p_rmsd.add_argument("--title", default="")
    p_rmsd.add_argument(
        "--engine",
        default="generic",
        choices=["glide", "unidock", "gnina", "generic"],
    )
    p_rmsd.add_argument("--output", required=True)

    p_box = subparsers.add_parser("generate_box")
    p_box.add_argument("--reference", required=True)
    p_box.add_argument("--receptor_name", required=True)
    p_box.add_argument("--inner_box", required=True)
    p_box.add_argument("--outer_box", required=True)
    p_box.add_argument("--autobox_add", type=float, required=True)
    p_box.add_argument("--output", required=True)

    args = parser.parse_args()
    if args.subcommand == "calc_rmsd":
        cmd_calc_rmsd(args)
    elif args.subcommand == "generate_box":
        cmd_generate_box(args)


if __name__ == "__main__":
    main()
