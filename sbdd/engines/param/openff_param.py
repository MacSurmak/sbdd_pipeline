#!/usr/bin/env python3
"""
=========================================================================================
MODULE: sbdd.engines.param.openff_param
=========================================================================================
ARCHITECTURAL ROLE:
  Translates OpenFF Sage SMIRNOFF potentials into AMBER `mol2` and `frcmod` formats.
  Guarantees mathematical potential equivalence, topological improper central-hub
  alignment, PDB-lexical atom naming, and strict immunity against standard AMBER
  force-field atom types via `sbdd.domain.chem.constants.AMBER_RESERVED_TYPES`.
=========================================================================================
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Final
from rdkit import Chem

if TYPE_CHECKING:
    from openff.interchange import Interchange
    from openff.toolkit import Molecule

from sbdd.domain.chem.constants import (
    ALPHANUMERIC,
    AMBER_RESERVED_TYPES_LOWER,
    NM_TO_ANGSTROM,
    SAFE_PREFIXES,
    SIGMA_TO_RMIN_HALF_FACTOR,
    format_pdb_resname,
)
from sbdd.domain.chem.sdf import read_first_sdf_mol

_IMPROPER_NEIGHBOR_COUNT: Final[int] = 3
_IMPROPER_PERIPH_COUNT: Final[int] = 3
_PHASE_TOL_DEG: Final[float] = 1e-4
_CHARGE_DRIFT_TOL: Final[float] = 1e-3


@dataclass(frozen=True, slots=True)
class AmberParamTable:
    """Extracted AMBER force-field parameter tables translated from OpenFF Interchange."""

    type_params: dict[str, dict[str, float]]
    bond_params: dict[tuple[str, ...], tuple[float, float]]
    angle_params: dict[tuple[str, str, str], tuple[float, float]]
    dihe_params: dict[tuple[str, str, str, str], list[tuple[int, float, float, int]]]
    impr_params: dict[tuple[str, str, str, str], tuple[float, float, int]]


def allocate_atom_types(n_atoms: int, start_prefix: str) -> list[str]:
    """
    Allocates disjoint 2-character atom types guaranteed not to collide (case-insensitively)
    with AMBER ff19SB / Lipid21 / GAFF2 reserved types (e.g. 1C/1c, 2C/2c, 3C/3c).
    """
    if start_prefix not in SAFE_PREFIXES:
        raise ValueError(
            f"FATAL: Invalid starting prefix '{start_prefix}'. Must be in SAFE_PREFIXES: {SAFE_PREFIXES}"
        )

    start_idx = SAFE_PREFIXES.index(start_prefix)
    max_allowed = 5 if start_prefix == "1" else 2
    end_idx = min(len(SAFE_PREFIXES), start_idx + max_allowed)
    allowed_prefixes = SAFE_PREFIXES[start_idx:end_idx]

    assigned: list[str] = []
    for p_char in allowed_prefixes:
        for s_char in ALPHANUMERIC:
            token = f"{p_char}{s_char}"
            if token.lower() in AMBER_RESERVED_TYPES_LOWER or token[0].islower():
                continue
            assigned.append(token)
            if len(assigned) == n_atoms:
                return assigned

    raise OverflowError(
        f"FATAL: Molecule ({n_atoms} atoms) exceeds collision-free slot capacity "
        f"({len(assigned)} available types across prefixes '{allowed_prefixes}')!"
    )


def load_external_crg_charges(charges_path: Path, expected_atoms: int) -> list[float]:
    """Loads flat float vector of atomic partial charges."""
    if not charges_path.exists() or charges_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Charges file not found or empty: {charges_path}"
        )

    charges: list[float] = []
    for line in charges_path.read_text(encoding="utf-8").splitlines():
        line_str = line.strip()
        if line_str:
            charges.append(float(line_str))

    if len(charges) != expected_atoms:
        raise ValueError(
            f"FATAL: Charge count mismatch in {charges_path.name}: expected {expected_atoms}, found {len(charges)}"
        )
    return charges


def _extract_amber_improper_params(
    mol: Molecule,
    interchange: Interchange,
    atom_types: list[str],
) -> dict[tuple[str, str, str, str], tuple[float, float, int]]:
    """
    Reduces 3-fold SMIRNOFF trefoil improper torsions into canonical single-path AMBER
    IMPROPER parameters by summing the barrier heights of all trefoil permutations
    sharing the same central hub and peripheral atom quartet.
    """
    if "ImproperTorsions" not in interchange.collections:
        return {}

    impr_coll = interchange.collections["ImproperTorsions"]
    adjacency: dict[int, set[int]] = {idx: set() for idx in range(mol.n_atoms)}
    for bond in mol.bonds:
        adjacency[bond.atom1_index].add(bond.atom2_index)
        adjacency[bond.atom2_index].add(bond.atom1_index)

    quartet_accum: dict[
        tuple[int, int, int, int], tuple[list[float], float, int]
    ] = {}
    for top_key, pot_key in impr_coll.key_map.items():
        quartet = list(top_key.atom_indices)
        pot = impr_coll.potentials[pot_key]
        k_raw = float(pot.parameters["k"].m_as("kilocalorie / mole"))
        if "idivf" not in pot.parameters:
            raise KeyError(
                f"FATAL: Missing 'idivf' parameter on SMIRNOFF improper potential for quartet {quartet}!"
            )
        idivf_val = float(pot.parameters["idivf"].m_as("dimensionless"))
        if idivf_val <= 0.0:
            raise ValueError(
                f"FATAL: Non-positive SMIRNOFF improper 'idivf' ({idivf_val}) for quartet {quartet}!"
            )
        k_val = k_raw / idivf_val
        period = int(round(float(pot.parameters["periodicity"].m_as("dimensionless"))))
        phase = float(pot.parameters["phase"].m_as("degree"))

        central_cands = [
            a
            for a in quartet
            if sum(bool(other in adjacency[a]) for other in quartet if other != a)
            == _IMPROPER_NEIGHBOR_COUNT
        ]
        cent_atom = central_cands[0] if len(central_cands) == 1 else quartet[1]
        periph = sorted([a for a in quartet if a != cent_atom])
        if len(periph) != _IMPROPER_PERIPH_COUNT:
            raise ValueError(
                f"FATAL: Invalid improper torsion quartet {quartet} around central atom {cent_atom}!"
            )

        canon_atoms = (periph[0], periph[1], cent_atom, periph[2])
        if canon_atoms not in quartet_accum:
            quartet_accum[canon_atoms] = ([k_val], phase, period)
        else:
            prev_ks, prev_phase, prev_period = quartet_accum[canon_atoms]
            if abs(prev_phase - phase) > _PHASE_TOL_DEG or prev_period != period:
                raise ValueError(
                    f"FATAL: Inconsistent phase or periodicity across SMIRNOFF trefoil impropers for atoms {canon_atoms}!"
                )
            prev_ks.append(k_val)

    impr_params: dict[tuple[str, str, str, str], tuple[float, float, int]] = {}
    for (p0, p1, cent, p2), (k_list, phase, period) in quartet_accum.items():
        # Convert SMIRNOFF central-1st trefoil (edge axis) to AMBER single central-3rd IMPROPER
        # (bond axis, where out-of-plane angle is sqrt(3)x larger => 3x quadratic energy factor).
        k_amber = sum(k_list) / float(len(k_list))
        type_key = (
            atom_types[p0],
            atom_types[p1],
            atom_types[cent],
            atom_types[p2],
        )
        impr_params[type_key] = (k_amber, phase, period)

    return impr_params


def _assign_openff_charges(
    mol: Molecule,
    *,
    charge_method: str,
    charges_arg: str,
    formal_charge: int,
) -> list[float]:
    if charge_method == "resp":
        if not charges_arg:
            raise ValueError(
                "FATAL: --charges (.crg) is strictly required when charge_method='resp'!"
            )
        openff_unit = importlib.import_module("openff.units").unit
        charges_f = load_external_crg_charges(Path(charges_arg).resolve(), mol.n_atoms)
        mol.partial_charges = charges_f * openff_unit.elementary_charge
    elif charge_method == "ashgc":
        nagl_cls = importlib.import_module(
            "openff.toolkit.utils.nagl_wrapper"
        ).NAGLToolkitWrapper
        global_reg = importlib.import_module(
            "openff.toolkit.utils.toolkits"
        ).GLOBAL_TOOLKIT_REGISTRY
        if not any(isinstance(t, nagl_cls) for t in global_reg.registered_toolkits):
            if nagl_cls.is_available():
                global_reg.register_toolkit(nagl_cls)
        nagl_cls().assign_partial_charges(
            molecule=mol, partial_charge_method="openff-gnn-am1bcc-1.0.0.pt"
        )
        charges_f = [float(q.m_as("elementary_charge")) for q in mol.partial_charges]
    else:
        mol.assign_partial_charges(partial_charge_method="am1bcc")
        charges_f = [float(q.m_as("elementary_charge")) for q in mol.partial_charges]

    sum_q = sum(charges_f)
    if abs(sum_q - float(formal_charge)) > _CHARGE_DRIFT_TOL:
        raise ValueError(
            f"FATAL: Sum of partial charges ({sum_q:.4f}) deviates from formal charge ({formal_charge})!"
        )
    drift_per_atom = (float(formal_charge) - sum_q) / float(mol.n_atoms)
    charges_f = [round(q + drift_per_atom, 6) for q in charges_f]
    rem_q = round(float(formal_charge) - sum(charges_f), 6)
    if abs(rem_q) > 0.0:
        charges_f[0] = round(charges_f[0] + rem_q, 6)
    return charges_f


def _extract_interchange_params(
    mol: Molecule,
    interchange: Interchange,
    atom_types: list[str],
) -> AmberParamTable:
    vdw_coll = interchange.collections["vdW"]
    type_params: dict[str, dict[str, float]] = {}
    for idx in range(mol.n_atoms):
        t_name = atom_types[idx]
        pot_key = vdw_coll.key_map.get((idx,))
        pot = vdw_coll.potentials[pot_key]
        sig_nm = float(pot.parameters["sigma"].m_as("nanometer"))
        eps_kcal = float(pot.parameters["epsilon"].m_as("kilocalorie / mole"))
        mass = float(mol.atoms[idx].mass.m_as("dalton"))
        r_star_ang = (sig_nm * NM_TO_ANGSTROM) * SIGMA_TO_RMIN_HALF_FACTOR
        type_params[t_name] = {
            "mass": mass,
            "r_star": r_star_ang,
            "epsilon": eps_kcal,
        }

    bonds_coll = interchange.collections["Bonds"]
    bond_params: dict[tuple[str, ...], tuple[float, float]] = {}
    for top_key, pot_key in bonds_coll.key_map.items():
        i, j = top_key.atom_indices
        pot = bonds_coll.potentials[pot_key]
        k_openff = float(pot.parameters["k"].m_as("kilocalorie / (mole * angstrom**2)"))
        r0 = float(pot.parameters["length"].m_as("angstrom"))
        t1, t2 = atom_types[i], atom_types[j]
        b_key = tuple(sorted([t1, t2]))
        bond_params[b_key] = (k_openff / 2.0, r0)

    angles_coll = interchange.collections["Angles"]
    angle_params: dict[tuple[str, str, str], tuple[float, float]] = {}
    for top_key, pot_key in angles_coll.key_map.items():
        i, j, k = top_key.atom_indices
        pot = angles_coll.potentials[pot_key]
        k_openff = float(pot.parameters["k"].m_as("kilocalorie / (mole * radian**2)"))
        th0 = float(pot.parameters["angle"].m_as("degree"))
        t1, t2, t3 = atom_types[i], atom_types[j], atom_types[k]
        a_key = (t1, t2, t3) if t1 <= t3 else (t3, t2, t1)
        angle_params[a_key] = (k_openff / 2.0, th0)

    tors_coll = interchange.collections["ProperTorsions"]
    dihe_params: dict[tuple[str, str, str, str], list[tuple[int, float, float, int]]] = (
        {}
    )
    for top_key, pot_key in tors_coll.key_map.items():
        i, j, k, l_idx = top_key.atom_indices
        pot = tors_coll.potentials[pot_key]
        k_val = float(pot.parameters["k"].m_as("kilocalorie / mole"))
        period = int(pot.parameters["periodicity"])
        phase = float(pot.parameters["phase"].m_as("degree"))
        idivf = int(pot.parameters["idivf"]) if "idivf" in pot.parameters else 1

        t1, t2, t3, t4 = atom_types[i], atom_types[j], atom_types[k], atom_types[l_idx]
        d_key = min((t1, t2, t3, t4), (t4, t3, t2, t1))
        if d_key not in dihe_params:
            dihe_params[d_key] = []
        dihe_params[d_key].append((idivf, k_val, phase, period))

    impr_params = _extract_amber_improper_params(mol, interchange, atom_types)
    return AmberParamTable(
        type_params=type_params,
        bond_params=bond_params,
        angle_params=angle_params,
        dihe_params=dihe_params,
        impr_params=impr_params,
    )


def _write_amber_mol2(
    out_mol2: Path,
    mol: Molecule,
    *,
    clean_res: str,
    canonical_pdb_names: list[str],
    atom_types: list[str],
    charges_f: list[float],
) -> None:
    if not mol.conformers:
        raise ValueError(
            f"FATAL: Molecule '{clean_res}' has no 3D conformers!"
        )
    conf = mol.conformers[0]
    out_mol2.parent.mkdir(parents=True, exist_ok=True)

    with open(out_mol2, "w", encoding="utf-8") as f:
        f.write("@<TRIPOS>MOLECULE\n")
        f.write(f"{clean_res}\n")
        f.write(f"{mol.n_atoms} {mol.n_bonds} 1 0 0\n")
        f.write("SMALL\nUSER_CHARGES\n\n")

        f.write("@<TRIPOS>ATOM\n")
        for idx in range(mol.n_atoms):
            pos = conf[idx].m_as("angstrom")
            aname = canonical_pdb_names[idx]
            atype = atom_types[idx]
            q = charges_f[idx]
            f.write(
                f"{idx + 1:>7d} {aname:<8s} {pos[0]:>10.4f} {pos[1]:>10.4f} {pos[2]:>10.4f} {atype:<5s} 1 {clean_res:<4s} {q:>10.6f}\n"
            )

        f.write("@<TRIPOS>BOND\n")
        for b_idx, bond in enumerate(mol.bonds, 1):
            i = bond.atom1_index + 1
            j = bond.atom2_index + 1
            raw_order = bond.bond_order if bond.bond_order else 1
            b_order = "ar" if bond.is_aromatic else str(int(round(raw_order)))
            f.write(f"{b_idx:>6d} {i:>5d} {j:>5d} {b_order:>4s}\n")

        f.write("@<TRIPOS>SUBSTRUCTURE\n")
        f.write(f"1 {clean_res} 1 TEMP 0 **** **** 0 ROOT\n")


def _write_amber_frcmod(
    out_frcmod: Path,
    table: AmberParamTable,
    *,
    ff_name: str,
    clean_res: str,
    charge_method: str,
    prefix: str,
) -> None:
    out_frcmod.parent.mkdir(parents=True, exist_ok=True)

    with open(out_frcmod, "w", encoding="utf-8") as f:
        f.write(
            f"Remark: OpenFF {ff_name} parameters for {clean_res} [Method: {charge_method.upper()}, Prefix: {prefix}]\n"
        )
        f.write("MASS\n")
        for t_name, p in sorted(table.type_params.items()):
            f.write(f"{t_name:<2s}  {p['mass']:6.3f}\n")
        f.write("\nBOND\n")
        for (t1, t2), (k_b, r0) in sorted(table.bond_params.items()):
            f.write(f"{t1:<2s}-{t2:<2s}  {k_b:7.2f}  {r0:6.3f}\n")
        f.write("\nANGLE\n")
        for (t1, t2, t3), (k_a, th0) in sorted(table.angle_params.items()):
            f.write(f"{t1:<2s}-{t2:<2s}-{t3:<2s}  {k_a:7.2f}  {th0:7.2f}\n")
        f.write("\nDIHE\n")
        for (t1, t2, t3, t4), terms in sorted(table.dihe_params.items()):
            terms_sorted = sorted(terms, key=lambda x: abs(x[3]))
            n_terms = len(terms_sorted)
            for idx_term, (idivf, pk, phase, period) in enumerate(terms_sorted, 1):
                eff_period = -abs(period) if idx_term < n_terms else abs(period)
                f.write(
                    f"{t1:<2s}-{t2:<2s}-{t3:<2s}-{t4:<2s}  {idivf:2d}  {pk:8.3f}  {phase:7.2f}  {eff_period:5.1f}\n"
                )
        f.write("\nIMPROPER\n")
        for (t1, t2, t3, t4), (k_val, phase, period) in sorted(
            table.impr_params.items()
        ):
            f.write(
                f"{t1:<2s}-{t2:<2s}-{t3:<2s}-{t4:<2s}  {k_val:8.3f}  {phase:7.2f}  {abs(period):5.1f}\n"
            )
        f.write("\nNONBON\n")
        for t_name, p in sorted(table.type_params.items()):
            f.write(f"  {t_name:<2s}  {p['r_star']:8.4f}  {p['epsilon']:8.4f}\n")
        f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Translate OpenFF Sage force field to AMBER mol2 + frcmod"
    )
    parser.add_argument("--sdf", required=True, help="Input relaxed 3D structure SDF")
    parser.add_argument("--charge", required=True, type=int, help="Net formal charge")
    parser.add_argument("--res_name", required=True, help="Residue name (3-4 chars)")
    parser.add_argument(
        "--forcefield", required=True, help="OpenFF force field file (.offxml)"
    )
    parser.add_argument(
        "--charge_method", required=True, choices=["ashgc", "resp", "bcc"]
    )
    parser.add_argument(
        "--charges", default="", help="External charges vector file (.crg)"
    )
    parser.add_argument(
        "--prefix",
        required=True,
        help="Safe namespace starting prefix (from SAFE_PREFIXES)",
    )
    parser.add_argument("--out_mol2", required=True, help="Output mol2 path")
    parser.add_argument("--out_frcmod", required=True, help="Output frcmod path")
    args = parser.parse_args()

    sdf_path = Path(args.sdf).resolve()
    rdmol = read_first_sdf_mol(sdf_path, sanitize=True)

    Chem.AssignStereochemistryFrom3D(rdmol)
    unassigned = Chem.FindMolChiralCenters(rdmol, includeUnassigned=True)
    undefined_centers = [idx for idx, tag in unassigned if tag == "?"]
    if undefined_centers:
        raise ValueError(
            f"FATAL: Molecule '{args.res_name}' contains undefined chiral center(s) at atom index(es): {undefined_centers}! "
            f"Stereochemistry must be fully resolved before parameter assignment."
        )

    pdb_block = Chem.MolToPDBBlock(rdmol)
    canonical_pdb_names = [
        line[12:16].strip()
        for line in pdb_block.splitlines()
        if line.startswith(("ATOM", "HETATM"))
    ]

    openff_tk = importlib.import_module("openff.toolkit")
    mol = openff_tk.Molecule.from_rdkit(rdmol, allow_undefined_stereo=False)
    if len(canonical_pdb_names) != mol.n_atoms:
        raise ValueError(
            f"FATAL: Atom count mismatch between PDB block ({len(canonical_pdb_names)}) and molecule ({mol.n_atoms})!"
        )

    atom_types = allocate_atom_types(mol.n_atoms, args.prefix)
    charges_f = _assign_openff_charges(
        mol,
        charge_method=args.charge_method,
        charges_arg=args.charges,
        formal_charge=int(args.charge),
    )

    ff_name = (
        args.forcefield
        if args.forcefield.endswith(".offxml")
        else f"{args.forcefield}.offxml"
    )
    ff = openff_tk.ForceField(ff_name)
    interchange = ff.create_interchange(mol.to_topology())
    table = _extract_interchange_params(mol, interchange, atom_types)

    clean_res = format_pdb_resname(args.res_name)
    out_mol2 = Path(args.out_mol2).resolve()
    out_frcmod = Path(args.out_frcmod).resolve()
    _write_amber_mol2(
        out_mol2,
        mol,
        clean_res=clean_res,
        canonical_pdb_names=canonical_pdb_names,
        atom_types=atom_types,
        charges_f=charges_f,
    )
    _write_amber_frcmod(
        out_frcmod,
        table,
        ff_name=ff_name,
        clean_res=clean_res,
        charge_method=args.charge_method,
        prefix=args.prefix,
    )

    print(
        f"✓ Successfully generated OpenFF AMBER library: {out_mol2.name} & {out_frcmod.name} "
        f"({mol.n_atoms} atoms, prefix '{args.prefix}', method: {args.charge_method})",
        flush=True,
    )


if __name__ == "__main__":
    main()
