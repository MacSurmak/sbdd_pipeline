#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.gromacs.ndx_posre
=========================================================================================
ARCHITECTURAL ROLE:
  Provides deterministic GROMACS index (`.ndx`) group construction (`PROT_LIG`,
  `SOL_ION`, `COMPLEX`, `Pocket`, `MMPBSA_REC`, `MMPBSA_LIG`) strictly by residue name
  matching (zero numeric index offsets) and dynamic multi-level position restraint
  (`.itp`) generation.
=========================================================================================
"""

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Dict, List, Set, TextIO
import MDAnalysis as mda
import parmed as pmd
from core.chem.constants import STANDARD_BACKBONE_NAMES
from core.runtime.executor import resolve_container_binary, run_isolated_cmd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


@dataclass(frozen=True)
class MolTypeTopology:
    """Topological profile of a GROMACS [ moleculetype ] parsed directly from [ atoms ]."""

    name: str
    n_atoms: int
    n_residues: int
    heavy_atom_nrs: list[str]
    backbone_atom_nrs: list[str]
    is_water: bool
    is_monoatomic_ion: bool


def parse_ndx(ndx_path: Path) -> Dict[str, List[int]]:
    """Parses a GROMACS NDX file into a dictionary of `group_name -> list[1-based atom IDs]`."""
    groups: Dict[str, List[int]] = {}
    current_group: str | None = None
    with open(ndx_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                current_group = line[1:-1].strip()
                groups[current_group] = []
            elif current_group is not None:
                groups[current_group].extend([int(x) for x in line.split()])
    return groups


def write_ndx_group(f: TextIO, name: str, atom_ids: List[int]) -> None:
    """Writes a single NDX group formatted in columns of 15 integers."""
    f.write(f"\n[ {name} ]\n")
    for i in range(0, len(atom_ids), 15):
        f.write(" ".join(f"{x:5d}" for x in atom_ids[i : i + 15]) + "\n")


def count_dry_top_atoms(dry_top_path: Path) -> int:
    """Counts the exact number of atoms in the dry complex topology to preserve pocket ions."""
    if not dry_top_path.exists() or dry_top_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Dry topology file missing or empty: {dry_top_path}"
        )
    struct = pmd.load_file(str(dry_top_path))
    if len(struct.atoms) == 0:
        raise ValueError(f"FATAL: Dry topology {dry_top_path} resolved to 0 atoms!")
    return len(struct.atoms)


def _parse_topol_moleculetypes_and_counts(
    top_file: Path,
) -> tuple[dict[str, MolTypeTopology], list[tuple[str, int]]]:
    """
    Parses `[ moleculetype ]`, `[ atoms ]`, and `[ molecules ]` sections of `topol.top`
    to classify every molecule species by its atomic masses and residue structure without
    any hardcoded residue/lipid/water/ion name lists.
    """
    lines = top_file.read_text(encoding="utf-8", errors="ignore").splitlines()
    section = ""
    current_mol: str | None = None

    raw_atoms: dict[str, list[tuple[str, int, str, float]]] = {}
    mol_counts: list[tuple[str, int]] = []

    for raw_line in lines:
        stripped = raw_line.split(";", 1)[0].strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped[1:-1].strip().lower()
            if section == "moleculetype":
                current_mol = "EXPECT_NAME"
            continue

        if section == "moleculetype" and current_mol == "EXPECT_NAME":
            current_mol = stripped.split()[0]
            raw_atoms[current_mol] = []
        elif (
            section == "atoms"
            and current_mol
            and current_mol != "EXPECT_NAME"
        ):
            parts = stripped.split()
            if len(parts) >= 8:
                atom_nr = parts[0]
                res_nr = int(parts[2])
                atom_name = parts[4].strip().upper()
                mass = float(parts[7])
                raw_atoms[current_mol].append(
                    (atom_nr, res_nr, atom_name, mass)
                )
        elif section == "molecules":
            parts = stripped.split()
            if len(parts) >= 2:
                mol_counts.append((parts[0], int(float(parts[1]))))

    mol_profiles: dict[str, MolTypeTopology] = {}
    for m_name, atom_list in raw_atoms.items():
        n_atoms = len(atom_list)
        res_numbers = {r_nr for _, r_nr, _, _ in atom_list}
        heavy_nrs: list[str] = []
        bb_nrs: list[str] = []
        heavy_masses: list[float] = []
        h_count = 0
        real_count = 0

        for a_nr, _, a_name, mass in atom_list:
            if mass < 0.5 or a_name.startswith(("EP", "LP", "MW")):
                continue
            real_count += 1
            if mass > 4.5:
                heavy_nrs.append(a_nr)
                heavy_masses.append(mass)
                if a_name in STANDARD_BACKBONE_NAMES:
                    bb_nrs.append(a_nr)
            else:
                h_count += 1

        is_water = (
            len(heavy_masses) == 1
            and 9.5 <= heavy_masses[0] <= 18.0
            and h_count == 2
        )
        is_ion = real_count == 1
        mol_profiles[m_name] = MolTypeTopology(
            name=m_name,
            n_atoms=n_atoms,
            n_residues=len(res_numbers),
            heavy_atom_nrs=heavy_nrs,
            backbone_atom_nrs=bb_nrs,
            is_water=is_water,
            is_monoatomic_ion=is_ion,
        )

    return mol_profiles, mol_counts


def ensure_complex_ndx_group(
    ndx_path: Path,
    dry_top_path: Path | None,
) -> None:
    """
    Builds `[ COMPLEX ]` containing Protein + Ligands + all structural Cofactors/Ions
    by taking the exact atom count $N_{\text{dry}}$ from `complex_dry.prmtop` / `dry_top`.
    """
    if not ndx_path.exists():
        raise FileNotFoundError(f"FATAL: index.ndx not found at {ndx_path}")
    if dry_top_path is None:
        raise ValueError(
            "FATAL: dry_top_path (complex_dry.prmtop / dry_top) is required for topological [ COMPLEX ] construction!"
        )

    groups = parse_ndx(ndx_path)
    if "System" not in groups:
        raise KeyError("Group [ System ] not found in index.ndx")

    n_dry = count_dry_top_atoms(dry_top_path)
    system_atoms_sorted = sorted(groups["System"])
    if len(system_atoms_sorted) < n_dry:
        raise ValueError(
            f"FATAL: System atom count ({len(system_atoms_sorted)}) is smaller than dry topology ({n_dry})!"
        )
    complex_atoms = system_atoms_sorted[:n_dry]

    if not complex_atoms:
        raise ValueError(
            "FATAL: Group [ COMPLEX ] resolved to zero atoms!"
        )

    lines = ndx_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out_lines: list[str] = []
    skip = False
    for line in lines:
        if line.strip().lower() == "[ complex ]":
            skip = True
            continue
        if skip and line.strip().startswith("["):
            skip = False
        if not skip:
            out_lines.append(line)

    ndx_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    with open(ndx_path, "a", encoding="utf-8") as f:
        write_ndx_group(f, "COMPLEX", complex_atoms)


def add_mmpbsa_groups(ndx_path: Path, pdb_path: Path, ligand_name: str) -> None:
    """Creates `[ MMPBSA_LIG ]` and `[ MMPBSA_REC ]` in clean `index.ndx`."""
    if not ligand_name or not ligand_name.strip():
        raise ValueError(
            "FATAL: ligand_name must be explicitly provided for MM-PBSA groups!"
        )

    u = mda.Universe(str(pdb_path))
    lig_res = ligand_name.strip().upper()
    lig_atoms = u.select_atoms(f"resname {lig_res}")
    if len(lig_atoms) == 0:
        raise ValueError(
            f"FATAL: Ligand residue '{lig_res}' not found in {pdb_path.name}!"
        )

    rec_atoms = u.atoms - lig_atoms
    if len(rec_atoms) == 0:
        raise ValueError(
            f"FATAL: MMPBSA_REC group is empty in {pdb_path.name}!"
        )

    lig_ids = [int(a.id) for a in lig_atoms]
    rec_ids = [int(a.id) for a in rec_atoms]

    with open(ndx_path, "a", encoding="utf-8") as f:
        write_ndx_group(f, "MMPBSA_LIG", lig_ids)
        write_ndx_group(f, "MMPBSA_REC", rec_ids)


def add_pocket_group(ndx_path: Path, pdb_path: Path, ligand_name: str) -> None:
    """Selects protein residues within 5.0 A of ligand plus ligand itself."""
    if not ligand_name or not ligand_name.strip():
        raise ValueError(
            "FATAL: ligand_name must be explicitly provided to generate the Pocket group."
        )

    u = mda.Universe(str(pdb_path))
    lig_res = ligand_name.strip().upper()
    lig_atoms = u.select_atoms(f"resname {lig_res}")
    if len(lig_atoms) == 0:
        raise ValueError(
            f"FATAL: Ligand residue '{lig_res}' not found in {pdb_path.name} for Pocket group!"
        )

    pocket = u.select_atoms(
        f"(same residue as (protein and around 5.0 resname {lig_res})) or resname {lig_res}"
    )
    if len(pocket) == 0:
        raise ValueError(
            f"FATAL: Pocket selection around '{lig_res}' resolved to 0 atoms in {pdb_path.name}!"
        )

    atom_ids = list(map(int, pocket.atoms.ids))
    with open(ndx_path, "a", encoding="utf-8") as f:
        write_ndx_group(f, "Pocket", atom_ids)


def add_thermostat_groups_topological(
    ndx_path: Path, top_file: Path, n_dry_atoms: int
) -> None:
    """
    Builds `PROT_LIG` (Protein + Ligand + Cofactors + Membrane Lipids) and
    `SOL_ION` (Water + Bulk Monoatomic Ions) strictly from the topological
    structure of `[ moleculetype ]` and `[ molecules ]` in `topol.top`, without
    any hardcoded water, ion, or lipid name lists.
    """
    groups = parse_ndx(ndx_path)
    if "System" not in groups:
        raise KeyError("Group [ System ] not found in index.ndx")

    mol_profiles, mol_counts = _parse_topol_moleculetypes_and_counts(top_file)
    sol_ion_atoms: Set[int] = set()
    cursor = 0

    for m_name, count in mol_counts:
        if m_name not in mol_profiles:
            raise KeyError(
                f"FATAL: Moleculetype '{m_name}' in [ molecules ] not found in topol.top!"
            )
        prof = mol_profiles[m_name]
        for _ in range(count):
            start_id = cursor + 1
            end_id = cursor + prof.n_atoms
            # Water molecules or bulk monoatomic ions outside the dry complex go to SOL_ION
            if prof.is_water or (prof.is_monoatomic_ion and start_id > n_dry_atoms):
                sol_ion_atoms.update(range(start_id, end_id + 1))
            cursor = end_id

    system_atoms = set(groups["System"])
    if cursor != len(system_atoms):
        raise ValueError(
            f"FATAL: Topology atom count ({cursor}) does not match System group in index.ndx ({len(system_atoms)})!"
        )

    prot_lig_atoms = system_atoms - sol_ion_atoms
    if not prot_lig_atoms or not sol_ion_atoms:
        raise ValueError(
            "FATAL: Topological partition produced an empty PROT_LIG or SOL_ION group!"
        )

    with open(ndx_path, "a", encoding="utf-8") as f:
        write_ndx_group(f, "PROT_LIG", sorted(list(prot_lig_atoms)))
        write_ndx_group(f, "SOL_ION", sorted(list(sol_ion_atoms)))


def generate_native_posre_from_ndx(
    ndx_path: Path,
    pdb_path: Path,
    group_name: str,
    fc: int,
    out_itp: Path,
) -> None:
    """Generates GROMACS position restraints using `gmx genrestr` from an index group."""
    ndx_groups = parse_ndx(ndx_path)
    matched_group = group_name
    if group_name not in ndx_groups:
        aliases = {
            "CA": "C-alpha",
            "C-alpha": "CA",
            "C_alpha": "C-alpha",
            "Backbone": "MainChain",
        }
        cand = aliases[group_name] if group_name in aliases else ""
        if cand and cand in ndx_groups:
            matched_group = cand
        else:
            raise KeyError(
                f"FATAL: Restraint group '{group_name}' not found in {ndx_path}! Available: {list(ndx_groups.keys())}"
            )

    gmx_bin = resolve_container_binary("gmx", "/opt/containers/bin/gmx")
    run_isolated_cmd(
        [
            gmx_bin,
            "genrestr",
            "-f",
            str(pdb_path),
            "-n",
            str(ndx_path),
            "-fc",
            str(fc),
            str(fc),
            str(fc),
            "-o",
            str(out_itp),
        ],
        desc=f"gmx genrestr ({matched_group}, fc={fc})",
        timeout_s=600,
        env=None,
        input_text=f"{matched_group}\n",
    )


def _write_posre_itp(out_path: Path, atom_nrs: list[str], fc: int) -> None:
    itp_lines = [
        "[ position_restraints ]",
        "; atom  type      fx      fy      fz",
    ]
    for nr in atom_nrs:
        itp_lines.append(f"{nr:>6}     1  {fc:6d}  {fc:6d}  {fc:6d}")
    out_path.write_text("\n".join(itp_lines) + "\n", encoding="utf-8")


def generate_posre(
    top_file: Path,
    n_dry_atoms: int,
    forces_str: str,
    ndx_path: Path | None,
    pdb_path: Path | None,
    prod_group: str,
    prod_fc: int,
) -> None:
    """
    Generates multi-level position restraints strictly for `[ moleculetype ]` blocks
    belonging to the Dry Solute Complex ($1 .. N_{\text{dry}}$).
    Any molecule outside $1 .. N_{\text{dry}}$ (Packmol membrane lipids, cholesterol,
    bulk water, bulk ions) is mathematically excluded without hardcoded name lists.
    """
    if not forces_str or not forces_str.strip():
        raise ValueError("FATAL: --forces argument cannot be empty.")

    raw_forces = [int(float(x.strip())) for x in forces_str.split(",") if x.strip()]
    if not raw_forces:
        raise ValueError("FATAL: No valid force constants parsed from configuration.")

    sorted_forces = sorted(list(set(raw_forces)), reverse=True)
    max_fc = sorted_forces[0]

    force_levels: list[tuple[str, int]] = []
    for fc in sorted_forces:
        force_levels.append((f"_{fc}", fc))
        if fc == max_fc:
            force_levels.append(("", fc))

    mol_profiles, mol_counts = _parse_topol_moleculetypes_and_counts(top_file)

    # Identify which moleculetypes lie strictly within the dry solute complex (1 .. n_dry_atoms)
    solute_moltypes: set[str] = set()
    cursor = 0
    for m_name, count in mol_counts:
        prof = mol_profiles[m_name]
        for _ in range(count):
            end_id = cursor + prof.n_atoms
            if end_id <= n_dry_atoms:
                solute_moltypes.add(m_name)
            cursor = end_id

    lines = top_file.read_text(encoding="utf-8").splitlines()
    out_lines: list[str] = []
    state = "NONE"
    current_mol: str | None = None

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[ moleculetype ]") or stripped.startswith("[ system ]"):
            if current_mol and current_mol in solute_moltypes:
                prof = mol_profiles[current_mol]
                if not prof.is_water and not prof.is_monoatomic_ion and prof.heavy_atom_nrs:
                    is_protein = prof.n_residues > 1
                    if is_protein:
                        for suffix, fc in force_levels:
                            out_lines.append(
                                f'#ifdef POSRES{suffix}\n#include "posre_{current_mol}_{fc}.itp"\n#endif'
                            )
                            if prof.backbone_atom_nrs:
                                out_lines.append(
                                    f'#ifdef POSRES_BB{suffix}\n#include "posre_bb_{current_mol}_{fc}.itp"\n#endif'
                                )
                        if prod_fc > 0:
                            out_lines.append(
                                f'#ifdef POSRES_PROD_{prod_fc}\n#include "posre_prod_{prod_fc}.itp"\n#endif'
                            )
                    else:
                        for suffix, fc in force_levels:
                            out_lines.append(
                                f'#ifdef POSRES_LIG{suffix}\n#include "posre_{current_mol}_{fc}.itp"\n#endif'
                            )

            state = "MOL_START" if stripped.startswith("[ moleculetype ]") else "SYSTEM"
            current_mol = None
        elif state == "MOL_START" and stripped and not stripped.startswith(";"):
            current_mol = stripped.split()[0]
            state = "INSIDE_MOL"

        out_lines.append(line)

    top_file.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    for mol_name in sorted(solute_moltypes):
        prof = mol_profiles[mol_name]
        if prof.is_water or prof.is_monoatomic_ion or not prof.heavy_atom_nrs:
            continue
        is_protein = prof.n_residues > 1
        for fc in sorted_forces:
            _write_posre_itp(
                Path(f"posre_{mol_name}_{fc}.itp"), prof.heavy_atom_nrs, fc
            )
            if is_protein and prof.backbone_atom_nrs:
                _write_posre_itp(
                    Path(f"posre_bb_{mol_name}_{fc}.itp"),
                    prof.backbone_atom_nrs,
                    fc,
                )

    if prod_fc > 0 and ndx_path and pdb_path and pdb_path.exists():
        target_group = prod_group if prod_group else "C-alpha"
        generate_native_posre_from_ndx(
            ndx_path=ndx_path,
            pdb_path=pdb_path,
            group_name=target_group,
            fc=prod_fc,
            out_itp=Path(f"posre_prod_{prod_fc}.itp"),
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build GROMACS index.ndx groups and topological position restraints"
    )
    parser.add_argument("--input_gro", required=True)
    parser.add_argument("--topol", required=True)
    parser.add_argument("--dry_prmtop", required=True)
    parser.add_argument("--forces", required=True)
    parser.add_argument("--prod_fc", type=int, default=0)
    parser.add_argument("--prod_group", default="C-alpha")
    args = parser.parse_args()

    dry_prmtop_p = Path(args.dry_prmtop).resolve()
    n_dry_atoms = count_dry_top_atoms(dry_prmtop_p)

    gmx_bin = resolve_container_binary("gmx", "/opt/containers/bin/gmx")
    run_isolated_cmd(
        [gmx_bin, "make_ndx", "-f", str(args.input_gro), "-o", "index.ndx"],
        desc="gmx make_ndx",
        timeout_s=600,
        env=None,
        input_text="q\n",
    )
    ndx_p = Path("index.ndx").resolve()
    top_p = Path(args.topol).resolve()
    add_thermostat_groups_topological(
        ndx_path=ndx_p,
        top_file=top_p,
        n_dry_atoms=n_dry_atoms,
    )
    prod_fc_val = int(args.prod_fc) if args.prod_fc else 0
    pdb_p = Path(args.input_gro).resolve() if prod_fc_val > 0 else None
    prod_grp_str = str(args.prod_group).strip() if args.prod_group else "C-alpha"
    generate_posre(
        top_file=top_p,
        n_dry_atoms=n_dry_atoms,
        forces_str=str(args.forces),
        ndx_path=ndx_p,
        pdb_path=pdb_p,
        prod_group=prod_grp_str,
        prod_fc=prod_fc_val,
    )


if __name__ == "__main__":
    main()
