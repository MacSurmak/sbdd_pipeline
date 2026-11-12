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
import logging
from pathlib import Path
from typing import Dict, List, Set, TextIO
import MDAnalysis as mda
import parmed as pmd
from core.runtime.executor import resolve_container_binary, run_isolated_cmd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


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


def ensure_complex_ndx_group(
    ndx_path: Path,
    water_names: str,
    ion_names: str,
    lipid_names: str,
    dry_top_path: Path | None,
) -> None:
    """
    Builds `[ COMPLEX ]` containing Protein + Ligands + all structural Cofactors/Ions.
    When `dry_top_path` is provided, guarantees exact atom-count parity with `complex_dry.prmtop`.
    """
    if not ndx_path.exists():
        raise FileNotFoundError(f"FATAL: index.ndx not found at {ndx_path}")

    groups = parse_ndx(ndx_path)
    if "System" not in groups:
        raise KeyError("Group [ System ] not found in index.ndx")

    if dry_top_path is not None:
        n_dry = count_dry_top_atoms(dry_top_path)
        system_atoms_sorted = sorted(groups["System"])
        if len(system_atoms_sorted) < n_dry:
            raise ValueError(
                f"FATAL: System atom count ({len(system_atoms_sorted)}) is smaller than dry topology ({n_dry})!"
            )
        complex_atoms = system_atoms_sorted[:n_dry]
    else:
        w_set = {x.strip() for x in water_names.split(",") if x.strip()}
        i_set = {x.strip() for x in ion_names.split(",") if x.strip()}
        l_set = {x.strip() for x in lipid_names.split(",") if x.strip()}
        solvent_and_lipid_names = w_set | i_set | l_set

        solvent_atoms: set[int] = set()
        for name in solvent_and_lipid_names:
            if name in groups:
                solvent_atoms.update(groups[name])

        system_atoms = set(groups["System"])
        complex_atoms = sorted(list(system_atoms - solvent_atoms))

    if not complex_atoms:
        raise ValueError(
            "FATAL: Group [ COMPLEX ] is empty after excluding solvent and lipids!"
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


def add_thermostat_groups_by_name(
    ndx_path: Path, water_names: str, ion_names: str
) -> None:
    """Builds `PROT_LIG` and `SOL_ION` groups strictly by lexical residue name matching."""
    groups = parse_ndx(ndx_path)
    if "System" not in groups:
        raise KeyError("Group [ System ] not found in index.ndx")

    water_and_ion_atoms: Set[int] = set()
    w_set = {x.strip() for x in water_names.split(",") if x.strip()}
    i_set = {x.strip() for x in ion_names.split(",") if x.strip()}

    matched_water = False
    for w_name in w_set:
        if w_name in groups:
            water_and_ion_atoms.update(groups[w_name])
            matched_water = True

    if not matched_water:
        raise KeyError(f"None of the config water names {w_set} found in index.ndx")

    for ion_name in i_set:
        if ion_name in groups:
            water_and_ion_atoms.update(groups[ion_name])

    system_atoms = set(groups["System"])
    solute_membrane_atoms = system_atoms - water_and_ion_atoms

    if not solute_membrane_atoms or not water_and_ion_atoms:
        raise ValueError("PROT_LIG or SOL_ION group is empty! Check index.ndx names.")
    if len(solute_membrane_atoms) + len(water_and_ion_atoms) != len(system_atoms):
        raise ValueError("Partition mismatch: PROT_LIG + SOL_ION != System!")

    with open(ndx_path, "a", encoding="utf-8") as f:
        write_ndx_group(f, "PROT_LIG", sorted(list(solute_membrane_atoms)))
        write_ndx_group(f, "SOL_ION", sorted(list(water_and_ion_atoms)))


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


def generate_posre(
    top_file: Path,
    forces_str: str,
    water_names: str,
    ion_names: str,
    ndx_path: Path | None,
    pdb_path: Path | None,
    prod_group: str,
    prod_fc: int,
) -> None:
    """Parses topology and dynamically generates multi-level position restraints."""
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

    lines = top_file.read_text(encoding="utf-8").splitlines()
    current_mol: str | None = None
    in_atoms = False
    mols: dict[str, list[str]] = {}

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith(";"):
            continue
        if stripped.startswith("["):
            section = stripped.strip("[]").strip()
            if section == "moleculetype":
                current_mol = "EXPECT_NAME"
                in_atoms = False
            elif section == "atoms":
                in_atoms = True
            else:
                in_atoms = False
            continue

        if current_mol == "EXPECT_NAME":
            current_mol = stripped.split()[0]
            mols[current_mol] = []
            continue

        if in_atoms and current_mol:
            parts = stripped.split()
            if len(parts) >= 8:
                atom_nr = parts[0]
                atom_name = parts[4]
                mass = float(parts[7])
                if mass > 4.5 and not atom_name.upper().startswith("EP"):
                    mols[current_mol].append(atom_nr)

    ions = {x.strip() for x in ion_names.split(",") if x.strip()}
    water = {x.strip() for x in water_names.split(",") if x.strip()}

    out_lines: list[str] = []
    state = "NONE"
    current_mol = None

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[ moleculetype ]") or stripped.startswith("[ system ]"):
            if current_mol and current_mol not in ions and current_mol not in water:
                is_protein = current_mol.startswith(
                    "system"
                ) or current_mol.startswith("Protein")
                prefix = "POSRES" if is_protein else "POSRES_LIG"

                for suffix, fc in force_levels:
                    macro = f"{prefix}{suffix}"
                    out_lines.append(
                        f'#ifdef {macro}\n#include "posre_{current_mol}_{fc}.itp"\n#endif'
                    )

                if is_protein and prod_fc > 0:
                    out_lines.append(
                        f'#ifdef POSRES_PROD_{prod_fc}\n#include "posre_prod_{prod_fc}.itp"\n#endif'
                    )

            state = "MOL_START" if stripped.startswith("[ moleculetype ]") else "SYSTEM"
            current_mol = None
        elif state == "MOL_START" and stripped and not stripped.startswith(";"):
            current_mol = stripped.split()[0]
            state = "INSIDE_MOL"

        out_lines.append(line)

    top_file.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    for mol, heavy_atoms in mols.items():
        if mol in ions or mol in water:
            continue
        for fc in sorted_forces:
            itp_lines = [
                "[ position_restraints ]",
                "; atom  type      fx      fy      fz",
            ]
            for nr in heavy_atoms:
                itp_lines.append(f"{nr:>6}     1  {fc:6d}  {fc:6d}  {fc:6d}")
            Path(f"posre_{mol}_{fc}.itp").write_text(
                "\n".join(itp_lines) + "\n", encoding="utf-8"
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
        description="Build GROMACS index.ndx groups and multi-level position restraints"
    )
    parser.add_argument("--input_gro", required=True)
    parser.add_argument("--topol", required=True)
    parser.add_argument("--forces", required=True)
    parser.add_argument("--water_names", required=True)
    parser.add_argument("--ion_names", required=True)
    parser.add_argument("--lipid_names", default="")
    parser.add_argument("--prod_fc", type=int, default=0)
    parser.add_argument("--prod_group", default="C-alpha")
    args = parser.parse_args()

    gmx_bin = resolve_container_binary("gmx", "/opt/containers/bin/gmx")
    run_isolated_cmd(
        [gmx_bin, "make_ndx", "-f", str(args.input_gro), "-o", "index.ndx"],
        desc="gmx make_ndx",
        timeout_s=600,
        env=None,
        input_text="q\n",
    )
    ndx_p = Path("index.ndx").resolve()
    add_thermostat_groups_by_name(
        ndx_path=ndx_p,
        water_names=str(args.water_names),
        ion_names=str(args.ion_names),
    )
    prod_fc_val = int(args.prod_fc) if args.prod_fc else 0
    pdb_p = Path(args.input_gro).resolve() if prod_fc_val > 0 else None
    prod_grp_str = str(args.prod_group).strip() if args.prod_group else "C-alpha"
    generate_posre(
        top_file=Path(args.topol),
        forces_str=str(args.forces),
        water_names=str(args.water_names),
        ion_names=str(args.ion_names),
        ndx_path=ndx_p,
        pdb_path=pdb_p,
        prod_group=prod_grp_str,
        prod_fc=prod_fc_val,
    )


if __name__ == "__main__":
    main()
