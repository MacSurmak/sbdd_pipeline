#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.amber.parmed_gmx
=========================================================================================
ARCHITECTURAL ROLE:
  Converts AMBER `prmtop` and `inpcrd` files into GROMACS `topol.top` and `.gro` files
  using ParmEd, applying Hydrogen Mass Repartitioning (HMR), verifying net box charge
  neutrality for PME electrostatics, and ensuring terminal caps (ACE/NME) did not detach.
=========================================================================================
"""

import argparse
from pathlib import Path
from typing import Final
import parmed as pmd
from parmed.tools import HMassRepartition
from core.chem.constants import WATER_RESIDUES

MASS_TO_ATOMIC_NUMBER: Final[tuple[tuple[float, int], ...]] = (
    (0.5, 0),
    (2.501, 1),
    (13.0, 6),
    (15.0, 7),
    (17.5, 8),
    (20.0, 9),
    (23.5, 11),
    (25.5, 12),
    (31.5, 15),
    (33.5, 16),
    (37.0, 17),
    (41.0, 19),
    (85.0, 35),
)


def _assign_atomic_numbers(struct: pmd.Structure) -> None:
    """Assigns canonical atomic numbers from initial pre-HMR atomic masses."""
    for a in struct.atoms:
        m = float(a.mass)
        at_num = 53
        for upper_mass, candidate_z in MASS_TO_ATOMIC_NUMBER:
            if m < upper_mass:
                at_num = candidate_z
                break
        a.atomic_number = at_num
        if a.atom_type is not None:
            a.atom_type.atomic_number = at_num


def _verify_update_groups_contiguity(struct: pmd.Structure) -> None:
    """
    Fail-Fast topological barrier: inspects the covalent bond graph (`struct.atoms`
    and `bond_partners`) using exact `atomic_number == 1` to guarantee that every
    heavy atom and its attached hydrogens form a contiguous index block
    (`max(grp) - min(grp) + 1 == len(grp)`), ensuring GROMACS Update Groups are active.
    """
    for a in struct.atoms:
        if a.atomic_number <= 1:
            continue
        h_partners = [
            int(nbr.idx) for nbr in a.bond_partners if nbr.atomic_number == 1
        ]
        if not h_partners:
            continue
        grp = [int(a.idx)] + h_partners
        if max(grp) - min(grp) + 1 != len(grp):
            res_name = a.residue.name.strip() if a.residue else "UNK"
            h_desc = ", ".join(
                f"{nbr.idx + 1}({nbr.name})"
                for nbr in a.bond_partners
                if nbr.atomic_number == 1
            )
            raise ValueError(
                f"FATAL: GROMACS Update Group contiguity violation in residue '{res_name}'! "
                f"Heavy atom {a.idx + 1}({a.name}) is bonded to non-contiguous hydrogen(s) [{h_desc}]. "
                "Re-prepare the substance via 'sbdd prep' so hydrogens immediately follow their parent heavy atom."
            )


def _apply_and_verify_hmr(struct: pmd.Structure, hmr_mass: float | None) -> None:
    """Applies Hydrogen Mass Repartitioning and validates resulting atomic masses."""
    if hmr_mass is None or hmr_mass <= 1.008:
        raise ValueError(
            f"FATAL: --hmr requires a valid --hmr_mass > 1.008 Da, got: {hmr_mass}"
        )

    HMassRepartition(struct, hmr_mass).execute()

    for a in struct.atoms:
        res_name = a.residue.name.strip().upper() if a.residue else ""
        if res_name in WATER_RESIDUES or a.atomic_number == 0:
            continue
        if a.atomic_number == 1 and abs(float(a.mass) - hmr_mass) > 0.05:
            raise ValueError(
                f"FATAL: HMR verification failed on hydrogen atom {a.name} (res {res_name}): "
                f"expected mass {hmr_mass:.3f} Da, got {a.mass:.3f} Da!"
            )
        if a.atomic_number > 1 and float(a.mass) < 4.5:
            raise ValueError(
                f"FATAL: HMR verification failed on heavy atom {a.name} (res {res_name}): "
                f"unphysical mass {a.mass:.3f} Da < 4.5 Da!"
            )


def _verify_and_neutralize_charges(struct: pmd.Structure) -> None:
    """Verifies net charge neutrality for PME and removes floating-point rounding drift."""
    total_q = sum(float(a.charge) for a in struct.atoms)
    if abs(total_q) > 0.05:
        raise ValueError(
            f"FATAL: Solvated system has non-zero net charge ({total_q:+.6f} e)! "
            "Ewald/PME electrostatics strictly require a neutral box."
        )
    for a in struct.atoms:
        a.charge = round(float(a.charge), 6)
    rem_q = round(sum(a.charge for a in struct.atoms), 6)
    if abs(rem_q) > 0.0 and len(struct.atoms) > 0:
        struct.atoms[0].charge = round(struct.atoms[0].charge - rem_q, 6)


def _verify_no_detached_caps(topol_text: str) -> None:
    """Ensures terminal caps (ACE/NME/NMA) were not exported as detached moleculetypes."""
    isolated_caps: list[str] = []
    in_moleculetype = False

    for raw_line in topol_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("["):
            in_moleculetype = "moleculetype" in line.lower()
            continue
        if in_moleculetype and not line.startswith((";", "#")):
            mname = line.split()[0].strip()
            if mname in ("NME", "NMA", "ACE"):
                isolated_caps.append(mname)
            in_moleculetype = False

    if isolated_caps:
        raise ValueError(
            f"FATAL: TopologyIntegrityError: Terminal cap(s) {isolated_caps} were exported as detached, "
            "independent moleculetype(s) in topol.top!"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Amber Topology to GROMACS via ParmEd"
    )
    parser.add_argument("--prmtop", required=True, help="Input Amber prmtop file")
    parser.add_argument("--inpcrd", default=None, help="Input Amber inpcrd file")
    parser.add_argument(
        "--out_top", default="topol.top", help="Output GROMACS top file"
    )
    parser.add_argument(
        "--out_gro", default="step3_input.gro", help="Output GROMACS gro file"
    )
    parser.add_argument(
        "--hmr", action="store_true", help="Enable Hydrogen Mass Repartitioning"
    )
    parser.add_argument(
        "--hmr_mass",
        type=float,
        default=None,
        help="Target hydrogen mass in Da for HMR",
    )
    args = parser.parse_args()

    struct = (
        pmd.load_file(args.prmtop, args.inpcrd)
        if args.inpcrd
        else pmd.load_file(args.prmtop)
    )
    _assign_atomic_numbers(struct)
    _verify_update_groups_contiguity(struct)

    if args.inpcrd:
        if args.hmr:
            _apply_and_verify_hmr(struct, args.hmr_mass)
        _verify_and_neutralize_charges(struct)

    struct.save(args.out_top, format="gromacs", overwrite=True)
    topol_text = Path(args.out_top).read_text(encoding="utf-8", errors="ignore")
    _verify_no_detached_caps(topol_text)

    if args.inpcrd:
        if struct.box is None or any(float(x) <= 0.0 for x in struct.box[:3]):
            raise ValueError(
                f"FATAL: Periodic box vectors are missing or non-positive in {args.prmtop}: {struct.box}!"
            )
        struct.save(args.out_gro, overwrite=True)


if __name__ == "__main__":
    main()
