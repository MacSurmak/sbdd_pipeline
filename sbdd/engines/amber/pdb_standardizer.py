#!/usr/bin/env python3
"""
=========================================================================================
MODULE: sbdd.engines.amber.pdb_standardizer
=========================================================================================
ARCHITECTURAL ROLE:
  Clean, deterministic PDB standardizer for AMBER/tLEaP compatibility.
  Translates covalent caps (ACE/NME), protonation microstates (ASH/GLH/LYN/HID/HIE/HIP),
  and disulfide bridges (CYX) in-memory via ParmEd without chain fragmentation.
=========================================================================================
"""

import argparse
import importlib
import math
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Final

from sbdd.domain.chem.constants import STANDARD_PROTEIN_RESIDUES
from sbdd.orchestration.runner import resolve_node_scratch_dir

if TYPE_CHECKING:
    import parmed as pmd

_OXYGEN_Z: Final[int] = 8
_MAX_WATER_H: Final[int] = 2
_CARBON_Z: Final[int] = 6
_SEGID_START: Final[int] = 72
_SEGID_END: Final[int] = 76
_NTERM_H_COUNT: Final[int] = 3


def is_water_residue(res: "pmd.Residue") -> bool:
    """
    Topologically identifies a water molecule without hardcoded residue name lists:
    strictly 1 heavy atom which is Oxygen (atomic_number == 8 or name starting with O)
    and at most 2 hydrogen atoms (plus optional virtual sites).
    """
    heavy_atoms: list[pmd.Atom] = []
    h_count = 0
    for a in res.atoms:
        aname = a.name.strip().upper()
        if aname.startswith(("EP", "LP", "MW")):
            continue
        if a.atomic_number == 1 or aname.startswith(("H", "D")):
            h_count += 1
        else:
            heavy_atoms.append(a)
    if len(heavy_atoms) != 1 or h_count > _MAX_WATER_H:
        return False
    only_heavy = heavy_atoms[0]
    return bool(
        only_heavy.atomic_number == _OXYGEN_Z
        or only_heavy.name.strip().upper().startswith("O")
    )


def _standardize_nme_atoms(res: "pmd.Residue") -> None:
    res.name = "NME"
    for a in res.atoms:
        an = a.name.strip()
        if an in ("CA", "CH3", "C"):
            a.name = "C"
            a.atomic_number = _CARBON_Z
        elif an in ("HN", "H"):
            a.name = "H"
            a.atomic_number = 1
        elif an in ("1HA", "1H", "HH31", "HA1", "H1"):
            a.name = "H1"
            a.atomic_number = 1
        elif an in ("2HA", "2H", "HH32", "HA2", "H2"):
            a.name = "H2"
            a.atomic_number = 1
        elif an in ("3HA", "3H", "HH33", "HA3", "H3"):
            a.name = "H3"
            a.atomic_number = 1


def _standardize_ace_atoms(res: "pmd.Residue") -> None:
    for a in res.atoms:
        an = a.name.strip()
        if an in ("CA", "CH3"):
            a.name = "CH3"
            a.atomic_number = _CARBON_Z
        elif an in ("1HA", "1H", "HH31", "HA1", "H1"):
            a.name = "H1"
            a.atomic_number = 1
        elif an in ("2HA", "2H", "HH32", "HA2", "H2"):
            a.name = "H2"
            a.atomic_number = 1
        elif an in ("3HA", "3H", "HH33", "HA3", "H3"):
            a.name = "H3"
            a.atomic_number = 1


def _standardize_lys_his(res: "pmd.Residue", atom_names: set[str]) -> None:
    if res.name in ("LYS", "LYN"):
        for a in res.atoms:
            if a.name.strip() == "HZ":
                if "HZ1" in atom_names and "HZ2" in atom_names:
                    a.name = "HZ3"
                elif "HZ1" in atom_names:
                    a.name = "HZ2"
                else:
                    a.name = "HZ1"
        updated_names = {a.name.strip() for a in res.atoms}
        if not ({"HZ3", "3HZ"} & updated_names):
            res.name = "LYN"
        return
    has_hd1 = "HD1" in atom_names
    has_he2 = "HE2" in atom_names
    if has_hd1 and has_he2:
        res.name = "HIP"
    elif has_hd1:
        res.name = "HID"
    else:
        res.name = "HIE"


def _standardize_protonation(
    res: "pmd.Residue",
    cyx_residues: set["pmd.Residue"],
    atoms_to_remove: list["pmd.Atom"],
) -> None:
    atom_names = {a.name.strip() for a in res.atoms}

    if res in cyx_residues:
        res.name = "CYX"
        for a in res.atoms:
            if a.name.strip() in ("HG", "2HG"):
                atoms_to_remove.append(a)
    elif res.name == "ASP" and ({"HD2", "2HD"} & atom_names):
        res.name = "ASH"
    elif res.name == "GLU" and ({"HE2", "2HE"} & atom_names):
        res.name = "GLH"
    elif res.name in ("LYS", "LYN", "HIS", "HSD", "HSE", "HSP"):
        _standardize_lys_his(res, atom_names)
    elif res.name in ("NMA", "NME"):
        _standardize_nme_atoms(res)
    elif res.name == "ACE":
        _standardize_ace_atoms(res)
    elif res.name in STANDARD_PROTEIN_RESIDUES and res.name != "PRO":
        amide_h = [
            a
            for a in res.atoms
            if a.name.strip() in ("H", "HN", "1H", "2H", "3H", "H1", "H2", "H3")
        ]
        if len(amide_h) == 1:
            amide_h[0].name = "H"
        elif len(amide_h) == _NTERM_H_COUNT:
            for h_idx, a in enumerate(sorted(amide_h, key=lambda x: x.name), start=1):
                a.name = f"H{h_idx}"


def _wire_caps(
    struct: "pmd.Structure",
    idx: int,
    res: "pmd.Residue",
    atoms_to_remove: list["pmd.Atom"],
) -> None:
    pmd_mod = importlib.import_module("parmed")
    if res.name == "ACE":
        res.ter = False
        if idx + 1 < len(struct.residues):
            next_res = struct.residues[idx + 1]
            res.chain = next_res.chain
            ace_c = next((a for a in res.atoms if a.name.strip() == "C"), None)
            next_n = next((a for a in next_res.atoms if a.name.strip() == "N"), None)
            if (
                ace_c is not None
                and next_n is not None
                and next_n not in ace_c.bond_partners
            ):
                struct.bonds.append(pmd_mod.Bond(ace_c, next_n))

    if idx + 1 < len(struct.residues) and struct.residues[idx + 1].name in (
        "NMA",
        "NME",
    ):
        next_res = struct.residues[idx + 1]
        res.ter = False
        next_res.chain = res.chain
        oxt = next((a for a in res.atoms if a.name.strip() == "OXT"), None)
        if oxt:
            atoms_to_remove.append(oxt)
        curr_c = next((a for a in res.atoms if a.name.strip() == "C"), None)
        cap_n = next((a for a in next_res.atoms if a.name.strip() == "N"), None)
        if (
            curr_c is not None
            and cap_n is not None
            and cap_n not in curr_c.bond_partners
        ):
            struct.bonds.append(pmd_mod.Bond(curr_c, cap_n))


def _load_clean_pdb(input_path: Path) -> "pmd.Structure":
    pmd_mod = importlib.import_module("parmed")
    raw_lines = input_path.read_text(encoding="utf-8", errors="ignore").splitlines(
        keepends=True
    )
    has_segid = any(
        line.startswith(("ATOM", "HETATM"))
        and len(line) >= _SEGID_END
        and line[_SEGID_START:_SEGID_END].strip()
        for line in raw_lines
    )

    if has_segid:
        clean_lines = [
            (
                (line[:_SEGID_START] + "    " + line[_SEGID_END:])
                if (line.startswith(("ATOM", "HETATM")) and len(line) >= _SEGID_END)
                else line
            )
            for line in raw_lines
        ]
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".pdb",
            dir=str(resolve_node_scratch_dir()),
            encoding="utf-8",
            delete=False,
        ) as tmp_f:
            tmp_f.write("".join(clean_lines))
            temp_pdb = Path(tmp_f.name)
        try:
            return pmd_mod.load_file(str(temp_pdb))
        finally:
            temp_pdb.unlink(missing_ok=True)
    return pmd_mod.load_file(str(input_path))


def _detect_disulfide_bonds(
    struct: "pmd.Structure",
    ss_cutoff: float,
) -> tuple[set["pmd.Residue"], list[str]]:
    cys_residues = [r for r in struct.residues if r.name in ("CYS", "CYX")]
    bonds: list[str] = []
    cyx_residues: set[pmd.Residue] = set()
    for i, r1 in enumerate(cys_residues):
        sg1 = next((a for a in r1.atoms if a.name == "SG"), None)
        if not sg1:
            continue
        for r2 in cys_residues[i + 1 :]:
            sg2 = next((a for a in r2.atoms if a.name == "SG"), None)
            if not sg2:
                continue
            dist = math.sqrt(
                (sg1.xx - sg2.xx) ** 2 + (sg1.xy - sg2.xy) ** 2 + (sg1.xz - sg2.xz) ** 2
            )
            if dist < ss_cutoff:
                cyx_residues.add(r1)
                cyx_residues.add(r2)
                bonds.append(f"bond complex.{r1.number}.SG complex.{r2.number}.SG")
    return cyx_residues, bonds


def standardize_pdb_for_amber(
    input_pdb: Path,
    output_pdb: Path,
    bonds_out: Path | None,
    ss_cutoff: float,
    strip_water: bool,
) -> None:
    """
    Standardizes a PDB structure for AMBER/tLEaP in-memory via ParmEd:
    topologically strips crystallographic water (when strip_water=True), assigns
    monotonic 1..N residue numbering, detects disulfide bridges, translates
    protonation states and terminal caps, and saves a clean PDB.
    """
    struct = _load_clean_pdb(input_pdb.resolve())

    if strip_water:
        water_atom_indices = [
            str(a.idx + 1)
            for r in struct.residues
            if is_water_residue(r)
            for a in r.atoms
        ]
        if water_atom_indices:
            struct.strip("@" + ",".join(water_atom_indices))

    for idx, res in enumerate(struct.residues, start=1):
        res.number = idx
        res.insertion_code = ""

    cyx_residues, bonds = _detect_disulfide_bonds(struct, ss_cutoff)

    if bonds_out is not None:
        with open(bonds_out, "w", encoding="utf-8") as fb:
            for b in bonds:
                fb.write(f"{b}\n")

    atoms_to_remove: list[pmd.Atom] = []

    for idx, res in enumerate(struct.residues):
        if res.name not in STANDARD_PROTEIN_RESIDUES and res not in cyx_residues:
            continue

        for a in res.atoms:
            a.hetatm = False

        _wire_caps(struct, idx, res, atoms_to_remove)
        _standardize_protonation(res, cyx_residues, atoms_to_remove)

    if atoms_to_remove:
        strip_indices = [str(a.idx + 1) for a in atoms_to_remove]
        struct.strip("@" + ",".join(strip_indices))

    struct.save(str(output_pdb), overwrite=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standardize PDB for AMBER without chain fragmentation"
    )
    parser.add_argument("input_pdb", help="Input PDB file")
    parser.add_argument("output_pdb", help="Output clean PDB file")
    parser.add_argument(
        "--bonds_out", default=None, help="Output tLEaP bond commands file"
    )
    parser.add_argument(
        "--ss_cutoff", type=float, required=True, help="Distance cutoff for SS bonds"
    )
    parser.add_argument(
        "--keep_water",
        action="store_true",
        help="Retain water molecules instead of stripping them",
    )
    args = parser.parse_args()

    bonds_path = Path(args.bonds_out) if args.bonds_out else None
    standardize_pdb_for_amber(
        input_pdb=Path(args.input_pdb),
        output_pdb=Path(args.output_pdb),
        bonds_out=bonds_path,
        ss_cutoff=float(args.ss_cutoff),
        strip_water=(not bool(args.keep_water)),
    )


if __name__ == "__main__":
    main()
