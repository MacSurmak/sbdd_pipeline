#!/usr/bin/env python3
"""
=========================================================================================
MODULE: sbdd.engines.amber.tleap
=========================================================================================
ARCHITECTURAL ROLE:
  Executes AMBER `tleap` to compile both:
    1. Dry complex topologies (`tleap_dry`: `complex_dry.prmtop` + `complex_dry.inpcrd`)
       for continuum MM-PBSA free energy evaluation and structural ion count parity.
    2. Solvated / membrane-embedded topologies (`tleap`: `complex.prmtop` + `complex.inpcrd`)
       with physiological K+/Cl- salt neutralization computed from real water counts.
=========================================================================================
"""

import argparse
from collections.abc import Sequence
import importlib
from pathlib import Path
from typing import Final

from sbdd.domain.chem.constants import WATER_MOLARITY, deduce_atom_element
from sbdd.engines.amber.pdb_standardizer import (
    is_water_residue,
    standardize_pdb_for_amber,
)
from sbdd.orchestration.contracts import CommandSpec
from sbdd.orchestration.runner import ProcessRunner

_TLEAP_TIMEOUT_S: Final[int] = 3600
_MIN_SUBSTRUCTURE_FIELDS: Final[int] = 2
_MIN_ATOM_FIELDS: Final[int] = 6
_MIN_BOND_FIELDS: Final[int] = 4
_SP2_BOND_TYPES: Final[frozenset[str]] = frozenset({"2", "3", "ar", "am"})
_ADD_PDB_RES_MAP: Final[str] = (
    'addPdbResMap { {"Zn2+" "ZN"} {"Ca2+" "CA"} {"Mg2+" "MG"} '
    '{"Na+" "NA"} {"K+" "K"} {"Cl-" "CL"} }\n'
)
_ADD_PDB_ATOM_MAP: Final[str] = 'addPdbAtomMap { {"HZ" "HZ3"} }\n'


def parse_mol2_resname(mol2_file: Path) -> str:
    """Extracts strict 3-4 letter residue name from canonical Tripos substructure record."""
    in_sub = False
    for line in mol2_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("@<TRIPOS>SUBSTRUCTURE"):
            in_sub = True
            continue
        if in_sub and line.strip():
            parts = line.split()
            if len(parts) >= _MIN_SUBSTRUCTURE_FIELDS:
                res = parts[1][:4].upper()
                if res:
                    return res
    raise ValueError(
        f"FATAL: Could not parse canonical residue name from @<TRIPOS>SUBSTRUCTURE in {mol2_file}."
    )


def build_tleap_atom_types_block(mol2_files: Sequence[str]) -> str:
    """
    Parses `@<TRIPOS>ATOM` and `@<TRIPOS>BOND` from custom OpenFF/GAFF2 mol2 files and
    constructs an explicit `addAtomTypes` block for tLEaP to prevent Sp0 warnings.
    """
    type_map: dict[str, tuple[str, str]] = {}
    for m_str in mol2_files:
        p = Path(m_str)
        if not p.exists():
            continue
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        section: str | None = None
        atoms_info: dict[int, tuple[str, str]] = {}
        has_multiple_or_ar_bond: set[int] = set()

        for line in lines:
            l_strip = line.strip()
            if l_strip.startswith("@<TRIPOS>"):
                section = l_strip
                continue
            if not l_strip:
                continue
            if section == "@<TRIPOS>ATOM":
                parts = l_strip.split()
                if len(parts) >= _MIN_ATOM_FIELDS and parts[0].isdigit():
                    a_idx = int(parts[0])
                    a_name = parts[1]
                    a_type = parts[5]
                    elem = deduce_atom_element(a_name, "", True)
                    atoms_info[a_idx] = (a_type, elem)
            elif section == "@<TRIPOS>BOND":
                parts = l_strip.split()
                if len(parts) >= _MIN_BOND_FIELDS and parts[0].isdigit():
                    a1, a2, b_type = int(parts[1]), int(parts[2]), parts[3].lower()
                    if b_type in _SP2_BOND_TYPES:
                        has_multiple_or_ar_bond.add(a1)
                        has_multiple_or_ar_bond.add(a2)

        for a_idx, (a_type, elem) in atoms_info.items():
            hyb = "sp2" if a_idx in has_multiple_or_ar_bond else "sp3"
            type_map[a_type] = (elem, hyb)

    if not type_map:
        return ""

    entries = [
        f'  {{ "{atype}" "{elem}" "{hyb}" }}'
        for atype, (elem, hyb) in sorted(type_map.items())
    ]
    return "addAtomTypes {\n" + "\n".join(entries) + "\n}\n"


def _count_water_residues_in_pdb(pdb_path: Path) -> int:
    """Counts water molecules topologically via ParmEd without hardcoded residue name lists."""
    pmd_mod = importlib.import_module("parmed")
    struct = pmd_mod.load_file(str(pdb_path))
    return sum(1 for r in struct.residues if is_water_residue(r))


def _render_tleap_preamble(
    *,
    protein_ff: str,
    gaff_ff: str,
    lipid_ff: str,
    water_leaprc: str,
    atom_types_block: str,
    mol2s: Sequence[str],
    frcmods: Sequence[str],
) -> str:
    """Builds the shared tLEaP preamble for dry, solvation-pass, and production inputs."""
    chunks: list[str] = [
        f"source {protein_ff}\nsource {gaff_ff}\nsource {lipid_ff}\nsource {water_leaprc}\n"
    ]
    if atom_types_block:
        chunks.append(atom_types_block)
    for m in mol2s:
        res_code = parse_mol2_resname(Path(m))
        chunks.append(f"{res_code} = loadmol2 {m}\n")
    for m in frcmods:
        chunks.append(f"loadAmberParams {m}\n")
    chunks.append(_ADD_PDB_RES_MAP)
    chunks.append(_ADD_PDB_ATOM_MAP)
    chunks.append("complex = loadPdb complex_clean.pdb\n")
    chunks.append("set default PBRadii mbondi3\nsource apply_bonds.in\n")
    return "".join(chunks)


def cmd_tleap_dry(args: argparse.Namespace) -> None:
    """Generates pristine, un-solvated AMBER topology of the complex strictly for MM-PBSA."""
    standardize_pdb_for_amber(
        input_pdb=Path(args.complex_pdb).resolve(),
        output_pdb=Path("complex_clean.pdb"),
        bonds_out=Path("apply_bonds.in"),
        ss_cutoff=float(args.ss_cutoff),
        strip_water=True,
    )

    atom_types_block = build_tleap_atom_types_block(args.mol2s)
    preamble = _render_tleap_preamble(
        protein_ff=str(args.protein_ff),
        gaff_ff=str(args.gaff_ff),
        lipid_ff=str(args.lipid_ff),
        water_leaprc=str(args.water_leaprc),
        atom_types_block=atom_types_block,
        mol2s=args.mol2s,
        frcmods=args.frcmods,
    )
    script = (
        preamble
        + "charge complex\n"
        + "saveAmberParm complex complex_dry.prmtop complex_dry.inpcrd\n"
        + "savepdb complex complex_dry_tleap.pdb\nquit\n"
    )
    Path("tleap_dry.in").write_text(script, encoding="utf-8")

    ProcessRunner().run(
        CommandSpec(
            argv=("tleap", "-f", "tleap_dry.in"),
            timeout_seconds=_TLEAP_TIMEOUT_S,
        ),
        cwd=Path.cwd(),
    )


def cmd_tleap(args: argparse.Namespace) -> None:
    standardize_pdb_for_amber(
        input_pdb=Path(args.complex_pdb).resolve(),
        output_pdb=Path("complex_clean.pdb"),
        bonds_out=Path("apply_bonds.in"),
        ss_cutoff=float(args.ss_cutoff),
        strip_water=(not bool(args.membrane)),
    )

    box = str(args.water_box)
    leaprc_water = str(args.water_leaprc)
    box_cmd = (
        f"solvateBox complex {box} {args.box_padding}"
        if args.box_type == "box"
        else f"solvateOct complex {box} {args.box_padding}"
    )

    atom_types_block = build_tleap_atom_types_block(args.mol2s)
    preamble = _render_tleap_preamble(
        protein_ff=str(args.protein_ff),
        gaff_ff=str(args.gaff_ff),
        lipid_ff=str(args.lipid_ff),
        water_leaprc=leaprc_water,
        atom_types_block=atom_types_block,
        mol2s=args.mol2s,
        frcmods=args.frcmods,
    )

    solv_box_line = f"{box_cmd}\n" if not args.membrane else "setBox complex vdw\n"
    Path("tleap_solv.in").write_text(
        preamble + solv_box_line + "savepdb complex complex_solv.pdb\nquit\n",
        encoding="utf-8",
    )

    runner = ProcessRunner()
    runner.run(
        CommandSpec(
            argv=("tleap", "-f", "tleap_solv.in"),
            timeout_seconds=_TLEAP_TIMEOUT_S,
        ),
        cwd=Path.cwd(),
    )

    salt_pairs = 0
    salt_conc = float(args.salt_conc) if args.salt_conc is not None else 0.0
    if not args.membrane and salt_conc > 0.0 and Path("complex_solv.pdb").exists():
        wat_count = _count_water_residues_in_pdb(Path("complex_solv.pdb"))
        if wat_count == 0:
            raise ValueError(
                "FATAL: Solvation failed! Topological water count in complex_solv.pdb is zero."
            )
        salt_pairs = int(round(wat_count * (salt_conc / WATER_MOLARITY)))

    prod_lines = [preamble]
    if not args.membrane:
        prod_lines.append(f"{box_cmd}\n")
        prod_lines.append("addIonsRand complex Cl- 0\naddIonsRand complex K+ 0\n")
        if salt_pairs > 0:
            prod_lines.append(f"addIonsRand complex K+ {salt_pairs} Cl- {salt_pairs}\n")
    else:
        prod_lines.append("setBox complex vdw\n")
        prod_lines.append("addIonsRand complex Cl- 0\naddIonsRand complex K+ 0\n")
    prod_lines.append("charge complex\n")
    prod_lines.append(
        "saveAmberParm complex complex.prmtop complex.inpcrd\nsavepdb complex complex_tleap.pdb\nquit\n"
    )
    Path("tleap.in").write_text("".join(prod_lines), encoding="utf-8")

    runner.run(
        CommandSpec(
            argv=("tleap", "-f", "tleap.in"),
            timeout_seconds=_TLEAP_TIMEOUT_S,
        ),
        cwd=Path.cwd(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AMBER tLEaP System Builder")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    p_tleap = subparsers.add_parser("tleap")
    p_tleap.add_argument("--complex_pdb", required=True)
    p_tleap.add_argument("--water_leaprc", required=True)
    p_tleap.add_argument("--water_box", required=True)
    p_tleap.add_argument("--box_type", required=True)
    p_tleap.add_argument("--box_padding", required=True)
    p_tleap.add_argument("--ss_cutoff", required=True)
    p_tleap.add_argument("--salt_conc", required=True)
    p_tleap.add_argument("--protein_ff", required=True)
    p_tleap.add_argument("--gaff_ff", required=True)
    p_tleap.add_argument("--lipid_ff", required=True)
    p_tleap.add_argument("--mol2s", nargs="*", default=[])
    p_tleap.add_argument("--frcmods", nargs="*", default=[])
    p_tleap.add_argument("--membrane", action="store_true")

    p_dry = subparsers.add_parser("tleap_dry")
    p_dry.add_argument("--complex_pdb", required=True)
    p_dry.add_argument("--water_leaprc", required=True)
    p_dry.add_argument("--ss_cutoff", required=True)
    p_dry.add_argument("--protein_ff", required=True)
    p_dry.add_argument("--gaff_ff", required=True)
    p_dry.add_argument("--lipid_ff", required=True)
    p_dry.add_argument("--mol2s", nargs="*", default=[])
    p_dry.add_argument("--frcmods", nargs="*", default=[])

    args = parser.parse_args()
    if args.subcommand == "tleap":
        cmd_tleap(args)
    elif args.subcommand == "tleap_dry":
        cmd_tleap_dry(args)


if __name__ == "__main__":
    main()
