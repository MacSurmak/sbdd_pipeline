#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.amber.tleap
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
from pathlib import Path
from core.chem.constants import WATER_MOLARITY, deduce_atom_element
from core.runtime.executor import run_isolated_cmd
from workers.amber.pdb_standardizer import standardize_pdb_for_amber


def parse_mol2_resname(mol2_file: Path) -> str:
    """Extracts strict 3-4 letter residue name from canonical Tripos substructure record."""
    in_sub = False
    for line in mol2_file.read_text(errors="ignore").splitlines():
        if line.startswith("@<TRIPOS>SUBSTRUCTURE"):
            in_sub = True
            continue
        if in_sub and line.strip():
            parts = line.split()
            if len(parts) >= 2:
                res = parts[1][:4].upper()
                if res:
                    return res
    raise ValueError(
        f"FATAL: Could not parse canonical residue name from @<TRIPOS>SUBSTRUCTURE in {mol2_file}."
    )


def build_tleap_atom_types_block(mol2_files: list[str]) -> str:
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
        section = None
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
                if len(parts) >= 6 and parts[0].isdigit():
                    a_idx = int(parts[0])
                    a_name = parts[1]
                    a_type = parts[5]
                    elem = deduce_atom_element(a_name, "")
                    atoms_info[a_idx] = (a_type, elem)
            elif section == "@<TRIPOS>BOND":
                parts = l_strip.split()
                if len(parts) >= 4 and parts[0].isdigit():
                    a1, a2, b_type = int(parts[1]), int(parts[2]), parts[3].lower()
                    if b_type in {"2", "3", "ar", "am"}:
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


def cmd_tleap_dry(args: argparse.Namespace) -> None:
    """Generates pristine, un-solvated AMBER topology of the complex strictly for MM-PBSA."""
    standardize_pdb_for_amber(
        input_pdb=Path(args.complex_pdb).resolve(),
        output_pdb=Path("complex_clean.pdb"),
        bonds_out=Path("apply_bonds.in"),
        ss_cutoff=float(args.ss_cutoff),
        water_names=str(args.water_names),
    )

    atom_types_block = build_tleap_atom_types_block(args.mol2s)
    with open("tleap_dry.in", "w", encoding="utf-8") as f:
        f.write(
            f"source {args.protein_ff}\nsource {args.gaff_ff}\nsource {args.lipid_ff}\nsource {args.water_leaprc}\n"
        )
        if atom_types_block:
            f.write(atom_types_block)
        for m in args.mol2s:
            res_code = parse_mol2_resname(Path(m))
            f.write(f"{res_code} = loadmol2 {m}\n")
        for m in args.frcmods:
            f.write(f"loadAmberParams {m}\n")
        f.write(
            'addPdbResMap { {"Zn2+" "ZN"} {"Ca2+" "CA"} {"Mg2+" "MG"} {"Na+" "NA"} {"K+" "K"} {"Cl-" "CL"} }\n'
        )
        f.write('addPdbAtomMap { {"HZ" "HZ3"} }\n')
        f.write("complex = loadPdb complex_clean.pdb\n")
        f.write("set default PBRadii mbondi3\nsource apply_bonds.in\n")
        f.write("charge complex\n")
        f.write(
            "saveAmberParm complex complex_dry.prmtop complex_dry.inpcrd\nsavepdb complex complex_dry_tleap.pdb\nquit\n"
        )

    run_isolated_cmd(
        ["tleap", "-f", "tleap_dry.in"],
        desc="tLEaP Dry Topology Build",
        timeout_s=3600,
        env=None,
        input_text=None,
    )


def cmd_tleap(args: argparse.Namespace) -> None:
    effective_water_strip = "" if args.membrane else str(args.water_names)
    standardize_pdb_for_amber(
        input_pdb=Path(args.complex_pdb).resolve(),
        output_pdb=Path("complex_clean.pdb"),
        bonds_out=Path("apply_bonds.in"),
        ss_cutoff=float(args.ss_cutoff),
        water_names=effective_water_strip,
    )

    box = args.water_box
    leaprc_water = args.water_leaprc
    box_cmd = (
        f"solvateBox complex {box} {args.box_padding}"
        if args.box_type == "box"
        else f"solvateOct complex {box} {args.box_padding}"
    )

    atom_types_block = build_tleap_atom_types_block(args.mol2s)

    with open("tleap_solv.in", "w", encoding="utf-8") as f:
        f.write(
            f"source {args.protein_ff}\nsource {args.gaff_ff}\nsource {args.lipid_ff}\nsource {leaprc_water}\n"
        )
        if atom_types_block:
            f.write(atom_types_block)
        for m in args.mol2s:
            res_code = parse_mol2_resname(Path(m))
            f.write(f"{res_code} = loadmol2 {m}\n")
        for m in args.frcmods:
            f.write(f"loadAmberParams {m}\n")
        f.write(
            'addPdbResMap { {"Zn2+" "ZN"} {"Ca2+" "CA"} {"Mg2+" "MG"} {"Na+" "NA"} {"K+" "K"} {"Cl-" "CL"} }\n'
        )
        f.write('addPdbAtomMap { {"HZ" "HZ3"} }\n')
        f.write("complex = loadPdb complex_clean.pdb\n")
        f.write("set default PBRadii mbondi3\nsource apply_bonds.in\n")
        if not args.membrane:
            f.write(f"{box_cmd}\n")
        else:
            f.write("setBox complex vdw\n")
        f.write("savepdb complex complex_solv.pdb\nquit\n")

    run_isolated_cmd(
        ["tleap", "-f", "tleap_solv.in"],
        desc="tLEaP Solvation Pass",
        timeout_s=3600,
        env=None,
        input_text=None,
    )

    salt_pairs = 0
    salt_conc = float(args.salt_conc) if args.salt_conc is not None else 0.0
    if not args.membrane and salt_conc > 0.0 and Path("complex_solv.pdb").exists():
        water_residues = {
            w.strip().upper() for w in args.water_names.split(",") if w.strip()
        }
        wat_count = 0
        current_res_key = None
        for line in Path("complex_solv.pdb").read_text(errors="ignore").splitlines():
            if line.startswith(("ATOM", "HETATM")):
                r_name = line[17:20].strip().upper()
                r_seq = line[21:26]
                if r_name in water_residues and r_seq != current_res_key:
                    current_res_key = r_seq
                    wat_count += 1
        if wat_count == 0:
            raise ValueError(
                "FATAL: Solvation failed! Real water count in complex_solv.pdb is zero."
            )
        salt_pairs = int(round(wat_count * (salt_conc / WATER_MOLARITY)))

    with open("tleap.in", "w", encoding="utf-8") as f:
        f.write(
            f"source {args.protein_ff}\nsource {args.gaff_ff}\nsource {args.lipid_ff}\nsource {leaprc_water}\n"
        )
        if atom_types_block:
            f.write(atom_types_block)
        for m in args.mol2s:
            res_code = parse_mol2_resname(Path(m))
            f.write(f"{res_code} = loadmol2 {m}\n")
        for m in args.frcmods:
            f.write(f"loadAmberParams {m}\n")
        f.write(
            'addPdbResMap { {"Zn2+" "ZN"} {"Ca2+" "CA"} {"Mg2+" "MG"} {"Na+" "NA"} {"K+" "K"} {"Cl-" "CL"} }\n'
        )
        f.write('addPdbAtomMap { {"HZ" "HZ3"} }\n')
        f.write("complex = loadPdb complex_clean.pdb\n")
        f.write("set default PBRadii mbondi3\nsource apply_bonds.in\n")
        if not args.membrane:
            f.write(f"{box_cmd}\n")
            f.write("addIonsRand complex Cl- 0\naddIonsRand complex K+ 0\n")
            if salt_pairs > 0:
                f.write(f"addIonsRand complex K+ {salt_pairs} Cl- {salt_pairs}\n")
        else:
            f.write("setBox complex vdw\n")
            f.write("addIonsRand complex Cl- 0\naddIonsRand complex K+ 0\n")
        f.write("charge complex\n")
        f.write(
            "saveAmberParm complex complex.prmtop complex.inpcrd\nsavepdb complex complex_tleap.pdb\nquit\n"
        )

    run_isolated_cmd(
        ["tleap", "-f", "tleap.in"],
        desc="tLEaP Production Topology Build",
        timeout_s=3600,
        env=None,
        input_text=None,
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
    p_tleap.add_argument("--water_names", required=True)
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
    p_dry.add_argument("--water_names", required=True)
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
