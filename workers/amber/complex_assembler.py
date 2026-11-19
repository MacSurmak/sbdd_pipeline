#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.amber.complex_assembler
=========================================================================================
ARCHITECTURAL ROLE:
  Assembles an apo receptor PDB with bound organic ligands, cofactors, and structural
  metal ions, assigning unique chain IDs, monotonic residue sequence numbers, and proper
  `TER` cards for AMBER tLEaP and Uni-Dock receptor PDBQT generation.
=========================================================================================
"""

import argparse
from pathlib import Path
import sys
import tempfile
from rdkit import Chem
from core.chem.constants import format_pdb_resname
from core.chem.formats.pdbqt import convert_receptor_pdb_to_pdbqt
from core.chem.formats.sdf import read_first_sdf_mol
from core.chem.isomorphism import transfer_coordinates_to_template
from workers.amber.pdb_standardizer import standardize_pdb_for_amber


def _append_small_molecule(
    sdf_path_str: str,
    resname: str,
    is_ion: bool,
    template_sdf_str: str | None,
    available_chains: list[str],
    out_lines: list[str],
    max_res_seq: int,
) -> int:
    mol = read_first_sdf_mol(Path(sdf_path_str), sanitize=False)
    if not available_chains:
        raise ValueError(
            "FATAL: Exhausted all available chain IDs for small molecules!"
        )

    chain_id = available_chains.pop(0)
    next_res_seq = max_res_seq + 1
    res_code = format_pdb_resname(resname)

    if is_ion:
        if mol.GetNumAtoms() != 1:
            raise ValueError(
                f"FATAL: Ion entity '{resname}' in {sdf_path_str} contains {mol.GetNumAtoms()} atoms! "
                "Monoatomic ions in AMBER must contain strictly 1 atom."
            )
        conf = mol.GetConformer()
        pos = conf.GetAtomPosition(0)
        elem = mol.GetAtomWithIdx(0).GetSymbol().upper()
        clean_atom = res_code.strip()
        formatted_atom = (
            f" {clean_atom:<3s}" if len(clean_atom) < 4 else f"{clean_atom:<4s}"
        )
        serial = (len(out_lines) + 1) % 100000
        new_line = (
            f"HETATM{serial:5d} {formatted_atom:4s} {res_code:>3s} "
            f"{chain_id}{next_res_seq:4d}    {pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00          {elem:>2s}"
        )
        out_lines.append(new_line)
    else:
        if template_sdf_str is not None:
            tmpl_path = Path(template_sdf_str).resolve()
            if not tmpl_path.exists() or tmpl_path.stat().st_size == 0:
                raise FileNotFoundError(
                    f"FATAL: Template SDF for '{resname}' missing or empty: {tmpl_path}"
                )
            tmpl_mol = read_first_sdf_mol(tmpl_path, sanitize=False)
            mol = transfer_coordinates_to_template(
                template_mol=tmpl_mol,
                source_mol=mol,
                relax_missing_hydrogens=False,
            )

        pdb_block = Chem.MolToPDBBlock(mol)
        for line in pdb_block.splitlines():
            if line.startswith(("ATOM", "HETATM")):
                atom_name = line[12:16]
                coords_and_rest = line[26:] if len(line) >= 26 else ""
                serial = (len(out_lines) + 1) % 100000
                new_line = f"HETATM{serial:5d} {atom_name:<4s} {res_code:>3s} {chain_id}{next_res_seq:4d}{coords_and_rest}"
                out_lines.append(new_line)

    out_lines.append("TER")
    return next_res_seq


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge receptor with organics and ions for AMBER and Uni-Dock"
    )
    parser.add_argument("--rec_pdb", required=True, help="Input receptor PDB")
    parser.add_argument("--lig_sdf", default=None, help="Active ligand SDF file")
    parser.add_argument(
        "--lig_template_sdf",
        default=None,
        help="Optional canonical SubstanceState template SDF for ligand atom ordering",
    )
    parser.add_argument("--lig_resname", default=None, help="Active ligand residue name")
    parser.add_argument("--ion_sdfs", nargs="*", default=[])
    parser.add_argument("--ion_resnames", nargs="*", default=[])
    parser.add_argument("--cofactor_sdfs", nargs="*", default=[])
    parser.add_argument(
        "--cofactor_template_sdfs",
        nargs="*",
        default=[],
        help="Optional canonical SubstanceState template SDFs for cofactor atom ordering",
    )
    parser.add_argument("--cofactor_resnames", nargs="*", default=[])
    parser.add_argument("--ss_cutoff", type=float, required=True)
    parser.add_argument("--out_pdb", required=True, help="Output complex PDB")
    parser.add_argument("--out_pdbqt", default=None, help="Optional receptor PDBQT")
    args = parser.parse_args()

    if (args.lig_sdf and not args.lig_resname) or (
        not args.lig_sdf and args.lig_resname
    ):
        print(
            "FATAL: --lig_sdf and --lig_resname must be provided together for holo systems!",
            file=sys.stderr,
        )
        sys.exit(1)

    if len(args.ion_sdfs) != len(args.ion_resnames) or len(
        args.cofactor_sdfs
    ) != len(args.cofactor_resnames):
        print(
            "FATAL: Mismatch between SDF paths and residue names for ions or cofactors!",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.cofactor_template_sdfs and len(args.cofactor_template_sdfs) != len(
        args.cofactor_sdfs
    ):
        print(
            "FATAL: Mismatch between --cofactor_template_sdfs and --cofactor_sdfs counts!",
            file=sys.stderr,
        )
        sys.exit(1)

    rec_path = Path(args.rec_pdb).resolve()
    if not rec_path.exists():
        raise FileNotFoundError(f"FATAL: Receptor PDB not found: {rec_path}")

    with tempfile.NamedTemporaryFile(suffix=".pdb", delete=False) as tmp_rec:
        clean_rec_path = Path(tmp_rec.name)

    try:
        standardize_pdb_for_amber(
            input_pdb=rec_path,
            output_pdb=clean_rec_path,
            bonds_out=None,
            ss_cutoff=float(args.ss_cutoff),
            strip_water=True,
        )
        rec_lines = clean_rec_path.read_text(errors="ignore").splitlines()
    finally:
        clean_rec_path.unlink(missing_ok=True)

    max_res_seq = 0
    used_chains: set[str] = set()
    out_lines: list[str] = []
    topology_lines: list[str] = []

    skip_resnames: set[str] = set()
    if args.lig_resname:
        skip_resnames.add(format_pdb_resname(args.lig_resname))
    for r in args.ion_resnames:
        skip_resnames.add(format_pdb_resname(r))
    for r in args.cofactor_resnames:
        skip_resnames.add(format_pdb_resname(r))

    for line in rec_lines:
        if line.startswith(("ATOM", "HETATM")):
            r_name = line[17:20].strip().upper()
            if r_name in skip_resnames:
                continue
            res_seq = int(line[22:26].strip())
            if res_seq > max_res_seq:
                max_res_seq = res_seq
            chain = line[21]
            if chain.strip():
                used_chains.add(chain)
            out_lines.append(line)
        elif line.startswith("TER"):
            out_lines.append(line)
        elif line.startswith(("CONECT", "LINK", "SSBOND")):
            topology_lines.append(line)

    if out_lines and not out_lines[-1].startswith("TER"):
        out_lines.append("TER")

    available_chains = [c for c in "ZYXWVUTSRQPONMLKJIHGFEDCB" if c not in used_chains]

    if args.lig_sdf:
        max_res_seq = _append_small_molecule(
            sdf_path_str=str(args.lig_sdf),
            resname=str(args.lig_resname),
            is_ion=False,
            template_sdf_str=args.lig_template_sdf,
            available_chains=available_chains,
            out_lines=out_lines,
            max_res_seq=max_res_seq,
        )

    for i_sdf, i_res in zip(args.ion_sdfs, args.ion_resnames):
        max_res_seq = _append_small_molecule(
            sdf_path_str=str(i_sdf),
            resname=str(i_res),
            is_ion=True,
            template_sdf_str=None,
            available_chains=available_chains,
            out_lines=out_lines,
            max_res_seq=max_res_seq,
        )

    cof_tmpls: list[str | None] = (
        [str(t) for t in args.cofactor_template_sdfs]
        if args.cofactor_template_sdfs
        else [None] * len(args.cofactor_sdfs)
    )
    for c_sdf, c_res, c_tmpl in zip(
        args.cofactor_sdfs, args.cofactor_resnames, cof_tmpls
    ):
        max_res_seq = _append_small_molecule(
            sdf_path_str=str(c_sdf),
            resname=str(c_res),
            is_ion=False,
            template_sdf_str=c_tmpl,
            available_chains=available_chains,
            out_lines=out_lines,
            max_res_seq=max_res_seq,
        )

    out_lines.extend(topology_lines)
    out_lines.append("END")
    Path(args.out_pdb).write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    if args.out_pdbqt:
        convert_receptor_pdb_to_pdbqt(args.out_pdb, args.out_pdbqt)


if __name__ == "__main__":
    main()
