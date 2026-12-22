#!/usr/bin/env python3
"""
=========================================================================================
MODULE: sbdd.engines.amber.complex_assembler
=========================================================================================
ARCHITECTURAL ROLE:
  Assembles an apo receptor PDB with bound organic ligands, cofactors, and structural
  metal ions, assigning unique chain IDs, monotonic residue sequence numbers, and proper
  `TER` cards for AMBER tLEaP and Uni-Dock receptor PDBQT generation.
=========================================================================================
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
import tempfile
from typing import Final
from rdkit import Chem

from sbdd.domain.chem.constants import format_pdb_resname
from sbdd.domain.chem.isomorphism import transfer_coordinates_to_template
from sbdd.domain.chem.pdbqt import convert_receptor_pdb_to_pdbqt
from sbdd.domain.chem.sdf import read_first_sdf_mol
from sbdd.engines.amber.pdb_standardizer import standardize_pdb_for_amber
from sbdd.orchestration.runner import resolve_node_scratch_dir

_MAX_PDB_SERIAL_MOD: Final[int] = 100000
_PDB_ATOM_NAME_MAX_PADDED_LEN: Final[int] = 4
_PDB_COORDS_START_COL: Final[int] = 26
_CHAIN_POOL: Final[str] = "ZYXWVUTSRQPONMLKJIHGFEDCB"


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
            f" {clean_atom:<3s}"
            if len(clean_atom) < _PDB_ATOM_NAME_MAX_PADDED_LEN
            else f"{clean_atom:<4s}"
        )
        serial = (len(out_lines) + 1) % _MAX_PDB_SERIAL_MOD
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
                coords_and_rest = (
                    line[_PDB_COORDS_START_COL:]
                    if len(line) >= _PDB_COORDS_START_COL
                    else ""
                )
                serial = (len(out_lines) + 1) % _MAX_PDB_SERIAL_MOD
                new_line = f"HETATM{serial:5d} {atom_name:<4s} {res_code:>3s} {chain_id}{next_res_seq:4d}{coords_and_rest}"
                out_lines.append(new_line)

    out_lines.append("TER")
    return next_res_seq


def _validate_assembly_inputs(
    *,
    lig_sdf: str | None,
    lig_resname: str | None,
    ion_sdfs: Sequence[str],
    ion_resnames: Sequence[str],
    cofactor_sdfs: Sequence[str],
    cofactor_resnames: Sequence[str],
    cofactor_template_sdfs: Sequence[str],
) -> None:
    """Validates argument pairing and cardinality before complex assembly."""
    if (lig_sdf and not lig_resname) or (not lig_sdf and lig_resname):
        raise ValueError(
            "FATAL: --lig_sdf and --lig_resname must be provided together for holo systems!"
        )

    if len(ion_sdfs) != len(ion_resnames) or len(cofactor_sdfs) != len(
        cofactor_resnames
    ):
        raise ValueError(
            "FATAL: Mismatch between SDF paths and residue names for ions or cofactors!"
        )

    if cofactor_template_sdfs and len(cofactor_template_sdfs) != len(cofactor_sdfs):
        raise ValueError(
            "FATAL: Mismatch between --cofactor_template_sdfs and --cofactor_sdfs counts!"
        )


def _extract_receptor_records(
    rec_lines: Sequence[str],
    skip_resnames: set[str],
) -> tuple[list[str], list[str], set[str], int]:
    """Filters standardized receptor PDB records, collecting used chains, max resseq, and topology."""
    max_res_seq = 0
    used_chains: set[str] = set()
    out_lines: list[str] = []
    topology_lines: list[str] = []

    for line in rec_lines:
        if line.startswith(("ATOM", "HETATM")):
            r_name = line[17:20].strip().upper()
            if r_name in skip_resnames:
                continue
            res_seq = int(line[22:26].strip())
            max_res_seq = max(max_res_seq, res_seq)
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
    return out_lines, topology_lines, used_chains, max_res_seq


def assemble_complex(
    *,
    rec_pdb: Path,
    out_pdb: Path,
    ss_cutoff: float,
    lig_sdf: str | None = None,
    lig_template_sdf: str | None = None,
    lig_resname: str | None = None,
    ion_sdfs: Sequence[str] = (),
    ion_resnames: Sequence[str] = (),
    cofactor_sdfs: Sequence[str] = (),
    cofactor_template_sdfs: Sequence[str] = (),
    cofactor_resnames: Sequence[str] = (),
    out_pdbqt: Path | None = None,
) -> None:
    """Assembles standardized receptor with ligand, structural ions, and cofactors."""
    _validate_assembly_inputs(
        lig_sdf=lig_sdf,
        lig_resname=lig_resname,
        ion_sdfs=ion_sdfs,
        ion_resnames=ion_resnames,
        cofactor_sdfs=cofactor_sdfs,
        cofactor_resnames=cofactor_resnames,
        cofactor_template_sdfs=cofactor_template_sdfs,
    )

    rec_path = rec_pdb.resolve()
    if not rec_path.exists():
        raise FileNotFoundError(f"FATAL: Receptor PDB not found: {rec_path}")

    with tempfile.NamedTemporaryFile(
        suffix=".pdb",
        dir=str(resolve_node_scratch_dir()),
        delete=False,
    ) as tmp_rec:
        clean_rec_path = Path(tmp_rec.name)

    try:
        standardize_pdb_for_amber(
            input_pdb=rec_path,
            output_pdb=clean_rec_path,
            bonds_out=None,
            ss_cutoff=float(ss_cutoff),
            strip_water=True,
        )
        rec_lines = clean_rec_path.read_text(
            encoding="utf-8", errors="ignore"
        ).splitlines()
    finally:
        clean_rec_path.unlink(missing_ok=True)

    skip_resnames: set[str] = {
        format_pdb_resname(r) for r in (*ion_resnames, *cofactor_resnames)
    }
    if lig_resname:
        skip_resnames.add(format_pdb_resname(lig_resname))

    out_lines, topology_lines, used_chains, max_res_seq = _extract_receptor_records(
        rec_lines, skip_resnames
    )
    available_chains = [c for c in _CHAIN_POOL if c not in used_chains]

    if lig_sdf is not None and lig_resname is not None:
        max_res_seq = _append_small_molecule(
            sdf_path_str=str(lig_sdf),
            resname=str(lig_resname),
            is_ion=False,
            template_sdf_str=lig_template_sdf,
            available_chains=available_chains,
            out_lines=out_lines,
            max_res_seq=max_res_seq,
        )

    for i_sdf, i_res in zip(ion_sdfs, ion_resnames, strict=True):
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
        [str(t) for t in cofactor_template_sdfs]
        if cofactor_template_sdfs
        else [None] * len(cofactor_sdfs)
    )
    for c_sdf, c_res, c_tmpl in zip(
        cofactor_sdfs, cofactor_resnames, cof_tmpls, strict=True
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
    out_pdb.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    if out_pdbqt is not None:
        convert_receptor_pdb_to_pdbqt(out_pdb, out_pdbqt)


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

    assemble_complex(
        rec_pdb=Path(args.rec_pdb),
        out_pdb=Path(args.out_pdb),
        ss_cutoff=float(args.ss_cutoff),
        lig_sdf=args.lig_sdf,
        lig_template_sdf=args.lig_template_sdf,
        lig_resname=args.lig_resname,
        ion_sdfs=args.ion_sdfs,
        ion_resnames=args.ion_resnames,
        cofactor_sdfs=args.cofactor_sdfs,
        cofactor_template_sdfs=args.cofactor_template_sdfs,
        cofactor_resnames=args.cofactor_resnames,
        out_pdbqt=Path(args.out_pdbqt) if args.out_pdbqt else None,
    )


if __name__ == "__main__":
    main()
