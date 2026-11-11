#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
from colabfold.batch import convert_pdb_to_mmcif
from Bio.PDB import PDBParser, PDBIO


def prep_colabfold_template(protein_pdb: Path, fasta_path: Path) -> None:
    os.makedirs("custom_templates", exist_ok=True)

    with open(fasta_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if not line.startswith(">")]

    with open("query.fasta", "w", encoding="utf-8") as f:
        f.write(">tmpl\n")
        f.write("".join(lines) + "\n")

    p = PDBParser(QUIET=True)
    st = p.get_structure("tmpl", str(protein_pdb))

    for model in st:
        for chain in model:
            chain.id = "A"
            break
        break

    tmpl_pdb = Path("custom_templates/tmpl.pdb")
    io = PDBIO()
    io.set_structure(st)
    io.save(str(tmpl_pdb))

    convert_pdb_to_mmcif(tmpl_pdb)
    tmpl_pdb.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protein", required=True)
    parser.add_argument("--fasta", required=True)
    args = parser.parse_args()

    prep_colabfold_template(
        protein_pdb=Path(args.protein),
        fasta_path=Path(args.fasta),
    )


if __name__ == "__main__":
    main()
