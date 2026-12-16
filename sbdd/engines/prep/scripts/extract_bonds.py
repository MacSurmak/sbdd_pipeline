#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.schrodinger.extract_bonds
=========================================================================================
ARCHITECTURAL BOUNDARY: CROSS-RUNTIME ISOLATION CONTRACT
  Atomic single-action worker invoked by `cli/commands/add.py` via
  `/opt/containers/bin/schrodinger run python3` to extract a heterogen residue from a raw
  PDB/mmCIF structure and perceive its chemical bond orders and formal charges using
  the Chemical Component Dictionary (`assignbondorders.assign_st(use_ccd=True)`).
=========================================================================================
"""

import sys
from typing import Final

_MIN_ARGV_LEN: Final[int] = 4
_MISSING_RESIDUE_RC: Final[int] = 42
from schrodinger import structure
from schrodinger.structutils import assignbondorders


def main() -> None:
    if len(sys.argv) < _MIN_ARGV_LEN:
        sys.exit(1)

    rec_file = sys.argv[1]
    lig_spec = sys.argv[2].strip()
    out_file = sys.argv[3]

    if ":" in lig_spec:
        parts = lig_spec.split(":")
        req_chain: str | None = parts[0].strip()
        req_resnum: int | None = int(parts[1].strip())
        lig_name = parts[2].strip().upper()
    else:
        req_chain = None
        req_resnum = None
        lig_name = lig_spec.upper()

    st = structure.StructureReader.read(rec_file)
    lig_atoms = [
        a.index
        for a in st.atom
        if a.pdbres.strip().upper() == lig_name
        and (req_chain is None or a.chain.strip() == req_chain)
        and (req_resnum is None or a.resnum == req_resnum)
    ]

    if not lig_atoms:
        avail = sorted(
            list(
                set(
                    f"{a.chain.strip()}:{a.resnum}:{a.pdbres.strip().upper()}"
                    for a in st.atom
                )
            )
        )
        print(f"RESIDUE_NOT_FOUND: {avail}", file=sys.stderr)
        sys.exit(_MISSING_RESIDUE_RC)

    lig_st = st.extract(lig_atoms)

    if len(lig_st.molecule) > 1:
        print(
            f"FATAL: Specification '{lig_spec}' resolves to {len(lig_st.molecule)} disconnected molecules! "
            f"Each cofactor or ion instance must be extracted by its unique residue identifier.",
            file=sys.stderr,
        )
        sys.exit(1)

    lig_st.title = lig_name
    assignbondorders.assign_st(lig_st, use_ccd=True)
    lig_st.write(out_file)


if __name__ == "__main__":
    main()
