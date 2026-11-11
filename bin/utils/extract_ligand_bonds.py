#!/usr/bin/env python3
"""
=========================================================================================
ARCHITECTURAL BOUNDARY: CROSS-RUNTIME ISOLATION CONTRACT
=========================================================================================
WHY THIS SCRIPT EXISTS AS AN ATOMIC STANDALONE WORKER:
  The SBDD platform strictly separates the system Conda orchestration environment
  (/opt/miniforge3/envs/sbdd_cluster_env) from the proprietary Schrodinger Apptainer
  container (/opt/containers/bin/schrodinger). Importing proprietary `schrodinger.*`
  modules inside system Conda Python is physically impossible and strictly prohibited.

HOW IT WORKS:
  When `sbdd add structure` imports a raw experimental PDB/mmCIF structure that lacks
  explicit bond order records for bound heterogens, `cli/commands/add.py` invokes this
  single-action worker via `/opt/containers/bin/schrodinger run python3`. This worker
  performs exactly one atomic task: it extracts the requested residue atoms, perceives
  chemical bond orders and formal charges via `assignbondorders.assign_st(use_ccd=True)`,
  writes the resulting SDF to disk, and exits immediately.

STRICT FAIL-FAST CONTRACT:
  Any failure in residue lookup, connectivity, or CCD bond order perception immediately
  terminates execution with a non-zero exit code. Silent fallbacks are forbidden.
=========================================================================================
"""

import sys
from schrodinger import structure
from schrodinger.structutils import assignbondorders


def main() -> None:
    if len(sys.argv) < 4:
        sys.exit(1)

    rec_file = sys.argv[1]
    lig_spec = sys.argv[2].strip()
    out_file = sys.argv[3]

    # Support both plain resname ("TGI") and exact chain:resnum:resname ("A:601:NA")
    if ":" in lig_spec:
        parts = lig_spec.split(":")
        req_chain = parts[0].strip()
        req_resnum = int(parts[1].strip())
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
        sys.exit(2)

    lig_st = st.extract(lig_atoms)

    # Strict Fail-Fast: Any extracted pose entity must be a single connected molecular graph
    if len(lig_st.molecule) > 1:
        print(
            f"FATAL: Specification '{lig_spec}' resolves to {len(lig_st.molecule)} disconnected molecules! "
            f"Each cofactor or ion instance must be extracted by its unique residue identifier.",
            file=sys.stderr,
        )
        sys.exit(1)

    lig_st.title = lig_name

    # Perceive chemical bond orders and formal charges using CCD template (strict Fail-Fast)
    assignbondorders.assign_st(lig_st, use_ccd=True)

    lig_st.write(out_file)


if __name__ == "__main__":
    main()
