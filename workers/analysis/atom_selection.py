"""
=========================================================================================
MODULE: workers.analysis.atom_selection
=========================================================================================
ARCHITECTURAL ROLE:
  Deterministic Atom Selection Parser for MDAnalysis trajectories.
  Enforces the strict physical definition of `Pocket` (heavy sidechain atoms within
  `pocket_radius` of the reference ligand), standard biophysical macros (`Backbone`,
  `C-alpha`, `Sidechains`, `Ligand`, `Pocket_All`), GROMACS `index.ndx` group lookups,
  and combinatorial set algebra (`+` union, `-` difference, `&` intersection).
=========================================================================================
"""

import re
from typing import Dict, List, Optional
import MDAnalysis as mda
from core.chem.constants import STANDARD_BACKBONE_NAMES


class AtomSelectionParser:
    """
    Evaluates hierarchical atom selections with strict Fail-Fast enforcement on empty
    resolutions or invalid syntax.
    """

    def __init__(
        self,
        universe: mda.Universe,
        ligand_resname: str,
        pocket_radius: float,
        ndx_groups: Optional[Dict[str, List[int]]],
    ) -> None:
        self.u = universe
        self.ligand_resname = ligand_resname.strip().upper() if ligand_resname else ""
        self.pocket_radius = float(pocket_radius)
        if ndx_groups is not None:
            self.ndx_groups: dict[str, list[int]] = {
                k.strip().lower(): v for k, v in ndx_groups.items()
            }
        else:
            self.ndx_groups = {}

    def _resolve_primitive(self, token: str, desc: str) -> mda.AtomGroup:
        t_clean = token.strip()
        t_lower = t_clean.lower()

        if t_lower in self.ndx_groups:
            atom_indices = self.ndx_groups[t_lower]
            ag = self.u.atoms[atom_indices]
            if len(ag) == 0:
                raise ValueError(
                    f"FATAL: Group '[ {t_clean} ]' from index.ndx resolved to 0 atoms for {desc}!"
                )
            return ag

        bb_expr = " or ".join(f"name {n}" for n in sorted(STANDARD_BACKBONE_NAMES))

        if t_lower in ("backbone", "bb"):
            ag = self.u.select_atoms(f"protein and ({bb_expr})")
            if len(ag) == 0:
                raise ValueError(
                    f"FATAL: Macro 'Backbone' resolved to 0 atoms for {desc}!"
                )
            return ag

        if t_lower in ("c-alpha", "ca"):
            ag = self.u.select_atoms("protein and name CA")
            if len(ag) == 0:
                raise ValueError(
                    f"FATAL: Macro 'C-alpha' resolved to 0 atoms for {desc}!"
                )
            return ag

        if t_lower in ("sidechains", "sc"):
            ag = self.u.select_atoms(
                f"protein and not ({bb_expr}) and not name H* and not type H"
            )
            if len(ag) == 0:
                raise ValueError(
                    f"FATAL: Macro 'Sidechains' resolved to 0 atoms for {desc}!"
                )
            return ag

        if t_lower in ("ligand", "lig"):
            if not self.ligand_resname:
                raise ValueError(
                    f"FATAL: Macro 'Ligand' requires --ligand_resname for {desc}, but none was provided!"
                )
            ag = self.u.select_atoms(
                f"resname {self.ligand_resname} and not name H* and not type H"
            )
            if len(ag) == 0:
                raise ValueError(
                    f"FATAL: Macro 'Ligand' (resname {self.ligand_resname}) resolved to 0 atoms in {desc}!"
                )
            return ag

        if t_lower == "pocket":
            if not self.ligand_resname:
                raise ValueError(
                    f"FATAL: Macro 'Pocket' requires --ligand_resname for {desc}, but none was provided!"
                )
            lig_atoms = self.u.select_atoms(
                f"resname {self.ligand_resname} and not name H* and not type H"
            )
            if len(lig_atoms) == 0:
                raise ValueError(
                    f"FATAL: Reference ligand '{self.ligand_resname}' not found for Pocket selection in {desc}!"
                )
            ag = self.u.select_atoms(
                f"(same residue as (protein and around {self.pocket_radius} resname {self.ligand_resname})) "
                f"and not ({bb_expr}) and not name H* and not type H"
            )
            if len(ag) == 0:
                raise ValueError(
                    f"FATAL: Macro 'Pocket' (sidechains around {self.pocket_radius} A of {self.ligand_resname}) "
                    f"resolved to 0 atoms in {desc}!"
                )
            return ag

        if t_lower in ("pocket_all", "pocket_full"):
            if not self.ligand_resname:
                raise ValueError(
                    f"FATAL: Macro 'Pocket_All' requires --ligand_resname for {desc}!"
                )
            ag = self.u.select_atoms(
                f"(same residue as (protein and around {self.pocket_radius} resname {self.ligand_resname})) "
                f"and not name H* and not type H"
            )
            if len(ag) == 0:
                raise ValueError(
                    f"FATAL: Macro 'Pocket_All' resolved to 0 atoms in {desc}!"
                )
            return ag

        try:
            ag = self.u.select_atoms(t_clean)
            if len(ag) > 0:
                return ag
        except (mda.SelectionError, ValueError, KeyError, RuntimeError) as e:
            raise ValueError(
                f"FATAL: Selection expression '{t_clean}' failed to parse for {desc}: {e}"
            ) from e

        avail_ndx = list(self.ndx_groups.keys())
        raise ValueError(
            f"FATAL: Selection token '{t_clean}' for {desc} resolved to 0 atoms!\n"
            f"Available NDX groups: {avail_ndx}\n"
            f"Recognized macros: Backbone, C-alpha, Sidechains, Ligand, Pocket, Pocket_All"
        )

    def parse(self, query: str, desc: str) -> mda.AtomGroup:
        """Parses composite query with set algebra (`+` union, `-` difference, `&` intersection)."""
        if not query or not query.strip():
            raise ValueError(f"FATAL: Empty atom selection query provided for {desc}!")

        raw_query = query.strip()
        raw_tokens = re.split(r"\s+(\-)\s+|\s*(\+|\&)\s*", raw_query)
        tokens = [t for t in raw_tokens if t is not None]

        ag = self._resolve_primitive(tokens[0], desc)
        i = 1
        while i < len(tokens):
            op = tokens[i].strip()
            rhs_token = tokens[i + 1].strip()
            rhs_ag = self._resolve_primitive(rhs_token, desc)

            if op == "+":
                ag = ag | rhs_ag
            elif op == "-":
                ag = ag - rhs_ag
            elif op == "&":
                ag = ag & rhs_ag
            else:
                raise ValueError(
                    f"FATAL: Unknown set operator '{op}' in query '{raw_query}'!"
                )
            i += 2

        if len(ag) == 0:
            raise ValueError(
                f"FATAL: Evaluated selection query '{raw_query}' for {desc} resulted in 0 atoms!"
            )

        return ag
