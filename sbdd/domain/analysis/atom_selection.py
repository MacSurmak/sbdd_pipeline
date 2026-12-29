"""
=========================================================================================
MODULE: sbdd.domain.analysis.atom_selection
=========================================================================================
ARCHITECTURAL ROLE:
  Deterministic Atom Selection Parser for MDAnalysis trajectories.
  Enforces the strict physical definition of `Pocket` (heavy sidechain atoms within
  `pocket_radius` of the reference ligand), standard biophysical macros (`Backbone`,
  `C-alpha`, `Sidechains`, `Ligand`, `Pocket_All`), GROMACS `index.ndx` group lookups,
  and combinatorial set algebra (`+` union, `-` difference, `&` intersection).
=========================================================================================
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping, Sequence
import re
from typing import Final, Protocol, Self

from sbdd.domain.chem.constants import STANDARD_BACKBONE_NAMES


class AtomGroupLike(Protocol):
    """Minimal structural protocol satisfied by `MDAnalysis.AtomGroup`."""

    @abstractmethod
    def __len__(self) -> int:
        """Returns number of selected atoms."""

    @abstractmethod
    def __or__(self, other: Self) -> Self:
        """Set union of two atom groups."""

    @abstractmethod
    def __sub__(self, other: Self) -> Self:
        """Set difference of two atom groups."""

    @abstractmethod
    def __and__(self, other: Self) -> Self:
        """Set intersection of two atom groups."""


class AtomCollectionLike(Protocol):
    """Minimal indexable atom collection protocol satisfied by `Universe.atoms`."""

    @abstractmethod
    def __getitem__(self, indices: Sequence[int]) -> AtomGroupLike:
        """Indexes atoms by 0-based integer indices."""


class UniverseLike(Protocol):
    """Minimal structural protocol satisfied by `MDAnalysis.Universe`."""

    @property
    @abstractmethod
    def atoms(self) -> AtomCollectionLike:
        """Returns indexable universe atom collection."""

    @abstractmethod
    def select_atoms(self, sel: str) -> AtomGroupLike:
        """Evaluates an MDAnalysis selection expression."""


_OP_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"\s+(\-)\s+|\s*(\+|\&)\s*")


class AtomSelectionParser:
    """
    Evaluates hierarchical atom selections with strict Fail-Fast enforcement on empty
    resolutions or invalid syntax.
    """

    def __init__(
        self,
        universe: UniverseLike,
        ligand_resname: str,
        pocket_radius: float,
        ndx_groups: Mapping[str, Sequence[int]] | None,
    ) -> None:
        self.u = universe
        self.ligand_resname = ligand_resname.strip().upper() if ligand_resname else ""
        self.pocket_radius = float(pocket_radius)
        if ndx_groups is not None:
            self.ndx_groups: dict[str, list[int]] = {
                k.strip().lower(): list(v) for k, v in ndx_groups.items()
            }
        else:
            self.ndx_groups = {}

    def _require_ligand(self, macro: str, desc: str) -> str:
        if not self.ligand_resname:
            raise ValueError(
                f"FATAL: Macro '{macro}' requires --ligand_resname for {desc}, "
                "but none was provided!"
            )
        return self.ligand_resname

    def _select_nonempty(self, expr: str, label: str, desc: str) -> AtomGroupLike:
        ag = self.u.select_atoms(expr)
        if len(ag) == 0:
            raise ValueError(
                f"FATAL: Macro '{label}' resolved to 0 atoms for {desc}!"
            )
        return ag

    def _resolve_macro(self, t_lower: str, desc: str) -> AtomGroupLike | None:
        bb_expr = " or ".join(f"name {n}" for n in sorted(STANDARD_BACKBONE_NAMES))
        if t_lower in ("backbone", "bb"):
            return self._select_nonempty(f"protein and ({bb_expr})", "Backbone", desc)
        if t_lower in ("c-alpha", "ca"):
            return self._select_nonempty("protein and name CA", "C-alpha", desc)
        if t_lower in ("sidechains", "sc"):
            return self._select_nonempty(
                f"protein and not ({bb_expr}) and not name H* and not type H",
                "Sidechains",
                desc,
            )
        if t_lower in ("ligand", "lig"):
            lig = self._require_ligand("Ligand", desc)
            return self._select_nonempty(
                f"resname {lig} and not name H* and not type H",
                f"Ligand (resname {lig})",
                desc,
            )
        if t_lower == "pocket":
            lig = self._require_ligand("Pocket", desc)
            self._select_nonempty(
                f"resname {lig} and not name H* and not type H",
                f"Reference ligand '{lig}' for Pocket",
                desc,
            )
            return self._select_nonempty(
                f"(same residue as (protein and around {self.pocket_radius} resname {lig})) "
                f"and not ({bb_expr}) and not name H* and not type H",
                f"Pocket (sidechains around {self.pocket_radius} A of {lig})",
                desc,
            )
        if t_lower in ("pocket_all", "pocket_full"):
            lig = self._require_ligand("Pocket_All", desc)
            return self._select_nonempty(
                f"(same residue as (protein and around {self.pocket_radius} resname {lig})) "
                "and not name H* and not type H",
                "Pocket_All",
                desc,
            )
        return None

    def _resolve_primitive(self, token: str, desc: str) -> AtomGroupLike:
        t_clean = token.strip()
        t_lower = t_clean.lower()

        if t_lower in self.ndx_groups:
            atom_indices = self.ndx_groups[t_lower]
            ag_raw = self.u.atoms[atom_indices]
            if len(ag_raw) == 0:
                raise ValueError(
                    f"FATAL: Group '[ {t_clean} ]' from index.ndx resolved to 0 atoms for {desc}!"
                )
            return ag_raw

        macro_ag = self._resolve_macro(t_lower, desc)
        if macro_ag is not None:
            return macro_ag

        try:
            ag = self.u.select_atoms(t_clean)
        except (ValueError, RuntimeError) as exc:
            raise ValueError(
                f"FATAL: Selection expression '{t_clean}' failed to parse for {desc}: {exc}"
            ) from exc

        if len(ag) > 0:
            return ag

        avail_ndx = list(self.ndx_groups.keys())
        raise ValueError(
            f"FATAL: Selection token '{t_clean}' for {desc} resolved to 0 atoms!\n"
            f"Available NDX groups: {avail_ndx}\n"
            "Recognized macros: Backbone, C-alpha, Sidechains, Ligand, Pocket, Pocket_All"
        )

    def parse(self, query: str, desc: str) -> AtomGroupLike:
        """Parses composite query with set algebra (`+` union, `-` difference, `&` intersection)."""
        if not query or not query.strip():
            raise ValueError(f"FATAL: Empty atom selection query provided for {desc}!")

        raw_query = query.strip()
        raw_tokens = _OP_SPLIT_RE.split(raw_query)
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
