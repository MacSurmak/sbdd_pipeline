"""Pure domain post-MD trajectory analysis primitives (zero DB/CLI/engine dependencies)."""

from sbdd.domain.analysis.atom_selection import (
    AtomGroupLike,
    AtomSelectionParser,
    UniverseLike,
)

__all__ = [
    "AtomGroupLike",
    "AtomSelectionParser",
    "UniverseLike",
]
