"""
=========================================================================================
MODULE: sbdd.domain.chem.constants
=========================================================================================
ARCHITECTURAL ROLE & SINGLE SOURCE OF TRUTH (SSOT):
  Centralizes all immutable biopolymer residue sets, backbone atom identifiers, solvent
  names, AMBER reserved atom-type namespaces, physical constants, and deterministic
  PDB/MDAnalysis element-deduction utilities.

WHY THIS MODULE EXISTS:
  In molecular modeling pipelines, subtle discrepancies between residue whitelists or
  two-letter element parsing (e.g. mistaking 'CA' alpha-carbon for Calcium or 'CL'
  Chlorine for Carbon) corrupt topologies and cause catastrophic force-field failures
  in AMBER tLEaP, GROMACS, and MDAnalysis. By freezing these sets as `Final[frozenset[str]]`
  in a single module, every stage of the pipeline—from initial crystal structure import
  to trajectory medoid extraction—shares the exact same chemical definitions.
=========================================================================================
"""

from typing import Final

# Canonical amino acid and terminal cap residue names recognized by AMBER ff19SB.
STANDARD_PROTEIN_RESIDUES: Final[frozenset[str]] = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "CYX",
        "CYM",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "HID",
        "HIE",
        "HIP",
        "ILE",
        "LEU",
        "LYS",
        "LYN",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
        "ASH",
        "GLH",
        "ACE",
        "NME",
        "NMA",
        "MSE",
        "CSE",
    }
)

# Canonical heavy polypeptide backbone atom names for Kabsch alignment and Pocket exclusion.
STANDARD_BACKBONE_NAMES: Final[frozenset[str]] = frozenset(
    {"CA", "C", "N", "O", "OXT"}
)

# Canonical crystallographic and explicit MD water residue names.
WATER_RESIDUES: Final[frozenset[str]] = frozenset(
    {"HOH", "WAT", "SOL", "TIP", "TIP3", "TIP4", "OPC", "OPC3", "TP3", "W"}
)

# Two-letter halogens and metalloids valid in unannotated organic atom names.
TWO_LETTER_ORGANIC_ELEMENTS: Final[frozenset[str]] = frozenset(
    {"Cl", "Br", "Si", "Se"}
)

# Two-letter IUPAC element symbols recognized in PDB element records and ions.
TWO_LETTER_PDB_ELEMENTS: Final[frozenset[str]] = frozenset(
    {
        "Cl",
        "Br",
        "Si",
        "Se",
        "Fe",
        "Mg",
        "Zn",
        "Ca",
        "Na",
        "Mn",
        "Cu",
        "Co",
        "Li",
        "Be",
        "Al",
        "Ni",
        "Cd",
        "Pt",
        "Au",
        "Hg",
        "As",
        "Ti",
        "Cr",
        "Mo",
        "Ru",
        "Rh",
        "Pd",
        "Ag",
        "Sn",
        "Sb",
        "Te",
        "Ba",
        "Cs",
        "Rb",
        "Sr",
        "Ga",
        "Ge",
        "In",
        "Pb",
        "Bi",
    }
)

# Reserved AMBER ff19SB / Lipid21 / ion / water atom types that small-molecule
# OpenFF / GAFF2 topologies must never overwrite in global tLEaP parameter tables.
AMBER_RESERVED_TYPES: Final[frozenset[str]] = frozenset(
    {
        "C",
        "CA",
        "CB",
        "CC",
        "CD",
        "CK",
        "CM",
        "CN",
        "CQ",
        "CR",
        "CT",
        "CV",
        "CW",
        "CX",
        "CY",
        "CZ",
        "C*",
        "1C",
        "2C",
        "3C",
        "H",
        "H1",
        "H2",
        "H3",
        "H4",
        "H5",
        "HA",
        "HC",
        "HN",
        "HO",
        "HP",
        "HS",
        "HW",
        "HX",
        "HY",
        "N",
        "NA",
        "NB",
        "NC",
        "NT",
        "NY",
        "N2",
        "N3",
        "N*",
        "O",
        "O2",
        "OH",
        "OS",
        "OW",
        "S",
        "SH",
        "P",
        "K",
        "K+",
        "Na",
        "Cl",
        "CL",
        "Cl-",
        "MG",
        "ZN",
        "C0",
        "MW",
        "EP",
        "LP",
    }
)
AMBER_RESERVED_TYPES_LOWER: Final[frozenset[str]] = frozenset(
    t.lower() for t in AMBER_RESERVED_TYPES
)

# Disjoint ahead-of-time prefix characters for collision-free OpenFF atom types in tLEaP.
SAFE_PREFIXES: Final[str] = "1234567890JQXUWYG"
ALPHANUMERIC: Final[str] = "0123456789abcdefghijklmnopqrstuvwxyz"

# Disjoint starting prefix slots allocated to non-ion cofactors (2 blocks = 72 types each),
# while prefix '1' (5 blocks = 180 types) is reserved for the primary active ligand.
COFACTOR_NAMESPACE_PREFIXES: Final[tuple[str, ...]] = ("6", "8", "0", "Q", "U", "Y")

# Standard molarity of bulk liquid water (mol/L) at 298.15 K for physiological salt calculation.
WATER_MOLARITY: Final[float] = 55.5084

# Boltzmann constant in kcal / (mol * K) for Free Energy Surface (FES) and MM-PBSA weighting.
BOLTZMANN_KCAL_MOL_K: Final[float] = 0.001987204

# Geometric conversion factors between Lennard-Jones sigma and AMBER Rmin parameters.
NM_TO_ANGSTROM: Final[float] = 10.0
SIGMA_TO_RMIN_FACTOR: Final[float] = 2.0 ** (1.0 / 6.0)
SIGMA_TO_RMIN_HALF_FACTOR: Final[float] = (2.0 ** (1.0 / 6.0)) / 2.0

# Upper mass bounds (Da) to IUPAC atomic numbers (Z) for pre-HMR fallback perception.
MASS_TO_ATOMIC_NUMBER: Final[tuple[tuple[float, int], ...]] = (
    (0.5, 0),
    (3.5, 1),
    (5.5, 2),
    (8.0, 3),
    (9.9, 4),
    (11.4, 5),
    (13.0, 6),
    (15.0, 7),
    (17.5, 8),
    (21.0, 9),
    (23.6, 11),
    (25.6, 12),
    (27.5, 13),
    (29.5, 14),
    (31.5, 15),
    (33.8, 16),
    (37.3, 17),
    (39.6, 19),
    (42.5, 20),
    (55.4, 25),
    (57.3, 26),
    (58.8, 28),
    (61.0, 27),
    (64.5, 29),
    (70.0, 30),
    (77.0, 33),
    (79.4, 34),
    (83.0, 35),
    (86.5, 37),
    (92.0, 38),
    (98.0, 42),
    (118.0, 48),
    (130.0, 53),
    (135.0, 55),
    (145.0, 56),
    (196.0, 78),
    (199.0, 79),
    (204.0, 80),
)


TWO_LETTER_SYMBOL_LEN: Final[int] = 2
MAX_PDB_RESNAME_LEN: Final[int] = 3

def deduce_atom_element(
    atom_name: str, explicit_element: str, is_organic: bool
) -> str:
    """
    Deterministically resolves the IUPAC chemical element symbol (e.g. 'C', 'N', 'Cl', 'Mg')
    from an explicit element attribute or a raw PDB/Tripos atom name.
    When `is_organic=True` and `explicit_element` is absent, only organic two-letter
    halogens/metalloids (`Cl`, `Br`, `Si`, `Se`) are matched so organic names like
    `CA1`, `NA1`, or `CO1` are never misclassified as metals.
    """
    exp_clean = explicit_element.strip()
    if exp_clean:
        alpha_exp = "".join(c for c in exp_clean if c.isalpha())
        if (
            len(alpha_exp) >= TWO_LETTER_SYMBOL_LEN
            and alpha_exp[:2].capitalize() in TWO_LETTER_PDB_ELEMENTS
        ):
            return alpha_exp[:2].capitalize()
        if alpha_exp:
            return alpha_exp[:1].upper()

    clean_alpha = "".join(c for c in atom_name if c.isalpha())
    if not clean_alpha:
        raise ValueError(
            f"FATAL: Could not deduce chemical element from non-alphabetic atom name '{atom_name}'!"
        )
    allowed_two = (
        TWO_LETTER_ORGANIC_ELEMENTS if is_organic else TWO_LETTER_PDB_ELEMENTS
    )
    if len(clean_alpha) >= TWO_LETTER_SYMBOL_LEN and clean_alpha[:2].capitalize() in allowed_two:
        return clean_alpha[:2].capitalize()
    return clean_alpha[:1].upper()


def format_pdb_resname(res_name: str) -> str:
    """
    Strictly validates and normalizes a PDB v3.3 / AMBER tLEaP residue name
    (1-3 uppercase alphanumeric ASCII characters for columns 18-20) with zero
    silent truncation or character stripping.
    """
    clean = res_name.strip().upper()
    if not clean:
        raise ValueError("FATAL: Residue name cannot be empty!")
    if len(clean) > MAX_PDB_RESNAME_LEN:
        raise ValueError(
            f"FATAL: Residue name '{res_name}' exceeds PDB v3.3 / AMBER tLEaP 3-character limit (columns 18-20)!"
        )
    if not (clean.isascii() and clean.isalnum()):
        raise ValueError(
            f"FATAL: Residue name '{res_name}' must contain only ASCII alphanumeric characters for PDB/tLEaP!"
        )
    return clean
