"""
=========================================================================================
MODULE: core.chem.constants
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

# Two-letter halogens, metalloids, and biologically relevant metal ions in PDB atom names.
TWO_LETTER_PDB_ELEMENTS: Final[frozenset[str]] = frozenset(
    {"Cl", "Br", "Si", "Se", "Fe", "Mg", "Zn", "Ca", "Na", "Mn", "Cu", "Co"}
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
        "NA",
        "Cl",
        "CL",
        "Cl-",
        "MG",
        "ZN",
        "CA",
        "C0",
        "MW",
        "EP",
        "LP",
    }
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

# Upper mass bounds (Da) to IUPAC atomic numbers (Z) for pre-HMR topology perception.
MASS_TO_ATOMIC_NUMBER: Final[tuple[tuple[float, int], ...]] = (
    (0.5, 0),
    (2.501, 1),
    (13.0, 6),
    (15.0, 7),
    (17.5, 8),
    (20.0, 9),
    (23.5, 11),
    (25.5, 12),
    (31.5, 15),
    (33.5, 16),
    (37.0, 17),
    (41.0, 19),
    (85.0, 35),
)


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
            len(alpha_exp) >= 2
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
    if len(clean_alpha) >= 2 and clean_alpha[:2].capitalize() in allowed_two:
        return clean_alpha[:2].capitalize()
    return clean_alpha[:1].upper()


def format_pdb_resname(res_name: str) -> str:
    """
    Normalizes a residue name into an uppercase 3-to-4 character token padded to at least
    3 characters for strict AMBER tLEaP and PDB v3.3 compliance.
    """
    clean = res_name.strip().upper()[:4]
    if not clean:
        raise ValueError("FATAL: Residue name cannot be empty!")
    if len(clean) < 3:
        return f"{clean:<3s}"
    return clean
