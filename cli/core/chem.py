"""
File: cli/core/chem.py
Description: Chemoinformatics helpers for ligand standardization and identity verification.
Computes Standard InChIKey and Canonical SMILES via RDKit for topological deduplication.
"""

from core.chem.box import compute_autobox_geometry
from core.chem.formats.pdbqt import (
    convert_prepared_mol_to_pdbqt,
    convert_receptor_pdb_to_pdbqt,
)
from core.chem.identity import (
    format_stereo_tag as _format_stereo_tag,
    get_microstate_identity,
    get_mol_identity,
)
from core.chem.isomorphism import (
    compute_pairwise_symmetry_rmsd_matrix,
    compute_symmetry_rmsd,
    restore_unidock_pdbqt_poses,
    signed_chiral_volume,
    transfer_array_to_template,
    transfer_coordinates_to_template,
)

__all__ = (
    "_format_stereo_tag",
    "compute_autobox_geometry",
    "compute_pairwise_symmetry_rmsd_matrix",
    "compute_symmetry_rmsd",
    "convert_prepared_mol_to_pdbqt",
    "convert_receptor_pdb_to_pdbqt",
    "get_microstate_identity",
    "get_mol_identity",
    "restore_unidock_pdbqt_poses",
    "signed_chiral_volume",
    "transfer_array_to_template",
    "transfer_coordinates_to_template",
)
