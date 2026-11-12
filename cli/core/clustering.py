"""
File: cli/core/clustering.py
Description: Single Source of Truth (SSOT) for conformational ensemble clustering of docked poses
and trajectory sub-ensembles. Supports K >= 1 distance-based hierarchical clustering,
symmetry-aware vectorized RMSD matrices, and minimum-energy basin leader selection.
"""

from core.chem.ensemble import (
    DEFAULT_POSE_CLUSTER_CUTOFF_A,
    MAX_ENSEMBLE_MODES_PER_ENGINE,
    PoseRecord,
    SubstanceClusterSummary,
    compute_all_pairs_symmetry_rmsd,
    evaluate_substance_pose_ensemble,
    index_engine_poses_from_sdf,
    partition_distance_matrix,
)

__all__ = (
    "DEFAULT_POSE_CLUSTER_CUTOFF_A",
    "MAX_ENSEMBLE_MODES_PER_ENGINE",
    "PoseRecord",
    "SubstanceClusterSummary",
    "compute_all_pairs_symmetry_rmsd",
    "evaluate_substance_pose_ensemble",
    "index_engine_poses_from_sdf",
    "partition_distance_matrix",
)
