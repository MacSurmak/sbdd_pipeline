"""
=========================================================================================
PACKAGE: core.db
=========================================================================================
ARCHITECTURAL ROLE & SINGLE SOURCE OF TRUTH (3NF):
  The `core.db` package is the sole persistence authority for the SBDD platform.
  Every biological target, 3D protein conformation, chemical substance, ligand library,
  protonation microstate, 3D binding pose, solvated thermodynamic system, MD trajectory,
  clustering run, and docking campaign is represented in Third Normal Form (3NF) with
  surrogate integer primary keys and strict foreign-key cascades.

MODULARITY:
  - `models.py`: Declarative SQLAlchemy ORM entities and ORM-level scratch-path barriers.
  - `migrations.py`: Idempotent schema evolution and metadata backfills.
  - `session.py`: Engine initialization, foreign-key pragma enforcement, and session factory.
  - `repositories.py`: Reusable, domain-specific relational queries shared across CLI commands.
=========================================================================================
"""

from core.db.bulk import (
    DockedPoseInsertRow,
    LibraryDockingSummary,
    RunFrameEngineStats,
    SubstanceReadyUpdate,
    SubstanceUpsertRow,
    bulk_backfill_substance_sha256,
    bulk_fetch_cached_docking_pairs,
    bulk_fetch_pose_ids_for_keys,
    bulk_mark_substances_ready,
    bulk_remove_library_substances,
    bulk_replace_docked_poses,
    bulk_replace_docking_run_links,
    bulk_upsert_library_substances,
    load_existing_substance_lookups,
    query_docking_run_tree_stats,
    query_library_docking_summary,
    query_run_best_mode_ranking_rows,
)
from core.db.models import (
    Base,
    ClusteringRun,
    DockedPose,
    DockingRun,
    DockingRunPose,
    EpikRun,
    EpikRunState,
    Library,
    MmpbsaRun,
    Pose,
    ReceptorFrame,
    Substance,
    SubstanceState,
    System,
    Target,
    Trajectory,
    TrajectoryCluster,
    library_substances,
    system_cofactors,
)
from core.db.repositories import (
    query_ready_structural_frames,
    query_trajectories,
    resolve_frame_structural_poses,
)
from core.db.session import FRAMEWORK_DIR, get_session, init_db

__all__ = (
    "FRAMEWORK_DIR",
    "Base",
    "ClusteringRun",
    "DockedPose",
    "DockedPoseInsertRow",
    "LibraryDockingSummary",
    "RunFrameEngineStats",
    "SubstanceReadyUpdate",
    "SubstanceUpsertRow",
    "bulk_backfill_substance_sha256",
    "bulk_fetch_cached_docking_pairs",
    "bulk_fetch_pose_ids_for_keys",
    "bulk_mark_substances_ready",
    "bulk_remove_library_substances",
    "bulk_replace_docked_poses",
    "bulk_replace_docking_run_links",
    "bulk_upsert_library_substances",
    "load_existing_substance_lookups",
    "query_docking_run_tree_stats",
    "query_library_docking_summary",
    "query_run_best_mode_ranking_rows",
    "DockingRun",
    "DockingRunPose",
    "EpikRun",
    "EpikRunState",
    "Library",
    "MmpbsaRun",
    "Pose",
    "ReceptorFrame",
    "Substance",
    "SubstanceState",
    "System",
    "Target",
    "Trajectory",
    "TrajectoryCluster",
    "get_session",
    "init_db",
    "library_substances",
    "query_ready_structural_frames",
    "query_trajectories",
    "resolve_frame_structural_poses",
    "system_cofactors",
)
