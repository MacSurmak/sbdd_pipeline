"""
=========================================================================================
PACKAGE: cli.commands.analysis
=========================================================================================
ARCHITECTURAL ROLE & DECOMPOSITION OF FORMER `traj.py` GOD-OBJECT:
  Partitions post-MD trajectory orchestration into four single-responsibility modules:
    - `clean.py`: Solvent stripping, PBC repair (`run_clean_traj`), and QC flagging (`run_flag_traj`).
    - `metrics.py`: Structural stability RMSD/RMSF/Contacts (`run_metrics`).
    - `cluster.py`: TICA/PCA+UMAP conformational clustering (`run_cluster`) and distributed
      3D medoid extraction (`run_extract_medoids`).
    - `free_energy.py`: Continuum MM-PBSA evaluation (`run_mmpbsa`) and Exclusion-First
      plateau stratification (`run_stratify`).
=========================================================================================
"""

from cli.commands.analysis.clean import (
    run_clean_traj,
    run_flag_traj,
    run_md_analyze,
)
from cli.commands.analysis.cluster import (
    run_cluster,
    run_extract_medoids,
    save_clustering_to_db,
)
from cli.commands.analysis.free_energy import (
    run_mmpbsa,
    run_stratify,
)
from cli.commands.analysis.metrics import run_metrics

__all__ = (
    "run_clean_traj",
    "run_cluster",
    "run_extract_medoids",
    "run_flag_traj",
    "run_md_analyze",
    "run_metrics",
    "run_mmpbsa",
    "run_stratify",
    "save_clustering_to_db",
)
