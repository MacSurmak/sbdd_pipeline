"""
=========================================================================================
PACKAGE: core.config
=========================================================================================
ARCHITECTURAL ROLE & MODULAREXTENSIBILITY:
  Replaces the former monolithic `config_loader.py` God-object with a clean, domain-sliced
  configuration architecture:
    - `loader.py`: YAML discovery, Slurm GRES hardware inspection, and top-level routing.
    - `schemas/prep.py`: Receptor PrepWizard, LigPrep, and PPM 3.0 membrane orientation.
    - `schemas/docking.py`: Glide, Uni-Dock, GNINA, and Prime MM-GBSA screening/rescoring.
    - `schemas/md.py`: Ligand QM/GNN parametrization (ORCA/OpenFF/GAFF2), tLEaP system
      assembly, Packmol bilayer packing, de-clashing, and production MD execution.
    - `schemas/analysis.py`: Trajectory sampling SSOT, MM-PBSA solvation, TICA/PCA+UMAP
      manifold clustering, and Exclusion-First plateau detection.

WHY THIS SEPARATION IS CRITICAL:
  Adding a new docking engine, quantum charge model, or trajectory analysis stage now
  requires editing only its corresponding domain schema file in `core/config/schemas/`
  without touching unrelated domains. Every validator enforces the Fail-Fast law before
  any job is submitted to the Slurm scheduler.
=========================================================================================
"""

from core.config.loader import (
    EXPECTED_CONFIG_FILES,
    SLURM_GRES_CONF_PATH,
    ConfigDict,
    ConfigValue,
    build_nextflow_args,
    load_project_configs,
    optional_section,
    require_section,
    resolve_cluster_gpu_shards,
)
from core.config.schemas.analysis import (
    validate_analysis_sampling_config,
    validate_clustering_config,
    validate_mmpbsa_config,
)
from core.config.schemas.md import validate_ligand_parametrization_config

__all__ = (
    "EXPECTED_CONFIG_FILES",
    "SLURM_GRES_CONF_PATH",
    "ConfigDict",
    "ConfigValue",
    "build_nextflow_args",
    "load_project_configs",
    "optional_section",
    "require_section",
    "resolve_cluster_gpu_shards",
    "validate_analysis_sampling_config",
    "validate_clustering_config",
    "validate_ligand_parametrization_config",
    "validate_mmpbsa_config",
)
