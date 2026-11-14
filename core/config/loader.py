"""
=========================================================================================
MODULE: core.config.loader
=========================================================================================
ARCHITECTURAL ROLE:
  Provides the core YAML configuration loader (`load_project_configs`), Slurm GRES
  shard capacity inspector (`resolve_cluster_gpu_shards`), section extractors
  (`require_section`, `optional_section`), and the domain-routing Nextflow argument
  dispatcher (`build_nextflow_args`).
=========================================================================================
"""

from pathlib import Path
import yaml
from core.config.base import (
    EXPECTED_CONFIG_FILES,
    SLURM_GRES_CONF_PATH,
    ConfigDict,
    ConfigValue,
    optional_section,
    require_section,
    resolve_cluster_gpu_shards,
)
from core.config.schemas.analysis import build_analyze_args as _b_analyze
from core.config.schemas.docking import (
    build_rescore_args as _b_rescore,
    build_screen_args as _b_screen,
)
from core.config.schemas.md import (
    build_dynamics_args as _b_dyn,
    build_md_setup_args as _b_md_setup,
    build_parametrize_args as _b_param,
)
from core.config.schemas.prep import build_prep_args as _b_prep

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
)


def load_project_configs(project_dir: Path) -> ConfigDict:
    """Merges all YAML files in `project_dir/configs` or `project_dir` into a single dictionary."""
    config_dir = project_dir / "configs"
    search_dirs = [config_dir] if config_dir.exists() else [project_dir]

    merged: ConfigDict = {}

    for sdir in search_dirs:
        for cfg_name in EXPECTED_CONFIG_FILES:
            yf = sdir / cfg_name
            if yf.exists():
                try:
                    with open(yf, "r", encoding="utf-8") as f:
                        data = yaml.safe_load(f)
                        if isinstance(data, dict):
                            merged.update(data)
                except (yaml.YAMLError, OSError, ValueError) as e:
                    raise ValueError(
                        f"FATAL: Failed to parse required YAML file {yf.name}: {e}"
                    ) from e

    if not merged:
        raise FileNotFoundError(
            f"FATAL: No SBDD YAML configuration files found in '{config_dir}' or '{project_dir}'! "
            "Ensure you are executing 'sbdd' from the root directory of an initialized project."
        )

    return merged


def build_nextflow_args(
    config: ConfigDict, project_dir: Path, entrypoint: str
) -> list[str]:
    """
    Translates dictionary of parameters into Nextflow CLI arguments with strict domain
    routing validation. Delegates to domain-specific schema builders.
    """
    valid_entrypoints = {
        "prepare",
        "screen",
        "dock",
        "mmgbsa",
        "mm-gbsa",
        "rescore",
        "md-setup",
        "dynamics",
        "md-analyze",
        "heal",
        "parametrize",
    }
    if entrypoint not in valid_entrypoints:
        raise ValueError(
            f"FATAL: Unknown routing entrypoint '{entrypoint}'. Cannot build arguments."
        )

    proj_cfg = require_section(config, "project", "project.yaml")
    if "name" not in proj_cfg or not proj_cfg["name"]:
        raise ValueError("FATAL: 'project.name' in project.yaml is required!")

    args: list[str] = [
        "--project_name",
        str(proj_cfg["name"]),
        "--outdir",
        str(project_dir.resolve()),
    ]

    if entrypoint == "prepare":
        args.extend(_b_prep(config))
    elif entrypoint in ("screen", "dock"):
        args.extend(_b_screen(config, project_dir))
    elif entrypoint in ("mmgbsa", "mm-gbsa", "rescore"):
        args.extend(_b_rescore(config))
    elif entrypoint == "md-setup":
        _ = _b_md_setup(config)
    elif entrypoint == "dynamics":
        args.extend(_b_dyn(config, project_dir))
    elif entrypoint == "md-analyze":
        args.extend(_b_analyze(config))
    elif entrypoint == "parametrize":
        args.extend(_b_param(config))

    return args
