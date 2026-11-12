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
import re
from typing import Final
import yaml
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

type ConfigValue = (
    str | int | float | bool | None | list[ConfigValue] | dict[str, ConfigValue]
)
type ConfigDict = dict[str, ConfigValue]

SLURM_GRES_CONF_PATH: Final[Path] = Path("/etc/slurm/gres.conf")

EXPECTED_CONFIG_FILES: Final[tuple[str, ...]] = (
    "project.yaml",
    "glide.yaml",
    "unidock.yaml",
    "gnina.yaml",
    "md.yaml",
    "membrane.yaml",
    "mmpbsa.yaml",
    "manifest.yaml",
)


def require_section(config: ConfigDict, key: str, source_hint: str) -> ConfigDict:
    """
    Strictly validates that `key` exists in `config` and is a dictionary, raising
    `ValueError` immediately if absent or malformed.
    """
    if key not in config or not isinstance(config[key], dict):
        raise ValueError(
            f"FATAL: '{key}' configuration section is missing or invalid in {source_hint}!"
        )
    return config[key]


def optional_section(config: ConfigDict, key: str) -> ConfigDict:
    """Returns `config[key]` if it is a dictionary, or an empty dictionary otherwise."""
    if key in config and isinstance(config[key], dict):
        return config[key]
    return {}


def resolve_cluster_gpu_shards(gres_conf_path: Path) -> int:
    """
    Reads total GPU shard count per device directly from the cluster's `/etc/slurm/gres.conf`.
    Enforces strict Fail-Fast validation with zero hardcoded fallbacks.
    """
    if not gres_conf_path.exists():
        raise FileNotFoundError(
            f"FATAL: Slurm GRES configuration file not found at {gres_conf_path}! "
            "Cannot determine cluster GPU shard capacity."
        )

    content = gres_conf_path.read_text(encoding="utf-8")
    for raw_line in content.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if re.search(r"\bName\s*=\s*shard\b", line, re.IGNORECASE):
            m_count = re.search(r"\bCount\s*=\s*(\d+)\b", line, re.IGNORECASE)
            if not m_count:
                raise ValueError(
                    f"FATAL: Malformed 'Name=shard' entry without 'Count=<N>' in {gres_conf_path}: '{raw_line}'"
                )
            total_shards = int(m_count.group(1))
            if total_shards <= 0:
                raise ValueError(
                    f"FATAL: Invalid non-positive shard Count={total_shards} in {gres_conf_path}!"
                )
            return total_shards

    raise ValueError(
        f"FATAL: No 'Name=shard Count=<N>' declaration found in {gres_conf_path}!"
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
    elif entrypoint == "rescore":
        args.extend(_b_rescore(config))
    elif entrypoint == "md-setup":
        args.extend(_b_md_setup(config))
    elif entrypoint == "dynamics":
        args.extend(_b_dyn(config, project_dir))
    elif entrypoint == "md-analyze":
        args.extend(_b_analyze(config))
    elif entrypoint == "parametrize":
        args.extend(_b_param(config))

    return args
