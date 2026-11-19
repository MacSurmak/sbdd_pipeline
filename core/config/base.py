"""
=========================================================================================
MODULE: core.config.base
=========================================================================================
ARCHITECTURAL ROLE & ACYCLIC DEPENDENCY INVARIANT:
  Defines the leaf-level configuration types (`ConfigValue`, `ConfigDict`), constants
  (`SLURM_GRES_CONF_PATH`, `EXPECTED_CONFIG_FILES`), section validators (`require_section`,
  `optional_section`), and hardware GRES parser (`resolve_cluster_gpu_shards`).

WHY THIS MODULE IS SEPARATED FROM `loader.py`:
  Domain schema modules (`core.config.schemas.*`) depend on `ConfigDict` and
  `require_section`, while `core.config.loader` (`build_nextflow_args`) depends on
  `core.config.schemas.*`. Placing the primitive types and section validators in
  `core.config.base` guarantees a strict, cycle-free DAG:
      `base.py` <- `schemas/*.py` <- `loader.py` <- `__init__.py`
=========================================================================================
"""

from pathlib import Path
import re
from typing import Final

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
    if key in config:
        sec = config[key]
        if isinstance(sec, dict):
            return sec
    return {}


def parse_bool(val: ConfigValue, key_path: str) -> bool:
    """
    Strictly validates that a YAML configuration value is a native boolean
    (`true`/`false`), rejecting quoted strings like `'false'` or numeric types.
    """
    if isinstance(val, bool):
        return val
    raise ValueError(
        f"FATAL: Configuration parameter '{key_path}' must be a YAML boolean (true/false), "
        f"got {type(val).__name__}: {val!r}!"
    )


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
