"""YAML loading, environment path resolution, and JSON Schema export for configs."""

import json
import os
from pathlib import Path
from typing import Final

import yaml
from pydantic import ValidationError

from sbdd.config.pipeline import PipelineConfig
from sbdd.config.project import ProjectConfig
from sbdd.domain.errors import ConfigurationError

DEFAULT_PIPELINE_CONFIG_PATH: Final[Path] = Path("/etc/sbdd/pipeline.yaml")
PIPELINE_CONFIG_ENV_VAR: Final[str] = "SBDD_PIPELINE_CONFIG"


def _load_yaml_as_json(path: Path) -> str:
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise ConfigurationError(f"Configuration file not found: {resolved}")
    if not resolved.is_file() or resolved.stat().st_size == 0:
        raise ConfigurationError(
            f"Configuration file is empty or not a regular file: {resolved}"
        )

    try:
        raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML syntax in {resolved}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigurationError(
            f"Configuration root in {resolved} must be a YAML mapping, got {type(raw).__name__}"
        )
    return json.dumps(raw)


class ConfigRepository:
    """Stateless repository for loading, validating, and exporting SBDD v2 configs."""

    @staticmethod
    def resolve_pipeline_config_path(explicit_path: Path | None = None) -> Path:
        """Resolves pipeline.yaml path: explicit argument > SBDD_PIPELINE_CONFIG > /etc/sbdd/pipeline.yaml."""
        if explicit_path is not None:
            return explicit_path
        if PIPELINE_CONFIG_ENV_VAR in os.environ:
            env_val = os.environ[PIPELINE_CONFIG_ENV_VAR].strip()
            if env_val:
                return Path(env_val)
        return DEFAULT_PIPELINE_CONFIG_PATH

    @classmethod
    def load_pipeline_config(cls, path: Path | None = None) -> PipelineConfig:
        """Loads and strictly validates PipelineConfig from YAML."""
        target_path = cls.resolve_pipeline_config_path(path)
        payload = _load_yaml_as_json(target_path)
        try:
            return PipelineConfig.model_validate_json(payload)
        except ValidationError as exc:
            raise ConfigurationError(
                f"Configuration validation failed for {target_path}:\n{exc}"
            ) from exc

    @staticmethod
    def load_project_yaml_json(path: Path) -> str:
        """Loads and returns canonical JSON string of project.yaml mapping."""
        return _load_yaml_as_json(path)

    @staticmethod
    def load_project_config(path: Path) -> ProjectConfig:
        """Loads and strictly validates ProjectConfig from project.yaml."""
        payload = _load_yaml_as_json(path)
        try:
            return ProjectConfig.model_validate_json(payload)
        except ValidationError as exc:
            raise ConfigurationError(
                f"Configuration validation failed for {path}:\n{exc}"
            ) from exc

    @staticmethod
    def export_json_schemas(output_dir: Path) -> tuple[Path, Path]:
        """Exports JSON Schema files for PipelineConfig and ProjectConfig (IDE/GUI validation)."""
        resolved_dir = output_dir.expanduser().resolve()
        resolved_dir.mkdir(parents=True, exist_ok=True)

        pipeline_schema_path = resolved_dir / "pipeline.schema.json"
        project_schema_path = resolved_dir / "project.schema.json"

        pipeline_schema_path.write_text(
            json.dumps(PipelineConfig.model_json_schema(), indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        project_schema_path.write_text(
            json.dumps(ProjectConfig.model_json_schema(), indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        return pipeline_schema_path, project_schema_path
