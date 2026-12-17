"""Project-local membrane preset schemas, copying, and validation."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Final

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from sbdd.domain.errors import ConfigurationError

BUILTIN_MEMBRANE_PRESETS_DIR: Final[Path] = (
    Path(__file__).resolve().parent.parent / "assets" / "presets" / "membranes"
)
PROJECT_MEMBRANE_PRESETS_RELDIR: Final[Path] = Path("presets") / "membranes"
PRESET_NAME_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
SOLUBLE_MEMBRANE_TOKEN: Final[str] = "none"

VALID_PPM_MEMBRANE_CODES: Final[frozenset[str]] = frozenset(
    {
        "ARC",
        "END",
        "EPC",
        "ERm",
        "Erf",
        "GOL",
        "GnI",
        "GnO",
        "GpI",
        "LPC",
        "LYS",
        "MIC",
        "MIM",
        "MOM",
        "MPC",
        "OPC",
        "PMf",
        "PMm",
        "PMp",
        "THb",
        "THp",
        "VAC",
    }
)


class LeafletConfig(BaseModel):
    """Lipid composition and stoichiometric ratio for a single bilayer leaflet."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    composition: str = Field(min_length=1)
    ratio: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_composition_and_ratio(self) -> LeafletConfig:
        lipids = [tok.strip() for tok in self.composition.split(":") if tok.strip()]
        raw_ratios = [tok.strip() for tok in self.ratio.split(":") if tok.strip()]
        if not lipids or len(lipids) != len(raw_ratios):
            raise ValueError(
                f"Leaflet composition ({self.composition!r}) and ratio ({self.ratio!r}) "
                "must contain the same non-zero number of colon-separated entries."
            )
        for item in raw_ratios:
            try:
                val = float(item)
            except ValueError as exc:
                raise ValueError(
                    f"Leaflet ratio entry {item!r} in {self.ratio!r} is not numeric."
                ) from exc
            if val <= 0.0:
                raise ValueError(
                    f"Leaflet ratio entries must be strictly positive, got {val} in {self.ratio!r}."
                )
        return self


class MembraneLipidsConfig(BaseModel):
    """Upper and lower leaflet composition specification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    upper_leaflet: LeafletConfig
    lower_leaflet: LeafletConfig


class MembranePaddingConfig(BaseModel):
    """Lateral lipid and vertical water padding distances (Angstrom)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lipid_padding: float = Field(default=10.0, gt=0.0, le=100.0)
    box_padding: float = Field(default=15.0, gt=0.0, le=100.0)


class MembranePackingConfig(BaseModel):
    """Packmol GENCAN packing iteration counts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    nloop: int = Field(default=30, ge=1, le=1000)
    nloop_all: int = Field(default=100, ge=1, le=5000)


class MembranePreset(BaseModel):
    """Validated lipid bilayer preset loaded from `<project>/presets/membranes/<name>.yaml`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ppm_type: str = Field(min_length=1)
    lipids: MembraneLipidsConfig
    padding: MembranePaddingConfig = Field(default_factory=MembranePaddingConfig)
    packing: MembranePackingConfig = Field(default_factory=MembranePackingConfig)

    @field_validator("ppm_type")
    @classmethod
    def _validate_ppm_type(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned not in VALID_PPM_MEMBRANE_CODES:
            allowed = ", ".join(sorted(VALID_PPM_MEMBRANE_CODES))
            raise ValueError(
                f"Invalid PPM 3.0 membrane code {value!r}; expected one of: {allowed}"
            )
        return cleaned


def project_membrane_presets_dir(project_dir: Path) -> Path:
    """Returns `<project_dir>/presets/membranes`."""
    return project_dir.expanduser().resolve() / PROJECT_MEMBRANE_PRESETS_RELDIR


def copy_builtin_membrane_presets(
    project_dir: Path,
    *,
    force: bool = False,
) -> list[Path]:
    """Copies built-in membrane preset YAML files into `<project_dir>/presets/membranes/`."""
    if not BUILTIN_MEMBRANE_PRESETS_DIR.is_dir():
        raise ConfigurationError(
            f"Built-in membrane presets directory missing: {BUILTIN_MEMBRANE_PRESETS_DIR}"
        )
    dest_dir = project_membrane_presets_dir(project_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for entry in sorted(BUILTIN_MEMBRANE_PRESETS_DIR.iterdir(), key=lambda p: p.name):
        if not entry.is_file() or entry.suffix != ".yaml":
            continue
        target_path = dest_dir / entry.name
        if not target_path.exists() or force:
            shutil.copy2(entry, target_path)
            copied.append(target_path)
    return copied


def list_project_membrane_presets(project_dir: Path) -> list[str]:
    """Returns sorted preset names available inside `<project_dir>/presets/membranes/`."""
    presets_dir = project_membrane_presets_dir(project_dir)
    if not presets_dir.is_dir():
        return []
    names: list[str] = []
    for entry in sorted(presets_dir.iterdir(), key=lambda p: p.name):
        if entry.is_file() and entry.suffix == ".yaml":
            names.append(entry.stem)
    return names


def load_membrane_preset(
    project_dir: Path,
    preset_name: str,
) -> tuple[MembranePreset, str]:
    """Loads, validates, and hashes `<project_dir>/presets/membranes/<preset_name>.yaml`."""
    cleaned = preset_name.strip()
    if not PRESET_NAME_PATTERN.match(cleaned) or cleaned.lower() == SOLUBLE_MEMBRANE_TOKEN:
        raise ConfigurationError(
            f"Invalid membrane preset name {preset_name!r}; must match "
            "^[A-Za-z0-9][A-Za-z0-9_-]*$ and cannot be 'none'."
        )
    presets_dir = project_membrane_presets_dir(project_dir)
    preset_path = presets_dir / f"{cleaned}.yaml"
    if not preset_path.is_file() or preset_path.stat().st_size == 0:
        available = list_project_membrane_presets(project_dir)
        hint = ", ".join(available) if available else "(none found in ./presets/membranes/)"
        raise ConfigurationError(
            f"Membrane preset {cleaned!r} not found at {preset_path}. Available presets: {hint}"
        )

    raw_bytes = preset_path.read_bytes()
    try:
        raw_obj = yaml.safe_load(raw_bytes.decode("utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in membrane preset {preset_path}: {exc}") from exc
    if not isinstance(raw_obj, dict):
        raise ConfigurationError(
            f"Membrane preset {preset_path} must be a YAML mapping, got {type(raw_obj).__name__}"
        )
    try:
        preset = MembranePreset.model_validate_json(json.dumps(raw_obj))
    except ValidationError as exc:
        raise ConfigurationError(
            f"Membrane preset validation failed for {preset_path}:\n{exc}"
        ) from exc

    canonical = json.dumps(preset.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return preset, digest


__all__ = [
    "BUILTIN_MEMBRANE_PRESETS_DIR",
    "PROJECT_MEMBRANE_PRESETS_RELDIR",
    "SOLUBLE_MEMBRANE_TOKEN",
    "VALID_PPM_MEMBRANE_CODES",
    "LeafletConfig",
    "MembraneLipidsConfig",
    "MembranePackingConfig",
    "MembranePaddingConfig",
    "MembranePreset",
    "copy_builtin_membrane_presets",
    "list_project_membrane_presets",
    "load_membrane_preset",
    "project_membrane_presets_dir",
]
