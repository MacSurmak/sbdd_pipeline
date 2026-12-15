"""Scientific campaign configuration schema (project.yaml) with per-target overrides."""

from pathlib import Path
import re
import json
from typing import Final, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

IDENTIFIER_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
MAX_PH: Final[float] = 14.0
MAX_PH_TOL: Final[float] = 7.0
MAX_IONIC_STRENGTH: Final[float] = 5.0
MAX_TIMESTEP_FS: Final[float] = 5.0
MAX_NON_HMR_TIMESTEP_FS: Final[float] = 2.0


def _validate_identifier(value: str, field_label: str) -> str:
    cleaned = value.strip()
    if not IDENTIFIER_PATTERN.match(cleaned):
        raise ValueError(
            f"{field_label} must match ^[A-Za-z0-9][A-Za-z0-9_-]*$, got: '{value}'"
        )
    return cleaned


def _validate_positive_box_dims(
    dims: tuple[float, float, float] | None,
) -> tuple[float, float, float] | None:
    if dims is not None and any(d <= 0.0 for d in dims):
        raise ValueError(f"box_dims_angstrom values must be positive, got: {dims}")
    return dims


class PrepConfig(BaseModel):
    """Receptor and ligand preparation stage parameters."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: Literal["schrodinger", "openbabel_pdbfixer"] = "schrodinger"
    ph: float = Field(default=7.4, ge=0.0, le=MAX_PH)
    ph_tolerance: float = Field(default=0.5, ge=0.0, le=MAX_PH_TOL)
    keep_waters_within_angstrom: float = Field(default=5.0, ge=0.0)
    cap_termini: bool = True
    minimize_rmsd: float = Field(default=0.3, ge=0.0, le=5.0)
    epik_max_states: int = Field(default=16, ge=1, le=64)
    max_state_combinations: int = Field(default=16, ge=1, le=256)
    min_state_population_pct: float = Field(default=5.0, ge=0.0, le=100.0)
    ligprep_batch_size: int = Field(default=256, ge=1, le=4096)
    ligprep_max_states: int = Field(default=8, ge=1, le=64)
    ligprep_ff_version: int = Field(default=16, ge=14, le=16)
    prime_job_type: Literal["REAL_MIN", "ENERGY", "MIN"] = "REAL_MIN"
    membrane_type: str = Field(default="plasma_mammal", min_length=1)
    membrane_topo: Literal["in", "out"] = "in"
    membrane_chains: str = Field(default="A", min_length=1)


class PrepOverride(BaseModel):
    """Partial per-target override for PrepConfig."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: Literal["schrodinger", "openbabel_pdbfixer"] | None = None
    ph: float | None = Field(default=None, ge=0.0, le=MAX_PH)
    ph_tolerance: float | None = Field(default=None, ge=0.0, le=MAX_PH_TOL)
    keep_waters_within_angstrom: float | None = Field(default=None, ge=0.0)
    cap_termini: bool | None = None
    minimize_rmsd: float | None = Field(default=None, ge=0.0, le=5.0)
    epik_max_states: int | None = Field(default=None, ge=1, le=64)
    max_state_combinations: int | None = Field(default=None, ge=1, le=256)
    min_state_population_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    ligprep_batch_size: int | None = Field(default=None, ge=1, le=4096)
    ligprep_max_states: int | None = Field(default=None, ge=1, le=64)
    ligprep_ff_version: int | None = Field(default=None, ge=14, le=16)
    prime_job_type: Literal["REAL_MIN", "ENERGY", "MIN"] | None = None
    membrane_type: str | None = Field(default=None, min_length=1)
    membrane_topo: Literal["in", "out"] | None = None
    membrane_chains: str | None = Field(default=None, min_length=1)


class DockingConfig(BaseModel):
    """Molecular docking stage parameters (strictly aligned with Uni-Dock)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: Literal["unidock"] = "unidock"
    search_mode: Literal["fast", "balance", "detail"] = "balance"
    scoring: Literal["vina", "vinardo", "ad4"] = "vina"
    refine_step: int = Field(default=5, ge=1, le=50)
    num_modes: int = Field(default=9, ge=1, le=50)
    energy_range: float = Field(default=3.0, gt=0.0, le=20.0)
    epik_penalties: bool = True
    autobox_add_angstrom: float = Field(default=4.0, ge=0.0, le=25.0)
    seed: int = Field(default=42, ge=0)
    box_dims_angstrom: tuple[float, float, float] | None = None

    @field_validator("box_dims_angstrom")
    @classmethod
    def _check_box_dims(
        cls, value: tuple[float, float, float] | None
    ) -> tuple[float, float, float] | None:
        return _validate_positive_box_dims(value)


class DockingOverride(BaseModel):
    """Partial per-target override for DockingConfig."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: Literal["unidock"] | None = None
    search_mode: Literal["fast", "balance", "detail"] | None = None
    scoring: Literal["vina", "vinardo", "ad4"] | None = None
    refine_step: int | None = Field(default=None, ge=1, le=50)
    num_modes: int | None = Field(default=None, ge=1, le=50)
    energy_range: float | None = Field(default=None, gt=0.0, le=20.0)
    epik_penalties: bool | None = None
    autobox_add_angstrom: float | None = Field(default=None, ge=0.0, le=25.0)
    seed: int | None = Field(default=None, ge=0)
    box_dims_angstrom: tuple[float, float, float] | None = None

    @field_validator("box_dims_angstrom")
    @classmethod
    def _check_box_dims(
        cls, value: tuple[float, float, float] | None
    ) -> tuple[float, float, float] | None:
        return _validate_positive_box_dims(value)


class MdConfig(BaseModel):
    """Molecular dynamics simulation stage parameters (aqueous or membrane)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: Literal["gromacs", "openmm"] = "gromacs"
    forcefield_protein: str = Field(default="amber14sb", min_length=1)
    forcefield_ligand: Literal["openff-2.2.0", "gaff2"] = "openff-2.2.0"
    water_model: Literal["tip3p", "opc", "spce"] = "tip3p"
    ionic_strength_molar: float = Field(default=0.15, ge=0.0, le=MAX_IONIC_STRENGTH)
    temperature_kelvin: float = Field(default=310.0, gt=0.0)
    pressure_bar: float = Field(default=1.0, gt=0.0)
    timestep_fs: float = Field(default=4.0, gt=0.0, le=MAX_TIMESTEP_FS)
    hmr: bool = True
    production_ns: float = Field(default=100.0, gt=0.0)
    chunk_ns: float = Field(default=25.0, gt=0.0)
    replicates: int = Field(default=3, ge=1)
    membrane: bool = False
    membrane_lipid: str | None = None

    @model_validator(mode="after")
    def _validate_md_invariants(self) -> "MdConfig":
        if self.chunk_ns > self.production_ns:
            raise ValueError(
                f"md.chunk_ns ({self.chunk_ns}) cannot exceed md.production_ns ({self.production_ns})"
            )
        if self.timestep_fs > MAX_NON_HMR_TIMESTEP_FS and not self.hmr:
            raise ValueError(
                f"md.timestep_fs ({self.timestep_fs} fs) > 2.0 fs requires md.hmr=True "
                "to prevent LINCS/SHAKE numerical instability"
            )
        if self.membrane and (
            self.membrane_lipid is None or not self.membrane_lipid.strip()
        ):
            raise ValueError("md.membrane_lipid is required when md.membrane is True")
        return self


class MdOverride(BaseModel):
    """Partial per-target override for MdConfig (e.g., membrane vs aqueous systems)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: Literal["gromacs", "openmm"] | None = None
    forcefield_protein: str | None = Field(default=None, min_length=1)
    forcefield_ligand: Literal["openff-2.2.0", "gaff2"] | None = None
    water_model: Literal["tip3p", "opc", "spce"] | None = None
    ionic_strength_molar: float | None = Field(
        default=None, ge=0.0, le=MAX_IONIC_STRENGTH
    )
    temperature_kelvin: float | None = Field(default=None, gt=0.0)
    pressure_bar: float | None = Field(default=None, gt=0.0)
    timestep_fs: float | None = Field(default=None, gt=0.0, le=MAX_TIMESTEP_FS)
    hmr: bool | None = None
    production_ns: float | None = Field(default=None, gt=0.0)
    chunk_ns: float | None = Field(default=None, gt=0.0)
    replicates: int | None = Field(default=None, ge=1)
    membrane: bool | None = None
    membrane_lipid: str | None = None


class MmpbsaConfig(BaseModel):
    """End-state MM-PBSA / MM-GBSA free-energy calculation parameters."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["gb", "pb"] = "gb"
    igb: Literal[2, 5, 8] = 5
    saltcon_molar: float = Field(default=0.15, ge=0.0, le=MAX_IONIC_STRENGTH)
    start_fraction: float = Field(default=0.5, ge=0.0, lt=1.0)
    stride: int = Field(default=10, ge=1)
    membrane_dielectric: float | None = Field(default=None, gt=0.0)


class MmpbsaOverride(BaseModel):
    """Partial per-target override for MmpbsaConfig."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["gb", "pb"] | None = None
    igb: Literal[2, 5, 8] | None = None
    saltcon_molar: float | None = Field(default=None, ge=0.0, le=MAX_IONIC_STRENGTH)
    start_fraction: float | None = Field(default=None, ge=0.0, lt=1.0)
    stride: int | None = Field(default=None, ge=1)
    membrane_dielectric: float | None = Field(default=None, gt=0.0)


class StageOverrides(BaseModel):
    """Collection of optional stage-level overrides scoped to a single target."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prep: PrepOverride | None = None
    docking: DockingOverride | None = None
    md: MdOverride | None = None
    mmpbsa: MmpbsaOverride | None = None


class TargetSpec(BaseModel):
    """Target receptor specification within a project campaign."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_id: str
    receptor_path: Path
    reference_ligand_path: Path | None = None
    overrides: StageOverrides | None = None

    @field_validator("target_id")
    @classmethod
    def _check_target_id(cls, value: str) -> str:
        return _validate_identifier(value, "target_id")


class ResolvedTargetConfig(BaseModel):
    """Fully materialized, re-validated stage configs for a specific target."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target: TargetSpec
    prep: PrepConfig | None = None
    docking: DockingConfig | None = None
    md: MdConfig | None = None
    mmpbsa: MmpbsaConfig | None = None


def _merge_stage_json(
    base: BaseModel | None,
    override: BaseModel | None,
    stage_name: str,
    target_id: str,
) -> str | None:
    if override is None:
        return None
    if base is None:
        raise ValueError(
            f"Target '{target_id}' defines '{stage_name}' overrides, "
            f"but project-level '{stage_name}' stage is not configured"
        )
    merged_data = base.model_dump(mode="json")
    merged_data.update(override.model_dump(mode="json", exclude_none=True))
    return json.dumps(merged_data)


class ProjectConfig(BaseModel):
    """Top-level scientific campaign configuration (project.yaml)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[2] = 2
    project_id: str
    targets: tuple[TargetSpec, ...] = Field(min_length=1)
    prep: PrepConfig | None = None
    docking: DockingConfig | None = None
    md: MdConfig | None = None
    mmpbsa: MmpbsaConfig | None = None

    @field_validator("project_id")
    @classmethod
    def _check_project_id(cls, value: str) -> str:
        return _validate_identifier(value, "project_id")

    @model_validator(mode="after")
    def _validate_unique_targets_and_overrides(self) -> "ProjectConfig":
        seen: set[str] = set()
        for target in self.targets:
            if target.target_id in seen:
                raise ValueError(f"Duplicate target_id in project: '{target.target_id}'")
            seen.add(target.target_id)
            # Eagerly validate merged stage configs so invalid overrides fail at load time
            self.resolve_target(target.target_id)
        return self

    def resolve_target(self, target_id: str) -> ResolvedTargetConfig:
        """Resolves and re-validates effective stage configs for a given target_id."""
        target = next((t for t in self.targets if t.target_id == target_id), None)
        if target is None:
            raise KeyError(
                f"Unknown target_id '{target_id}' in project '{self.project_id}'"
            )

        ovr = target.overrides
        prep_json = _merge_stage_json(
            self.prep, ovr.prep if ovr else None, "prep", target_id
        )
        dock_json = _merge_stage_json(
            self.docking, ovr.docking if ovr else None, "docking", target_id
        )
        md_json = _merge_stage_json(
            self.md, ovr.md if ovr else None, "md", target_id
        )
        mmpbsa_json = _merge_stage_json(
            self.mmpbsa, ovr.mmpbsa if ovr else None, "mmpbsa", target_id
        )
        return ResolvedTargetConfig(
            target=target,
            prep=PrepConfig.model_validate_json(prep_json) if prep_json else self.prep,
            docking=(
                DockingConfig.model_validate_json(dock_json)
                if dock_json
                else self.docking
            ),
            md=MdConfig.model_validate_json(md_json) if md_json else self.md,
            mmpbsa=(
                MmpbsaConfig.model_validate_json(mmpbsa_json)
                if mmpbsa_json
                else self.mmpbsa
            ),
        )
