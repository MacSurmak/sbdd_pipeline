"""Scientific campaign configuration schema (project.yaml) with SOTA defaults."""

from __future__ import annotations

import re
from typing import Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

IDENTIFIER_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
MAX_PH: Final[float] = 14.0
MAX_PH_TOL: Final[float] = 7.0
MAX_IONIC_STRENGTH: Final[float] = 5.0
MAX_TIMESTEP_PS: Final[float] = 0.005
MAX_NON_HMR_TIMESTEP_PS: Final[float] = 0.002

GMX_MINIM_FLAGS_DEFAULT: Final[str] = "-nb gpu -ntmpi 1 -pin inherit"
GMX_OPC_FLAGS_DEFAULT: Final[str] = "-nb gpu -pme gpu -bonded gpu -ntmpi 1 -pin inherit"
GMX_OPC3_FLAGS_DEFAULT: Final[str] = (
    "-nb gpu -pme gpu -bonded gpu -update gpu -ntmpi 1 -pin inherit"
)

EQUIL_RESTRAINT_LADDER_KJ: Final[tuple[float, ...]] = (
    1000.0,
    500.0,
    250.0,
    100.0,
    50.0,
    10.0,
)

YamlLeaf: TypeAlias = str | int | float | bool | None
YamlSection: TypeAlias = dict[str, YamlLeaf]
ConciseProjectDict: TypeAlias = dict[str, str | YamlSection]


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


class ConditionsConfig(BaseModel):
    """Unified physical-chemical environment shared across Prep, MD, and MM-PBSA (SSOT)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ph: float = Field(default=7.4, ge=0.0, le=MAX_PH)
    salt_conc: float = Field(default=0.15, ge=0.0, le=MAX_IONIC_STRENGTH)
    temperature_k: float = Field(default=310.15, gt=0.0, le=600.0)
    water: Literal["opc", "opc3"] = "opc"

    @property
    def water_leaprc(self) -> str:
        """Returns the AMBER tLEaP water forcefield script for the configured water model."""
        return "leaprc.water.opc" if self.water == "opc" else "leaprc.water.opc3"

    @property
    def water_box(self) -> str:
        """Returns the AMBER tLEaP solvent box name for the configured water model."""
        return "OPCBOX" if self.water == "opc" else "OPC3BOX"

    @property
    def default_gmx_gpu_flags(self) -> str:
        """Returns safe GROMACS GPU flags (no -update gpu for 4-site OPC virtual sites)."""
        return GMX_OPC_FLAGS_DEFAULT if self.water == "opc" else GMX_OPC3_FLAGS_DEFAULT


class PrepConfig(BaseModel):
    """Receptor and ligand preparation stage SOTA defaults (all overridable)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: Literal["schrodinger", "openbabel_pdbfixer"] = "schrodinger"
    ph_tolerance: float = Field(default=1.0, gt=0.0, le=MAX_PH_TOL)
    keep_waters_within_angstrom: float = Field(default=5.0, ge=0.0)
    cap_termini: bool = True
    minimize_rmsd: float = Field(default=0.3, ge=0.0, le=5.0)
    epik_max_states: int = Field(default=16, ge=1, le=64)
    max_state_combinations: int = Field(default=4, ge=1, le=256)
    min_state_population_pct: float = Field(default=10.0, ge=0.0, le=100.0)
    ligprep_batch_size: int = Field(default=256, ge=1, le=4096)
    ligprep_max_states: int = Field(default=8, ge=1, le=64)
    ligprep_ff_version: int = Field(default=16, ge=14, le=16)


class DockingConfig(BaseModel):
    """Molecular docking stage parameters (strictly aligned with Uni-Dock, SOTA detail defaults)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: Literal["unidock"] = "unidock"
    search_mode: Literal["fast", "balance", "detail"] = "detail"
    scoring: Literal["vina", "vinardo", "ad4"] = "vina"
    refine_step: int | None = Field(default=None, ge=1, le=50)
    num_modes: int = Field(default=16, ge=1, le=50)
    energy_range: float = Field(default=5.0, gt=0.0, le=20.0)
    epik_penalties: bool = True
    autobox_add: float = Field(default=4.0, ge=0.0, le=25.0)
    batch_size: int = Field(default=500, ge=1, le=10000)
    seed: int = Field(default=42, ge=0)
    box_dims_angstrom: tuple[float, float, float] | None = None
    cpus: int = Field(default=4, ge=1, le=64)
    mem_gb: int = Field(default=8, ge=1, le=256)
    gpus: int = Field(default=1, ge=1, le=8)

    @field_validator("box_dims_angstrom")
    @classmethod
    def _check_box_dims(
        cls, value: tuple[float, float, float] | None
    ) -> tuple[float, float, float] | None:
        return _validate_positive_box_dims(value)

    @property
    def effective_refine_step(self) -> int:
        """Returns explicit refine_step or auto-matches search_mode (5 for detail, 3 otherwise)."""
        if self.refine_step is not None:
            return self.refine_step
        return 5 if self.search_mode == "detail" else 3


class PrimeMmgbsaConfig(BaseModel):
    """Schrodinger Prime MM-GBSA rescoring stage configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    top_n: int | Literal["all"] = 1000
    poses_per_substance: int | Literal["best", "all"] = 3
    job_type: Literal["REAL_MIN", "ENERGY", "MIN"] = "REAL_MIN"
    batch_size: int = Field(default=25, ge=1, le=500)

    @field_validator("top_n")
    @classmethod
    def _validate_top_n(cls, value: int | Literal["all"]) -> int | Literal["all"]:
        if isinstance(value, int) and value <= 0:
            raise ValueError(f"prime_mmgbsa.top_n must be positive or 'all', got {value}")
        return value

    @field_validator("poses_per_substance")
    @classmethod
    def _validate_poses_per_substance(
        cls, value: int | Literal["best", "all"]
    ) -> int | Literal["best", "all"]:
        if isinstance(value, int) and value <= 0:
            raise ValueError(
                f"prime_mmgbsa.poses_per_substance must be positive, 'best', or 'all', got {value}"
            )
        return value


class HmrSpectralConfig(BaseModel):
    """Two-tier spectral X-H Hydrogen Mass Repartitioning physics parameters."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hmr_mass: float = Field(default=3.0, gt=1.0, le=5.0)
    hmr_min_h_mass: float = Field(default=1.40, gt=1.0, le=3.0)
    hmr_heavy_mass_floor: float = Field(default=6.00, gt=1.0, le=12.0)
    hmr_rayleigh_c_tail: float = Field(default=7.0, gt=0.0, le=20.0)
    hmr_lincs_theta_crit_deg: float = Field(default=20.0, gt=0.0, lt=30.0)
    hmr_resonance_margin: float = Field(default=0.015, gt=0.0, le=0.5)
    hmr_alpha_max: float = Field(default=1.40, gt=0.0, lt=1.732)
    hmr_alpha_ceiling: float = Field(default=1.60, gt=0.0, lt=1.732)


class DeclashConfig(BaseModel):
    """Pre-minimization steric clash relaxation parameters."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cutoff: float = Field(default=0.10, gt=0.0, le=1.0)
    niter: int = Field(default=300, ge=1, le=5000)
    damping: float = Field(default=0.8, gt=0.0, le=1.0)
    max_move: float = Field(default=0.05, gt=0.0, le=1.0)
    jitter: float = Field(default=0.02, ge=0.0, le=0.5)
    tolerance: float = Field(default=1e-6, gt=0.0, le=1e-1)


class MdConfig(BaseModel):
    """Molecular dynamics parameters with SOTA ff19SB / OpenFF 2.3.0 / 4fs spectral HMR defaults."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: Literal["gromacs"] = "gromacs"
    total_time_ns: float = Field(default=100.0, gt=0.0)
    chunk_size_ns: float = Field(default=10.0, gt=0.0)
    replicates: int = Field(default=3, ge=1, le=50)
    cpus: int = Field(default=6, ge=1, le=64)
    jobs_per_gpu: int = Field(default=4, ge=1, le=12)
    restraint_forces: tuple[float, ...] = Field(
        default=EQUIL_RESTRAINT_LADDER_KJ, min_length=1
    )
    prod_restraints_fc: str = Field(default="0", min_length=1)
    prod_restraints_group: Literal["C-alpha", "Backbone", "Protein-H"] = "C-alpha"
    ligand_charges: Literal["resp", "ashgc", "bcc"] = "resp"

    protein_forcefield: str = Field(default="leaprc.protein.ff19SB", min_length=1)
    ligand_forcefield: Literal["openff-2.3.0", "openff-2.2.1", "gaff2", "gaff"] = "openff-2.3.0"
    lipid_forcefield: str = Field(default="leaprc.lipid21", min_length=1)
    gaff_forcefield: str = Field(default="leaprc.gaff2", min_length=1)
    box_type: Literal["oct", "cubic", "dodecahedron"] = "oct"
    box_padding: float = Field(default=10.0, gt=0.0, le=50.0)
    ss_cutoff: float = Field(default=3.0, gt=0.0, le=10.0)

    hmr: bool = True
    hmr_mode: Literal["spectral", "uniform"] = "spectral"
    hmr_spectral: HmrSpectralConfig = Field(default_factory=HmrSpectralConfig)
    declash: DeclashConfig = Field(default_factory=DeclashConfig)

    dt_ps: float = Field(default=0.004, gt=0.0, le=MAX_TIMESTEP_PS)
    lincs_order: int = Field(default=6, ge=4, le=12)
    lincs_iter: int = Field(default=2, ge=1, le=8)
    nstlist: int = Field(default=20, ge=1, le=500)
    verlet_buffer_tolerance: float = Field(default=0.0005, gt=0.0, le=0.1)
    tau_t: float = Field(default=1.0, gt=0.0, le=20.0)
    compressibility: float = Field(default=4.5e-5, gt=0.0)
    tau_p: float = Field(default=5.0, gt=0.0, le=50.0)
    pressure_bar: float = Field(default=1.0, gt=0.0)

    orca_nprocs: int = Field(default=8, ge=1, le=128)
    orca_maxcore_mb: int = Field(default=2000, ge=256, le=65536)
    bcc_scfconv: str = Field(default="1.d-10", min_length=1)
    bcc_grms_tol: float = Field(default=0.0005, gt=0.0)

    pbc_center: str = Field(default="Protein", min_length=1)
    pbc_extract: str = Field(default="COMPLEX", min_length=1)
    minim_flags: str | None = None
    eq_flags: str | None = None
    prod_flags: str | None = None

    @model_validator(mode="after")
    def _validate_md_physics(self) -> MdConfig:
        if not self.hmr and self.dt_ps > MAX_NON_HMR_TIMESTEP_PS:
            raise ValueError(
                f"dt_ps={self.dt_ps} exceeds {MAX_NON_HMR_TIMESTEP_PS} ps without HMR enabled"
            )
        if self.chunk_size_ns > self.total_time_ns:
            raise ValueError(
                f"chunk_size_ns ({self.chunk_size_ns}) cannot exceed total_time_ns ({self.total_time_ns})"
            )
        if any(fc <= 0.0 for fc in self.restraint_forces):
            raise ValueError(
                f"restraint_forces must contain strictly positive force constants, got {self.restraint_forces}"
            )
        return self

    def effective_disp_corr(self, *, is_membrane: bool) -> Literal["no", "EnerPres"]:
        """Enforces DispCorr=no for membrane bilayers and EnerPres for aqueous systems."""
        return "no" if is_membrane else "EnerPres"

    def effective_gmx_flags(self, conditions: ConditionsConfig) -> tuple[str, str, str]:
        """Returns (minim_flags, eq_flags, prod_flags) derived safely from water model."""
        minim = self.minim_flags if self.minim_flags is not None else GMX_MINIM_FLAGS_DEFAULT
        default_gpu = conditions.default_gmx_gpu_flags
        eq = self.eq_flags if self.eq_flags is not None else default_gpu
        prod = self.prod_flags if self.prod_flags is not None else default_gpu
        return minim, eq, prod


class PlateauDetectionConfig(BaseModel):
    """Equilibrium plateau detection parameters for post-MD trajectory analysis."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    paradigm: Literal["adaptive_zscore", "macro_step", "running_range", "inverted_vel"] = (
        "adaptive_zscore"
    )
    smoothing_tau_ns: float = Field(default=0.5, gt=0.0)
    significance_z_crit: float = Field(default=2.0, gt=0.0)
    dilation_buffer_ns: float = Field(default=0.4, ge=0.0)
    min_dwell_ns: float = Field(default=5.0, gt=0.0)
    enforce_cluster_continuity: bool = True


class AnalysisConfig(BaseModel):
    """Unified post-MD sampling, MM-PBSA/GBSA solvation, contact metrics, and clustering."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    start_ns: float = Field(default=1.0, ge=0.0)
    sample_interval_ps: float = Field(default=500.0, gt=0.0)
    mmpbsa_method: Literal["auto", "gb", "pb"] = "auto"
    per_residue_decomp: bool = False

    gb_model: Literal[1, 2, 5, 7, 8] = 2
    pb_fillratio: float = Field(default=1.25, gt=0.0)
    pb_radii: Literal["mbondi", "mbondi2", "mbondi3", "bondi", "parse"] = "mbondi3"
    emem: float = Field(default=7.0, gt=0.0)
    indi: float = Field(default=4.0, gt=0.0)

    heavy_cutoff: float = Field(default=3.5, gt=0.0)
    hyd_cutoff: float = Field(default=4.0, gt=0.0)
    pol_cutoff: float = Field(default=3.4, gt=0.0)

    align_group: str = Field(default="Backbone", min_length=1)
    cluster_group: str = Field(default="Ligand", min_length=1)
    dim_reduction: Literal["tica", "pca"] = "tica"
    algorithm: Literal["hdbscan", "hierarchical", "auto_kmeans", "kmeans"] = "auto_kmeans"
    rmsd_cutoff: float = Field(default=1.5, gt=0.0)
    tica_lag_ns: float = Field(default=2.0, gt=0.0)
    variance_cutoff: float = Field(default=0.85, gt=0.0, le=1.0)
    n_clusters: int = Field(default=3, ge=1, le=50)
    pocket_radius: float = Field(default=5.0, gt=0.0)
    min_cluster_population: float = Field(default=5.0, ge=0.0, le=100.0)
    auto_promote: bool = False
    plateau_detection: PlateauDetectionConfig = Field(default_factory=PlateauDetectionConfig)

    def effective_mmpbsa_method(self, *, is_membrane: bool) -> Literal["gb", "pb"]:
        """Resolves 'auto' to PB for membrane systems and GB for aqueous systems."""
        if self.mmpbsa_method != "auto":
            return self.mmpbsa_method
        return "pb" if is_membrane else "gb"


class ProjectConfig(BaseModel):
    """Top-level scientific campaign configuration (project.yaml)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    project_id: str = Field(min_length=1)
    db_url: str | None = None
    conditions: ConditionsConfig = Field(default_factory=ConditionsConfig)
    prep: PrepConfig = Field(default_factory=PrepConfig)
    docking: DockingConfig = Field(default_factory=DockingConfig)
    prime_mmgbsa: PrimeMmgbsaConfig = Field(default_factory=PrimeMmgbsaConfig)
    md: MdConfig = Field(default_factory=MdConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)

    @field_validator("project_id")
    @classmethod
    def _check_project_id(cls, value: str) -> str:
        return _validate_identifier(value, "project_id")

    @field_validator("db_url")
    @classmethod
    def _check_db_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("db_url must be non-empty when provided")
        if not cleaned.startswith(("sqlite:", "postgresql://", "postgresql+")):
            raise ValueError(
                "db_url must use a supported dialect ('sqlite:...' or 'postgresql[+driver]://...')"
            )
        return cleaned

    def to_concise_yaml_dict(self) -> ConciseProjectDict:
        """Emits the clean, human-editable campaign project.yaml without junk or duplicated keys."""
        out: ConciseProjectDict = {
            "project_id": self.project_id,
            "conditions": {
                "ph": self.conditions.ph,
                "salt_conc": self.conditions.salt_conc,
                "temperature_k": self.conditions.temperature_k,
                "water": self.conditions.water,
            },
            "docking": {
                "search_mode": self.docking.search_mode,
                "scoring": self.docking.scoring,
                "num_modes": self.docking.num_modes,
                "energy_range": self.docking.energy_range,
                "epik_penalties": self.docking.epik_penalties,
                "autobox_add": self.docking.autobox_add,
            },
            "prime_mmgbsa": {
                "top_n": self.prime_mmgbsa.top_n,
                "poses_per_substance": self.prime_mmgbsa.poses_per_substance,
                "job_type": self.prime_mmgbsa.job_type,
            },
            "md": {
                "total_time_ns": self.md.total_time_ns,
                "chunk_size_ns": self.md.chunk_size_ns,
                "replicates": self.md.replicates,
                "ligand_charges": self.md.ligand_charges,
            },
            "analysis": {
                "start_ns": self.analysis.start_ns,
                "sample_interval_ps": self.analysis.sample_interval_ps,
                "mmpbsa_method": self.analysis.mmpbsa_method,
                "per_residue_decomp": self.analysis.per_residue_decomp,
            },
        }
        if self.db_url is not None:
            out["db_url"] = self.db_url
        return out
