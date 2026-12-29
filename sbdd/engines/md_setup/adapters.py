"""EngineAdapter for node-local MD system setup (AMBER tLEaP + Packmol + Spectral HMR + GROMACS)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from sbdd.config.project import EQUIL_RESTRAINT_LADDER_KJ
from sbdd.domain.errors import OrchestrationError
from sbdd.orchestration.contracts import CommandSpec, ResourceSpec, StageName
from sbdd.orchestration.registry import (
    EngineAdapter,
    EngineRegistry,
    require_input_path,
    require_output_file,
)

MD_SETUP_ENGINE_NAME: Final[str] = "amber_gromacs"
_MD_SETUP_WORKER_MODULE: Final[str] = "sbdd.engines.md_setup.worker"
_SOLUBLE_CPUS: Final[int] = 4
_SOLUBLE_MEM_GB: Final[int] = 8
_SOLUBLE_WALLTIME_MIN: Final[int] = 120
_MEMBRANE_CPUS: Final[int] = 8
_MEMBRANE_MEM_GB: Final[int] = 16
_MEMBRANE_WALLTIME_MIN: Final[int] = 360
_SOLUBLE_TIMEOUT_S: Final[int] = 7200
_MEMBRANE_TIMEOUT_S: Final[int] = 21600


class MdSetupTaskConfig(BaseModel):
    """Validated task configuration for assembling one GROMACS MD system."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    system_id: str = Field(min_length=1, max_length=128)
    has_ligand: bool = False
    has_ligand_template: bool = False
    lig_resname: str | None = None
    ion_resnames: tuple[str, ...] = ()
    cofactor_resnames: tuple[str, ...] = ()
    mol2_count: int = Field(default=0, ge=0)
    frcmod_count: int = Field(default=0, ge=0)

    water_leaprc: str = Field(default="leaprc.water.opc", min_length=1)
    water_box: str = Field(default="OPCBOX", min_length=1)
    box_type: Literal["oct", "cubic", "dodecahedron"] = "oct"
    box_padding: float = Field(default=10.0, gt=0.0, le=50.0)
    ss_cutoff: float = Field(default=3.0, gt=0.0, le=10.0)
    salt_conc: float = Field(default=0.15, ge=0.0, le=5.0)
    protein_ff: str = Field(default="leaprc.protein.ff19SB", min_length=1)
    gaff_ff: str = Field(default="leaprc.gaff2", min_length=1)
    lipid_ff: str = Field(default="leaprc.lipid21", min_length=1)

    membrane: bool = False
    upper_lipids: str | None = None
    upper_ratio: str | None = None
    lower_lipids: str | None = None
    lower_ratio: str | None = None
    lipid_padding: float = Field(default=10.0, gt=0.0, le=100.0)
    mem_box_padding: float = Field(default=15.0, gt=0.0, le=100.0)
    packmol_nloop: int = Field(default=30, ge=1, le=1000)
    packmol_nloop_all: int = Field(default=100, ge=1, le=5000)

    hmr: bool = True
    hmr_mode: Literal["spectral", "uniform"] = "spectral"
    hmr_mass: float = Field(default=3.0, gt=1.0, le=5.0)
    hmr_min_h_mass: float = Field(default=1.40, gt=1.0, le=3.0)
    hmr_heavy_mass_floor: float = Field(default=6.00, gt=1.0, le=12.0)
    hmr_rayleigh_c_tail: float = Field(default=7.0, gt=0.0, le=20.0)
    hmr_lincs_theta_crit_deg: float = Field(default=20.0, gt=0.0, lt=30.0)
    hmr_resonance_margin: float = Field(default=0.015, gt=0.0, le=0.5)
    hmr_alpha_max: float = Field(default=1.40, gt=0.0, lt=1.732)
    hmr_alpha_ceiling: float = Field(default=1.60, gt=0.0, lt=1.732)
    dt_ps: float = Field(default=0.004, gt=0.0, le=0.005)
    temperature_k: float = Field(default=310.15, gt=0.0, le=600.0)

    declash_cutoff: float = Field(default=0.10, gt=0.0, le=1.0)
    declash_niter: int = Field(default=300, ge=1, le=5000)
    declash_damping: float = Field(default=0.8, gt=0.0, le=1.0)
    declash_max_move: float = Field(default=0.05, gt=0.0, le=1.0)
    declash_jitter: float = Field(default=0.02, ge=0.0, le=0.5)
    declash_tol: float = Field(default=1e-6, gt=0.0, le=1e-1)

    restraints_fc: tuple[float, ...] = EQUIL_RESTRAINT_LADDER_KJ
    prod_restraints_fc: float = Field(default=0.0, ge=0.0)
    prod_restraints_group: str = Field(default="C-alpha", min_length=1)
    out_meta: str = "md_setup_meta.json"

    @model_validator(mode="after")
    def _validate_membrane_and_topology_counts(self) -> MdSetupTaskConfig:
        if self.mol2_count != self.frcmod_count:
            raise ValueError(
                f"mol2_count ({self.mol2_count}) must equal frcmod_count ({self.frcmod_count})"
            )
        if not self.restraints_fc:
            raise ValueError("restraints_fc must contain at least one force constant")
        if self.membrane and (
            not self.upper_lipids
            or not self.upper_ratio
            or not self.lower_lipids
            or not self.lower_ratio
        ):
            raise ValueError(
                "Membrane MD setup requires upper_lipids, upper_ratio, lower_lipids, and lower_ratio"
            )
        return self






class MdSetupMetaPayload(BaseModel):
    """Strict schema for `md_setup_meta.json` emitted by the MD setup worker."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    system_id: str = Field(min_length=1)
    membrane: bool
    hmr_enabled: bool
    gro_filename: str = Field(min_length=1)
    top_filename: str = Field(min_length=1)
    ndx_filename: str = Field(min_length=1)
    dry_prmtop_filename: str = Field(min_length=1)
    dry_top_filename: str = Field(min_length=1)
    hmr_report_filename: str = Field(min_length=1)
    posre_filenames: tuple[str, ...] = Field(default_factory=tuple)


def resources_for_md_setup_config(cfg: MdSetupTaskConfig) -> ResourceSpec:
    """Computes CPU-only Slurm resources for soluble vs membrane MD system setup."""
    if cfg.membrane:
        return ResourceSpec(
            cpus=_MEMBRANE_CPUS,
            gpus=0,
            mem_gb=_MEMBRANE_MEM_GB,
            walltime_minutes=_MEMBRANE_WALLTIME_MIN,
        )
    return ResourceSpec(
        cpus=_SOLUBLE_CPUS,
        gpus=0,
        mem_gb=_SOLUBLE_MEM_GB,
        walltime_minutes=_SOLUBLE_WALLTIME_MIN,
    )


def _append_component_argv(
    argv: list[str],
    staged_inputs: dict[str, Path],
    cfg: MdSetupTaskConfig,
) -> None:
    if cfg.has_ligand:
        argv.extend(["--lig_sdf", str(require_input_path(staged_inputs, "ligand_sdf", MD_SETUP_ENGINE_NAME))])
        if cfg.lig_resname:
            argv.extend(["--lig_resname", cfg.lig_resname])
    if cfg.has_ligand_template:
        argv.extend(
            [
                "--lig_template_sdf",
                str(require_input_path(staged_inputs, "ligand_template_sdf", MD_SETUP_ENGINE_NAME)),
            ]
        )
    if cfg.ion_resnames:
        argv.append("--ion_sdfs")
        argv.extend(
            str(require_input_path(staged_inputs, f"ion_sdf_{i}", MD_SETUP_ENGINE_NAME))
            for i in range(len(cfg.ion_resnames))
        )
        argv.append("--ion_resnames")
        argv.extend(cfg.ion_resnames)
    if cfg.cofactor_resnames:
        argv.append("--cofactor_sdfs")
        argv.extend(
            str(require_input_path(staged_inputs, f"cofactor_sdf_{i}", MD_SETUP_ENGINE_NAME))
            for i in range(len(cfg.cofactor_resnames))
        )
        argv.append("--cofactor_template_sdfs")
        argv.extend(
            str(require_input_path(staged_inputs, f"cofactor_template_sdf_{i}", MD_SETUP_ENGINE_NAME))
            for i in range(len(cfg.cofactor_resnames))
        )
        argv.append("--cofactor_resnames")
        argv.extend(cfg.cofactor_resnames)
    if cfg.mol2_count > 0:
        argv.append("--mol2s")
        argv.extend(
            str(require_input_path(staged_inputs, f"mol2_{i}", MD_SETUP_ENGINE_NAME))
            for i in range(cfg.mol2_count)
        )
        argv.append("--frcmods")
        argv.extend(
            str(require_input_path(staged_inputs, f"frcmod_{i}", MD_SETUP_ENGINE_NAME))
            for i in range(cfg.frcmod_count)
        )


class MdSetupAdapter(EngineAdapter):
    """CPU-only MD system assembly adapter (AMBER tLEaP + Packmol + Spectral HMR + GROMACS)."""

    def __init__(
        self,
        *,
        gromacs_bin: str = "gmx",
        python_bin: str | None = None,
    ) -> None:
        resolved_gmx = gromacs_bin.strip()
        if not resolved_gmx:
            raise OrchestrationError("gromacs_bin must be a non-empty executable path.")
        resolved_python = python_bin.strip() if python_bin is not None else sys.executable
        if not resolved_python:
            raise OrchestrationError("python_bin must be a non-empty executable path.")
        self._gromacs_bin = resolved_gmx
        self._python_bin = resolved_python

    @property
    def stage(self) -> StageName:
        return "md_setup"

    @property
    def engine_name(self) -> str:
        return MD_SETUP_ENGINE_NAME

    def config_schema(self) -> type[BaseModel]:
        return MdSetupTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(
            cpus=_SOLUBLE_CPUS,
            gpus=0,
            mem_gb=_SOLUBLE_MEM_GB,
            walltime_minutes=_SOLUBLE_WALLTIME_MIN,
        )

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del work_dir
        cfg = MdSetupTaskConfig.model_validate(config.model_dump())
        rec_pdb = require_input_path(staged_inputs, "receptor_pdb", MD_SETUP_ENGINE_NAME)
        restraints_str = " ".join(
            str(int(fc)) if float(fc).is_integer() else str(fc)
            for fc in cfg.restraints_fc
        )
        argv: list[str] = [
            self._python_bin,
            "-m",
            _MD_SETUP_WORKER_MODULE,
            "--system_id",
            cfg.system_id,
            "--rec_pdb",
            str(rec_pdb),
            "--water_leaprc",
            cfg.water_leaprc,
            "--water_box",
            cfg.water_box,
            "--box_type",
            cfg.box_type,
            "--box_padding",
            str(cfg.box_padding),
            "--ss_cutoff",
            str(cfg.ss_cutoff),
            "--salt_conc",
            str(cfg.salt_conc),
            "--protein_ff",
            cfg.protein_ff,
            "--gaff_ff",
            cfg.gaff_ff,
            "--lipid_ff",
            cfg.lipid_ff,
            "--restraints_fc",
            restraints_str,
            "--prod_restraints_fc",
            str(cfg.prod_restraints_fc),
            "--prod_restraints_group",
            cfg.prod_restraints_group,
            "--gromacs_bin",
            self._gromacs_bin,
            "--out_meta",
            cfg.out_meta,
            "--dt_ps",
            str(cfg.dt_ps),
            "--temperature_k",
            str(cfg.temperature_k),
            "--declash_cutoff",
            str(cfg.declash_cutoff),
            "--declash_niter",
            str(cfg.declash_niter),
            "--declash_damping",
            str(cfg.declash_damping),
            "--declash_max_move",
            str(cfg.declash_max_move),
            "--declash_jitter",
            str(cfg.declash_jitter),
            "--declash_tol",
            str(cfg.declash_tol),
        ]
        _append_component_argv(argv, staged_inputs, cfg)
        if cfg.membrane:
            argv.extend(
                [
                    "--membrane",
                    "--upper_lipids",
                    str(cfg.upper_lipids),
                    "--upper_ratio",
                    str(cfg.upper_ratio),
                    "--lower_lipids",
                    str(cfg.lower_lipids),
                    "--lower_ratio",
                    str(cfg.lower_ratio),
                    "--lipid_padding",
                    str(cfg.lipid_padding),
                    "--mem_box_padding",
                    str(cfg.mem_box_padding),
                    "--packmol_nloop",
                    str(cfg.packmol_nloop),
                    "--packmol_nloop_all",
                    str(cfg.packmol_nloop_all),
                ]
            )
        if cfg.hmr:
            argv.extend(
                [
                    "--hmr",
                    "--hmr_mode",
                    cfg.hmr_mode,
                    "--hmr_mass",
                    str(cfg.hmr_mass),
                    "--hmr_min_h_mass",
                    str(cfg.hmr_min_h_mass),
                    "--hmr_heavy_mass_floor",
                    str(cfg.hmr_heavy_mass_floor),
                    "--hmr_rayleigh_c_tail",
                    str(cfg.hmr_rayleigh_c_tail),
                    "--hmr_lincs_theta_crit_deg",
                    str(cfg.hmr_lincs_theta_crit_deg),
                    "--hmr_resonance_margin",
                    str(cfg.hmr_resonance_margin),
                    "--hmr_alpha_max",
                    str(cfg.hmr_alpha_max),
                    "--hmr_alpha_ceiling",
                    str(cfg.hmr_alpha_ceiling),
                ]
            )
        timeout_s = _MEMBRANE_TIMEOUT_S if cfg.membrane else _SOLUBLE_TIMEOUT_S
        return CommandSpec(
            argv=tuple(argv),
            timeout_seconds=timeout_s,
            resources=resources_for_md_setup_config(cfg),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        meta_path = require_output_file(work_dir, "md_setup_meta.json", MD_SETUP_ENGINE_NAME)
        try:
            meta = MdSetupMetaPayload.model_validate_json(
                meta_path.read_text(encoding="utf-8")
            )
        except ValidationError as exc:
            raise OrchestrationError(
                f"Invalid md_setup_meta.json payload in {meta_path}: {exc}"
            ) from exc

        outputs: dict[str, Path] = {
            "gro": require_output_file(work_dir, meta.gro_filename, MD_SETUP_ENGINE_NAME),
            "top": require_output_file(work_dir, meta.top_filename, MD_SETUP_ENGINE_NAME),
            "ndx": require_output_file(work_dir, meta.ndx_filename, MD_SETUP_ENGINE_NAME),
            "dry_prmtop": require_output_file(
                work_dir, meta.dry_prmtop_filename, MD_SETUP_ENGINE_NAME
            ),
            "dry_top": require_output_file(
                work_dir, meta.dry_top_filename, MD_SETUP_ENGINE_NAME
            ),
            "hmr_report": require_output_file(
                work_dir, meta.hmr_report_filename, MD_SETUP_ENGINE_NAME
            ),
            "meta": meta_path,
        }
        for fname in meta.posre_filenames:
            p_path = require_output_file(work_dir, fname, MD_SETUP_ENGINE_NAME)
            outputs[f"posre__{p_path.stem}"] = p_path

        metrics: dict[str, float | int | str | bool] = {
            "system_id": meta.system_id,
            "membrane": meta.membrane,
            "hmr_enabled": meta.hmr_enabled,
            "posre_count": len(meta.posre_filenames),
        }
        return outputs, metrics


def register_md_setup_adapters(
    registry: EngineRegistry,
    *,
    gromacs_bin: str = "gmx",
    python_bin: str | None = None,
) -> None:
    """Registers the AMBER/Membrane/GROMACS MD system setup adapter into `registry`."""
    registry.register(
        MdSetupAdapter(gromacs_bin=gromacs_bin, python_bin=python_bin)
    )
