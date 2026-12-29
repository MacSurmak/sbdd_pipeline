"""EngineAdapters for GROMACS GPU equilibration and atomic production MD chunks."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sbdd.domain.errors import OrchestrationError
from sbdd.orchestration.contracts import CommandSpec, ResourceSpec, StageName
from sbdd.orchestration.registry import EngineAdapter, EngineRegistry

GROMACS_EQUIL_ENGINE_NAME: Final[str] = "gromacs_equil"
GROMACS_PROD_ENGINE_NAME: Final[str] = "gromacs_prod"
_EQUIL_WORKER_MODULE: Final[str] = "sbdd.engines.gromacs.equilibrate"
_PROD_WORKER_MODULE: Final[str] = "sbdd.engines.gromacs.prod_chunk"
_DEFAULT_MD_CPUS: Final[int] = 6
_DEFAULT_MD_GPU_SHARDS: Final[int] = 3
_DEFAULT_MD_MEM_GB: Final[int] = 16
_EQUIL_WALLTIME_MIN: Final[int] = 720
_PROD_WALLTIME_MIN: Final[int] = 1440
_EQUIL_TIMEOUT_S: Final[int] = 43200
_PROD_TIMEOUT_S: Final[int] = 86400


def _assert_safe_water_gpu_flags(water: Literal["opc", "opc3"], flags: str, label: str) -> None:
    if water == "opc" and "-update gpu" in " ".join(flags.split()):
        raise ValueError(
            f"Unsafe GROMACS {label}: '-update gpu' is forbidden for 4-site OPC water "
            "(virtual sites require CPU update)."
        )


class GromacsMdpParams(BaseModel):
    """Serializable physics parameters for generating system `.mdp` files on the compute node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_membrane: bool
    temperature: float = Field(gt=0.0, le=600.0)
    chunk_ns: float = Field(gt=0.0)
    dt_ps: str = Field(min_length=1)
    nstlist: int = Field(ge=1)
    verlet_buffer_tol: str = Field(min_length=1)
    tau_t: str = Field(min_length=1)
    compressibility_val: str = Field(min_length=1)
    tau_p: str = Field(min_length=1)
    disp_corr_val: Literal["no", "EnerPres"]
    lincs_order: int = Field(ge=4, le=12)
    lincs_iter: int = Field(ge=1, le=8)
    restraint_forces: tuple[int, ...] = Field(min_length=1)
    prod_restraints_fc: str = "0"
    pressure_bar: float = Field(default=1.0, gt=0.0, le=1000.0)


class GromacsEquilTaskConfig(BaseModel):
    """Validated task configuration for multi-stage GROMACS GPU equilibration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sys_name: str = Field(min_length=1, max_length=128)
    water: Literal["opc", "opc3"] = "opc"
    cpus: int = Field(default=_DEFAULT_MD_CPUS, ge=1, le=64)
    gpu_shards: int = Field(default=_DEFAULT_MD_GPU_SHARDS, ge=0, le=12)
    posre_count: int = Field(ge=1)
    minim_flags: str = Field(min_length=1)
    eq_flags: str = Field(min_length=1)
    maxwarn: int = Field(default=0, ge=0)
    mdp_params: GromacsMdpParams

    @model_validator(mode="after")
    def _validate_gpu_flags(self) -> GromacsEquilTaskConfig:
        _assert_safe_water_gpu_flags(self.water, self.minim_flags, "minim_flags")
        _assert_safe_water_gpu_flags(self.water, self.eq_flags, "eq_flags")
        return self


class GromacsProdChunkTaskConfig(BaseModel):
    """Validated task configuration for one atomic GROMACS GPU production chunk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sys_name: str = Field(min_length=1, max_length=128)
    water: Literal["opc", "opc3"] = "opc"
    chunk_ns: float = Field(gt=0.0)
    chunk_idx: int = Field(ge=1)
    cpus: int = Field(default=_DEFAULT_MD_CPUS, ge=1, le=64)
    gpu_shards: int = Field(default=_DEFAULT_MD_GPU_SHARDS, ge=0, le=12)
    posre_count: int = Field(ge=1)
    prod_flags: str = Field(min_length=1)
    maxwarn: int = Field(default=0, ge=0)
    mdp_params: GromacsMdpParams
    out_meta: str = "prod_chunk_meta.json"

    @model_validator(mode="after")
    def _validate_gpu_flags(self) -> GromacsProdChunkTaskConfig:
        _assert_safe_water_gpu_flags(self.water, self.prod_flags, "prod_flags")
        return self


def _resolve_gpu_allocation(gpu_shards: int) -> tuple[int, int]:
    """Maps `gpu_shards` (`0` = exclusive whole GPU, `> 0` = MPS shard count) to `(gpus, gpu_shards)`."""
    if gpu_shards == 0:
        return 1, 0
    return 0, gpu_shards


def _require_input(staged_inputs: dict[str, Path], key: str, engine: str) -> Path:
    if key not in staged_inputs:
        raise OrchestrationError(
            f"Engine {engine!r} requires staged input {key!r}; got {sorted(staged_inputs)}"
        )
    return staged_inputs[key]


def _require_output_file(work_dir: Path, rel_name: str, engine: str) -> Path:
    candidate = (work_dir / rel_name).resolve()
    if not candidate.is_file() or candidate.stat().st_size == 0:
        raise OrchestrationError(
            f"Engine {engine!r} failed to produce non-empty output {rel_name!r} in {work_dir}."
        )
    return candidate


class GromacsEquilAdapter(EngineAdapter):
    """GPU GROMACS multi-stage equilibration adapter (EM -> NVT -> NPT relax -> NPT equil)."""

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
        return "md_run"

    @property
    def engine_name(self) -> str:
        return GROMACS_EQUIL_ENGINE_NAME

    def config_schema(self) -> type[BaseModel]:
        return GromacsEquilTaskConfig

    def default_resources(self) -> ResourceSpec:
        gpus, shards = _resolve_gpu_allocation(_DEFAULT_MD_GPU_SHARDS)
        return ResourceSpec(
            cpus=_DEFAULT_MD_CPUS,
            gpus=gpus,
            gpu_shards=shards,
            mem_gb=_DEFAULT_MD_MEM_GB,
            walltime_minutes=_EQUIL_WALLTIME_MIN,
            requeue=True,
        )

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del work_dir
        cfg = GromacsEquilTaskConfig.model_validate(config.model_dump())
        in_gro = _require_input(staged_inputs, "input_gro", self.engine_name)
        topol = _require_input(staged_inputs, "topol", self.engine_name)
        ndx = _require_input(staged_inputs, "ndx", self.engine_name)
        posre_paths = [
            str(_require_input(staged_inputs, f"posre_{i}", self.engine_name))
            for i in range(cfg.posre_count)
        ]
        argv = (
            self._python_bin,
            "-m",
            _EQUIL_WORKER_MODULE,
            "--input_gro",
            str(in_gro),
            "--topol",
            str(topol),
            "--ndx",
            str(ndx),
            "--cpus",
            str(cfg.cpus),
            "--posre_files",
            *posre_paths,
            "--sys_name",
            cfg.sys_name,
            f"--minim_flags={cfg.minim_flags}",
            f"--eq_flags={cfg.eq_flags}",
            "--maxwarn",
            str(cfg.maxwarn),
            "--gmx_bin",
            self._gromacs_bin,
            "--mdp_params_json",
            cfg.mdp_params.model_dump_json(),
        )
        gpus, shards = _resolve_gpu_allocation(cfg.gpu_shards)
        return CommandSpec(
            argv=argv,
            timeout_seconds=_EQUIL_TIMEOUT_S,
            resources=ResourceSpec(
                cpus=cfg.cpus,
                gpus=gpus,
                gpu_shards=shards,
                mem_gb=_DEFAULT_MD_MEM_GB,
                walltime_minutes=_EQUIL_WALLTIME_MIN,
                requeue=True,
            ),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        outputs = {
            "eq_final_gro": _require_output_file(work_dir, "eq_final.gro", self.engine_name),
            "eq_final_cpt": _require_output_file(work_dir, "eq_final.cpt", self.engine_name),
            "eq_final_tpr": _require_output_file(work_dir, "eq_final.tpr", self.engine_name),
            "grompp_audit": _require_output_file(
                work_dir, "grompp_audit.jsonl", self.engine_name
            ),
        }
        return outputs, {"equilibrated": True}


class GromacsProdChunkAdapter(EngineAdapter):
    """GPU GROMACS atomic production MD chunk adapter (`chunk_idx = 1..N`)."""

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
        return "md_run"

    @property
    def engine_name(self) -> str:
        return GROMACS_PROD_ENGINE_NAME

    def config_schema(self) -> type[BaseModel]:
        return GromacsProdChunkTaskConfig

    def default_resources(self) -> ResourceSpec:
        gpus, shards = _resolve_gpu_allocation(_DEFAULT_MD_GPU_SHARDS)
        return ResourceSpec(
            cpus=_DEFAULT_MD_CPUS,
            gpus=gpus,
            gpu_shards=shards,
            mem_gb=_DEFAULT_MD_MEM_GB,
            walltime_minutes=_PROD_WALLTIME_MIN,
            requeue=True,
        )

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del work_dir
        cfg = GromacsProdChunkTaskConfig.model_validate(config.model_dump())
        prev_gro = _require_input(staged_inputs, "prev_gro", self.engine_name)
        prev_cpt = _require_input(staged_inputs, "prev_cpt", self.engine_name)
        prev_tpr = _require_input(staged_inputs, "prev_tpr", self.engine_name)
        topol = _require_input(staged_inputs, "topol", self.engine_name)
        ndx = _require_input(staged_inputs, "ndx", self.engine_name)
        posre_paths = [
            str(_require_input(staged_inputs, f"posre_{i}", self.engine_name))
            for i in range(cfg.posre_count)
        ]
        argv = (
            self._python_bin,
            "-m",
            _PROD_WORKER_MODULE,
            "--prev_gro",
            str(prev_gro),
            "--prev_cpt",
            str(prev_cpt),
            "--prev_tpr",
            str(prev_tpr),
            "--topol",
            str(topol),
            "--ndx",
            str(ndx),
            "--chunk_ns",
            str(cfg.chunk_ns),
            "--chunk_idx",
            str(cfg.chunk_idx),
            "--cpus",
            str(cfg.cpus),
            "--posre_files",
            *posre_paths,
            "--sys_name",
            cfg.sys_name,
            f"--prod_flags={cfg.prod_flags}",
            "--maxwarn",
            str(cfg.maxwarn),
            "--gmx_bin",
            self._gromacs_bin,
            "--mdp_params_json",
            cfg.mdp_params.model_dump_json(),
            "--out_meta",
            cfg.out_meta,
        )
        gpus, shards = _resolve_gpu_allocation(cfg.gpu_shards)
        return CommandSpec(
            argv=argv,
            timeout_seconds=_PROD_TIMEOUT_S,
            resources=ResourceSpec(
                cpus=cfg.cpus,
                gpus=gpus,
                gpu_shards=shards,
                mem_gb=_DEFAULT_MD_MEM_GB,
                walltime_minutes=_PROD_WALLTIME_MIN,
                requeue=True,
            ),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        meta_path = _require_output_file(work_dir, "prod_chunk_meta.json", self.engine_name)
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(raw_meta, dict):
            raise OrchestrationError(f"Invalid prod_chunk_meta.json in {meta_path}")
        xtc_name = str(raw_meta.get("xtc_filename", ""))
        chunk_idx = int(raw_meta.get("chunk_idx", 0))
        outputs = {
            "out_gro": _require_output_file(work_dir, "out.gro", self.engine_name),
            "out_cpt": _require_output_file(work_dir, "out.cpt", self.engine_name),
            "out_tpr": _require_output_file(work_dir, "out.tpr", self.engine_name),
            "sys_ref_tpr": _require_output_file(work_dir, "sys_ref.tpr", self.engine_name),
            "xtc": _require_output_file(work_dir, xtc_name, self.engine_name),
            "meta": meta_path,
        }
        audit_path = work_dir / "grompp_audit.jsonl"
        if chunk_idx == 1:
            outputs["grompp_audit"] = _require_output_file(
                work_dir, "grompp_audit.jsonl", self.engine_name
            )
        elif audit_path.is_file() and audit_path.stat().st_size > 0:
            outputs["grompp_audit"] = audit_path
        metrics: dict[str, float | int | str | bool] = {
            "chunk_idx": chunk_idx,
            "chunk_ns": float(raw_meta.get("chunk_ns", 0.0)),
        }
        ns_val = raw_meta.get("ns_per_day")
        if isinstance(ns_val, (int, float)):
            metrics["ns_per_day"] = float(ns_val)
        return outputs, metrics


def register_gromacs_adapters(
    registry: EngineRegistry,
    *,
    gromacs_bin: str = "gmx",
    python_bin: str | None = None,
) -> None:
    """Registers GROMACS GPU equilibration and production chunk adapters into `registry`."""
    registry.register(
        GromacsEquilAdapter(gromacs_bin=gromacs_bin, python_bin=python_bin)
    )
    registry.register(
        GromacsProdChunkAdapter(gromacs_bin=gromacs_bin, python_bin=python_bin)
    )
