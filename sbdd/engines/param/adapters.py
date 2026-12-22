"""EngineAdapter for node-local ligand parametrization (ORCA RESP / AshGC / AM1-BCC)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sbdd.domain.chem.constants import SAFE_PREFIXES
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.param.worker import validate_param_combination
from sbdd.orchestration.contracts import CommandSpec, ResourceSpec, StageName
from sbdd.orchestration.registry import EngineAdapter, EngineRegistry

LIGAND_PARAM_ENGINE_NAME: Final[str] = "ligand_param"
_PARAM_WORKER_MODULE: Final[str] = "sbdd.engines.param.worker"
_RESP_TIMEOUT_S: Final[int] = 86400
_FAST_TIMEOUT_S: Final[int] = 7200
_RESP_WALLTIME_MIN: Final[int] = 1440
_FAST_WALLTIME_MIN: Final[int] = 120
_FAST_CPUS: Final[int] = 4
_FAST_MEM_GB: Final[int] = 8
_MB_PER_GB: Final[int] = 1024
_ORCA_MEM_OVERHEAD_GB: Final[int] = 4


class LigandParamTaskConfig(BaseModel):
    """Validated task configuration for parametrizing a single SubstanceState."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    state_hash: str = Field(min_length=4, max_length=64)
    mol_id: str = Field(min_length=1, max_length=128)
    res_name: str = Field(min_length=1, max_length=8)
    formal_charge: int
    forcefield: Literal["openff-2.3.0", "openff-2.2.1", "gaff2", "gaff"] = "openff-2.3.0"
    charge_method: Literal["resp", "ashgc", "bcc"] = "resp"
    atom_type_prefix: str = Field(default="1", min_length=1, max_length=1)
    orca_nprocs: int = Field(default=8, ge=1, le=128)
    orca_maxcore_mb: int = Field(default=2000, ge=256, le=65536)
    bcc_scfconv: str = Field(default="1.d-10", min_length=1)
    bcc_grms_tol: float = Field(default=0.0005, gt=0.0)
    out_mol2: str = "ligand.mol2"
    out_frcmod: str = "ligand.frcmod"
    out_meta: str = "param_meta.json"

    @model_validator(mode="after")
    def _validate_method_and_prefix(self) -> LigandParamTaskConfig:
        validate_param_combination(self.forcefield, self.charge_method)
        if self.atom_type_prefix not in SAFE_PREFIXES:
            raise ValueError(
                f"Invalid atom_type_prefix {self.atom_type_prefix!r}; must be in {SAFE_PREFIXES!r}"
            )
        return self


def _require_input(staged_inputs: dict[str, Path], key: str) -> Path:
    if key not in staged_inputs:
        raise OrchestrationError(
            f"Engine {LIGAND_PARAM_ENGINE_NAME!r} requires staged input {key!r}; "
            f"got {sorted(staged_inputs)}"
        )
    return staged_inputs[key]


def _require_output_file(work_dir: Path, rel_name: str) -> Path:
    candidate = (work_dir / rel_name).resolve()
    if not candidate.is_file() or candidate.stat().st_size == 0:
        raise OrchestrationError(
            f"Engine {LIGAND_PARAM_ENGINE_NAME!r} failed to produce non-empty "
            f"output {rel_name!r} in {work_dir}."
        )
    return candidate


def resources_for_param_config(cfg: LigandParamTaskConfig) -> ResourceSpec:
    """Computes CPU-only Slurm resources for a validated `LigandParamTaskConfig`."""
    if cfg.charge_method == "resp":
        mem_gb = max(
            _FAST_MEM_GB,
            (cfg.orca_nprocs * cfg.orca_maxcore_mb) // _MB_PER_GB
            + _ORCA_MEM_OVERHEAD_GB,
        )
        return ResourceSpec(
            cpus=cfg.orca_nprocs,
            gpus=0,
            mem_gb=mem_gb,
            walltime_minutes=_RESP_WALLTIME_MIN,
        )
    return ResourceSpec(
        cpus=_FAST_CPUS,
        gpus=0,
        mem_gb=_FAST_MEM_GB,
        walltime_minutes=_FAST_WALLTIME_MIN,
    )


class LigandParamAdapter(EngineAdapter):
    """CPU-only ligand parametrization adapter (ORCA 6 RESP, OpenFF AshGC/BCC, GAFF2)."""

    def __init__(
        self,
        *,
        orca_bin: str = "/opt/containers/bin/orca",
        python_bin: str | None = None,
    ) -> None:
        resolved_orca = orca_bin.strip()
        if not resolved_orca:
            raise OrchestrationError("orca_bin must be a non-empty executable path.")
        resolved_python = python_bin.strip() if python_bin is not None else sys.executable
        if not resolved_python:
            raise OrchestrationError("python_bin must be a non-empty executable path.")
        self._orca_bin = resolved_orca
        self._python_bin = resolved_python

    @property
    def stage(self) -> StageName:
        return "param"

    @property
    def engine_name(self) -> str:
        return LIGAND_PARAM_ENGINE_NAME

    def config_schema(self) -> type[BaseModel]:
        return LigandParamTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(
            cpus=_FAST_CPUS,
            gpus=0,
            mem_gb=_FAST_MEM_GB,
            walltime_minutes=_FAST_WALLTIME_MIN,
        )

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del work_dir
        cfg = LigandParamTaskConfig.model_validate(config.model_dump())
        in_sdf = _require_input(staged_inputs, "ligand_sdf")
        timeout_s = _RESP_TIMEOUT_S if cfg.charge_method == "resp" else _FAST_TIMEOUT_S
        return CommandSpec(
            argv=(
                self._python_bin,
                "-m",
                _PARAM_WORKER_MODULE,
                "--sdf",
                str(in_sdf),
                "--state_hash",
                cfg.state_hash,
                "--mol_id",
                cfg.mol_id,
                "--res_name",
                cfg.res_name,
                "--charge",
                str(cfg.formal_charge),
                "--forcefield",
                cfg.forcefield,
                "--charge_method",
                cfg.charge_method,
                "--prefix",
                cfg.atom_type_prefix,
                "--orca_nprocs",
                str(cfg.orca_nprocs),
                "--orca_maxcore_mb",
                str(cfg.orca_maxcore_mb),
                "--orca_bin",
                self._orca_bin,
                "--bcc_scfconv",
                cfg.bcc_scfconv,
                "--bcc_grms_tol",
                str(cfg.bcc_grms_tol),
                "--out_mol2",
                cfg.out_mol2,
                "--out_frcmod",
                cfg.out_frcmod,
                "--out_meta",
                cfg.out_meta,
            ),
            timeout_seconds=timeout_s,
            resources=resources_for_param_config(cfg),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        mol2_path = _require_output_file(work_dir, "ligand.mol2")
        frcmod_path = _require_output_file(work_dir, "ligand.frcmod")
        meta_path = _require_output_file(work_dir, "param_meta.json")

        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        metrics: dict[str, float | int | str | bool] = {
            "state_hash": str(raw_meta["state_hash"]),
            "forcefield": str(raw_meta["forcefield"]),
            "charge_method": str(raw_meta["charge_method"]),
            "atom_type_prefix": str(raw_meta["atom_type_prefix"]),
            "formal_charge": int(raw_meta["formal_charge"]),
            "elapsed_s": float(raw_meta["elapsed_s"]),
        }
        outputs: dict[str, Path] = {
            "mol2": mol2_path,
            "frcmod": frcmod_path,
            "param_meta": meta_path,
        }
        charges_crg = (work_dir / "05_resp" / "charges.crg").resolve()
        if charges_crg.is_file() and charges_crg.stat().st_size > 0:
            outputs["charges_crg"] = charges_crg
        refined_sdf = (work_dir / "03_refine" / "refined.sdf").resolve()
        if refined_sdf.is_file() and refined_sdf.stat().st_size > 0:
            outputs["refined_sdf"] = refined_sdf
        return outputs, metrics


def register_param_adapters(
    registry: EngineRegistry,
    *,
    orca_bin: str = "/opt/containers/bin/orca",
    python_bin: str | None = None,
) -> None:
    """Registers the ligand parametrization EngineAdapter on `registry`."""
    registry.register(LigandParamAdapter(orca_bin=orca_bin, python_bin=python_bin))
