"""EngineAdapter and strict 104-column CSV parser for CPU-only ADMET-AI 2.0.1."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from sbdd.domain.chem.descriptors import (
    ADMET_AI_ALL_COLUMNS,
    ADMET_AI_ENGINE_NAME,
)
from sbdd.domain.errors import OrchestrationError
from sbdd.orchestration.contracts import CommandSpec, ResourceSpec, StageName
from sbdd.orchestration.registry import EngineAdapter, EngineRegistry

_ADMET_WORKER_MODULE: Final[str] = "sbdd.engines.admet.worker"
_DEFAULT_ADMET_TIMEOUT_S: Final[int] = 14400
_DEFAULT_ADMET_CPUS: Final[int] = 4
_DEFAULT_ADMET_MEM_GB: Final[int] = 8
_DEFAULT_ADMET_WALLTIME_MIN: Final[int] = 180


class AdmetAiTaskConfig(BaseModel):
    """Validated task configuration for a single CPU ADMET-AI batch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_size: int = Field(default=100, ge=1, le=5000)
    num_workers: int = Field(default=0, ge=0, le=32)
    cpus: int = Field(default=_DEFAULT_ADMET_CPUS, ge=1, le=64)
    mem_gb: int = Field(default=_DEFAULT_ADMET_MEM_GB, ge=2, le=256)
    out_csv: str = "admet_predictions.csv"
    out_meta: str = "admet_meta.json"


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


def parse_admet_predictions_csv(csv_path: Path) -> list[tuple[int, str, dict[str, float]]]:
    """
    Parses a canonical ADMET-AI batch output CSV into `(substance_id, inchikey, sql_values)`
    tuples with all 104 finite float columns mapped to `SubstanceAdmet` SQL names.
    """
    resolved = csv_path.expanduser().resolve()
    if not resolved.is_file() or resolved.stat().st_size == 0:
        raise OrchestrationError(f"ADMET predictions CSV missing or empty: {resolved}")

    parsed: list[tuple[int, str, dict[str, float]]] = []
    with resolved.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise OrchestrationError(f"ADMET predictions CSV has no header: {resolved}")
        header_set = set(reader.fieldnames)
        missing = [
            col
            for col in ("substance_id", "inchikey", *(c for c, _ in ADMET_AI_ALL_COLUMNS))
            if col not in header_set
        ]
        if missing:
            raise OrchestrationError(
                f"ADMET predictions CSV missing {len(missing)} required column(s): "
                f"{missing[:5]}"
            )
        for idx, row in enumerate(reader, start=1):
            sub_id_raw = (row["substance_id"] or "").strip()
            ik = (row["inchikey"] or "").strip()
            if not sub_id_raw or not ik:
                raise OrchestrationError(
                    f"ADMET predictions CSV row #{idx} has empty substance_id/inchikey."
                )
            sql_vals: dict[str, float] = {}
            for csv_col, sql_col in ADMET_AI_ALL_COLUMNS:
                raw_val = (row[csv_col] or "").strip()
                if not raw_val:
                    raise OrchestrationError(
                        f"ADMET predictions CSV row #{idx} ({ik}) missing value for {csv_col!r}."
                    )
                fval = float(raw_val)
                if not math.isfinite(fval):
                    raise OrchestrationError(
                        f"ADMET predictions CSV row #{idx} ({ik}) has non-finite {csv_col!r}={fval!r}."
                    )
                sql_vals[sql_col] = fval
            parsed.append((int(sub_id_raw), ik, sql_vals))

    if not parsed:
        raise OrchestrationError(f"ADMET predictions CSV contains zero rows: {resolved}")
    return parsed


class AdmetAiAdapter(EngineAdapter):
    """CPU-only ADMET-AI 2.0.1 adapter running directly inside `sbdd_cluster_env` (`gpus=0`)."""

    def __init__(self, *, python_bin: str | None = None) -> None:
        resolved_python = python_bin.strip() if python_bin is not None else sys.executable
        if not resolved_python:
            raise OrchestrationError("python_bin must be a non-empty executable path.")
        self._python_bin = resolved_python

    @property
    def stage(self) -> StageName:
        return "profiling"

    @property
    def engine_name(self) -> str:
        return ADMET_AI_ENGINE_NAME

    def config_schema(self) -> type[BaseModel]:
        return AdmetAiTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(
            cpus=_DEFAULT_ADMET_CPUS,
            mem_gb=_DEFAULT_ADMET_MEM_GB,
            gpus=0,
            walltime_minutes=_DEFAULT_ADMET_WALLTIME_MIN,
        )

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del work_dir
        cfg = AdmetAiTaskConfig.model_validate(config.model_dump())
        input_csv = _require_input(staged_inputs, "input_csv", self.engine_name)
        argv = (
            self._python_bin,
            "-m",
            _ADMET_WORKER_MODULE,
            "--input",
            str(input_csv),
            "--output",
            cfg.out_csv,
            "--meta",
            cfg.out_meta,
            "--chunk-size",
            str(cfg.chunk_size),
            "--num-workers",
            str(cfg.num_workers),
        )
        res = ResourceSpec(
            cpus=cfg.cpus,
            mem_gb=cfg.mem_gb,
            gpus=0,
            walltime_minutes=_DEFAULT_ADMET_WALLTIME_MIN,
        )
        return CommandSpec(
            argv=argv,
            timeout_seconds=_DEFAULT_ADMET_TIMEOUT_S,
            resources=res,
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        out_csv = _require_output_file(work_dir, "admet_predictions.csv", self.engine_name)
        out_meta = _require_output_file(work_dir, "admet_meta.json", self.engine_name)
        parsed = parse_admet_predictions_csv(out_csv)
        meta_obj = json.loads(out_meta.read_text(encoding="utf-8"))
        model_ver = str(meta_obj["model_version"]) if "model_version" in meta_obj else "unknown"
        return (
            {"admet_csv": out_csv, "admet_meta": out_meta},
            {
                "molecule_count": len(parsed),
                "endpoint_count": len(ADMET_AI_ALL_COLUMNS),
                "model_version": model_ver,
            },
        )


def register_admet_adapters(
    registry: EngineRegistry,
    *,
    python_bin: str | None = None,
) -> None:
    """Registers the CPU-only ADMET-AI adapter in an EngineRegistry."""
    registry.register(AdmetAiAdapter(python_bin=python_bin))
