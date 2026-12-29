"""EngineAdapters for post-MD trajectory cleaning (GROMACS trjconv) and stability metrics."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sbdd.domain.errors import OrchestrationError
from sbdd.engines.analysis.metrics import MdMetricsSummaryPayload
from sbdd.orchestration.contracts import CommandSpec, ResourceSpec, StageName
from sbdd.orchestration.registry import (
    EngineAdapter,
    EngineRegistry,
    require_input_path,
    require_output_file,
)

GROMACS_TRJCONV_ENGINE_NAME: Final[str] = "gromacs_trjconv"
MD_METRICS_ENGINE_NAME: Final[str] = "md_metrics"
_TRJCONV_WORKER_MODULE: Final[str] = "sbdd.engines.gromacs.trjconv"
_METRICS_WORKER_MODULE: Final[str] = "sbdd.engines.analysis.metrics"
_ANALYSIS_CPUS: Final[int] = 4
_ANALYSIS_MEM_GB: Final[int] = 16
_TRJCONV_WALLTIME_MIN: Final[int] = 180
_METRICS_WALLTIME_MIN: Final[int] = 120
_TRJCONV_TIMEOUT_S: Final[int] = 7200
_METRICS_TIMEOUT_S: Final[int] = 7200


class TrjconvTaskConfig(BaseModel):
    """Validated scientific parameters for single-pass GROMACS trajectory cleaning."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trajectory_name: str = Field(min_length=1, max_length=128)
    chunk_count: int = Field(ge=1)
    pbc_center: str = Field(default="Protein", min_length=1)
    pbc_extract: str = Field(default="COMPLEX", min_length=1)
    ligand_resname: str = ""


class MdMetricsTaskConfig(BaseModel):
    """Validated scientific parameters for post-MD RMSD/RMSF/contacts calculation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trajectory_name: str = Field(min_length=1, max_length=128)
    ligand_resname: str = ""
    cofactor_resnames: tuple[str, ...] = ()
    heavy_cutoff: float = Field(default=3.5, gt=0.0)
    hyd_cutoff: float = Field(default=4.0, gt=0.0)
    pol_cutoff: float = Field(default=3.4, gt=0.0)


class GromacsTrjconvAdapter(EngineAdapter):
    """CPU EngineAdapter running `sbdd.engines.gromacs.trjconv` in node-local scratch."""

    def __init__(
        self,
        *,
        gromacs_bin: str = "gmx",
        python_bin: str | None = None,
    ) -> None:
        self._gmx_bin = gromacs_bin
        self._python_bin = python_bin if python_bin is not None else sys.executable

    @property
    def stage(self) -> StageName:
        return "analysis"

    @property
    def engine_name(self) -> str:
        return GROMACS_TRJCONV_ENGINE_NAME

    def config_schema(self) -> type[BaseModel]:
        return TrjconvTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(
            cpus=_ANALYSIS_CPUS,
            mem_gb=_ANALYSIS_MEM_GB,
            gpus=0,
            walltime_minutes=_TRJCONV_WALLTIME_MIN,
            requeue=True,
        )

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        cfg = TrjconvTaskConfig.model_validate(config)
        tpr_path = require_input_path(staged_inputs, "tpr", self.engine_name)
        dry_top_path = require_input_path(staged_inputs, "dry_top", self.engine_name)
        xtc_paths = [
            require_input_path(staged_inputs, f"xtc_{i}", self.engine_name)
            for i in range(cfg.chunk_count)
        ]

        out_xtc = work_dir / "trajectory_clean.xtc"
        out_pdb = work_dir / "complex_ref.pdb"
        out_ndx = work_dir / "complex_clean.ndx"

        argv: list[str] = [
            self._python_bin,
            "-m",
            _TRJCONV_WORKER_MODULE,
            "--xtcs",
            *[str(p) for p in xtc_paths],
            "--tpr",
            str(tpr_path),
            "--dry_top",
            str(dry_top_path),
            "--pbc_center",
            cfg.pbc_center,
            "--pbc_extract",
            cfg.pbc_extract,
            "--out_xtc",
            str(out_xtc),
            "--out_pdb",
            str(out_pdb),
            "--out_ndx",
            str(out_ndx),
            "--ligand",
            cfg.ligand_resname,
            "--gmx_bin",
            self._gmx_bin,
        ]
        return CommandSpec(
            argv=tuple(argv),
            timeout_seconds=_TRJCONV_TIMEOUT_S,
            resources=self.default_resources(),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        outputs = {
            "clean_xtc": require_output_file(work_dir, "trajectory_clean.xtc", self.engine_name),
            "ref_pdb": require_output_file(work_dir, "complex_ref.pdb", self.engine_name),
            "clean_ndx": require_output_file(work_dir, "complex_clean.ndx", self.engine_name),
        }
        return outputs, {"cleaned": True}


class MdMetricsAdapter(EngineAdapter):
    """CPU EngineAdapter running `sbdd.engines.analysis.metrics` in node-local scratch."""

    def __init__(self, *, python_bin: str | None = None) -> None:
        self._python_bin = python_bin if python_bin is not None else sys.executable

    @property
    def stage(self) -> StageName:
        return "analysis"

    @property
    def engine_name(self) -> str:
        return MD_METRICS_ENGINE_NAME

    def config_schema(self) -> type[BaseModel]:
        return MdMetricsTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(
            cpus=_ANALYSIS_CPUS,
            mem_gb=_ANALYSIS_MEM_GB,
            gpus=0,
            walltime_minutes=_METRICS_WALLTIME_MIN,
            requeue=True,
        )

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        cfg = MdMetricsTaskConfig.model_validate(config)
        ref_pdb = require_input_path(staged_inputs, "ref_pdb", self.engine_name)
        clean_xtc = require_input_path(staged_inputs, "clean_xtc", self.engine_name)

        argv: list[str] = [
            self._python_bin,
            "-m",
            _METRICS_WORKER_MODULE,
            "--struct",
            str(ref_pdb),
            "--xtc",
            str(clean_xtc),
            "--outdir",
            str(work_dir),
            "--ligand",
            cfg.ligand_resname,
            "--heavy_cutoff",
            str(cfg.heavy_cutoff),
            "--hydrophobic_cutoff",
            str(cfg.hyd_cutoff),
            "--polar_cutoff",
            str(cfg.pol_cutoff),
        ]
        if cfg.cofactor_resnames:
            argv.extend(["--cofactors", *cfg.cofactor_resnames])

        return CommandSpec(
            argv=tuple(argv),
            timeout_seconds=_METRICS_TIMEOUT_S,
            resources=self.default_resources(),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        summary_path = require_output_file(
            work_dir, "md_metrics_summary.json", self.engine_name
        )
        try:
            summary = MdMetricsSummaryPayload.model_validate_json(
                summary_path.read_text(encoding="utf-8")
            )
        except ValidationError as exc:
            raise OrchestrationError(
                f"Invalid md_metrics_summary.json in {summary_path}: {exc}"
            ) from exc

        outputs = {
            "rmsd_csv": require_output_file(work_dir, "rmsd.csv", self.engine_name),
            "rmsf_csv": require_output_file(work_dir, "rmsf.csv", self.engine_name),
            "contacts_csv": require_output_file(work_dir, "contacts.csv", self.engine_name),
            "rmsd_plot": require_output_file(work_dir, "rmsd_plot.png", self.engine_name),
            "metrics_summary": summary_path,
        }
        metrics: dict[str, float | int | str | bool] = {
            "prot_bb_rmsd_mean_a": summary.Prot_BB_RMSD_Mean_A,
            "prot_bb_rmsd_std_a": summary.Prot_BB_RMSD_Std_A,
            "prot_bb_rmsd_last_a": summary.Prot_BB_RMSD_Last_A,
        }
        if summary.Lig_Heavy_RMSD_Mean_A is not None:
            metrics["lig_heavy_rmsd_mean_a"] = summary.Lig_Heavy_RMSD_Mean_A
        if summary.Lig_Heavy_RMSD_Last_A is not None:
            metrics["lig_heavy_rmsd_last_a"] = summary.Lig_Heavy_RMSD_Last_A
        return outputs, metrics


def register_analysis_adapters(
    registry: EngineRegistry,
    *,
    gromacs_bin: str = "gmx",
    python_bin: str | None = None,
) -> None:
    """Registers post-MD trajectory cleaning and metrics EngineAdapters into `registry`."""
    registry.register(
        GromacsTrjconvAdapter(gromacs_bin=gromacs_bin, python_bin=python_bin)
    )
    registry.register(MdMetricsAdapter(python_bin=python_bin))
