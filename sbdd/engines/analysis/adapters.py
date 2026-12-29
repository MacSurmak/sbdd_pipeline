"""EngineAdapters for post-MD cleaning, stability metrics, clustering, and medoid extraction."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sbdd.domain.errors import OrchestrationError
from sbdd.engines.analysis.basins import ClusteringAlgorithm
from sbdd.engines.analysis.medoids_extractor import MedoidExtractionReceipt
from sbdd.engines.analysis.metrics import MdMetricsSummaryPayload
from sbdd.engines.analysis.reports import ClustersManifestPayload
from sbdd.engines.gromacs.mmpbsa import MmpbsaMethod, MmpbsaSummaryPayload
from sbdd.orchestration.contracts import CommandSpec, ResourceSpec, StageName
from sbdd.orchestration.registry import (
    EngineAdapter,
    EngineRegistry,
    require_input_path,
    require_output_file,
)

GROMACS_TRJCONV_ENGINE_NAME: Final[str] = "gromacs_trjconv"
MD_METRICS_ENGINE_NAME: Final[str] = "md_metrics"
MD_CLUSTER_ENGINE_NAME: Final[str] = "md_cluster"
MD_MEDOIDS_ENGINE_NAME: Final[str] = "md_medoids"
GMX_MMPBSA_ENGINE_NAME: Final[str] = "gmx_mmpbsa"

_TRJCONV_WORKER_MODULE: Final[str] = "sbdd.engines.gromacs.trjconv"
_METRICS_WORKER_MODULE: Final[str] = "sbdd.engines.analysis.metrics"
_CLUSTER_WORKER_MODULE: Final[str] = "sbdd.engines.analysis.cluster_worker"
_MEDOIDS_WORKER_MODULE: Final[str] = "sbdd.engines.analysis.medoids_extractor"
_MMPBSA_WORKER_MODULE: Final[str] = "sbdd.engines.gromacs.mmpbsa"

_ANALYSIS_CPUS: Final[int] = 4
_ANALYSIS_MEM_GB: Final[int] = 16
_MEDOIDS_CPUS: Final[int] = 2
_MEDOIDS_MEM_GB: Final[int] = 8
_TRJCONV_WALLTIME_MIN: Final[int] = 180
_METRICS_WALLTIME_MIN: Final[int] = 120
_CLUSTER_WALLTIME_MIN: Final[int] = 180
_MEDOIDS_WALLTIME_MIN: Final[int] = 120
_ANALYSIS_TIMEOUT_S: Final[int] = 7200
_MMPBSA_CPUS: Final[int] = 8
_MMPBSA_MEM_GB: Final[int] = 16
_MMPBSA_WALLTIME_MIN: Final[int] = 720
_MMPBSA_TIMEOUT_S: Final[int] = 86400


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


class MdClusterTaskConfig(BaseModel):
    """Validated scientific parameters for conformational macro-basin clustering."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    system_name: str = Field(min_length=1, max_length=128)
    rep_names: tuple[str, ...] = Field(min_length=1)
    has_ndx: bool = False
    align_group: str = Field(default="Backbone", min_length=1)
    cluster_group: str = Field(default="Ligand", min_length=1)
    ligand_resname: str = ""
    pocket_radius: float = Field(default=5.0, gt=0.0)
    dim_reduction: Literal["pca", "tica"] = "tica"
    algorithm: ClusteringAlgorithm = "auto_kmeans"
    n_clusters: int = Field(default=3, ge=1, le=50)
    rmsd_cutoff: float = Field(default=1.5, gt=0.0)
    min_cluster_pop_pct: float = Field(default=5.0, ge=0.0, le=100.0)
    start_ns: float = Field(default=1.0, ge=0.0)
    sample_interval_ps: float = Field(default=500.0, gt=0.0)
    tica_lag_ns: float = Field(default=2.0, gt=0.0)
    variance_cutoff: float = Field(default=0.85, gt=0.0, le=1.0)
    temp_k: float = Field(default=310.15, gt=0.0)


class MedoidExtractTaskConfig(BaseModel):
    """Validated staging counts for 3D medoid structure extraction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    system_name: str = Field(min_length=1, max_length=128)
    clustering_name: str = Field(min_length=1, max_length=128)
    rep_names: tuple[str, ...] = Field(min_length=1)
    template_count: int = Field(default=0, ge=0)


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
            "--gmx_bin",
            self._gmx_bin,
        ]
        if cfg.ligand_resname:
            argv.extend(["--ligand", cfg.ligand_resname])
        return CommandSpec(
            argv=tuple(argv),
            timeout_seconds=_ANALYSIS_TIMEOUT_S,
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
            "--heavy_cutoff",
            str(cfg.heavy_cutoff),
            "--hydrophobic_cutoff",
            str(cfg.hyd_cutoff),
            "--polar_cutoff",
            str(cfg.pol_cutoff),
        ]
        if cfg.ligand_resname:
            argv.extend(["--ligand", cfg.ligand_resname])
        if cfg.cofactor_resnames:
            argv.extend(["--cofactors", *cfg.cofactor_resnames])

        return CommandSpec(
            argv=tuple(argv),
            timeout_seconds=_ANALYSIS_TIMEOUT_S,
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


class MdClusterAdapter(EngineAdapter):
    """CPU EngineAdapter running `sbdd.engines.analysis.cluster_worker` in scratch."""

    def __init__(self, *, python_bin: str | None = None) -> None:
        self._python_bin = python_bin if python_bin is not None else sys.executable

    @property
    def stage(self) -> StageName:
        return "analysis"

    @property
    def engine_name(self) -> str:
        return MD_CLUSTER_ENGINE_NAME

    def config_schema(self) -> type[BaseModel]:
        return MdClusterTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(
            cpus=_ANALYSIS_CPUS,
            mem_gb=_ANALYSIS_MEM_GB,
            gpus=0,
            walltime_minutes=_CLUSTER_WALLTIME_MIN,
            requeue=True,
        )

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        cfg = MdClusterTaskConfig.model_validate(config)
        ref_pdb = require_input_path(staged_inputs, "ref_pdb", self.engine_name)
        xtc_paths = [
            require_input_path(staged_inputs, f"xtc_{i}", self.engine_name)
            for i in range(len(cfg.rep_names))
        ]
        argv: list[str] = [
            self._python_bin,
            "-m",
            _CLUSTER_WORKER_MODULE,
            "--system",
            cfg.system_name,
            "--struct",
            str(ref_pdb),
            "--xtc",
            *[str(p) for p in xtc_paths],
            "--rep_names",
            *cfg.rep_names,
            "--align_group",
            cfg.align_group,
            "--cluster_group",
            cfg.cluster_group,
            "--pocket_radius",
            str(cfg.pocket_radius),
            "--dim_reduction",
            cfg.dim_reduction,
            "--algorithm",
            cfg.algorithm,
            "--n_clusters",
            str(cfg.n_clusters),
            "--rmsd_cutoff",
            str(cfg.rmsd_cutoff),
            "--min_cluster_pop_pct",
            str(cfg.min_cluster_pop_pct),
            "--start_ns",
            str(cfg.start_ns),
            "--sample_interval_ps",
            str(cfg.sample_interval_ps),
            "--tica_lag_ns",
            str(cfg.tica_lag_ns),
            "--variance_cutoff",
            str(cfg.variance_cutoff),
            "--temp_k",
            str(cfg.temp_k),
            "--outdir",
            str(work_dir),
        ]
        if cfg.ligand_resname:
            argv.extend(["--ligand_resname", cfg.ligand_resname])
        if cfg.has_ndx:
            ndx_path = require_input_path(staged_inputs, "ndx", self.engine_name)
            argv.extend(["--ndx", str(ndx_path)])

        return CommandSpec(
            argv=tuple(argv),
            timeout_seconds=_ANALYSIS_TIMEOUT_S,
            resources=self.default_resources(),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        manifest_path = require_output_file(
            work_dir, "clusters_manifest.json", self.engine_name
        )
        try:
            manifest = ClustersManifestPayload.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except ValidationError as exc:
            raise OrchestrationError(
                f"Invalid clusters_manifest.json in {manifest_path}: {exc}"
            ) from exc

        outputs = {
            "clusters_manifest": manifest_path,
            "cluster_labels": require_output_file(
                work_dir, "cluster_labels.npy", self.engine_name
            ),
            "frame_time_map": require_output_file(
                work_dir, "frame_time_map.json", self.engine_name
            ),
            "landscape_png": require_output_file(
                work_dir, manifest.png_overview, self.engine_name
            ),
            "interactive_html": require_output_file(
                work_dir, manifest.html_report, self.engine_name
            ),
            "pymol_session": require_output_file(
                work_dir, manifest.pymol_session, self.engine_name
            ),
            "reference_pdb": require_output_file(
                work_dir, "reference.pdb", self.engine_name
            ),
        }
        return outputs, {
            "n_frames": manifest.n_frames,
            "n_clusters": manifest.n_clusters,
        }


class MedoidExtractAdapter(EngineAdapter):
    """CPU EngineAdapter running `sbdd.engines.analysis.medoids_extractor` in scratch."""

    def __init__(
        self,
        *,
        schrodinger_bin: str = "schrodinger",
        python_bin: str | None = None,
    ) -> None:
        self._schrodinger_bin = schrodinger_bin
        self._python_bin = python_bin if python_bin is not None else sys.executable

    @property
    def stage(self) -> StageName:
        return "analysis"

    @property
    def engine_name(self) -> str:
        return MD_MEDOIDS_ENGINE_NAME

    def config_schema(self) -> type[BaseModel]:
        return MedoidExtractTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(
            cpus=_MEDOIDS_CPUS,
            mem_gb=_MEDOIDS_MEM_GB,
            gpus=0,
            walltime_minutes=_MEDOIDS_WALLTIME_MIN,
            requeue=True,
        )

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        cfg = MedoidExtractTaskConfig.model_validate(config)
        spec_json = require_input_path(staged_inputs, "spec_json", self.engine_name)
        ref_pdb = require_input_path(staged_inputs, "ref_pdb", self.engine_name)
        xtc_paths = [
            require_input_path(staged_inputs, f"xtc_{i}", self.engine_name)
            for i in range(len(cfg.rep_names))
        ]
        tmpl_paths = [
            require_input_path(staged_inputs, f"tmpl_{i}", self.engine_name)
            for i in range(cfg.template_count)
        ]

        argv: list[str] = [
            self._python_bin,
            "-m",
            _MEDOIDS_WORKER_MODULE,
            "--spec",
            str(spec_json),
            "--ref_pdb",
            str(ref_pdb),
            "--xtcs",
            *[str(p) for p in xtc_paths],
            "--rep_names",
            *cfg.rep_names,
            "--schrodinger_bin",
            self._schrodinger_bin,
            "--outdir",
            str(work_dir),
        ]
        if tmpl_paths:
            argv.extend(["--template_sdfs", *[str(p) for p in tmpl_paths]])

        return CommandSpec(
            argv=tuple(argv),
            timeout_seconds=_ANALYSIS_TIMEOUT_S,
            resources=self.default_resources(),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        receipt_path = require_output_file(
            work_dir, "medoids_receipt.json", self.engine_name
        )
        try:
            receipt = MedoidExtractionReceipt.model_validate_json(
                receipt_path.read_text(encoding="utf-8")
            )
        except ValidationError as exc:
            raise OrchestrationError(
                f"Invalid medoids_receipt.json in {receipt_path}: {exc}"
            ) from exc

        outputs: dict[str, Path] = {"medoid_receipt": receipt_path}
        for fr in receipt.frames:
            outputs[fr.pdb_logical_name] = require_output_file(
                work_dir, fr.pdb_relpath, self.engine_name
            )
            if fr.mae_relpath is not None and fr.mae_logical_name is not None:
                outputs[fr.mae_logical_name] = require_output_file(
                    work_dir, fr.mae_relpath, self.engine_name
                )
        for ps in receipt.poses:
            outputs[ps.sdf_logical_name] = require_output_file(
                work_dir, ps.sdf_relpath, self.engine_name
            )
            if ps.mae_relpath is not None and ps.mae_logical_name is not None:
                outputs[ps.mae_logical_name] = require_output_file(
                    work_dir, ps.mae_relpath, self.engine_name
                )

        return outputs, {
            "frames_extracted": len(receipt.frames),
            "poses_extracted": len(receipt.poses),
            "systems_extracted": len(receipt.systems),
        }




class MmpbsaTaskConfig(BaseModel):
    """Validated scientific parameters for per-replicate `gmx_MMPBSA` calculation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    system_name: str = Field(min_length=1, max_length=128)
    replicate: int = Field(ge=1)
    ligand_resname: str = Field(min_length=1, max_length=16)
    start_ns: float = Field(ge=0.0)
    sample_interval_ps: float = Field(gt=0.0)
    temp_k: float = Field(gt=0.0)
    salt_conc: float = Field(ge=0.0)
    cpus: int = Field(default=_MMPBSA_CPUS, ge=1)
    method: MmpbsaMethod = "auto"
    gb_model: int = Field(default=2, ge=1)
    emem: float = Field(default=7.0, gt=0.0)
    indi: float = Field(default=4.0, gt=0.0)
    fillratio: float = Field(default=1.25, gt=0.0)
    membrane: bool = False
    membrane_thickness: float | None = None
    decomp: bool = False


class GmxMmpbsaAdapter(EngineAdapter):
    """CPU EngineAdapter running `sbdd.engines.gromacs.mmpbsa` in node-local scratch."""

    def __init__(
        self,
        *,
        gmx_mmpbsa_bin: str = "gmx_MMPBSA",
        mpirun_bin: str = "mpirun",
        python_bin: str | None = None,
    ) -> None:
        self._gmx_mmpbsa_bin = gmx_mmpbsa_bin
        self._mpirun_bin = mpirun_bin
        self._python_bin = python_bin if python_bin is not None else sys.executable

    @property
    def stage(self) -> StageName:
        return "analysis"

    @property
    def engine_name(self) -> str:
        return GMX_MMPBSA_ENGINE_NAME

    def config_schema(self) -> type[BaseModel]:
        return MmpbsaTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(
            cpus=_MMPBSA_CPUS,
            mem_gb=_MMPBSA_MEM_GB,
            gpus=0,
            walltime_minutes=_MMPBSA_WALLTIME_MIN,
            requeue=True,
        )

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del work_dir
        cfg = MmpbsaTaskConfig.model_validate(config)
        clean_xtc = require_input_path(staged_inputs, "clean_xtc", self.engine_name)
        ref_pdb = require_input_path(staged_inputs, "ref_pdb", self.engine_name)
        topol = require_input_path(staged_inputs, "topol", self.engine_name)
        ndx = require_input_path(staged_inputs, "ndx", self.engine_name)

        argv: list[str] = [
            self._python_bin,
            "-m",
            _MMPBSA_WORKER_MODULE,
            "--clean_xtc",
            str(clean_xtc),
            "--ref_pdb",
            str(ref_pdb),
            "--topol",
            str(topol),
            "--ndx",
            str(ndx),
            "--ligand",
            cfg.ligand_resname,
            "--start_ns",
            str(cfg.start_ns),
            "--sample_interval_ps",
            str(cfg.sample_interval_ps),
            "--temp",
            str(cfg.temp_k),
            "--salt_conc",
            str(cfg.salt_conc),
            "--cpus",
            str(cfg.cpus),
            "--method",
            cfg.method,
            "--gb_model",
            str(cfg.gb_model),
            "--emem",
            str(cfg.emem),
            "--indi",
            str(cfg.indi),
            "--fillratio",
            str(cfg.fillratio),
            "--gmx_mmpbsa_bin",
            self._gmx_mmpbsa_bin,
            "--mpirun_bin",
            self._mpirun_bin,
        ]
        if cfg.membrane:
            if cfg.membrane_thickness is None or cfg.membrane_thickness <= 0.0:
                raise OrchestrationError(
                    f"System '{cfg.system_name}' has membrane=True but missing positive membrane_thickness."
                )
            argv.extend(
                ["--membrane", "--membrane_thickness", str(cfg.membrane_thickness)]
            )
        if cfg.decomp:
            argv.append("--decomp")

        res = self.default_resources().model_copy(update={"cpus": cfg.cpus})
        return CommandSpec(
            argv=tuple(argv),
            timeout_seconds=_MMPBSA_TIMEOUT_S,
            resources=res,
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        summary_path = require_output_file(
            work_dir, "mmpbsa_summary.json", self.engine_name
        )
        try:
            summary = MmpbsaSummaryPayload.model_validate_json(
                summary_path.read_text(encoding="utf-8")
            )
        except ValidationError as exc:
            raise OrchestrationError(
                f"Invalid mmpbsa_summary.json in {summary_path}: {exc}"
            ) from exc

        outputs: dict[str, Path] = {
            "mmpbsa_csv": require_output_file(
                work_dir, "thermodynamics_mmpbsa_pb.csv", self.engine_name
            ),
            "mmpbsa_dat": require_output_file(
                work_dir, "thermodynamics_mmpbsa_pb.dat", self.engine_name
            ),
            "mmpbsa_summary": summary_path,
        }
        if summary.has_decomp:
            outputs["decomp_csv"] = require_output_file(
                work_dir, "decomposition_mmpbsa_gb.csv", self.engine_name
            )
            outputs["decomp_dat"] = require_output_file(
                work_dir, "thermodynamics_mmpbsa_gb.dat", self.engine_name
            )

        return outputs, {
            "method": summary.method,
            "n_frames": summary.n_frames,
            "delta_g_mean": summary.delta_g_mean,
            "delta_g_sem": summary.delta_g_sem,
            "has_decomp": summary.has_decomp,
        }


def register_analysis_adapters(
    registry: EngineRegistry,
    *,
    gromacs_bin: str = "gmx",
    schrodinger_bin: str = "schrodinger",
    gmx_mmpbsa_bin: str = "gmx_MMPBSA",
    mpirun_bin: str = "mpirun",
    python_bin: str | None = None,
) -> None:
    """Registers all post-MD analysis EngineAdapters into `registry`."""
    registry.register(
        GromacsTrjconvAdapter(gromacs_bin=gromacs_bin, python_bin=python_bin)
    )
    registry.register(MdMetricsAdapter(python_bin=python_bin))
    registry.register(MdClusterAdapter(python_bin=python_bin))
    registry.register(
        MedoidExtractAdapter(schrodinger_bin=schrodinger_bin, python_bin=python_bin)
    )
    registry.register(
        GmxMmpbsaAdapter(
            gmx_mmpbsa_bin=gmx_mmpbsa_bin,
            mpirun_bin=mpirun_bin,
            python_bin=python_bin,
        )
    )
