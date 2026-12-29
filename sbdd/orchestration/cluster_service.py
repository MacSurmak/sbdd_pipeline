"""Orchestration service for conformational clustering (`sbdd cluster`) and medoids (`sbdd extract-medoids`)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from sbdd.config import (
    ConfigRepository,
    PipelineConfig,
    ProjectConfig,
    compute_param_hash,
    resolve_effective_config,
)
from sbdd.config.resolver import JsonNode
from sbdd.db import (
    ClusterBasinInput,
    DbSession,
    MdSystem,
    StructuralPose,
    TrajectoryReplicate,
    find_frame_ligand_structural_pose,
    get_md_system_by_id,
    get_or_create_target,
    get_receptor_frame_by_id,
    get_substance_state_with_substance,
    get_target_by_id,
    list_clustering_runs,
    list_clusters_for_run,
    list_md_system_cofactor_poses,
    project_session,
    query_md_systems,
    query_trajectory_replicates,
    save_clustering_run,
    upsert_md_system_for_frame,
    upsert_medoid_receptor_frame,
    upsert_structural_pose,
)
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.analysis import (
    MD_CLUSTER_ENGINE_NAME,
    MD_MEDOIDS_ENGINE_NAME,
    BasinStatPayload,
    ClusteringAlgorithm,
    ClustersManifestPayload,
    MdClusterTaskConfig,
    MedoidClusterSpec,
    MedoidExtractionReceipt,
    MedoidExtractionSpec,
    MedoidExtractTaskConfig,
    MedoidMoleculeSpec,
    register_analysis_adapters,
)
from sbdd.orchestration.contracts import (
    PartitionName,
    TaskInputArtifact,
    TaskSpec,
    split_csv_tokens,
)
from sbdd.orchestration.reconcile import reconcile_receipts
from sbdd.orchestration.registry import EngineAdapter, EngineRegistry
from sbdd.orchestration.slurm import (
    SlurmEngine,
    SlurmJobSubmission,
    resolve_slurm_log_dir,
)
from sbdd.orchestration.worker import execute_registered_task
from sbdd.storage import ArtifactStore

CLUSTER_MANIFEST_FILENAME: Final[str] = "cluster_manifest.json"
MEDOIDS_MANIFEST_FILENAME: Final[str] = "extract_medoids_manifest.json"
_HASH_LEN: Final[int] = 16


class ManifestClusterTask(BaseModel):
    """Manifest entry tracking one conformational clustering Slurm/local task."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str = Field(min_length=1)
    md_system_id: int = Field(ge=1)
    system_name: str = Field(min_length=1)
    run_name: str = Field(min_length=1)
    receipt_key: str = Field(min_length=1)
    start_ns: float | None = None
    sample_interval_ps: float | None = None
    slurm_job_id: str | None = None


class ClusterManifest(BaseModel):
    """Persisted batch manifest for `sbdd cluster`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tasks: tuple[ManifestClusterTask, ...]


class ManifestMedoidTask(BaseModel):
    """Manifest entry tracking one 3D medoid extraction Slurm/local task."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str = Field(min_length=1)
    md_system_id: int = Field(ge=1)
    system_name: str = Field(min_length=1)
    clustering_name: str = Field(min_length=1)
    receipt_key: str = Field(min_length=1)
    slurm_job_id: str | None = None


class MedoidExtractManifest(BaseModel):
    """Persisted batch manifest for `sbdd extract-medoids`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tasks: tuple[ManifestMedoidTask, ...]


@dataclass(frozen=True)
class ClusterSystemPreview:
    """Reconciled clustering output summary for one MdSystem."""

    system_name: str
    run_name: str
    saved_to_db: bool
    align_group: str
    cluster_group: str
    dim_reduction: str
    algorithm: str
    n_frames: int
    basins: tuple[BasinStatPayload, ...]
    html_artifact_key: str
    png_artifact_key: str
    pymol_artifact_key: str


@dataclass(frozen=True)
class ClusterReconcileResult:
    """Outcome of reconciling clustering receipts into 3NF DB."""

    previews: tuple[ClusterSystemPreview, ...]
    saved_runs: int
    pending_tasks: tuple[str, ...]
    failed_tasks: tuple[str, ...]


@dataclass(frozen=True)
class ClusterRunResult:
    """Outcome of `run_cluster` across local, Slurm, dry-run, and empty-input modes."""

    execution_mode: Literal["empty", "dry_run", "local", "slurm"]
    total_systems: int
    dispatched_tasks: int
    saved_runs: int = 0
    previews: tuple[ClusterSystemPreview, ...] = ()
    submitted_jobs: tuple[SlurmJobSubmission, ...] = ()
    manifest_path: Path | None = None
    slurm_log_dir: Path | None = None


@dataclass(frozen=True)
class MedoidExtractReconcileResult:
    """Outcome of reconciling 3D medoid extraction receipts into 3NF DB."""

    frames_upserted: int
    poses_upserted: int
    systems_upserted: int
    pending_tasks: tuple[str, ...]
    failed_tasks: tuple[str, ...]


@dataclass(frozen=True)
class MedoidExtractRunResult:
    """Outcome of `run_extract_medoids` across local, Slurm, dry-run, and empty modes."""

    execution_mode: Literal["empty", "dry_run", "local", "slurm"]
    total_systems: int
    dispatched_tasks: int
    frames_upserted: int = 0
    poses_upserted: int = 0
    systems_upserted: int = 0
    submitted_jobs: tuple[SlurmJobSubmission, ...] = ()
    manifest_path: Path | None = None
    slurm_log_dir: Path | None = None


class _ClusterScientificHashPayload(BaseModel):
    """Pure scientific identity of a conformational clustering task."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    system_name: str
    ref_pdb_key: str
    ndx_key: str
    xtc_keys: tuple[str, ...]
    rep_names: tuple[str, ...]
    align_group: str
    cluster_group: str
    ligand_resname: str
    pocket_radius: float
    dim_reduction: Literal["pca", "tica"]
    algorithm: ClusteringAlgorithm
    n_clusters: int
    rmsd_cutoff: float
    min_cluster_pop_pct: float
    start_ns: float
    sample_interval_ps: float
    tica_lag_ns: float
    variance_cutoff: float
    temp_k: float


class _MedoidExtractScientificHashPayload(BaseModel):
    """Pure scientific identity of a 3D medoid extraction task."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    system_name: str
    clustering_name: str
    ref_pdb_key: str
    xtc_keys: tuple[str, ...]
    template_keys: tuple[str, ...]
    cluster_ranks: tuple[int, ...]


def _load_project_config_and_yaml(
    proj_dir: Path,
) -> tuple[ProjectConfig, dict[str, JsonNode] | None]:
    cfg_path = proj_dir / "project.yaml"
    base_cfg = ConfigRepository.load_project_config(cfg_path)
    raw_loaded = json.loads(ConfigRepository.load_project_yaml_json(cfg_path))
    raw_yaml: dict[str, JsonNode] | None = (
        raw_loaded if isinstance(raw_loaded, dict) else None
    )
    return base_cfg, raw_yaml


def _require_store_key(store: ArtifactStore, key: str | None, label: str) -> str:
    if not key or not store.exists(key):
        raise OrchestrationError(
            f"Required artifact missing in ArtifactStore for {label}: {key!r}"
        )
    return key


def _parse_replicate_index(rep_label: str) -> int:
    match = re.search(r"(\d+)$", rep_label.strip())
    if match is None:
        raise OrchestrationError(
            f"Cannot parse integer replicate index from label {rep_label!r}."
        )
    return int(match.group(1))


def _default_run_name(cluster_group: str, algorithm: str) -> str:
    clean_tag = re.sub(r"[^a-zA-Z0-9_]", "_", cluster_group).strip("_")
    return f"{clean_tag}_{algorithm}"


def _resolve_system_ligand_resname(session: DbSession, sys_obj: MdSystem) -> str:
    if sys_obj.ligand_state_id is None:
        return ""
    pose = find_frame_ligand_structural_pose(
        session,
        receptor_frame_id=sys_obj.receptor_frame_id,
        substance_state_id=sys_obj.ligand_state_id,
    )
    if pose is not None and pose.res_name:
        return pose.res_name.strip().upper()
    return "LIG"


def _submit_specs(
    specs: Sequence[TaskSpec],
    *,
    project_id: str,
    subdir: str,
    store: ArtifactStore,
    pipeline_cfg: PipelineConfig,
    slurm_engine: SlurmEngine | None,
) -> tuple[tuple[SlurmJobSubmission, ...], Path]:
    engine = (
        slurm_engine
        if slurm_engine is not None
        else SlurmEngine(cluster_config=pipeline_cfg.slurm)
    )
    log_dir = resolve_slurm_log_dir(pipeline_cfg)
    submissions: list[SlurmJobSubmission] = []
    for spec in specs:
        spec_key = f"_runs/{project_id}/{subdir}/{spec.task_id}_spec.json"
        store.put_bytes(
            spec_key,
            spec.model_dump_json(indent=2).encode("utf-8"),
            overwrite=True,
        )
        worker_argv = (sys.executable, "-m", "sbdd", "worker", f"store://{spec_key}")
        submissions.append(
            engine.submit_task(spec, worker_argv=worker_argv, log_dir=log_dir)
        )
    return tuple(submissions), log_dir


def _collect_cleaned_replicates_by_system(
    session: DbSession,
    *,
    systems: Sequence[str] | None,
    target: str | None,
    traj_names: Sequence[str] | None,
) -> dict[int, list[TrajectoryReplicate]]:
    reps = query_trajectory_replicates(
        session,
        systems=split_csv_tokens(systems) or None,
        target=target,
        traj_names=split_csv_tokens(traj_names) or None,
        statuses=("cleaned",),
    )
    by_sys: dict[int, list[TrajectoryReplicate]] = {}
    for row in reps:
        by_sys.setdefault(row.md_system_id, []).append(row)
    return by_sys


def _plan_cluster_tasks(
    session: DbSession,
    store: ArtifactStore,
    *,
    base_cfg: ProjectConfig,
    raw_yaml: dict[str, JsonNode] | None,
    adapter: EngineAdapter,
    systems: Sequence[str] | None,
    target: str | None,
    traj_names: Sequence[str] | None,
    align_group: str | None,
    cluster_group: str | None,
    dim_reduction: Literal["pca", "tica"] | None,
    algorithm: ClusteringAlgorithm | None,
    n_clusters: int | None,
    rmsd_cutoff: float | None,
    min_population: float | None,
    run_name_override: str | None,
    urgent: bool,
) -> tuple[int, list[TaskSpec], list[ManifestClusterTask]]:
    by_sys = _collect_cleaned_replicates_by_system(
        session, systems=systems, target=target, traj_names=traj_names
    )
    partition: PartitionName = "urgent" if urgent else "main"
    specs: list[TaskSpec] = []
    entries: list[ManifestClusterTask] = []

    for sys_id, rep_rows in by_sys.items():
        sys_obj = get_md_system_by_id(session, sys_id)
        if sys_obj is None:
            continue
        eff_cfg, _ = resolve_effective_config(
            base_cfg, raw_yaml_dict=raw_yaml, session=session, system_name=sys_obj.name
        )
        eff_align = align_group if align_group is not None else eff_cfg.analysis.align_group
        eff_cluster = cluster_group if cluster_group is not None else eff_cfg.analysis.cluster_group
        eff_dim: Literal["pca", "tica"] = (
            dim_reduction if dim_reduction is not None else eff_cfg.analysis.dim_reduction
        )
        eff_algo: ClusteringAlgorithm = (
            algorithm if algorithm is not None else eff_cfg.analysis.algorithm
        )
        eff_k = n_clusters if n_clusters is not None else eff_cfg.analysis.n_clusters
        eff_cutoff = rmsd_cutoff if rmsd_cutoff is not None else eff_cfg.analysis.rmsd_cutoff
        eff_min_pop = (
            min_population
            if min_population is not None
            else eff_cfg.analysis.min_cluster_population
        )

        lig_resname = _resolve_system_ligand_resname(session, sys_obj)
        if eff_cluster.lower() in ("pocket", "pocket_all", "ligand", "lig") and not lig_resname:
            raise OrchestrationError(
                f"System '{sys_obj.name}' has no registered ligand; cannot cluster group '{eff_cluster}'."
            )

        rep_rows_sorted = sorted(rep_rows, key=lambda r: r.replicate)
        rep_labels = tuple(f"rep_{r.replicate}" for r in rep_rows_sorted)
        if len(set(rep_labels)) != len(rep_labels):
            raise OrchestrationError(
                f"Duplicate cleaned replicate labels detected for system '{sys_obj.name}'."
            )

        ref_pdb_key = _require_store_key(
            store, rep_rows_sorted[0].ref_pdb_artifact_key, f"{sys_obj.name}:ref_pdb"
        )
        xtc_keys = tuple(
            _require_store_key(store, r.clean_xtc_artifact_key, f"{r.name}:clean_xtc")
            for r in rep_rows_sorted
        )
        ndx_key = ""
        if sys_obj.ndx_artifact_key and store.exists(sys_obj.ndx_artifact_key):
            ndx_key = sys_obj.ndx_artifact_key

        hash_payload = _ClusterScientificHashPayload(
            system_name=sys_obj.name,
            ref_pdb_key=ref_pdb_key,
            ndx_key=ndx_key,
            xtc_keys=xtc_keys,
            rep_names=rep_labels,
            align_group=eff_align,
            cluster_group=eff_cluster,
            ligand_resname=lig_resname,
            pocket_radius=eff_cfg.analysis.pocket_radius,
            dim_reduction=eff_dim,
            algorithm=eff_algo,
            n_clusters=eff_k,
            rmsd_cutoff=eff_cutoff,
            min_cluster_pop_pct=eff_min_pop,
            start_ns=eff_cfg.analysis.start_ns,
            sample_interval_ps=eff_cfg.analysis.sample_interval_ps,
            tica_lag_ns=eff_cfg.analysis.tica_lag_ns,
            variance_cutoff=eff_cfg.analysis.variance_cutoff,
            temp_k=eff_cfg.conditions.temperature_k,
        )
        c_hash = compute_param_hash(hash_payload)
        short_h = c_hash[:_HASH_LEN]
        task_id = f"cluster_{sys_obj.name}_{short_h}"
        output_prefix = f"systems/{sys_obj.name}/md/clusters/{short_h}"
        receipt_key = f"{output_prefix}/{task_id}_result.json"
        run_name = (
            run_name_override.strip()
            if run_name_override is not None and run_name_override.strip()
            else _default_run_name(eff_cluster, eff_algo)
        )

        input_artifacts: list[TaskInputArtifact] = [
            TaskInputArtifact(
                logical_name="ref_pdb",
                artifact_key=ref_pdb_key,
                local_filename=Path(ref_pdb_key).name,
            )
        ]
        if ndx_key:
            input_artifacts.append(
                TaskInputArtifact(
                    logical_name="ndx",
                    artifact_key=ndx_key,
                    local_filename=Path(ndx_key).name,
                )
            )
        for idx, x_key in enumerate(xtc_keys):
            input_artifacts.append(
                TaskInputArtifact(
                    logical_name=f"xtc_{idx}",
                    artifact_key=x_key,
                    local_filename=f"rep_{rep_rows_sorted[idx].replicate}_{Path(x_key).name}",
                )
            )

        task_cfg = MdClusterTaskConfig(
            system_name=sys_obj.name,
            rep_names=rep_labels,
            has_ndx=bool(ndx_key),
            align_group=eff_align,
            cluster_group=eff_cluster,
            ligand_resname=lig_resname,
            pocket_radius=eff_cfg.analysis.pocket_radius,
            dim_reduction=eff_dim,
            algorithm=eff_algo,
            n_clusters=eff_k,
            rmsd_cutoff=eff_cutoff,
            min_cluster_pop_pct=eff_min_pop,
            start_ns=eff_cfg.analysis.start_ns,
            sample_interval_ps=eff_cfg.analysis.sample_interval_ps,
            tica_lag_ns=eff_cfg.analysis.tica_lag_ns,
            variance_cutoff=eff_cfg.analysis.variance_cutoff,
            temp_k=eff_cfg.conditions.temperature_k,
        )
        staged_dummy = {
            art.logical_name: Path("../in") / art.local_filename for art in input_artifacts
        }
        cmd = adapter.build_command(staged_dummy, Path("."), task_cfg)
        base_res = cmd.resources if cmd.resources is not None else adapter.default_resources()
        cmd_with_part = cmd.model_copy(
            update={"resources": base_res.model_copy(update={"partition": partition})}
        )
        specs.append(
            TaskSpec(
                task_id=task_id,
                stage="analysis",
                engine=MD_CLUSTER_ENGINE_NAME,
                param_hash=c_hash,
                inputs=tuple(input_artifacts),
                output_prefix=output_prefix,
                command=cmd_with_part,
            )
        )
        entries.append(
            ManifestClusterTask(
                task_id=task_id,
                md_system_id=sys_obj.id,
                system_name=sys_obj.name,
                run_name=run_name,
                receipt_key=receipt_key,
                start_ns=eff_cfg.analysis.start_ns,
                sample_interval_ps=eff_cfg.analysis.sample_interval_ps,
            )
        )

    return len(by_sys), specs, entries


def reconcile_cluster_manifest(
    project_dir: Path,
    store: ArtifactStore,
    *,
    manifest_path: Path | None = None,
    save: bool = True,
    overwrite: bool = False,
) -> ClusterReconcileResult:
    """Reconciles completed clustering receipts and optionally commits `ClusteringRun` rows."""
    proj_dir = project_dir.expanduser().resolve()
    m_path = (
        manifest_path.expanduser().resolve()
        if manifest_path is not None
        else (proj_dir / CLUSTER_MANIFEST_FILENAME)
    )
    if not m_path.is_file():
        raise OrchestrationError(f"Cluster manifest not found: {m_path}")

    manifest = ClusterManifest.model_validate_json(m_path.read_text(encoding="utf-8"))
    expected = {e.task_id: e.receipt_key for e in manifest.tasks}
    entry_by_id = {e.task_id: e for e in manifest.tasks}

    previews: list[ClusterSystemPreview] = []
    saved_runs = 0
    with project_session(proj_dir, create_if_missing=False) as session:
        summary = reconcile_receipts(session, store, expected_receipts=expected)
        for res in summary.succeeded_results:
            entry = entry_by_id[res.task_id]
            out_by_name = {o.logical_name: o.artifact_key for o in res.outputs}
            for req_k in (
                "clusters_manifest",
                "cluster_labels",
                "frame_time_map",
                "landscape_png",
                "interactive_html",
                "pymol_session",
            ):
                if req_k not in out_by_name:
                    raise OrchestrationError(
                        f"Cluster receipt for '{entry.system_name}' missing output {req_k!r}."
                    )
            c_manifest = ClustersManifestPayload.model_validate_json(
                store.read_bytes(out_by_name["clusters_manifest"]).decode("utf-8")
            )
            if save:
                basin_inputs = [
                    ClusterBasinInput(
                        cluster_index=b.raw_cluster_id,
                        cluster_rank=b.rank,
                        population_fraction=round(b.population_pct / 100.0, 4),
                        frame_count=b.population_count,
                        medoid_replicate=_parse_replicate_index(b.medoid_replicate),
                        medoid_frame=b.medoid_frame,
                        medoid_time_ns=b.medoid_time_ns,
                        compactness_spread=b.compactness_spread,
                    )
                    for b in c_manifest.basins
                ]
                try:
                    save_clustering_run(
                        session,
                        md_system_id=entry.md_system_id,
                        name=entry.run_name,
                        feature_group=c_manifest.cluster_group,
                        align_group=c_manifest.align_group,
                        algorithm=c_manifest.algorithm,
                        dim_reduction=c_manifest.dim_reduction,
                        labels_artifact_key=out_by_name["cluster_labels"],
                        time_map_artifact_key=out_by_name["frame_time_map"],
                        basins=basin_inputs,
                        start_ns=entry.start_ns,
                        sample_interval_ps=entry.sample_interval_ps,
                        overwrite=overwrite,
                    )
                except ValueError as exc:
                    raise OrchestrationError(str(exc)) from exc
                saved_runs += 1

            previews.append(
                ClusterSystemPreview(
                    system_name=entry.system_name,
                    run_name=entry.run_name,
                    saved_to_db=save,
                    align_group=c_manifest.align_group,
                    cluster_group=c_manifest.cluster_group,
                    dim_reduction=c_manifest.dim_reduction,
                    algorithm=c_manifest.algorithm,
                    n_frames=c_manifest.n_frames,
                    basins=c_manifest.basins,
                    html_artifact_key=out_by_name["interactive_html"],
                    png_artifact_key=out_by_name["landscape_png"],
                    pymol_artifact_key=out_by_name["pymol_session"],
                )
            )

    return ClusterReconcileResult(
        previews=tuple(previews),
        saved_runs=saved_runs,
        pending_tasks=summary.pending_task_ids,
        failed_tasks=tuple(r.task_id for r in summary.failed_results),
    )


def run_cluster(
    project_dir: Path,
    store: ArtifactStore,
    pipeline_cfg: PipelineConfig,
    *,
    systems: Sequence[str] | None = None,
    target: str | None = None,
    traj_names: Sequence[str] | None = None,
    align_group: str | None = None,
    cluster_group: str | None = None,
    dim_reduction: Literal["pca", "tica"] | None = None,
    algorithm: ClusteringAlgorithm | None = None,
    n_clusters: int | None = None,
    rmsd_cutoff: float | None = None,
    min_population: float | None = None,
    run_name: str | None = None,
    save: bool = True,
    overwrite: bool = False,
    urgent: bool = False,
    local: bool = False,
    dry_run: bool = False,
    registry: EngineRegistry | None = None,
    slurm_engine: SlurmEngine | None = None,
) -> ClusterRunResult:
    """Plans and executes conformational macro-basin clustering (`sbdd cluster`)."""
    proj_dir = project_dir.expanduser().resolve()
    base_cfg, raw_yaml = _load_project_config_and_yaml(proj_dir)

    eng_registry = registry if registry is not None else EngineRegistry()
    if not eng_registry.has("analysis", MD_CLUSTER_ENGINE_NAME):
        register_analysis_adapters(
            eng_registry,
            gromacs_bin=pipeline_cfg.tools.gromacs_bin,
            schrodinger_bin=pipeline_cfg.tools.schrodinger_bin,
        )
    adapter = eng_registry.get("analysis", MD_CLUSTER_ENGINE_NAME)

    with project_session(proj_dir, create_if_missing=False) as session:
        total_sys, specs, entries = _plan_cluster_tasks(
            session,
            store,
            base_cfg=base_cfg,
            raw_yaml=raw_yaml,
            adapter=adapter,
            systems=systems,
            target=target,
            traj_names=traj_names,
            align_group=align_group,
            cluster_group=cluster_group,
            dim_reduction=dim_reduction,
            algorithm=algorithm,
            n_clusters=n_clusters,
            rmsd_cutoff=rmsd_cutoff,
            min_population=min_population,
            run_name_override=run_name,
            urgent=urgent,
        )

    if not specs:
        return ClusterRunResult(
            execution_mode="empty",
            total_systems=total_sys,
            dispatched_tasks=0,
        )

    if dry_run:
        return ClusterRunResult(
            execution_mode="dry_run",
            total_systems=total_sys,
            dispatched_tasks=len(specs),
        )

    manifest_path = proj_dir / CLUSTER_MANIFEST_FILENAME
    manifest_path.write_text(
        ClusterManifest(tasks=tuple(entries)).model_dump_json(indent=2),
        encoding="utf-8",
    )

    if local:
        for spec in specs:
            res = execute_registered_task(
                spec,
                registry=eng_registry,
                store=store,
                tmpdir_env_var=pipeline_cfg.slurm.tmpdir_env_var,
            )
            if res.status != "succeeded":
                raise OrchestrationError(
                    f"Local clustering task '{spec.task_id}' failed: {res.error_message}"
                )
        rec = reconcile_cluster_manifest(
            proj_dir,
            store,
            manifest_path=manifest_path,
            save=save,
            overwrite=overwrite,
        )
        return ClusterRunResult(
            execution_mode="local",
            total_systems=total_sys,
            dispatched_tasks=len(specs),
            saved_runs=rec.saved_runs,
            previews=rec.previews,
            manifest_path=manifest_path,
        )

    submissions, log_dir = _submit_specs(
        specs,
        project_id=base_cfg.project_id,
        subdir="cluster",
        store=store,
        pipeline_cfg=pipeline_cfg,
        slurm_engine=slurm_engine,
    )
    job_by_task = {sub.task_id: sub.slurm_job_id for sub in submissions}
    updated_entries = tuple(
        e.model_copy(update={"slurm_job_id": job_by_task.get(e.task_id)}) for e in entries
    )
    manifest_path.write_text(
        ClusterManifest(tasks=updated_entries).model_dump_json(indent=2),
        encoding="utf-8",
    )
    return ClusterRunResult(
        execution_mode="slurm",
        total_systems=total_sys,
        dispatched_tasks=len(specs),
        submitted_jobs=submissions,
        manifest_path=manifest_path,
        slurm_log_dir=log_dir,
    )


def _parse_rank_filter(ranks: Sequence[str] | None) -> set[int]:
    tokens = split_csv_tokens(ranks)
    parsed: set[int] = set()
    for tok in tokens:
        cleaned = tok.replace("#", "").strip()
        if not cleaned.isdigit() or int(cleaned) <= 0:
            raise OrchestrationError(f"Invalid cluster rank specification: {tok!r}")
        parsed.add(int(cleaned))
    return parsed


def _build_molecule_specs_for_system(
    session: DbSession,
    store: ArtifactStore,
    sys_obj: MdSystem,
) -> tuple[MedoidMoleculeSpec | None, tuple[MedoidMoleculeSpec, ...], list[str]]:
    lig_pose: StructuralPose | None = None
    if sys_obj.ligand_state_id is not None:
        lig_pose = find_frame_ligand_structural_pose(
            session,
            receptor_frame_id=sys_obj.receptor_frame_id,
            substance_state_id=sys_obj.ligand_state_id,
        )
    cof_poses = list_md_system_cofactor_poses(session, md_system_id=sys_obj.id)

    resname_totals: dict[str, int] = {}
    if lig_pose is not None:
        p_res = lig_pose.res_name.strip().upper()
        resname_totals[p_res] = resname_totals.get(p_res, 0) + 1
    for cof in cof_poses:
        c_res = cof.res_name.strip().upper()
        resname_totals[c_res] = resname_totals.get(c_res, 0) + 1

    resname_seen: dict[str, int] = {}
    template_keys: list[str] = []

    lig_spec: MedoidMoleculeSpec | None = None
    if lig_pose is not None:
        p_res = lig_pose.res_name.strip().upper()
        copy_idx = resname_seen.get(p_res, 0)
        resname_seen[p_res] = copy_idx + 1
        state_obj = get_substance_state_with_substance(
            session, state_id=lig_pose.substance_state_id
        )
        if state_obj is None:
            raise OrchestrationError(
                f"SubstanceState id={lig_pose.substance_state_id} not found for '{sys_obj.name}'."
            )
        subst_obj = state_obj.substance
        tmpl_key = _require_store_key(
            store, state_obj.sdf_artifact_key, f"{sys_obj.name}:{p_res}_template_sdf"
        )
        tmpl_idx = len(template_keys)
        template_keys.append(tmpl_key)
        lig_spec = MedoidMoleculeSpec(
            res_name=p_res,
            inchikey=subst_obj.inchikey,
            state_id=state_obj.id,
            template_idx=tmpl_idx,
            is_ion=(subst_obj.substance_type == "ion"),
            copy_idx=copy_idx,
            copy_count=resname_totals[p_res],
        )

    cofactor_specs: list[MedoidMoleculeSpec] = []
    for cof in cof_poses:
        c_res = cof.res_name.strip().upper()
        copy_idx = resname_seen.get(c_res, 0)
        resname_seen[c_res] = copy_idx + 1
        state_obj = get_substance_state_with_substance(
            session, state_id=cof.substance_state_id
        )
        if state_obj is None:
            raise OrchestrationError(
                f"SubstanceState id={cof.substance_state_id} not found for '{sys_obj.name}'."
            )
        subst_obj = state_obj.substance
        tmpl_key = _require_store_key(
            store, state_obj.sdf_artifact_key, f"{sys_obj.name}:{c_res}_template_sdf"
        )
        tmpl_idx = len(template_keys)
        template_keys.append(tmpl_key)
        cofactor_specs.append(
            MedoidMoleculeSpec(
                res_name=c_res,
                inchikey=subst_obj.inchikey,
                state_id=state_obj.id,
                template_idx=tmpl_idx,
                is_ion=(subst_obj.substance_type == "ion"),
                copy_idx=copy_idx,
                copy_count=resname_totals[c_res],
            )
        )

    return lig_spec, tuple(cofactor_specs), template_keys


def _build_medoid_task_spec(
    *,
    store: ArtifactStore,
    project_id: str,
    adapter: EngineAdapter,
    sys_obj: MdSystem,
    clustering_name: str,
    extract_spec: MedoidExtractionSpec,
    ref_pdb_key: str,
    xtc_keys: tuple[str, ...],
    rep_numbers: tuple[int, ...],
    rep_labels: tuple[str, ...],
    template_keys: Sequence[str],
    cluster_ranks: tuple[int, ...],
    partition: PartitionName,
) -> tuple[TaskSpec, ManifestMedoidTask]:
    hash_payload = _MedoidExtractScientificHashPayload(
        system_name=sys_obj.name,
        clustering_name=clustering_name,
        ref_pdb_key=ref_pdb_key,
        xtc_keys=xtc_keys,
        template_keys=tuple(template_keys),
        cluster_ranks=cluster_ranks,
    )
    m_hash = compute_param_hash(hash_payload)
    short_h = m_hash[:_HASH_LEN]
    task_id = f"medoids_{sys_obj.name}_{short_h}"
    output_prefix = f"systems/{sys_obj.name}/md/medoids/{clustering_name}/{short_h}"
    receipt_key = f"{output_prefix}/{task_id}_result.json"

    spec_key = f"_runs/{project_id}/medoids/{task_id}_extract_spec.json"
    store.put_bytes(
        spec_key,
        extract_spec.model_dump_json(indent=2).encode("utf-8"),
        overwrite=True,
    )

    input_artifacts: list[TaskInputArtifact] = [
        TaskInputArtifact(
            logical_name="spec_json",
            artifact_key=spec_key,
            local_filename="extract_spec.json",
        ),
        TaskInputArtifact(
            logical_name="ref_pdb",
            artifact_key=ref_pdb_key,
            local_filename=Path(ref_pdb_key).name,
        ),
    ]
    for idx, x_key in enumerate(xtc_keys):
        input_artifacts.append(
            TaskInputArtifact(
                logical_name=f"xtc_{idx}",
                artifact_key=x_key,
                local_filename=f"rep_{rep_numbers[idx]}_{Path(x_key).name}",
            )
        )
    for idx, t_key in enumerate(template_keys):
        input_artifacts.append(
            TaskInputArtifact(
                logical_name=f"tmpl_{idx}",
                artifact_key=t_key,
                local_filename=f"tmpl_{idx}_{Path(t_key).name}",
            )
        )

    task_cfg = MedoidExtractTaskConfig(
        system_name=sys_obj.name,
        clustering_name=clustering_name,
        rep_names=rep_labels,
        template_count=len(template_keys),
    )
    staged_dummy = {
        art.logical_name: Path("../in") / art.local_filename for art in input_artifacts
    }
    cmd = adapter.build_command(staged_dummy, Path("."), task_cfg)
    base_res = cmd.resources if cmd.resources is not None else adapter.default_resources()
    cmd_with_part = cmd.model_copy(
        update={"resources": base_res.model_copy(update={"partition": partition})}
    )
    spec = TaskSpec(
        task_id=task_id,
        stage="analysis",
        engine=MD_MEDOIDS_ENGINE_NAME,
        param_hash=m_hash,
        inputs=tuple(input_artifacts),
        output_prefix=output_prefix,
        command=cmd_with_part,
    )
    entry = ManifestMedoidTask(
        task_id=task_id,
        md_system_id=sys_obj.id,
        system_name=sys_obj.name,
        clustering_name=clustering_name,
        receipt_key=receipt_key,
    )
    return spec, entry


def _plan_extract_medoids_tasks(
    session: DbSession,
    store: ArtifactStore,
    *,
    project_id: str,
    adapter: EngineAdapter,
    clustering_name: str,
    system: str | None,
    ranks: Sequence[str] | None,
    urgent: bool,
) -> tuple[int, list[TaskSpec], list[ManifestMedoidTask]]:
    sys_id_filter: int | None = None
    if system is not None and system.strip():
        matched_sys = query_md_systems(session, systems=[system.strip()])
        if not matched_sys:
            raise OrchestrationError(f"MdSystem '{system}' not found in 3NF database.")
        sys_id_filter = matched_sys[0].id

    matched_runs = list_clustering_runs(
        session, name=clustering_name.strip(), md_system_id=sys_id_filter
    )
    if not matched_runs:
        avail = sorted({r.name for r in list_clustering_runs(session)})
        raise OrchestrationError(
            f"ClusteringRun '{clustering_name}' not found in 3NF database. Available: {avail}"
        )

    rank_filter = _parse_rank_filter(ranks)
    partition: PartitionName = "urgent" if urgent else "main"
    specs: list[TaskSpec] = []
    entries: list[ManifestMedoidTask] = []
    planned_frames: set[str] = set()
    planned_systems: set[str] = set()

    for c_run in matched_runs:
        sys_obj = get_md_system_by_id(session, c_run.md_system_id)
        if sys_obj is None:
            continue
        target_obj = get_target_by_id(session, sys_obj.target_id)
        parent_frame = get_receptor_frame_by_id(session, sys_obj.receptor_frame_id)
        if target_obj is None or parent_frame is None:
            raise OrchestrationError(
                f"MdSystem '{sys_obj.name}' is missing Target or parent ReceptorFrame."
            )

        all_clusters = list_clusters_for_run(session, clustering_run_id=c_run.id)
        selected_clusters = (
            [tc for tc in all_clusters if tc.cluster_rank in rank_filter]
            if rank_filter
            else all_clusters
        )
        if not selected_clusters:
            continue

        cleaned_reps = query_trajectory_replicates(
            session, systems=[sys_obj.name], statuses=("cleaned",)
        )
        if not cleaned_reps:
            raise OrchestrationError(
                f"No cleaned trajectories found for system '{sys_obj.name}'."
            )
        cleaned_sorted = sorted(cleaned_reps, key=lambda r: r.replicate)
        rep_labels = tuple(f"rep_{r.replicate}" for r in cleaned_sorted)
        ref_pdb_key = _require_store_key(
            store, cleaned_sorted[0].ref_pdb_artifact_key, f"{sys_obj.name}:ref_pdb"
        )
        xtc_keys = tuple(
            _require_store_key(store, r.clean_xtc_artifact_key, f"{r.name}:clean_xtc")
            for r in cleaned_sorted
        )

        lig_spec, cofactor_specs, template_keys = _build_molecule_specs_for_system(
            session, store, sys_obj
        )
        lig_res_clean = lig_spec.res_name if lig_spec is not None else ""

        for tc in selected_clusters:
            f_name = f"{sys_obj.name}_{c_run.name}_c{tc.cluster_rank}"
            if f_name in planned_frames:
                raise OrchestrationError(
                    f"Medoid ReceptorFrame name collision '{f_name}' in extraction plan."
                )
            planned_frames.add(f_name)
            s_name = f"{f_name}_{lig_res_clean}" if lig_res_clean else f_name
            if s_name in planned_systems:
                raise OrchestrationError(
                    f"Medoid MdSystem name collision '{s_name}' in extraction plan."
                )
            planned_systems.add(s_name)

        extract_spec = MedoidExtractionSpec(
            target_name=target_obj.name,
            system_name=sys_obj.name,
            clustering_name=c_run.name,
            parent_frame_id=parent_frame.id,
            membrane=sys_obj.membrane,
            feature_group=c_run.feature_group,
            align_group=c_run.align_group,
            dim_reduction=c_run.dim_reduction,
            clusters=tuple(
                MedoidClusterSpec(
                    cluster_id=tc.id,
                    rank=tc.cluster_rank,
                    medoid_frame=tc.medoid_frame,
                    medoid_replicate=f"rep_{tc.medoid_replicate}",
                    medoid_time_ns=tc.medoid_time_ns,
                    population=tc.population_fraction,
                    spread=tc.compactness_spread,
                )
                for tc in selected_clusters
            ),
            ligand=lig_spec,
            cofactors=cofactor_specs,
        )

        spec, entry = _build_medoid_task_spec(
            store=store,
            project_id=project_id,
            adapter=adapter,
            sys_obj=sys_obj,
            clustering_name=c_run.name,
            extract_spec=extract_spec,
            ref_pdb_key=ref_pdb_key,
            xtc_keys=xtc_keys,
            rep_numbers=tuple(r.replicate for r in cleaned_sorted),
            rep_labels=rep_labels,
            template_keys=template_keys,
            cluster_ranks=tuple(tc.cluster_rank for tc in selected_clusters),
            partition=partition,
        )
        specs.append(spec)
        entries.append(entry)

    return len(matched_runs), specs, entries


def reconcile_extract_medoids_manifest(
    project_dir: Path,
    store: ArtifactStore,
    *,
    manifest_path: Path | None = None,
) -> MedoidExtractReconcileResult:
    """Reconciles 3D medoid extraction receipts into 3NF ReceptorFrame, StructuralPose, and MdSystem."""
    proj_dir = project_dir.expanduser().resolve()
    m_path = (
        manifest_path.expanduser().resolve()
        if manifest_path is not None
        else (proj_dir / MEDOIDS_MANIFEST_FILENAME)
    )
    if not m_path.is_file():
        raise OrchestrationError(f"Medoid extraction manifest not found: {m_path}")

    manifest = MedoidExtractManifest.model_validate_json(m_path.read_text(encoding="utf-8"))
    expected = {e.task_id: e.receipt_key for e in manifest.tasks}

    frames_upserted = 0
    poses_upserted = 0
    systems_upserted = 0

    with project_session(proj_dir, create_if_missing=False) as session:
        summary = reconcile_receipts(session, store, expected_receipts=expected)
        for res in summary.succeeded_results:
            out_by_name = {o.logical_name: o.artifact_key for o in res.outputs}
            if "medoid_receipt" not in out_by_name:
                raise OrchestrationError(
                    f"Medoid extraction receipt missing 'medoid_receipt' for task '{res.task_id}'."
                )
            receipt = MedoidExtractionReceipt.model_validate_json(
                store.read_bytes(out_by_name["medoid_receipt"]).decode("utf-8")
            )

            frame_id_by_name: dict[str, int] = {}
            for fr in receipt.frames:
                tgt = get_or_create_target(session, name=fr.target_name)
                pdb_key = out_by_name[fr.pdb_logical_name]
                mae_key = (
                    out_by_name[fr.mae_logical_name]
                    if fr.mae_logical_name is not None and fr.mae_logical_name in out_by_name
                    else None
                )
                frame_row, _ = upsert_medoid_receptor_frame(
                    session,
                    target_id=tgt.id,
                    name=fr.frame_name,
                    parent_frame_id=fr.parent_frame_id,
                    source_cluster_id=fr.source_cluster_id,
                    artifact_key=pdb_key,
                    mae_artifact_key=mae_key,
                )
                frame_id_by_name[fr.frame_name] = frame_row.id
                frames_upserted += 1

            pose_by_name: dict[str, StructuralPose] = {}
            for ps in receipt.poses:
                frame_id = frame_id_by_name[ps.frame_name]
                sdf_key = out_by_name[ps.sdf_logical_name]
                pose_row = upsert_structural_pose(
                    session,
                    substance_state_id=ps.state_id,
                    receptor_frame_id=frame_id,
                    name=ps.pose_name,
                    role="ligand" if ps.is_primary_ligand else "cofactor",
                    res_name=ps.res_name,
                    chain_id=None,
                    resnum=None,
                    origin="md_centroid",
                    artifact_key=sdf_key,
                )
                pose_by_name[ps.pose_name] = pose_row
                poses_upserted += 1

            for sy in receipt.systems:
                tgt = get_or_create_target(session, name=sy.target_name)
                frame_id = frame_id_by_name[sy.frame_name]
                cof_rows = [pose_by_name[cn] for cn in sy.cofactor_pose_names]
                sys_row = upsert_md_system_for_frame(
                    session,
                    target_id=tgt.id,
                    receptor_frame_id=frame_id,
                    name=sy.system_name,
                    ligand_state_id=sy.ligand_state_id,
                    cofactors=cof_rows,
                    membrane=sy.membrane,
                )
                if sy.ligand_pose_name is not None and sy.ligand_pose_name in pose_by_name:
                    sys_row.ligand_pose_id = pose_by_name[sy.ligand_pose_name].id
                    session.flush()
                systems_upserted += 1

    return MedoidExtractReconcileResult(
        frames_upserted=frames_upserted,
        poses_upserted=poses_upserted,
        systems_upserted=systems_upserted,
        pending_tasks=summary.pending_task_ids,
        failed_tasks=tuple(r.task_id for r in summary.failed_results),
    )


def run_extract_medoids(
    project_dir: Path,
    store: ArtifactStore,
    pipeline_cfg: PipelineConfig,
    *,
    clustering: str,
    system: str | None = None,
    ranks: Sequence[str] | None = None,
    urgent: bool = False,
    local: bool = False,
    dry_run: bool = False,
    registry: EngineRegistry | None = None,
    slurm_engine: SlurmEngine | None = None,
) -> MedoidExtractRunResult:
    """Plans and executes 3D medoid complex extraction (`sbdd extract-medoids`)."""
    proj_dir = project_dir.expanduser().resolve()
    base_cfg, _ = _load_project_config_and_yaml(proj_dir)

    eng_registry = registry if registry is not None else EngineRegistry()
    if not eng_registry.has("analysis", MD_MEDOIDS_ENGINE_NAME):
        register_analysis_adapters(
            eng_registry,
            gromacs_bin=pipeline_cfg.tools.gromacs_bin,
            schrodinger_bin=pipeline_cfg.tools.schrodinger_bin,
        )
    adapter = eng_registry.get("analysis", MD_MEDOIDS_ENGINE_NAME)

    with project_session(proj_dir, create_if_missing=False) as session:
        total_sys, specs, entries = _plan_extract_medoids_tasks(
            session,
            store,
            project_id=base_cfg.project_id,
            adapter=adapter,
            clustering_name=clustering,
            system=system,
            ranks=ranks,
            urgent=urgent,
        )

    if not specs:
        return MedoidExtractRunResult(
            execution_mode="empty",
            total_systems=total_sys,
            dispatched_tasks=0,
        )

    if dry_run:
        return MedoidExtractRunResult(
            execution_mode="dry_run",
            total_systems=total_sys,
            dispatched_tasks=len(specs),
        )

    manifest_path = proj_dir / MEDOIDS_MANIFEST_FILENAME
    manifest_path.write_text(
        MedoidExtractManifest(tasks=tuple(entries)).model_dump_json(indent=2),
        encoding="utf-8",
    )

    if local:
        for spec in specs:
            res = execute_registered_task(
                spec,
                registry=eng_registry,
                store=store,
                tmpdir_env_var=pipeline_cfg.slurm.tmpdir_env_var,
            )
            if res.status != "succeeded":
                raise OrchestrationError(
                    f"Local medoid extraction task '{spec.task_id}' failed: {res.error_message}"
                )
        rec = reconcile_extract_medoids_manifest(
            proj_dir, store, manifest_path=manifest_path
        )
        return MedoidExtractRunResult(
            execution_mode="local",
            total_systems=total_sys,
            dispatched_tasks=len(specs),
            frames_upserted=rec.frames_upserted,
            poses_upserted=rec.poses_upserted,
            systems_upserted=rec.systems_upserted,
            manifest_path=manifest_path,
        )

    submissions, log_dir = _submit_specs(
        specs,
        project_id=base_cfg.project_id,
        subdir="medoids",
        store=store,
        pipeline_cfg=pipeline_cfg,
        slurm_engine=slurm_engine,
    )
    job_by_task = {sub.task_id: sub.slurm_job_id for sub in submissions}
    updated_entries = tuple(
        e.model_copy(update={"slurm_job_id": job_by_task.get(e.task_id)}) for e in entries
    )
    manifest_path.write_text(
        MedoidExtractManifest(tasks=updated_entries).model_dump_json(indent=2),
        encoding="utf-8",
    )
    return MedoidExtractRunResult(
        execution_mode="slurm",
        total_systems=total_sys,
        dispatched_tasks=len(specs),
        submitted_jobs=submissions,
        manifest_path=manifest_path,
        slurm_log_dir=log_dir,
    )
