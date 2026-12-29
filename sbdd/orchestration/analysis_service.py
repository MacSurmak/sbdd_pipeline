"""Post-MD trajectory cleaning (`clean-traj`), QC flagging (`flag-traj`), and stability metrics (`metrics`)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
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
    DbSession,
    MdSystem,
    TrajectoryReplicate,
    TrajectoryReplicateStatus,
    find_frame_ligand_docking_pose,
    find_frame_ligand_structural_pose,
    get_md_system_by_id,
    get_or_create_trajectory_replicate,
    get_trajectory_replicate_by_name,
    list_completed_replicates_for_system,
    list_completed_trajectory_chunks,
    list_md_system_cofactor_poses,
    project_session,
    query_md_systems,
    query_trajectory_replicates,
    update_trajectory_replicate_cleaned,
    update_trajectory_replicate_metrics,
)
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.analysis import (
    GROMACS_TRJCONV_ENGINE_NAME,
    MD_METRICS_ENGINE_NAME,
    MdMetricsTaskConfig,
    TrjconvTaskConfig,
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
from sbdd.orchestration.slurm import SlurmEngine, SlurmJobSubmission, resolve_slurm_log_dir
from sbdd.orchestration.worker import execute_registered_task
from sbdd.storage.protocol import ArtifactStore

CLEAN_TRAJ_MANIFEST_FILENAME: Final[str] = "clean_traj_manifest.json"
MD_METRICS_MANIFEST_FILENAME: Final[str] = "md_metrics_manifest.json"
_HASH_LEN: Final[int] = 12


class ManifestCleanTrajTask(BaseModel):
    """Manifest entry for one trajectory cleaning task (`GromacsTrjconvAdapter`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str = Field(min_length=1)
    md_system_id: int = Field(ge=1)
    system_name: str = Field(min_length=1)
    replicate: int = Field(ge=1)
    trajectory_name: str = Field(min_length=1)
    cleaned_end_ns: float = Field(gt=0.0)
    receipt_key: str = Field(min_length=1)
    slurm_job_id: str | None = None


class CleanTrajManifest(BaseModel):
    """Serializable manifest tracking dispatched trajectory cleaning tasks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tasks: tuple[ManifestCleanTrajTask, ...] = ()


class ManifestMdMetricsTask(BaseModel):
    """Manifest entry for one MD stability metrics task (`MdMetricsAdapter`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str = Field(min_length=1)
    replicate_id: int = Field(ge=1)
    trajectory_name: str = Field(min_length=1)
    system_name: str = Field(min_length=1)
    replicate: int = Field(ge=1)
    receipt_key: str = Field(min_length=1)
    slurm_job_id: str | None = None


class MdMetricsManifest(BaseModel):
    """Serializable manifest tracking dispatched MD stability metrics tasks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tasks: tuple[ManifestMdMetricsTask, ...] = ()


@dataclass(frozen=True)
class CleanTrajReconcileResult:
    """Summary of reconciling trajectory cleaning receipts into 3NF DB."""

    cleaned_trajectories: int
    pending_tasks: tuple[str, ...]
    failed_tasks: tuple[str, ...]


@dataclass(frozen=True)
class CleanTrajRunResult:
    """Outcome of `run_clean_traj` across local, Slurm, cache-hit, and dry-run modes."""

    execution_mode: Literal["cache_hit", "dry_run", "local", "slurm"]
    total_replicates: int
    dispatched_tasks: int
    cleaned_trajectories: int = 0
    submitted_jobs: tuple[SlurmJobSubmission, ...] = ()
    manifest_path: Path | None = None
    slurm_log_dir: Path | None = None


@dataclass(frozen=True)
class FlagTrajectoryResult:
    """Outcome of flagging a trajectory replicate status."""

    trajectory_name: str
    old_status: str
    new_status: TrajectoryReplicateStatus


@dataclass(frozen=True)
class TrajectoryMetricsSummaryRow:
    """Tabular view row of reconciled per-replicate MD stability metrics."""

    trajectory_name: str
    system_name: str
    replicate: int
    status: str
    cleaned_end_ns: float | None
    prot_bb_rmsd_mean_a: float | None
    prot_bb_rmsd_std_a: float | None
    prot_bb_rmsd_last_a: float | None
    lig_heavy_rmsd_mean_a: float | None
    lig_heavy_rmsd_last_a: float | None


@dataclass(frozen=True)
class MdMetricsReconcileResult:
    """Summary of reconciling MD metrics receipts into 3NF DB."""

    computed_trajectories: int
    pending_tasks: tuple[str, ...]
    failed_tasks: tuple[str, ...]


@dataclass(frozen=True)
class MdMetricsRunResult:
    """Outcome of `run_md_metrics` across local, Slurm, cache-hit, and dry-run modes."""

    execution_mode: Literal["cache_hit", "dry_run", "local", "slurm"]
    total_replicates: int
    dispatched_tasks: int
    computed_trajectories: int = 0
    submitted_jobs: tuple[SlurmJobSubmission, ...] = ()
    manifest_path: Path | None = None
    slurm_log_dir: Path | None = None
    rows: tuple[TrajectoryMetricsSummaryRow, ...] = ()


class _CleanScientificHashPayload(BaseModel):
    """Pure scientific identity of a trajectory cleaning task."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trajectory_name: str
    tpr_key: str
    dry_top_key: str
    xtc_keys: tuple[str, ...]
    pbc_center: str
    pbc_extract: str
    ligand_resname: str


class _MetricsScientificHashPayload(BaseModel):
    """Pure scientific identity of an MD stability metrics calculation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trajectory_name: str
    clean_xtc_key: str
    ref_pdb_key: str
    ligand_resname: str
    cofactor_resnames: tuple[str, ...]
    heavy_cutoff: float
    hyd_cutoff: float
    pol_cutoff: float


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


def _resolve_system_ligand_and_cofactors(
    session: DbSession,
    sys_obj: MdSystem,
) -> tuple[str, tuple[str, ...]]:
    lig_resname = ""
    if sys_obj.ligand_state_id is not None:
        pose = find_frame_ligand_structural_pose(
            session,
            receptor_frame_id=sys_obj.receptor_frame_id,
            substance_state_id=sys_obj.ligand_state_id,
        )
        if pose is not None and pose.res_name:
            lig_resname = pose.res_name.strip().upper()
        else:
            dock_pose = find_frame_ligand_docking_pose(
                session,
                receptor_frame_id=sys_obj.receptor_frame_id,
                substance_state_id=sys_obj.ligand_state_id,
            )
            if dock_pose is not None:
                lig_resname = "LIG"

    cof_poses = list_md_system_cofactor_poses(session, md_system_id=sys_obj.id)
    cofactors = tuple(
        sorted(
            {
                p.res_name.strip().upper()
                for p in cof_poses
                if p.res_name and p.res_name.strip()
            }
        )
    )
    return lig_resname, cofactors


def _require_store_key(store: ArtifactStore, key: str | None, label: str) -> str:
    if not key or not store.exists(key):
        raise OrchestrationError(
            f"Required artifact missing in ArtifactStore for {label}: {key!r}"
        )
    return key


def _extract_float_metric(
    metrics: dict[str, float | int | str | bool],
    key: str,
) -> float:
    raw = metrics.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise OrchestrationError(
            f"Expected numeric metric {key!r} in task receipt, got {raw!r}."
        )
    return float(raw)


def _extract_optional_float_metric(
    metrics: dict[str, float | int | str | bool],
    key: str,
) -> float | None:
    if key not in metrics:
        return None
    return _extract_float_metric(metrics, key)


def reconcile_clean_traj_manifest(
    project_dir: Path,
    store: ArtifactStore,
    *,
    manifest_path: Path | None = None,
) -> CleanTrajReconcileResult:
    """Reconciles completed trajectory cleaning receipts into 3NF `trajectory_replicates`."""
    proj_dir = project_dir.expanduser().resolve()
    m_path = (
        manifest_path.expanduser().resolve()
        if manifest_path is not None
        else (proj_dir / CLEAN_TRAJ_MANIFEST_FILENAME)
    )
    if not m_path.is_file():
        raise OrchestrationError(f"Clean-traj manifest not found: {m_path}")

    manifest = CleanTrajManifest.model_validate_json(m_path.read_text(encoding="utf-8"))
    expected = {e.task_id: e.receipt_key for e in manifest.tasks}
    entry_by_id = {e.task_id: e for e in manifest.tasks}

    cleaned = 0
    with project_session(proj_dir, create_if_missing=False) as session:
        summary = reconcile_receipts(session, store, expected_receipts=expected)
        for res in summary.succeeded_results:
            entry = entry_by_id[res.task_id]
            out_by_name = {o.logical_name: o.artifact_key for o in res.outputs}
            for req_k in ("clean_xtc", "ref_pdb", "clean_ndx"):
                if req_k not in out_by_name:
                    raise OrchestrationError(
                        f"Clean-traj receipt for '{entry.trajectory_name}' missing output {req_k!r}."
                    )
            update_trajectory_replicate_cleaned(
                session,
                md_system_id=entry.md_system_id,
                replicate=entry.replicate,
                name=entry.trajectory_name,
                cleaned_end_ns=entry.cleaned_end_ns,
                clean_xtc_key=out_by_name["clean_xtc"],
                ref_pdb_key=out_by_name["ref_pdb"],
                clean_ndx_key=out_by_name["clean_ndx"],
            )
            cleaned += 1

    return CleanTrajReconcileResult(
        cleaned_trajectories=cleaned,
        pending_tasks=summary.pending_task_ids,
        failed_tasks=tuple(r.task_id for r in summary.failed_results),
    )


def _plan_clean_traj_tasks(
    session: DbSession,
    store: ArtifactStore,
    *,
    base_cfg: ProjectConfig,
    raw_yaml: dict[str, JsonNode] | None,
    adapter: EngineAdapter,
    systems: Sequence[str] | None,
    target: str | None,
    traj_names: Sequence[str] | None,
    force: bool,
    urgent: bool,
) -> tuple[int, list[TaskSpec], list[ManifestCleanTrajTask]]:
    sys_tokens = split_csv_tokens(systems)
    traj_filter = set(split_csv_tokens(traj_names))
    md_systems = query_md_systems(
        session,
        systems=sys_tokens if sys_tokens else None,
        target=target,
        state_filter="ready",
    )

    partition: PartitionName = "urgent" if urgent else "main"
    total_replicates = 0
    specs: list[TaskSpec] = []
    entries: list[ManifestCleanTrajTask] = []

    for sys_obj in md_systems:
        reps = list_completed_replicates_for_system(session, md_system_id=sys_obj.id)
        if not reps:
            continue
        eff_cfg, _ = resolve_effective_config(
            base_cfg,
            raw_yaml_dict=raw_yaml,
            session=session,
            system_name=sys_obj.name,
        )
        lig_resname, _ = _resolve_system_ligand_and_cofactors(session, sys_obj)
        dry_top_key = _require_store_key(
            store, sys_obj.prmtop_artifact_key, f"{sys_obj.name}:dry_prmtop"
        )

        for rep in reps:
            traj_name = f"{sys_obj.name}_rep{rep}"
            if traj_filter and traj_name not in traj_filter:
                continue
            chunks = list_completed_trajectory_chunks(
                session, md_system_id=sys_obj.id, replicate=rep
            )
            if not chunks:
                continue
            total_replicates += 1

            rep_row = get_or_create_trajectory_replicate(
                session,
                md_system_id=sys_obj.id,
                replicate=rep,
                name=traj_name,
            )
            max_end_ns = float(chunks[-1].end_ns)
            if not force:
                if rep_row.status in ("drifted", "disabled"):
                    continue
                if (
                    rep_row.status == "cleaned"
                    and rep_row.cleaned_end_ns is not None
                    and rep_row.cleaned_end_ns >= max_end_ns
                    and rep_row.clean_xtc_artifact_key is not None
                    and store.exists(rep_row.clean_xtc_artifact_key)
                    and rep_row.ref_pdb_artifact_key is not None
                    and store.exists(rep_row.ref_pdb_artifact_key)
                ):
                    continue

            tpr_key = _require_store_key(
                store, chunks[0].tpr_artifact_key, f"{traj_name}:chunk1_tpr"
            )
            xtc_keys = tuple(
                _require_store_key(
                    store, ch.xtc_artifact_key, f"{traj_name}:chunk{ch.chunk_index}_xtc"
                )
                for ch in chunks
            )
            hash_payload = _CleanScientificHashPayload(
                trajectory_name=traj_name,
                tpr_key=tpr_key,
                dry_top_key=dry_top_key,
                xtc_keys=xtc_keys,
                pbc_center=eff_cfg.md.pbc_center,
                pbc_extract=eff_cfg.md.pbc_extract,
                ligand_resname=lig_resname,
            )
            clean_hash = compute_param_hash(hash_payload)
            short_h = clean_hash[:_HASH_LEN]
            task_id = f"trjconv_{traj_name}_{short_h}"
            output_prefix = f"systems/{sys_obj.name}/md/clean/rep{rep}/{short_h}"
            receipt_key = f"{output_prefix}/{task_id}_result.json"

            task_cfg = TrjconvTaskConfig(
                trajectory_name=traj_name,
                chunk_count=len(xtc_keys),
                pbc_center=eff_cfg.md.pbc_center,
                pbc_extract=eff_cfg.md.pbc_extract,
                ligand_resname=lig_resname,
            )
            input_artifacts: list[TaskInputArtifact] = [
                TaskInputArtifact(
                    logical_name="tpr",
                    artifact_key=tpr_key,
                    local_filename=Path(tpr_key).name,
                ),
                TaskInputArtifact(
                    logical_name="dry_top",
                    artifact_key=dry_top_key,
                    local_filename=Path(dry_top_key).name,
                ),
            ]
            for idx, x_key in enumerate(xtc_keys):
                input_artifacts.append(
                    TaskInputArtifact(
                        logical_name=f"xtc_{idx}",
                        artifact_key=x_key,
                        local_filename=f"chunk_{idx + 1}_{Path(x_key).name}",
                    )
                )

            staged_dummy = {
                art.logical_name: Path("../in") / art.local_filename
                for art in input_artifacts
            }
            cmd = adapter.build_command(staged_dummy, Path("."), task_cfg)
            base_res = cmd.resources if cmd.resources is not None else adapter.default_resources()
            cmd_with_part = cmd.model_copy(
                update={"resources": base_res.model_copy(update={"partition": partition})}
            )
            spec = TaskSpec(
                task_id=task_id,
                stage="analysis",
                engine=GROMACS_TRJCONV_ENGINE_NAME,
                param_hash=clean_hash,
                inputs=tuple(input_artifacts),
                output_prefix=output_prefix,
                command=cmd_with_part,
            )
            specs.append(spec)
            entries.append(
                ManifestCleanTrajTask(
                    task_id=task_id,
                    md_system_id=sys_obj.id,
                    system_name=sys_obj.name,
                    replicate=rep,
                    trajectory_name=traj_name,
                    cleaned_end_ns=max_end_ns,
                    receipt_key=receipt_key,
                )
            )

    return total_replicates, specs, entries


def _submit_analysis_specs(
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


def run_clean_traj(
    project_dir: Path,
    store: ArtifactStore,
    pipeline_cfg: PipelineConfig,
    *,
    systems: Sequence[str] | None = None,
    target: str | None = None,
    traj_names: Sequence[str] | None = None,
    force: bool = False,
    urgent: bool = False,
    local: bool = False,
    dry_run: bool = False,
    registry: EngineRegistry | None = None,
    slurm_engine: SlurmEngine | None = None,
) -> CleanTrajRunResult:
    """Plans and executes streaming GROMACS trajectory cleaning in scratch (`$SLURM_TMPDIR`)."""
    proj_dir = project_dir.expanduser().resolve()
    base_cfg, raw_yaml = _load_project_config_and_yaml(proj_dir)

    eng_registry = registry if registry is not None else EngineRegistry()
    if not eng_registry.has("analysis", GROMACS_TRJCONV_ENGINE_NAME):
        register_analysis_adapters(
            eng_registry, gromacs_bin=pipeline_cfg.tools.gromacs_bin
        )
    adapter = eng_registry.get("analysis", GROMACS_TRJCONV_ENGINE_NAME)

    existing_manifest = proj_dir / CLEAN_TRAJ_MANIFEST_FILENAME
    if not force and not dry_run and existing_manifest.is_file():
        reconcile_clean_traj_manifest(proj_dir, store, manifest_path=existing_manifest)

    with project_session(proj_dir, create_if_missing=False) as session:
        total_reps, specs, entries = _plan_clean_traj_tasks(
            session,
            store,
            base_cfg=base_cfg,
            raw_yaml=raw_yaml,
            adapter=adapter,
            systems=systems,
            target=target,
            traj_names=traj_names,
            force=force,
            urgent=urgent,
        )

    if not specs:
        return CleanTrajRunResult(
            execution_mode="cache_hit",
            total_replicates=total_reps,
            dispatched_tasks=0,
        )

    if dry_run:
        return CleanTrajRunResult(
            execution_mode="dry_run",
            total_replicates=total_reps,
            dispatched_tasks=len(specs),
        )

    manifest_path = proj_dir / CLEAN_TRAJ_MANIFEST_FILENAME
    manifest = CleanTrajManifest(tasks=tuple(entries))
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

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
                    f"Local trajectory cleaning task '{spec.task_id}' failed: {res.error_message}"
                )
        rec = reconcile_clean_traj_manifest(proj_dir, store, manifest_path=manifest_path)
        return CleanTrajRunResult(
            execution_mode="local",
            total_replicates=total_reps,
            dispatched_tasks=len(specs),
            cleaned_trajectories=rec.cleaned_trajectories,
            manifest_path=manifest_path,
        )

    submissions, log_dir = _submit_analysis_specs(
        specs,
        project_id=base_cfg.project_id,
        subdir="clean_traj",
        store=store,
        pipeline_cfg=pipeline_cfg,
        slurm_engine=slurm_engine,
    )
    job_by_task = {sub.task_id: sub.slurm_job_id for sub in submissions}
    updated_entries = tuple(
        e.model_copy(update={"slurm_job_id": job_by_task.get(e.task_id)})
        for e in entries
    )
    manifest_path.write_text(
        CleanTrajManifest(tasks=updated_entries).model_dump_json(indent=2),
        encoding="utf-8",
    )
    return CleanTrajRunResult(
        execution_mode="slurm",
        total_replicates=total_reps,
        dispatched_tasks=len(specs),
        submitted_jobs=submissions,
        manifest_path=manifest_path,
        slurm_log_dir=log_dir,
    )


def flag_trajectory(
    project_dir: Path,
    *,
    trajectory_name: str,
    status: TrajectoryReplicateStatus = "drifted",
    disable: bool = False,
    enable: bool = False,
) -> FlagTrajectoryResult:
    """Marks a trajectory replicate as `drifted`, `disabled`, or re-enables it."""
    if disable and enable:
        raise OrchestrationError("Cannot specify both --disable and --enable.")
    proj_dir = project_dir.expanduser().resolve()

    with project_session(proj_dir, create_if_missing=False) as session:
        row = get_trajectory_replicate_by_name(session, trajectory_name)
        if row is None:
            raise OrchestrationError(
                f"Trajectory '{trajectory_name}' not found in 3NF database."
            )
        old_status = row.status
        new_status: TrajectoryReplicateStatus
        if disable:
            new_status = "disabled"
        elif enable:
            new_status = "cleaned" if row.clean_xtc_artifact_key is not None else "raw"
        else:
            new_status = status
        row.status = new_status
        session.flush()

    return FlagTrajectoryResult(
        trajectory_name=trajectory_name,
        old_status=old_status,
        new_status=new_status,
    )


def reconcile_md_metrics_manifest(
    project_dir: Path,
    store: ArtifactStore,
    *,
    manifest_path: Path | None = None,
) -> MdMetricsReconcileResult:
    """Reconciles completed MD stability metrics receipts into `trajectory_replicates`."""
    proj_dir = project_dir.expanduser().resolve()
    m_path = (
        manifest_path.expanduser().resolve()
        if manifest_path is not None
        else (proj_dir / MD_METRICS_MANIFEST_FILENAME)
    )
    if not m_path.is_file():
        raise OrchestrationError(f"MD metrics manifest not found: {m_path}")

    manifest = MdMetricsManifest.model_validate_json(m_path.read_text(encoding="utf-8"))
    expected = {e.task_id: e.receipt_key for e in manifest.tasks}
    entry_by_id = {e.task_id: e for e in manifest.tasks}

    computed = 0
    with project_session(proj_dir, create_if_missing=False) as session:
        summary = reconcile_receipts(session, store, expected_receipts=expected)
        for res in summary.succeeded_results:
            entry = entry_by_id[res.task_id]
            out_by_name = {o.logical_name: o.artifact_key for o in res.outputs}
            for req_k in (
                "metrics_summary",
                "rmsd_csv",
                "rmsf_csv",
                "contacts_csv",
                "rmsd_plot",
            ):
                if req_k not in out_by_name:
                    raise OrchestrationError(
                        f"MD metrics receipt for '{entry.trajectory_name}' missing output {req_k!r}."
                    )
            update_trajectory_replicate_metrics(
                session,
                replicate_id=entry.replicate_id,
                metrics_summary_key=out_by_name["metrics_summary"],
                rmsd_csv_key=out_by_name["rmsd_csv"],
                rmsf_csv_key=out_by_name["rmsf_csv"],
                contacts_csv_key=out_by_name["contacts_csv"],
                rmsd_plot_key=out_by_name["rmsd_plot"],
                prot_bb_rmsd_mean_a=_extract_float_metric(res.metrics, "prot_bb_rmsd_mean_a"),
                prot_bb_rmsd_std_a=_extract_float_metric(res.metrics, "prot_bb_rmsd_std_a"),
                prot_bb_rmsd_last_a=_extract_float_metric(res.metrics, "prot_bb_rmsd_last_a"),
                lig_heavy_rmsd_mean_a=_extract_optional_float_metric(
                    res.metrics, "lig_heavy_rmsd_mean_a"
                ),
                lig_heavy_rmsd_last_a=_extract_optional_float_metric(
                    res.metrics, "lig_heavy_rmsd_last_a"
                ),
            )
            computed += 1

    return MdMetricsReconcileResult(
        computed_trajectories=computed,
        pending_tasks=summary.pending_task_ids,
        failed_tasks=tuple(r.task_id for r in summary.failed_results),
    )


def _snapshot_metrics_rows(
    session: DbSession,
    replicates: Sequence[TrajectoryReplicate],
) -> tuple[TrajectoryMetricsSummaryRow, ...]:
    rows: list[TrajectoryMetricsSummaryRow] = []
    for rep in replicates:
        sys_obj = get_md_system_by_id(session, rep.md_system_id)
        sys_name = sys_obj.name if sys_obj is not None else rep.name
        rows.append(
            TrajectoryMetricsSummaryRow(
                trajectory_name=rep.name,
                system_name=sys_name,
                replicate=rep.replicate,
                status=rep.status,
                cleaned_end_ns=rep.cleaned_end_ns,
                prot_bb_rmsd_mean_a=rep.prot_bb_rmsd_mean_a,
                prot_bb_rmsd_std_a=rep.prot_bb_rmsd_std_a,
                prot_bb_rmsd_last_a=rep.prot_bb_rmsd_last_a,
                lig_heavy_rmsd_mean_a=rep.lig_heavy_rmsd_mean_a,
                lig_heavy_rmsd_last_a=rep.lig_heavy_rmsd_last_a,
            )
        )
    return tuple(rows)


def _plan_md_metrics_tasks(
    session: DbSession,
    store: ArtifactStore,
    *,
    base_cfg: ProjectConfig,
    raw_yaml: dict[str, JsonNode] | None,
    adapter: EngineAdapter,
    systems: Sequence[str] | None,
    target: str | None,
    traj_names: Sequence[str] | None,
    force: bool,
    urgent: bool,
) -> tuple[list[TrajectoryReplicate], list[TaskSpec], list[ManifestMdMetricsTask]]:
    sys_tokens = split_csv_tokens(systems)
    traj_tokens = split_csv_tokens(traj_names)
    replicates = query_trajectory_replicates(
        session,
        systems=sys_tokens if sys_tokens else None,
        target=target,
        traj_names=traj_tokens if traj_tokens else None,
        statuses=("cleaned",),
    )
    partition: PartitionName = "urgent" if urgent else "main"
    specs: list[TaskSpec] = []
    entries: list[ManifestMdMetricsTask] = []

    for rep in replicates:
        sys_obj = get_md_system_by_id(session, rep.md_system_id)
        if sys_obj is None:
            raise OrchestrationError(
                f"MdSystem id={rep.md_system_id} missing for trajectory '{rep.name}'."
            )
        clean_xtc_key = _require_store_key(
            store, rep.clean_xtc_artifact_key, f"{rep.name}:clean_xtc"
        )
        ref_pdb_key = _require_store_key(
            store, rep.ref_pdb_artifact_key, f"{rep.name}:ref_pdb"
        )
        eff_cfg, _ = resolve_effective_config(
            base_cfg,
            raw_yaml_dict=raw_yaml,
            session=session,
            system_name=sys_obj.name,
        )
        lig_resname, cofactors = _resolve_system_ligand_and_cofactors(session, sys_obj)
        hash_payload = _MetricsScientificHashPayload(
            trajectory_name=rep.name,
            clean_xtc_key=clean_xtc_key,
            ref_pdb_key=ref_pdb_key,
            ligand_resname=lig_resname,
            cofactor_resnames=cofactors,
            heavy_cutoff=eff_cfg.analysis.heavy_cutoff,
            hyd_cutoff=eff_cfg.analysis.hyd_cutoff,
            pol_cutoff=eff_cfg.analysis.pol_cutoff,
        )
        metrics_hash = compute_param_hash(hash_payload)
        short_h = metrics_hash[:_HASH_LEN]
        output_prefix = f"systems/{sys_obj.name}/md/metrics/rep{rep.replicate}/{short_h}"
        expected_summary_key = f"{output_prefix}/md_metrics_summary.json"

        if (
            not force
            and rep.metrics_summary_artifact_key == expected_summary_key
            and store.exists(expected_summary_key)
        ):
            continue

        task_id = f"metrics_{rep.name}_{short_h}"
        receipt_key = f"{output_prefix}/{task_id}_result.json"
        task_cfg = MdMetricsTaskConfig(
            trajectory_name=rep.name,
            ligand_resname=lig_resname,
            cofactor_resnames=cofactors,
            heavy_cutoff=eff_cfg.analysis.heavy_cutoff,
            hyd_cutoff=eff_cfg.analysis.hyd_cutoff,
            pol_cutoff=eff_cfg.analysis.pol_cutoff,
        )
        input_artifacts = (
            TaskInputArtifact(
                logical_name="ref_pdb",
                artifact_key=ref_pdb_key,
                local_filename=Path(ref_pdb_key).name,
            ),
            TaskInputArtifact(
                logical_name="clean_xtc",
                artifact_key=clean_xtc_key,
                local_filename=Path(clean_xtc_key).name,
            ),
        )
        staged_dummy = {
            art.logical_name: Path("../in") / art.local_filename
            for art in input_artifacts
        }
        cmd = adapter.build_command(staged_dummy, Path("."), task_cfg)
        base_res = cmd.resources if cmd.resources is not None else adapter.default_resources()
        cmd_with_part = cmd.model_copy(
            update={"resources": base_res.model_copy(update={"partition": partition})}
        )
        spec = TaskSpec(
            task_id=task_id,
            stage="analysis",
            engine=MD_METRICS_ENGINE_NAME,
            param_hash=metrics_hash,
            inputs=input_artifacts,
            output_prefix=output_prefix,
            command=cmd_with_part,
        )
        specs.append(spec)
        entries.append(
            ManifestMdMetricsTask(
                task_id=task_id,
                replicate_id=rep.id,
                trajectory_name=rep.name,
                system_name=sys_obj.name,
                replicate=rep.replicate,
                receipt_key=receipt_key,
            )
        )

    return replicates, specs, entries


def run_md_metrics(
    project_dir: Path,
    store: ArtifactStore,
    pipeline_cfg: PipelineConfig,
    *,
    systems: Sequence[str] | None = None,
    target: str | None = None,
    traj_names: Sequence[str] | None = None,
    force: bool = False,
    urgent: bool = False,
    local: bool = False,
    dry_run: bool = False,
    registry: EngineRegistry | None = None,
    slurm_engine: SlurmEngine | None = None,
) -> MdMetricsRunResult:
    """Computes RMSD, RMSF, and protein-ligand contacts on cleaned trajectories."""
    proj_dir = project_dir.expanduser().resolve()
    base_cfg, raw_yaml = _load_project_config_and_yaml(proj_dir)

    eng_registry = registry if registry is not None else EngineRegistry()
    if not eng_registry.has("analysis", MD_METRICS_ENGINE_NAME):
        register_analysis_adapters(
            eng_registry, gromacs_bin=pipeline_cfg.tools.gromacs_bin
        )
    adapter = eng_registry.get("analysis", MD_METRICS_ENGINE_NAME)

    existing_manifest = proj_dir / MD_METRICS_MANIFEST_FILENAME
    if not force and not dry_run and existing_manifest.is_file():
        reconcile_md_metrics_manifest(proj_dir, store, manifest_path=existing_manifest)

    with project_session(proj_dir, create_if_missing=False) as session:
        replicates, specs, entries = _plan_md_metrics_tasks(
            session,
            store,
            base_cfg=base_cfg,
            raw_yaml=raw_yaml,
            adapter=adapter,
            systems=systems,
            target=target,
            traj_names=traj_names,
            force=force,
            urgent=urgent,
        )
        rows = _snapshot_metrics_rows(session, replicates)

    if not specs:
        return MdMetricsRunResult(
            execution_mode="cache_hit",
            total_replicates=len(replicates),
            dispatched_tasks=0,
            rows=rows,
        )

    if dry_run:
        return MdMetricsRunResult(
            execution_mode="dry_run",
            total_replicates=len(replicates),
            dispatched_tasks=len(specs),
            rows=rows,
        )

    manifest_path = proj_dir / MD_METRICS_MANIFEST_FILENAME
    manifest_path.write_text(
        MdMetricsManifest(tasks=tuple(entries)).model_dump_json(indent=2),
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
                    f"Local MD metrics task '{spec.task_id}' failed: {res.error_message}"
                )
        rec = reconcile_md_metrics_manifest(proj_dir, store, manifest_path=manifest_path)
        with project_session(proj_dir, create_if_missing=False) as session:
            refreshed = query_trajectory_replicates(
                session,
                systems=split_csv_tokens(systems) or None,
                target=target,
                traj_names=split_csv_tokens(traj_names) or None,
                statuses=("cleaned",),
            )
            updated_rows = _snapshot_metrics_rows(session, refreshed)
        return MdMetricsRunResult(
            execution_mode="local",
            total_replicates=len(replicates),
            dispatched_tasks=len(specs),
            computed_trajectories=rec.computed_trajectories,
            manifest_path=manifest_path,
            rows=updated_rows,
        )

    submissions, log_dir = _submit_analysis_specs(
        specs,
        project_id=base_cfg.project_id,
        subdir="md_metrics",
        store=store,
        pipeline_cfg=pipeline_cfg,
        slurm_engine=slurm_engine,
    )
    job_by_task = {sub.task_id: sub.slurm_job_id for sub in submissions}
    updated_entries = tuple(
        e.model_copy(update={"slurm_job_id": job_by_task.get(e.task_id)})
        for e in entries
    )
    manifest_path.write_text(
        MdMetricsManifest(tasks=updated_entries).model_dump_json(indent=2),
        encoding="utf-8",
    )
    return MdMetricsRunResult(
        execution_mode="slurm",
        total_replicates=len(replicates),
        dispatched_tasks=len(specs),
        submitted_jobs=submissions,
        manifest_path=manifest_path,
        slurm_log_dir=log_dir,
        rows=rows,
    )
