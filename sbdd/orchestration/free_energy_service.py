"""Orchestration services for continuum MM-PBSA/GBSA (`sbdd mmpbsa`) and stratification (`sbdd stratify`)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sbdd.config import (
    ConfigRepository,
    PipelineConfig,
    ProjectConfig,
    compute_param_hash,
    resolve_effective_config,
)
from sbdd.config.resolver import JsonNode
from sbdd.db import (
    BasinStratifyUpdate,
    ClusteringRun,
    DbSession,
    MdSystem,
    MmpbsaReplicate,
    TrajectoryReplicate,
    find_frame_ligand_structural_pose,
    get_md_system_by_id,
    upsert_config_snapshot,
    get_receptor_frame_by_id,
    list_clustering_runs,
    list_mmpbsa_replicates,
    project_session,
    query_md_systems,
    query_trajectory_replicates,
    register_artifact,
    save_stratification_results,
    upsert_mmpbsa_replicate,
)
from sbdd.domain.chem.mae import extract_mae_ct_float_property
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.analysis.adapters import (
    GMX_MMPBSA_ENGINE_NAME,
    MmpbsaTaskConfig,
    register_analysis_adapters,
)
from sbdd.engines.analysis.stratify import (
    StratifyClusterStatPayload,
    StratifyReplicateInput,
    StratifySummaryPayload,
    stratify_system_mmpbsa,
)
from sbdd.engines.gromacs.mmpbsa import MmpbsaMethod, MmpbsaSummaryPayload
from sbdd.orchestration.contracts import (
    PartitionName,
    TaskInputArtifact,
    TaskResult,
    TaskSpec,
    split_csv_tokens,
)
from sbdd.orchestration.registry import EngineAdapter, EngineRegistry
from sbdd.orchestration.slurm import (
    SlurmEngine,
    SlurmJobSubmission,
    resolve_slurm_log_dir,
)
from sbdd.orchestration.worker import execute_registered_task
from sbdd.storage import ArtifactRef, ArtifactStore

MMPBSA_MANIFEST_FILENAME: Final[str] = "mmpbsa_manifest.json"
_HASH_LEN: Final[int] = 16
_GRID_TOLERANCE: Final[float] = 1e-3
_MEMBRANE_THICKNESS_PROP: Final[str] = "r_psp_Prime_Membrane_Thickness"


class ManifestMmpbsaTask(BaseModel):
    """Manifest entry tracking one per-replicate `gmx_MMPBSA` task."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str = Field(min_length=1)
    md_system_id: int = Field(ge=1)
    system_name: str = Field(min_length=1)
    replicate: int = Field(ge=1)
    config_hash: str = Field(min_length=1)
    config_json: str = Field(min_length=2)
    start_ns: float = Field(ge=0.0)
    sample_interval_ps: float = Field(gt=0.0)
    receipt_key: str = Field(min_length=1)


class MmpbsaDispatchManifest(BaseModel):
    """Persistent Slurm/local dispatch manifest for `sbdd mmpbsa`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    project_id: str = Field(min_length=1)
    tasks: tuple[ManifestMmpbsaTask, ...]


@dataclass(frozen=True)
class MmpbsaReplicatePreview:
    """Summary row for display in CLI Rich table after `sbdd mmpbsa`."""

    system_name: str
    replicate: int
    method: str
    n_frames: int
    delta_g_mean: float
    delta_g_sem: float
    has_decomp: bool


@dataclass(frozen=True)
class MmpbsaReconcileResult:
    """Outcome of reconciling `gmx_MMPBSA` receipts into 3NF `mmpbsa_replicates`."""

    replicates_saved: int
    previews: tuple[MmpbsaReplicatePreview, ...]
    pending_tasks: tuple[str, ...]
    failed_tasks: tuple[str, ...]


@dataclass(frozen=True)
class MmpbsaRunResult:
    """Outcome of `run_mmpbsa` across empty, dry-run, local, and Slurm modes."""

    execution_mode: Literal["empty", "dry_run", "local", "slurm"]
    total_replicates: int
    dispatched_tasks: int
    replicates_saved: int = 0
    previews: tuple[MmpbsaReplicatePreview, ...] = ()
    submitted_jobs: tuple[SlurmJobSubmission, ...] = ()
    manifest_path: Path | None = None
    slurm_log_dir: Path | None = None


@dataclass(frozen=True)
class SystemStratifyResult:
    """Stratification outcome for a single physical MdSystem."""

    system_name: str
    clustering_name: str
    equilibrium_mean_delta_g: float
    equilibrium_sem_delta_g: float
    equilibrium_samples: int
    total_samples: int
    clusters: tuple[StratifyClusterStatPayload, ...]
    summary_artifact_key: str
    plot_artifact_key: str
    timeseries_artifact_key: str


class _MmpbsaScientificHashPayload(BaseModel):
    """Pure scientific identity of a per-replicate `gmx_MMPBSA` calculation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    system_name: str
    replicate: int
    clean_xtc_key: str
    ref_pdb_key: str
    dry_prmtop_key: str
    clean_ndx_key: str
    ligand_resname: str
    start_ns: float
    sample_interval_ps: float
    temp_k: float
    salt_conc: float
    method: MmpbsaMethod
    gb_model: int
    emem: float
    indi: float
    fillratio: float
    membrane: bool
    membrane_thickness: float | None
    decomp: bool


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


def _resolve_holo_ligand_resname(session: DbSession, sys_obj: MdSystem) -> str:
    if sys_obj.ligand_state_id is None:
        raise OrchestrationError(
            f"System '{sys_obj.name}' is an Apo system. "
            "MM-PBSA binding free energy requires a Holo system with a bound ligand."
        )
    pose = find_frame_ligand_structural_pose(
        session,
        receptor_frame_id=sys_obj.receptor_frame_id,
        substance_state_id=sys_obj.ligand_state_id,
    )
    if pose is not None and pose.res_name:
        return pose.res_name.strip().upper()
    return "LIG"


def _resolve_system_membrane_thickness(
    session: DbSession,
    store: ArtifactStore,
    sys_obj: MdSystem,
    *,
    explicit_thickness: float | None,
) -> float | None:
    """
    Resolves physical membrane slab thickness (A) for a membrane MdSystem by checking:
      1. Explicit caller override
      2. Walking `ReceptorFrame -> parent_frame` MAE artifacts for `r_psp_Prime_Membrane_Thickness`
    Raises OrchestrationError if `sys_obj.membrane` is True and thickness cannot be determined.
    """
    if not sys_obj.membrane:
        return None
    if explicit_thickness is not None:
        if explicit_thickness <= 0.0:
            raise OrchestrationError(
                f"Membrane thickness must be strictly positive, got {explicit_thickness}."
            )
        return explicit_thickness

    curr_id: int | None = sys_obj.receptor_frame_id
    visited: set[int] = set()
    with tempfile.TemporaryDirectory(prefix="sbdd_mae_thick_") as tmp_str:
        tmp_dir = Path(tmp_str)
        while curr_id is not None and curr_id not in visited:
            visited.add(curr_id)
            frame = get_receptor_frame_by_id(session, curr_id)
            if frame is None:
                break
            if frame.mae_artifact_key and store.exists(frame.mae_artifact_key):
                local_mae = tmp_dir / f"frame_{frame.id}.mae"
                store.get_file(frame.mae_artifact_key, local_mae)
                thick = extract_mae_ct_float_property(local_mae, _MEMBRANE_THICKNESS_PROP)
                if thick is not None and thick > 0.0:
                    return thick
            curr_id = frame.parent_frame_id

    raise OrchestrationError(
        f"Membrane is enabled for system '{sys_obj.name}', but positive "
        f"'{_MEMBRANE_THICKNESS_PROP}' was not found in its ReceptorFrame MAE lineage. "
        "Provide --membrane-thickness explicitly."
    )


def _submit_mmpbsa_specs(
    specs: Sequence[TaskSpec],
    *,
    project_id: str,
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
        spec_key = f"_runs/{project_id}/mmpbsa/{spec.task_id}_spec.json"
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


def _plan_mmpbsa_tasks(
    session: DbSession,
    store: ArtifactStore,
    *,
    base_cfg: ProjectConfig,
    raw_yaml: dict[str, JsonNode] | None,
    adapter: EngineAdapter,
    systems: Sequence[str] | None,
    target: str | None,
    traj_names: Sequence[str] | None,
    membrane_thickness: float | None,
    cpus_override: int | None,
    urgent: bool,
) -> tuple[int, list[TaskSpec], list[ManifestMmpbsaTask]]:
    reps = query_trajectory_replicates(
        session,
        systems=split_csv_tokens(systems) or None,
        target=target,
        traj_names=split_csv_tokens(traj_names) or None,
        statuses=("cleaned",),
    )
    if not reps:
        return 0, [], []

    partition: PartitionName = "urgent" if urgent else "main"
    specs: list[TaskSpec] = []
    entries: list[ManifestMmpbsaTask] = []
    default_cpus = adapter.default_resources().cpus

    for rep in reps:
        sys_obj = get_md_system_by_id(session, rep.md_system_id)
        if sys_obj is None:
            continue

        eff_cfg, _ = resolve_effective_config(
            base_cfg, raw_yaml_dict=raw_yaml, session=session, system_name=sys_obj.name
        )
        lig_resname = _resolve_holo_ligand_resname(session, sys_obj)
        clean_xtc_key = _require_store_key(
            store, rep.clean_xtc_artifact_key, f"{rep.name}:clean_xtc"
        )
        ref_pdb_key = _require_store_key(
            store, rep.ref_pdb_artifact_key, f"{rep.name}:ref_pdb"
        )
        clean_ndx_key = _require_store_key(
            store, rep.clean_ndx_artifact_key, f"{rep.name}:clean_ndx"
        )
        dry_prmtop_key = _require_store_key(
            store, sys_obj.prmtop_artifact_key, f"{sys_obj.name}:dry_prmtop"
        )
        mem_thick = _resolve_system_membrane_thickness(
            session, store, sys_obj, explicit_thickness=membrane_thickness
        )

        hash_payload = _MmpbsaScientificHashPayload(
            system_name=sys_obj.name,
            replicate=rep.replicate,
            clean_xtc_key=clean_xtc_key,
            ref_pdb_key=ref_pdb_key,
            dry_prmtop_key=dry_prmtop_key,
            clean_ndx_key=clean_ndx_key,
            ligand_resname=lig_resname,
            start_ns=eff_cfg.analysis.start_ns,
            sample_interval_ps=eff_cfg.analysis.sample_interval_ps,
            temp_k=eff_cfg.conditions.temperature_k,
            salt_conc=eff_cfg.conditions.salt_conc,
            method=eff_cfg.analysis.mmpbsa_method,
            gb_model=eff_cfg.analysis.gb_model,
            emem=eff_cfg.analysis.emem,
            indi=eff_cfg.analysis.indi,
            fillratio=eff_cfg.analysis.pb_fillratio,
            membrane=sys_obj.membrane,
            membrane_thickness=mem_thick,
            decomp=eff_cfg.analysis.per_residue_decomp,
        )
        m_hash = compute_param_hash(hash_payload)
        short_h = m_hash[:_HASH_LEN]
        task_id = f"mmpbsa_{sys_obj.name}_r{rep.replicate}_{short_h}"
        output_prefix = f"systems/{sys_obj.name}/md/mmpbsa/rep_{rep.replicate}/{short_h}"
        receipt_key = f"{output_prefix}/{task_id}_result.json"

        input_artifacts = (
            TaskInputArtifact(
                logical_name="clean_xtc",
                artifact_key=clean_xtc_key,
                local_filename=Path(clean_xtc_key).name,
            ),
            TaskInputArtifact(
                logical_name="ref_pdb",
                artifact_key=ref_pdb_key,
                local_filename=Path(ref_pdb_key).name,
            ),
            TaskInputArtifact(
                logical_name="topol",
                artifact_key=dry_prmtop_key,
                local_filename=Path(dry_prmtop_key).name,
            ),
            TaskInputArtifact(
                logical_name="ndx",
                artifact_key=clean_ndx_key,
                local_filename=Path(clean_ndx_key).name,
            ),
        )
        eff_cpus = cpus_override if cpus_override is not None else default_cpus
        task_cfg = MmpbsaTaskConfig(
            system_name=sys_obj.name,
            replicate=rep.replicate,
            ligand_resname=lig_resname,
            start_ns=eff_cfg.analysis.start_ns,
            sample_interval_ps=eff_cfg.analysis.sample_interval_ps,
            temp_k=eff_cfg.conditions.temperature_k,
            salt_conc=eff_cfg.conditions.salt_conc,
            cpus=eff_cpus,
            method=eff_cfg.analysis.mmpbsa_method,
            gb_model=eff_cfg.analysis.gb_model,
            emem=eff_cfg.analysis.emem,
            indi=eff_cfg.analysis.indi,
            fillratio=eff_cfg.analysis.pb_fillratio,
            membrane=sys_obj.membrane,
            membrane_thickness=mem_thick,
            decomp=eff_cfg.analysis.per_residue_decomp,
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
                engine=GMX_MMPBSA_ENGINE_NAME,
                param_hash=m_hash,
                inputs=input_artifacts,
                output_prefix=output_prefix,
                command=cmd_with_part,
            )
        )
        entries.append(
            ManifestMmpbsaTask(
                task_id=task_id,
                md_system_id=sys_obj.id,
                system_name=sys_obj.name,
                replicate=rep.replicate,
                config_hash=m_hash,
                config_json=hash_payload.model_dump_json(),
                start_ns=eff_cfg.analysis.start_ns,
                sample_interval_ps=eff_cfg.analysis.sample_interval_ps,
                receipt_key=receipt_key,
            )
        )

    return len(reps), specs, entries


def reconcile_mmpbsa_manifest(
    project_dir: Path,
    store: ArtifactStore,
    *,
    manifest_path: Path | None = None,
) -> MmpbsaReconcileResult:
    """Reconciles completed `gmx_MMPBSA` receipts into 3NF `mmpbsa_replicates` rows."""
    proj_dir = project_dir.expanduser().resolve()
    m_path = (
        manifest_path.expanduser().resolve()
        if manifest_path is not None
        else proj_dir / MMPBSA_MANIFEST_FILENAME
    )
    if not m_path.exists():
        raise OrchestrationError(f"MM-PBSA manifest not found: {m_path}")

    try:
        manifest = MmpbsaDispatchManifest.model_validate_json(
            m_path.read_text(encoding="utf-8")
        )
    except ValidationError as exc:
        raise OrchestrationError(f"Invalid MM-PBSA manifest {m_path}: {exc}") from exc

    saved = 0
    previews: list[MmpbsaReplicatePreview] = []
    pending: list[str] = []
    failed: list[str] = []

    with project_session(proj_dir) as session:
        for entry in manifest.tasks:
            if not store.exists(entry.receipt_key):
                pending.append(entry.task_id)
                continue

            res = TaskResult.model_validate_json(
                store.read_bytes(entry.receipt_key).decode("utf-8")
            )
            if res.status != "succeeded":
                failed.append(entry.task_id)
                continue

            out_by_name = {out.logical_name: out.artifact_key for out in res.outputs}
            for req_out in ("mmpbsa_csv", "mmpbsa_summary"):
                if req_out not in out_by_name:
                    raise OrchestrationError(
                        f"MM-PBSA task '{entry.task_id}' missing required output '{req_out}'."
                    )

            for out in res.outputs:
                register_artifact(
                    session,
                    ArtifactRef(
                        key=out.artifact_key,
                        sha256=out.sha256,
                        size_bytes=out.size_bytes,
                    ),
                    kind=out.kind,
                    overwrite=True,
                )

            summary = MmpbsaSummaryPayload.model_validate_json(
                store.read_bytes(out_by_name["mmpbsa_summary"]).decode("utf-8")
            )
            cfg_snap = upsert_config_snapshot(
                session,
                stage="analysis",
                engine=GMX_MMPBSA_ENGINE_NAME,
                param_hash=entry.config_hash,
                canonical_json=entry.config_json,
            )
            decomp_key = out_by_name.get("decomp_csv")
            upsert_mmpbsa_replicate(
                session,
                md_system_id=entry.md_system_id,
                replicate=entry.replicate,
                config_snapshot_id=cfg_snap.id,
                delta_g_mean=summary.delta_g_mean,
                delta_g_sem=summary.delta_g_sem,
                csv_artifact_key=out_by_name["mmpbsa_csv"],
                start_ns=entry.start_ns,
                sample_interval_ps=entry.sample_interval_ps,
                decomp_csv_artifact_key=decomp_key,
            )
            saved += 1
            previews.append(
                MmpbsaReplicatePreview(
                    system_name=entry.system_name,
                    replicate=entry.replicate,
                    method=summary.method,
                    n_frames=summary.n_frames,
                    delta_g_mean=summary.delta_g_mean,
                    delta_g_sem=summary.delta_g_sem,
                    has_decomp=summary.has_decomp,
                )
            )

    return MmpbsaReconcileResult(
        replicates_saved=saved,
        previews=tuple(previews),
        pending_tasks=tuple(pending),
        failed_tasks=tuple(failed),
    )


def run_mmpbsa(
    project_dir: Path,
    store: ArtifactStore,
    pipeline_cfg: PipelineConfig,
    *,
    registry: EngineRegistry | None = None,
    systems: Sequence[str] | None = None,
    target: str | None = None,
    traj_names: Sequence[str] | None = None,
    membrane_thickness: float | None = None,
    cpus: int | None = None,
    urgent: bool = False,
    local: bool = False,
    dry_run: bool = False,
    slurm_engine: SlurmEngine | None = None,
) -> MmpbsaRunResult:
    """Plans, dispatches (local or Slurm), and reconciles per-replicate `gmx_MMPBSA` jobs."""
    proj_dir = project_dir.expanduser().resolve()
    base_cfg, raw_yaml = _load_project_config_and_yaml(proj_dir)
    eng_registry = registry if registry is not None else EngineRegistry()
    if registry is None:
        register_analysis_adapters(
            eng_registry,
            gromacs_bin=pipeline_cfg.tools.gromacs_bin,
            schrodinger_bin=pipeline_cfg.tools.schrodinger_bin,
            gmx_mmpbsa_bin=pipeline_cfg.tools.gmx_mmpbsa_bin,
            mpirun_bin=pipeline_cfg.tools.mpirun_bin,
        )
    adapter = eng_registry.get("analysis", GMX_MMPBSA_ENGINE_NAME)

    with project_session(proj_dir) as session:
        total_reps, specs, entries = _plan_mmpbsa_tasks(
            session,
            store,
            base_cfg=base_cfg,
            raw_yaml=raw_yaml,
            adapter=adapter,
            systems=systems,
            target=target,
            traj_names=traj_names,
            membrane_thickness=membrane_thickness,
            cpus_override=cpus,
            urgent=urgent,
        )

    if total_reps == 0:
        return MmpbsaRunResult(
            execution_mode="empty", total_replicates=0, dispatched_tasks=0
        )
    if dry_run:
        return MmpbsaRunResult(
            execution_mode="dry_run",
            total_replicates=total_reps,
            dispatched_tasks=len(specs),
        )

    manifest_path = proj_dir / MMPBSA_MANIFEST_FILENAME
    manifest_obj = MmpbsaDispatchManifest(
        project_id=base_cfg.project_id, tasks=tuple(entries)
    )
    manifest_path.write_text(
        manifest_obj.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    if local:
        for spec in specs:
            execute_registered_task(spec, store=store, registry=eng_registry, tmpdir_env_var=pipeline_cfg.slurm.tmpdir_env_var)
        rec = reconcile_mmpbsa_manifest(proj_dir, store, manifest_path=manifest_path)
        if rec.failed_tasks or rec.pending_tasks:
            raise OrchestrationError(
                f"Local MM-PBSA incomplete: failed={rec.failed_tasks}, pending={rec.pending_tasks}"
            )
        return MmpbsaRunResult(
            execution_mode="local",
            total_replicates=total_reps,
            dispatched_tasks=len(specs),
            replicates_saved=rec.replicates_saved,
            previews=rec.previews,
            manifest_path=manifest_path,
        )

    submitted, log_dir = _submit_mmpbsa_specs(
        specs,
        project_id=base_cfg.project_id,
        store=store,
        pipeline_cfg=pipeline_cfg,
        slurm_engine=slurm_engine,
    )
    return MmpbsaRunResult(
        execution_mode="slurm",
        total_replicates=total_reps,
        dispatched_tasks=len(specs),
        submitted_jobs=submitted,
        manifest_path=manifest_path,
        slurm_log_dir=log_dir,
    )


def _select_target_systems_for_stratify(
    session: DbSession,
    *,
    system: str | None,
    all_systems: bool,
) -> list[MdSystem]:
    if system and not all_systems:
        matched = query_md_systems(session, systems=[system.strip()])
        if not matched:
            raise OrchestrationError(f"MdSystem '{system}' not found in 3NF database.")
        return matched

    all_c_runs = list_clustering_runs(session)
    all_mm_reps = list_mmpbsa_replicates(session)
    sys_ids_with_both = sorted(
        {cr.md_system_id for cr in all_c_runs} & {mr.md_system_id for mr in all_mm_reps}
    )
    if not sys_ids_with_both:
        raise OrchestrationError(
            "No physical MdSystems found having both MM-PBSA and Clustering runs."
        )
    result: list[MdSystem] = []
    for sys_id in sys_ids_with_both:
        sys_obj = get_md_system_by_id(session, sys_id)
        if sys_obj is not None:
            result.append(sys_obj)
    return result


def _validate_provenance_grid(
    sys_name: str,
    c_run: ClusteringRun,
    latest_mm_by_rep: dict[int, MmpbsaReplicate],
) -> None:
    if c_run.start_ns is None or c_run.sample_interval_ps is None:
        return
    for rep_idx, m_row in sorted(latest_mm_by_rep.items()):
        if m_row.start_ns is None or m_row.sample_interval_ps is None:
            continue
        if (
            abs(m_row.start_ns - c_run.start_ns) > _GRID_TOLERANCE
            or abs(m_row.sample_interval_ps - c_run.sample_interval_ps) > _GRID_TOLERANCE
        ):
            raise OrchestrationError(
                f"SSOT provenance conflict for '{sys_name}' rep_{rep_idx}: "
                f"MM-PBSA grid ({m_row.start_ns} ns, {m_row.sample_interval_ps} ps) "
                f"diverges from ClusteringRun '{c_run.name}' "
                f"({c_run.start_ns} ns, {c_run.sample_interval_ps} ps)."
            )


def _stratify_one_system(
    session: DbSession,
    store: ArtifactStore,
    *,
    sys_obj: MdSystem,
    c_run: ClusteringRun,
    latest_mm_by_rep: dict[int, MmpbsaReplicate],
    cleaned_by_rep: dict[int, TrajectoryReplicate],
    eff_cfg: ProjectConfig,
    plateau_enabled: bool,
) -> SystemStratifyResult:
    _validate_provenance_grid(sys_obj.name, c_run, latest_mm_by_rep)
    p_cfg = eff_cfg.analysis.plateau_detection

    with tempfile.TemporaryDirectory(prefix=f"sbdd_strat_{sys_obj.name}_") as tmp_str:
        tmp_dir = Path(tmp_str)
        labels_local = tmp_dir / "cluster_labels.npy"
        time_map_local = tmp_dir / "frame_time_map.json"
        store.get_file(
            _require_store_key(store, c_run.labels_artifact_key, f"{c_run.name}:labels"),
            labels_local,
        )
        store.get_file(
            _require_store_key(store, c_run.time_map_artifact_key, f"{c_run.name}:time_map"),
            time_map_local,
        )

        manifest_records: list[StratifyReplicateInput] = []
        for rep_idx in sorted(latest_mm_by_rep.keys()):
            mm_row = latest_mm_by_rep[rep_idx]
            if rep_idx not in cleaned_by_rep:
                raise OrchestrationError(
                    f"Cleaned TrajectoryReplicate rep_{rep_idx} missing for '{sys_obj.name}'."
                )
            rep_row = cleaned_by_rep[rep_idx]
            rmsd_key = _require_store_key(
                store, rep_row.rmsd_csv_artifact_key, f"{rep_row.name}:rmsd_csv"
            )
            mm_csv_local = tmp_dir / f"rep_{rep_idx}_mmpbsa.csv"
            rmsd_csv_local = tmp_dir / f"rep_{rep_idx}_rmsd.csv"
            store.get_file(
                _require_store_key(store, mm_row.csv_artifact_key, f"{rep_row.name}:mmpbsa_csv"),
                mm_csv_local,
            )
            store.get_file(rmsd_key, rmsd_csv_local)
            manifest_records.append(
                StratifyReplicateInput(
                    replicate=f"rep_{rep_idx}",
                    mmpbsa_csv=mm_csv_local,
                    rmsd_csv=rmsd_csv_local,
                )
            )

        out_json = tmp_dir / "stratification_summary.json"
        out_plot = tmp_dir / f"{c_run.name}_stratified_rmsd.png"
        out_ts = tmp_dir / "stratified_timeseries.tsv"

        summary: StratifySummaryPayload = stratify_system_mmpbsa(
            system_name=sys_obj.name,
            labels_path=labels_local,
            time_map_path=time_map_local,
            manifest_records=manifest_records,
            plateau_enabled=plateau_enabled,
            paradigm=p_cfg.paradigm,
            smoothing_tau_ns=p_cfg.smoothing_tau_ns,
            significance_z_crit=p_cfg.significance_z_crit,
            dilation_buffer_ns=p_cfg.dilation_buffer_ns,
            min_dwell_ns=p_cfg.min_dwell_ns,
            enforce_cluster_continuity=p_cfg.enforce_cluster_continuity,
            out_json=out_json,
            out_plot=out_plot,
            out_timeseries=out_ts,
        )

        out_prefix = f"systems/{sys_obj.name}/md/stratify/{c_run.name}"
        sum_ref = store.put_file(
            f"{out_prefix}/stratification_summary.json", out_json, overwrite=True
        )
        plot_ref = store.put_file(
            f"{out_prefix}/{c_run.name}_stratified_rmsd.png", out_plot, overwrite=True
        )
        ts_ref = store.put_file(
            f"{out_prefix}/stratified_timeseries.tsv", out_ts, overwrite=True
        )

    for ref, kind in (
        (sum_ref, "stratify_summary"),
        (plot_ref, "stratify_plot"),
        (ts_ref, "stratify_timeseries"),
    ):
        register_artifact(
            session,
            ref,
            kind=kind,
            overwrite=True,
        )

    basin_updates = [
        BasinStratifyUpdate(
            cluster_index=c_stat.cluster_id,
            delta_g_mean=c_stat.delta_g_mean,
            delta_g_sem=c_stat.delta_g_sem,
            delta_g_std=c_stat.delta_g_std,
        )
        for c_stat in summary.clusters
    ]
    save_stratification_results(
        session,
        clustering_run_id=c_run.id,
        equilibrium_delta_g_mean=summary.equilibrium_mean_delta_g,
        equilibrium_delta_g_sem=summary.equilibrium_sem_delta_g,
        stratify_summary_artifact_key=sum_ref.key,
        stratify_plot_artifact_key=plot_ref.key,
        stratify_ts_artifact_key=ts_ref.key,
        basin_updates=basin_updates,
    )

    return SystemStratifyResult(
        system_name=sys_obj.name,
        clustering_name=c_run.name,
        equilibrium_mean_delta_g=summary.equilibrium_mean_delta_g,
        equilibrium_sem_delta_g=summary.equilibrium_sem_delta_g,
        equilibrium_samples=summary.equilibrium_samples,
        total_samples=summary.total_independent_samples,
        clusters=summary.clusters,
        summary_artifact_key=sum_ref.key,
        plot_artifact_key=plot_ref.key,
        timeseries_artifact_key=ts_ref.key,
    )


def run_stratify(
    project_dir: Path,
    store: ArtifactStore,
    *,
    system: str | None = None,
    all_systems: bool = False,
    clustering: str | None = None,
    plateau_enabled: bool = True,
) -> tuple[SystemStratifyResult, ...]:
    """Projects per-replicate MM-PBSA `dG(t)` onto conformational macro-basins `C(t)`."""
    proj_dir = project_dir.expanduser().resolve()
    base_cfg, raw_yaml = _load_project_config_and_yaml(proj_dir)
    results: list[SystemStratifyResult] = []

    with project_session(proj_dir) as session:
        target_systems = _select_target_systems_for_stratify(
            session, system=system, all_systems=all_systems
        )
        for sys_obj in target_systems:
            c_runs = list_clustering_runs(session, md_system_id=sys_obj.id)
            mm_reps = list_mmpbsa_replicates(session, md_system_id=sys_obj.id)
            if not c_runs or not mm_reps:
                continue

            if clustering is not None and clustering.strip():
                target_c_run = next(
                    (cr for cr in c_runs if cr.name == clustering.strip()), None
                )
                if target_c_run is None:
                    raise OrchestrationError(
                        f"ClusteringRun '{clustering}' not found for '{sys_obj.name}'."
                    )
            else:
                target_c_run = c_runs[-1]

            latest_mm_by_rep: dict[int, MmpbsaReplicate] = {}
            for mr in mm_reps:
                if mr.replicate not in latest_mm_by_rep:
                    latest_mm_by_rep[mr.replicate] = mr

            cleaned_rows = query_trajectory_replicates(
                session, systems=[sys_obj.name], statuses=("cleaned",)
            )
            cleaned_by_rep = {r.replicate: r for r in cleaned_rows}

            eff_cfg, _ = resolve_effective_config(
                base_cfg,
                raw_yaml_dict=raw_yaml,
                session=session,
                system_name=sys_obj.name,
            )
            results.append(
                _stratify_one_system(
                    session,
                    store,
                    sys_obj=sys_obj,
                    c_run=target_c_run,
                    latest_mm_by_rep=latest_mm_by_rep,
                    cleaned_by_rep=cleaned_by_rep,
                    eff_cfg=eff_cfg,
                    plateau_enabled=plateau_enabled,
                )
            )

    return tuple(results)
