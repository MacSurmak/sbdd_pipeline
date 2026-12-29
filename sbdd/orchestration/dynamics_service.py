"""Production MD orchestration service (equilibration + dynamic TrajectoryChunk afterok chains)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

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
    TrajectoryChunkStatus,
    find_latest_equil_artifact_triplet,
    has_completed_trajectory_chunks,
    open_project_db,
    list_completed_trajectory_chunks,
    list_system_restraints,
    query_md_systems,
    session_scope,
    upsert_trajectory_chunk,
)
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.gromacs import (
    GROMACS_EQUIL_ENGINE_NAME,
    GROMACS_PROD_ENGINE_NAME,
    GromacsEquilTaskConfig,
    GromacsMdpParams,
    GromacsProdChunkTaskConfig,
    parse_maxwarn_spec,
    register_gromacs_adapters,
)
from sbdd.orchestration.contracts import TaskInputArtifact, TaskResult, TaskSpec
from sbdd.orchestration.import_service import (
    PROJECT_CONFIG_FILENAME,
)
from sbdd.orchestration.reconcile import reconcile_receipts
from sbdd.orchestration.registry import EngineAdapter, EngineRegistry
from sbdd.orchestration.slurm import SlurmEngine, SlurmJobSubmission, resolve_slurm_log_dir
from sbdd.orchestration.worker import execute_registered_task
from sbdd.storage import ArtifactStore

DYNAMICS_MANIFEST_FILENAME: Final[str] = "dynamics_manifest.json"
_CHUNK_EPSILON_NS: Final[float] = 1e-6


class ManifestDynamicsEquilTask(BaseModel):
    """Manifest entry for the single shared GPU equilibration task of an `MdSystem`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    md_system_id: int
    system_name: str
    replicate: int | None = None
    receipt_key: str
    slurm_job_id: str | None = None


class ManifestDynamicsChunkTask(BaseModel):
    """Manifest entry for one atomic GPU production chunk of an `(MdSystem, replicate)` branch."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    md_system_id: int
    system_name: str
    replicate: int
    chunk_index: int
    start_ns: float
    end_ns: float
    receipt_key: str
    slurm_job_id: str | None = None


class DynamicsManifest(BaseModel):
    """Typed manifest bridging chained GPU Slurm/local MD execution and 3NF `trajectory_chunks`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    equil_tasks: tuple[ManifestDynamicsEquilTask, ...]
    chunk_tasks: tuple[ManifestDynamicsChunkTask, ...]


@dataclass(frozen=True, slots=True)
class DynamicsReconcileResult:
    """Outcome of reconciling `dynamics_manifest.json` into 3NF `trajectory_chunks`."""

    equilibrated_replicates: int
    completed_chunks: int
    pending_tasks: tuple[str, ...]
    failed_tasks: tuple[str, ...]
    grompp_audit_keys: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DynamicsRunResult:
    """Summary returned by `run_dynamics` after planning and local/Slurm chain dispatch."""

    execution_mode: Literal["cache_hit", "dry_run", "local", "slurm"]
    total_systems: int
    total_replicates_dispatched: int
    total_equil_tasks: int
    total_chunk_tasks: int
    completed_chunks: int = 0
    grompp_audit_keys: tuple[str, ...] = ()
    submitted_jobs: tuple[SlurmJobSubmission, ...] = ()
    manifest_path: Path | None = None
    slurm_log_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class _PlannedBranch:
    """Ordered production chunk chain (`[chunk_k..chunk_N]`) for one `(MdSystem, replicate)`."""

    system_name: str
    replicate: int
    specs: tuple[TaskSpec, ...]
    chunk_entries: tuple[ManifestDynamicsChunkTask, ...]
    depends_on_equil: bool


@dataclass(frozen=True, slots=True)
class _PlannedSystem:
    """Shared per-system equilibration (if needed) plus all missing replicate chunk chains."""

    system_name: str
    equil_spec: TaskSpec | None
    equil_entry: ManifestDynamicsEquilTask | None
    branches: tuple[_PlannedBranch, ...]


def plan_chunk_windows(
    total_time_ns: float, chunk_size_ns: float
) -> tuple[tuple[int, float, float, float], ...]:
    """Splits `total_time_ns` into deterministic `(chunk_idx, start_ns, end_ns, duration_ns)` tuples."""
    if total_time_ns <= 0.0 or chunk_size_ns <= 0.0:
        raise OrchestrationError(
            f"MD durations must be positive: total_time_ns={total_time_ns}, chunk_size_ns={chunk_size_ns}"
        )
    windows: list[tuple[int, float, float, float]] = []
    idx = 1
    cursor = 0.0
    while cursor + _CHUNK_EPSILON_NS < total_time_ns:
        next_end = min(total_time_ns, round(cursor + chunk_size_ns, 6))
        duration = round(next_end - cursor, 6)
        if duration <= _CHUNK_EPSILON_NS:
            break
        windows.append((idx, round(cursor, 6), round(next_end, 6), duration))
        cursor = next_end
        idx += 1
    return tuple(windows)


def _select_ready_systems(
    session: DbSession,
    *,
    systems: Sequence[str] | None,
    target: str | None,
) -> list[MdSystem]:
    return query_md_systems(
        session,
        state_filter="ready",
        systems=systems,
        target=target,
    )


def _require_store_key(store: ArtifactStore, key: str | None, label: str) -> str:
    if not key or not store.exists(key):
        raise OrchestrationError(
            f"Required MD artifact missing in ArtifactStore ({label}): {key!r}"
        )
    return key


def _posix_parent(artifact_key: str) -> str:
    idx = artifact_key.rfind("/")
    return artifact_key[:idx] if idx > 0 else ""


def _resolve_system_posre_keys(
    store: ArtifactStore,
    sys_obj: MdSystem,
) -> tuple[tuple[str, str], ...]:
    top_key = _require_store_key(store, sys_obj.top_artifact_key, f"{sys_obj.name}:top")
    top_prefix = _posix_parent(top_key)
    meta_key = f"{top_prefix}/md_setup_meta.json" if top_prefix else "md_setup_meta.json"
    _require_store_key(store, meta_key, f"{sys_obj.name}:md_setup_meta.json")

    with tempfile.TemporaryDirectory(prefix="sbdd_dyn_meta_") as tmp_dir:
        local_meta = Path(tmp_dir) / "md_setup_meta.json"
        store.get_file(meta_key, local_meta)
        raw = json.loads(local_meta.read_text(encoding="utf-8"))

    if not isinstance(raw, dict):
        raise OrchestrationError(
            f"Corrupted md_setup_meta.json for MdSystem '{sys_obj.name}': {meta_key}"
        )
    raw_posre = raw.get("posre_filenames", [])
    if not isinstance(raw_posre, list) or not raw_posre:
        raise OrchestrationError(
            f"No position restraint files recorded in {meta_key} for MdSystem '{sys_obj.name}'."
        )
    pairs: list[tuple[str, str]] = []
    for item in raw_posre:
        fname = str(item).strip()
        if not fname:
            continue
        p_key = f"{top_prefix}/{fname}" if top_prefix else fname
        _require_store_key(store, p_key, f"{sys_obj.name}:posre:{fname}")
        pairs.append((fname, p_key))
    if not pairs:
        raise OrchestrationError(
            f"No valid position restraint files found for MdSystem '{sys_obj.name}'."
        )
    return tuple(pairs)


def _load_restraint_forces(session: DbSession, sys_obj: MdSystem) -> tuple[int, ...]:
    rows = list_system_restraints(session, sys_obj.id)
    if not rows:
        raise OrchestrationError(
            f"MdSystem '{sys_obj.name}' has no SystemRestraint ladder rows in 3NF database. "
            "Run 'sbdd md-setup' first."
        )
    return tuple(int(round(r.force_constant_kj)) for r in rows)


def _build_mdp_params(
    effective_cfg: ProjectConfig,
    *,
    is_membrane: bool,
    chunk_ns: float,
    restraint_forces: tuple[int, ...],
) -> GromacsMdpParams:
    md_cfg = effective_cfg.md
    cond_cfg = effective_cfg.conditions
    comp = md_cfg.compressibility
    comp_val = f"{comp:g} {comp:g}" if is_membrane else f"{comp:g}"
    return GromacsMdpParams(
        is_membrane=is_membrane,
        temperature=cond_cfg.temperature_k,
        chunk_ns=chunk_ns,
        dt_ps=f"{md_cfg.dt_ps:g}",
        nstlist=md_cfg.nstlist,
        verlet_buffer_tol=f"{md_cfg.verlet_buffer_tolerance:g}",
        tau_t=f"{md_cfg.tau_t:g}",
        compressibility_val=comp_val,
        tau_p=f"{md_cfg.tau_p:g}",
        disp_corr_val=md_cfg.effective_disp_corr(is_membrane=is_membrane),
        lincs_order=md_cfg.lincs_order,
        lincs_iter=md_cfg.lincs_iter,
        restraint_forces=restraint_forces,
        prod_restraints_fc=md_cfg.prod_restraints_fc,
        pressure_bar=md_cfg.pressure_bar,
    )


def _find_contiguous_completed_chunk(
    session: DbSession,
    store: ArtifactStore,
    *,
    md_system_id: int,
    replicate: int,
) -> tuple[int, tuple[str, str, str] | None]:
    """Returns `(last_completed_idx, (gro_key, cpt_key, tpr_key))` for contiguous completed chunks."""
    rows = list_completed_trajectory_chunks(
        session,
        md_system_id=md_system_id,
        replicate=replicate,
    )
    by_idx = {int(r.chunk_index): r for r in rows}
    last_idx = 0
    last_triplet: tuple[str, str, str] | None = None
    expected_idx = 1
    while expected_idx in by_idx:
        row = by_idx[expected_idx]
        if not (row.tpr_artifact_key and row.cpt_artifact_key and row.xtc_artifact_key):
            break
        gro_key = f"{_posix_parent(row.tpr_artifact_key)}/out.gro"
        if not (
            store.exists(row.tpr_artifact_key)
            and store.exists(row.cpt_artifact_key)
            and store.exists(row.xtc_artifact_key)
            and store.exists(gro_key)
        ):
            break
        last_idx = expected_idx
        last_triplet = (gro_key, row.cpt_artifact_key, row.tpr_artifact_key)
        expected_idx += 1
    return last_idx, last_triplet


def resolve_md_gpu_shards(total_gpu_shards: int, jobs_per_gpu: int) -> int:
    """
    Computes MPS Slurm shard count per MD job (`0` signals exclusive `gpu:1`).
    Fails fast if `jobs_per_gpu` does not evenly divide `total_gpu_shards`.
    """
    if total_gpu_shards <= 0 or jobs_per_gpu <= 0:
        raise ValueError(
            f"FATAL: slurm.gpu_shards ({total_gpu_shards}) and md.jobs_per_gpu ({jobs_per_gpu}) must be positive!"
        )
    if jobs_per_gpu == 1:
        return 0
    if total_gpu_shards % jobs_per_gpu != 0:
        raise ValueError(
            f"FATAL: md.jobs_per_gpu ({jobs_per_gpu}) must evenly divide "
            f"slurm.gpu_shards ({total_gpu_shards})!"
        )
    return total_gpu_shards // jobs_per_gpu


class _EquilScientificHashPayload(BaseModel):
    """Hardware-independent scientific identity for shared equilibration caching."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sys_name: str
    water: str
    posre_count: int
    mdp_params: GromacsMdpParams


class _ChunkScientificHashPayload(BaseModel):
    """Hardware-independent scientific identity for one production MD chunk."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sys_name: str
    water: str
    chunk_ns: float
    chunk_idx: int
    posre_count: int
    mdp_params: GromacsMdpParams


def _compute_equil_scientific_hash(eq_cfg: GromacsEquilTaskConfig) -> str:
    """Computes a hardware-independent scientific cache hash for shared equilibration."""
    return compute_param_hash(
        _EquilScientificHashPayload(
            sys_name=eq_cfg.sys_name,
            water=eq_cfg.water,
            posre_count=eq_cfg.posre_count,
            mdp_params=eq_cfg.mdp_params,
        )
    )


def _compute_chunk_scientific_hash(chunk_cfg: GromacsProdChunkTaskConfig) -> str:
    """Computes a hardware-independent scientific cache hash for one production MD chunk."""
    return compute_param_hash(
        _ChunkScientificHashPayload(
            sys_name=chunk_cfg.sys_name,
            water=chunk_cfg.water,
            chunk_ns=chunk_cfg.chunk_ns,
            chunk_idx=chunk_cfg.chunk_idx,
            posre_count=chunk_cfg.posre_count,
            mdp_params=chunk_cfg.mdp_params,
        )
    )


def _promote_equil_triplet(
    store: ArtifactStore,
    src_triplet: tuple[str, str, str],
    dst_triplet: tuple[str, str, str],
) -> None:
    """Copies a verified legacy equilibration triplet to the canonical scientific hash prefix."""
    for src_key, dst_key in zip(src_triplet, dst_triplet, strict=True):
        if src_key != dst_key and not store.exists(dst_key):
            store.put_bytes(dst_key, store.read_bytes(src_key), overwrite=False)


def _resolve_cached_equil_triplet(
    session: DbSession,
    store: ArtifactStore,
    *,
    sys_obj: MdSystem,
    canonical_triplet: tuple[str, str, str],
    manifest_path: Path,
    force: bool,
    dry_run: bool,
) -> tuple[bool, tuple[str, str, str]]:
    """Resolves a verified completed equilibration triplet from canonical store, manifest, or 3NF DB."""
    if force:
        return False, canonical_triplet
    if all(store.exists(k) for k in canonical_triplet):
        return True, canonical_triplet
    prior_triplet = _resolve_prior_manifest_equil_triplet(store, manifest_path, int(sys_obj.id))
    if prior_triplet is None:
        db_triplet = find_latest_equil_artifact_triplet(session, system_name=sys_obj.name)
        if db_triplet is not None and all(store.exists(k) for k in db_triplet):
            prior_triplet = db_triplet
    if prior_triplet is not None:
        if not dry_run:
            _promote_equil_triplet(store, prior_triplet, canonical_triplet)
            return True, canonical_triplet
        return True, prior_triplet
    return False, canonical_triplet


def _resolve_prior_manifest_equil_triplet(
    store: ArtifactStore,
    manifest_path: Path,
    md_system_id: int,
) -> tuple[str, str, str] | None:
    """Reuses a verified completed equilibration triplet from an existing dynamics manifest."""
    if not manifest_path.is_file():
        return None
    manifest = DynamicsManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    for eq_entry in manifest.equil_tasks:
        if eq_entry.md_system_id != md_system_id:
            continue
        if not store.exists(eq_entry.receipt_key):
            continue
        result = TaskResult.model_validate_json(
            store.read_bytes(eq_entry.receipt_key).decode("utf-8")
        )
        if result.status != "succeeded":
            continue
        out_by_name = {out.logical_name: out.artifact_key for out in result.outputs}
        required = ("eq_final_gro", "eq_final_cpt", "eq_final_tpr")
        if all(name in out_by_name and store.exists(out_by_name[name]) for name in required):
            return (
                out_by_name["eq_final_gro"],
                out_by_name["eq_final_cpt"],
                out_by_name["eq_final_tpr"],
            )
    return None


def _build_equil_spec(
    *,
    equil_adapter: EngineAdapter,
    sys_obj: MdSystem,
    effective_cfg: ProjectConfig,
    restraint_forces: tuple[int, ...],
    gro_key: str,
    top_key: str,
    ndx_key: str,
    posre_pairs: tuple[tuple[str, str], ...],
    gpu_shards: int,
    maxwarn: int,
    urgent: bool,
) -> tuple[TaskSpec, ManifestDynamicsEquilTask, tuple[str, str, str]]:
    minim_flags, eq_flags, _ = effective_cfg.md.effective_gmx_flags(effective_cfg.conditions)
    mdp_params = _build_mdp_params(
        effective_cfg,
        is_membrane=sys_obj.membrane,
        chunk_ns=effective_cfg.md.chunk_size_ns,
        restraint_forces=restraint_forces,
    )
    eq_cfg = GromacsEquilTaskConfig(
        sys_name=sys_obj.name,
        water=effective_cfg.conditions.water,
        cpus=effective_cfg.md.cpus,
        gpu_shards=gpu_shards,
        posre_count=len(posre_pairs),
        minim_flags=minim_flags,
        eq_flags=eq_flags,
        maxwarn=maxwarn,
        mdp_params=mdp_params,
    )
    eq_hash = _compute_equil_scientific_hash(eq_cfg)
    task_id = f"equil_{sys_obj.name}_{eq_hash[:8]}"
    output_prefix = f"systems/{sys_obj.name}/md/equil/{eq_hash[:12]}"
    receipt_key = f"{output_prefix}/{task_id}_result.json"

    inputs: list[TaskInputArtifact] = [
        TaskInputArtifact(
            logical_name="input_gro",
            artifact_key=gro_key,
            local_filename=Path(gro_key).name,
        ),
        TaskInputArtifact(
            logical_name="topol",
            artifact_key=top_key,
            local_filename=Path(top_key).name,
        ),
        TaskInputArtifact(
            logical_name="ndx",
            artifact_key=ndx_key,
            local_filename=Path(ndx_key).name,
        ),
    ]
    for i, (fname, p_key) in enumerate(posre_pairs):
        inputs.append(
            TaskInputArtifact(
                logical_name=f"posre_{i}",
                artifact_key=p_key,
                local_filename=fname,
            )
        )
    staged_placeholders = {
        art.logical_name: Path("../in") / art.local_filename for art in inputs
    }
    cmd = equil_adapter.build_command(staged_placeholders, Path("."), eq_cfg)
    if urgent:
        cmd = cmd.model_copy(
            update={"resources": cmd.resources.model_copy(update={"partition": "urgent"})}
        )
    spec = TaskSpec(
        task_id=task_id,
        stage="md_run",
        engine=GROMACS_EQUIL_ENGINE_NAME,
        param_hash=eq_hash,
        command=cmd,
        inputs=tuple(inputs),
        output_prefix=output_prefix,
    )
    entry = ManifestDynamicsEquilTask(
        task_id=task_id,
        md_system_id=int(sys_obj.id),
        system_name=sys_obj.name,
        replicate=None,
        receipt_key=receipt_key,
    )
    out_triplet = (
        f"{output_prefix}/eq_final.gro",
        f"{output_prefix}/eq_final.cpt",
        f"{output_prefix}/eq_final.tpr",
    )
    return spec, entry, out_triplet


def _build_chunk_spec(
    *,
    prod_adapter: EngineAdapter,
    sys_obj: MdSystem,
    replicate: int,
    chunk_idx: int,
    start_ns: float,
    end_ns: float,
    duration_ns: float,
    effective_cfg: ProjectConfig,
    restraint_forces: tuple[int, ...],
    prev_triplet: tuple[str, str, str],
    top_key: str,
    ndx_key: str,
    posre_pairs: tuple[tuple[str, str], ...],
    gpu_shards: int,
    maxwarn: int,
    urgent: bool,
) -> tuple[TaskSpec, ManifestDynamicsChunkTask, tuple[str, str, str]]:
    _, _, prod_flags = effective_cfg.md.effective_gmx_flags(effective_cfg.conditions)
    mdp_params = _build_mdp_params(
        effective_cfg,
        is_membrane=sys_obj.membrane,
        chunk_ns=duration_ns,
        restraint_forces=restraint_forces,
    )
    chunk_cfg = GromacsProdChunkTaskConfig(
        sys_name=f"{sys_obj.name}_rep{replicate}",
        water=effective_cfg.conditions.water,
        chunk_ns=duration_ns,
        chunk_idx=chunk_idx,
        cpus=effective_cfg.md.cpus,
        gpu_shards=gpu_shards,
        posre_count=len(posre_pairs),
        prod_flags=prod_flags,
        maxwarn=maxwarn,
        mdp_params=mdp_params,
    )
    chunk_hash = _compute_chunk_scientific_hash(chunk_cfg)
    task_id = f"md_{sys_obj.name}_rep{replicate}_c{chunk_idx:03d}_{chunk_hash[:8]}"
    output_prefix = (
        f"systems/{sys_obj.name}/md/rep_{replicate}/chunk_{chunk_idx:04d}/{chunk_hash[:12]}"
    )
    receipt_key = f"{output_prefix}/{task_id}_result.json"
    prev_gro_key, prev_cpt_key, prev_tpr_key = prev_triplet

    inputs: list[TaskInputArtifact] = [
        TaskInputArtifact(
            logical_name="prev_gro",
            artifact_key=prev_gro_key,
            local_filename="prev.gro",
        ),
        TaskInputArtifact(
            logical_name="prev_cpt",
            artifact_key=prev_cpt_key,
            local_filename="prev.cpt",
        ),
        TaskInputArtifact(
            logical_name="prev_tpr",
            artifact_key=prev_tpr_key,
            local_filename="prev.tpr",
        ),
        TaskInputArtifact(
            logical_name="topol",
            artifact_key=top_key,
            local_filename=Path(top_key).name,
        ),
        TaskInputArtifact(
            logical_name="ndx",
            artifact_key=ndx_key,
            local_filename=Path(ndx_key).name,
        ),
    ]
    for i, (fname, p_key) in enumerate(posre_pairs):
        inputs.append(
            TaskInputArtifact(
                logical_name=f"posre_{i}",
                artifact_key=p_key,
                local_filename=fname,
            )
        )
    staged_placeholders = {
        art.logical_name: Path("../in") / art.local_filename for art in inputs
    }
    cmd = prod_adapter.build_command(staged_placeholders, Path("."), chunk_cfg)
    if urgent:
        cmd = cmd.model_copy(
            update={"resources": cmd.resources.model_copy(update={"partition": "urgent"})}
        )
    spec = TaskSpec(
        task_id=task_id,
        stage="md_run",
        engine=GROMACS_PROD_ENGINE_NAME,
        param_hash=chunk_hash,
        command=cmd,
        inputs=tuple(inputs),
        output_prefix=output_prefix,
    )
    entry = ManifestDynamicsChunkTask(
        task_id=task_id,
        md_system_id=int(sys_obj.id),
        system_name=sys_obj.name,
        replicate=replicate,
        chunk_index=chunk_idx,
        start_ns=start_ns,
        end_ns=end_ns,
        receipt_key=receipt_key,
    )
    next_triplet = (
        f"{output_prefix}/out.gro",
        f"{output_prefix}/out.cpt",
        f"{output_prefix}/out.tpr",
    )
    return spec, entry, next_triplet


def _plan_replicate_branch(
    session: DbSession,
    store: ArtifactStore,
    *,
    prod_adapter: EngineAdapter,
    sys_obj: MdSystem,
    replicate: int,
    effective_cfg: ProjectConfig,
    restraint_forces: tuple[int, ...],
    shared_equil_triplet: tuple[str, str, str],
    equil_pending: bool,
    top_key: str,
    ndx_key: str,
    posre_pairs: tuple[tuple[str, str], ...],
    gpu_shards: int,
    maxwarn: int,
    force: bool,
    urgent: bool,
) -> _PlannedBranch | None:
    windows = plan_chunk_windows(
        effective_cfg.md.total_time_ns,
        effective_cfg.md.chunk_size_ns,
    )
    last_done_idx, last_triplet = (
        (0, None)
        if force
        else _find_contiguous_completed_chunk(
            session, store, md_system_id=int(sys_obj.id), replicate=replicate
        )
    )
    if last_done_idx >= len(windows):
        return None

    specs: list[TaskSpec] = []
    chunk_entries: list[ManifestDynamicsChunkTask] = []

    if last_done_idx == 0:
        prev_triplet = shared_equil_triplet
        depends_on_equil = equil_pending
    else:
        if last_triplet is None:
            raise OrchestrationError(
                f"Internal error: missing artifact triplet for {sys_obj.name} rep {replicate} chunk {last_done_idx}"
            )
        prev_triplet = last_triplet
        depends_on_equil = False

    for chunk_idx, start_ns, end_ns, duration_ns in windows[last_done_idx:]:
        c_spec, c_ent, next_triplet = _build_chunk_spec(
            prod_adapter=prod_adapter,
            sys_obj=sys_obj,
            replicate=replicate,
            chunk_idx=chunk_idx,
            start_ns=start_ns,
            end_ns=end_ns,
            duration_ns=duration_ns,
            effective_cfg=effective_cfg,
            restraint_forces=restraint_forces,
            prev_triplet=prev_triplet,
            top_key=top_key,
            ndx_key=ndx_key,
            posre_pairs=posre_pairs,
            gpu_shards=gpu_shards,
            maxwarn=maxwarn,
            urgent=urgent,
        )
        specs.append(c_spec)
        chunk_entries.append(c_ent)
        prev_triplet = next_triplet

    return _PlannedBranch(
        system_name=sys_obj.name,
        replicate=replicate,
        specs=tuple(specs),
        chunk_entries=tuple(chunk_entries),
        depends_on_equil=depends_on_equil,
    )


def _upsert_chunk_row(
    session: DbSession,
    entry: ManifestDynamicsChunkTask,
    *,
    status: TrajectoryChunkStatus,
    slurm_job_id: str | None = None,
    tpr_key: str | None = None,
    xtc_key: str | None = None,
    cpt_key: str | None = None,
) -> None:
    upsert_trajectory_chunk(
        session,
        md_system_id=entry.md_system_id,
        replicate=entry.replicate,
        chunk_index=entry.chunk_index,
        start_ns=entry.start_ns,
        end_ns=entry.end_ns,
        status=status,
        slurm_job_id=slurm_job_id,
        tpr_key=tpr_key,
        xtc_key=xtc_key,
        cpt_key=cpt_key,
    )


def _collect_grompp_audit_keys(results: Sequence[TaskResult]) -> tuple[str, ...]:
    audit_keys: list[str] = []
    seen: set[str] = set()
    for res in results:
        for out in res.outputs:
            if out.logical_name == "grompp_audit" and out.artifact_key not in seen:
                seen.add(out.artifact_key)
                audit_keys.append(out.artifact_key)
    return tuple(audit_keys)


def reconcile_dynamics_manifest(
    project_dir: Path,
    store: ArtifactStore,
    *,
    manifest_path: Path | None = None,
) -> DynamicsReconcileResult:
    """Atomically commits completed MD chunk receipts into 3NF `trajectory_chunks`."""
    proj_dir = project_dir.expanduser().resolve()
    m_path = (
        manifest_path.expanduser().resolve()
        if manifest_path is not None
        else proj_dir / DYNAMICS_MANIFEST_FILENAME
    )
    if not m_path.is_file():
        raise OrchestrationError(f"Dynamics manifest not found: {m_path}")

    manifest = DynamicsManifest.model_validate_json(m_path.read_text(encoding="utf-8"))
    expected: dict[str, str] = {}
    equil_by_id = {e.task_id: e for e in manifest.equil_tasks}
    chunk_by_id = {c.task_id: c for c in manifest.chunk_tasks}
    for e in manifest.equil_tasks:
        expected[e.task_id] = e.receipt_key
    for c in manifest.chunk_tasks:
        expected[c.task_id] = c.receipt_key

    db_engine, factory = open_project_db(proj_dir, create_if_missing=False)
    eq_done = 0
    chunks_done = 0
    try:
        with session_scope(factory) as session:
            summary = reconcile_receipts(session, store, expected_receipts=expected)
            for res in summary.succeeded_results:
                if res.task_id in equil_by_id:
                    eq_done += 1
                elif res.task_id in chunk_by_id:
                    entry = chunk_by_id[res.task_id]
                    out_by_name = {o.logical_name: o.artifact_key for o in res.outputs}
                    for req_k in ("out_tpr", "xtc", "out_cpt"):
                        if req_k not in out_by_name:
                            raise OrchestrationError(
                                f"Chunk receipt for '{entry.task_id}' missing output {req_k!r}."
                            )
                    _upsert_chunk_row(
                        session,
                        entry,
                        status="completed",
                        slurm_job_id=entry.slurm_job_id,
                        tpr_key=out_by_name["out_tpr"],
                        xtc_key=out_by_name["xtc"],
                        cpt_key=out_by_name["out_cpt"],
                    )
                    chunks_done += 1
            for failed in summary.failed_results:
                if failed.task_id in chunk_by_id:
                    _upsert_chunk_row(
                        session,
                        chunk_by_id[failed.task_id],
                        status="failed",
                        slurm_job_id=chunk_by_id[failed.task_id].slurm_job_id,
                    )
    finally:
        db_engine.dispose()

    audit_keys = _collect_grompp_audit_keys(
        (*summary.succeeded_results, *summary.failed_results)
    )
    return DynamicsReconcileResult(
        equilibrated_replicates=eq_done,
        completed_chunks=chunks_done,
        pending_tasks=summary.pending_task_ids,
        failed_tasks=tuple(r.task_id for r in summary.failed_results),
        grompp_audit_keys=audit_keys,
    )


def _upload_spec_to_store(store: ArtifactStore, spec: TaskSpec) -> str:
    spec_key = f"specs/dynamics/{spec.task_id}.json"
    with tempfile.TemporaryDirectory(prefix="sbdd_dyn_spec_") as tmp_dir:
        tmp_path = Path(tmp_dir) / f"{spec.task_id}.json"
        tmp_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        store.put_file(spec_key, tmp_path, overwrite=True)
    return spec_key


def _plan_all_systems(
    session: DbSession,
    store: ArtifactStore,
    *,
    base_cfg: ProjectConfig,
    raw_yaml: Mapping[str, JsonNode] | None,
    equil_adapter: EngineAdapter,
    prod_adapter: EngineAdapter,
    systems: Sequence[str] | None,
    target: str | None,
    total_gpu_shards: int,
    manifest_path: Path,
    maxwarn: str | None,
    force: bool,
    urgent: bool,
    dry_run: bool,
) -> tuple[int, list[_PlannedSystem]]:
    ready_systems = _select_ready_systems(session, systems=systems, target=target)
    valid_names = {s.name for s in ready_systems}
    maxwarn_map = parse_maxwarn_spec(maxwarn, valid_names)

    planned_systems: list[_PlannedSystem] = []
    for sys_obj in ready_systems:
        effective_cfg, _ = resolve_effective_config(
            base_cfg,
            raw_yaml_dict=raw_yaml,
            session=session,
            system_name=sys_obj.name,
        )
        gro_key = _require_store_key(store, sys_obj.gro_artifact_key, f"{sys_obj.name}:gro")
        top_key = _require_store_key(store, sys_obj.top_artifact_key, f"{sys_obj.name}:top")
        ndx_key = _require_store_key(store, sys_obj.ndx_artifact_key, f"{sys_obj.name}:ndx")
        posre_pairs = _resolve_system_posre_keys(store, sys_obj)
        restraint_forces = _load_restraint_forces(session, sys_obj)
        sys_maxwarn = maxwarn_map[sys_obj.name] if sys_obj.name in maxwarn_map else 0
        sys_gpu_shards = resolve_md_gpu_shards(total_gpu_shards, effective_cfg.md.jobs_per_gpu)

        eq_spec, eq_entry, eq_triplet = _build_equil_spec(
            equil_adapter=equil_adapter,
            sys_obj=sys_obj,
            effective_cfg=effective_cfg,
            restraint_forces=restraint_forces,
            gro_key=gro_key,
            top_key=top_key,
            ndx_key=ndx_key,
            posre_pairs=posre_pairs,
            gpu_shards=sys_gpu_shards,
            maxwarn=sys_maxwarn,
            urgent=urgent,
        )
        eq_cached, eq_triplet = _resolve_cached_equil_triplet(
            session,
            store,
            sys_obj=sys_obj,
            canonical_triplet=eq_triplet,
            manifest_path=manifest_path,
            force=force,
            dry_run=dry_run,
        )
        if not eq_cached and not force and has_completed_trajectory_chunks(session, md_system_id=int(sys_obj.id)):
            raise OrchestrationError(
                f"Refusing to run a new equilibration for '{sys_obj.name}' while completed "
                "production chunks already exist from a prior equilibration! "
                "Re-run with --force to recompute the entire system consistently."
            )

        sys_branches: list[_PlannedBranch] = []
        for rep_idx in range(1, effective_cfg.md.replicates + 1):
            branch = _plan_replicate_branch(
                session,
                store,
                prod_adapter=prod_adapter,
                sys_obj=sys_obj,
                replicate=rep_idx,
                effective_cfg=effective_cfg,
                restraint_forces=restraint_forces,
                shared_equil_triplet=eq_triplet,
                equil_pending=not eq_cached,
                top_key=top_key,
                ndx_key=ndx_key,
                posre_pairs=posre_pairs,
                gpu_shards=sys_gpu_shards,
                maxwarn=sys_maxwarn,
                force=force,
                urgent=urgent,
            )
            if branch is not None:
                sys_branches.append(branch)
        if not sys_branches:
            continue
        needs_equil = any(b.depends_on_equil for b in sys_branches)
        planned_systems.append(
            _PlannedSystem(
                system_name=sys_obj.name,
                equil_spec=eq_spec if needs_equil else None,
                equil_entry=eq_entry if needs_equil else None,
                branches=tuple(sys_branches),
            )
        )
    return len(ready_systems), planned_systems


def _execute_planned_systems_local(
    planned_systems: Sequence[_PlannedSystem],
    *,
    store: ArtifactStore,
    registry: EngineRegistry,
    scratch_root: Path | None,
) -> None:
    for ps in planned_systems:
        if ps.equil_spec is not None:
            eq_res = execute_registered_task(
                ps.equil_spec,
                store=store,
                registry=registry,
                scratch_root=scratch_root,
            )
            if eq_res.status != "succeeded":
                continue
        for branch in ps.branches:
            for spec in branch.specs:
                res = execute_registered_task(
                    spec,
                    store=store,
                    registry=registry,
                    scratch_root=scratch_root,
                )
                if res.status != "succeeded":
                    break


def _submit_planned_systems_slurm(
    planned_systems: Sequence[_PlannedSystem],
    *,
    slurm: SlurmEngine,
    store: ArtifactStore,
    log_dir: Path,
    pipeline_config_path: Path | None,
) -> tuple[list[SlurmJobSubmission], dict[str, str]]:
    def _worker_argv(spec: TaskSpec) -> tuple[str, ...]:
        spec_key = _upload_spec_to_store(store, spec)
        argv: list[str] = [sys.executable, "-m", "sbdd.cli.main", "worker", f"store://{spec_key}"]
        if pipeline_config_path is not None:
            argv.extend(["--config", str(pipeline_config_path.expanduser().resolve())])
        return tuple(argv)

    all_submissions: list[SlurmJobSubmission] = []
    job_id_by_task: dict[str, str] = {}
    for ps in planned_systems:
        equil_deps: tuple[str, ...] = ()
        if ps.equil_spec is not None:
            eq_sub = slurm.submit_task(
                ps.equil_spec,
                worker_argv=_worker_argv(ps.equil_spec),
                log_dir=log_dir,
            )
            all_submissions.append(eq_sub)
            job_id_by_task[eq_sub.task_id] = eq_sub.slurm_job_id
            equil_deps = (eq_sub.slurm_job_id,)
        for branch in ps.branches:
            subs = slurm.submit_chain(
                branch.specs,
                worker_argv_factory=_worker_argv,
                log_dir=log_dir,
                initial_afterok_job_ids=equil_deps if branch.depends_on_equil else (),
            )
            all_submissions.extend(subs)
            for sub in subs:
                job_id_by_task[sub.task_id] = sub.slurm_job_id
    return all_submissions, job_id_by_task


def run_dynamics(
    project_dir: Path,
    store: ArtifactStore,
    pipeline_cfg: PipelineConfig,
    *,
    systems: Sequence[str] | None = None,
    target: str | None = None,
    maxwarn: str | None = None,
    force: bool = False,
    local: bool = False,
    urgent: bool = False,
    dry_run: bool = False,
    pipeline_config_path: Path | None = None,
    slurm_engine: SlurmEngine | None = None,
    registry: EngineRegistry | None = None,
    scratch_root: Path | None = None,
) -> DynamicsRunResult:
    """
    Plans and dispatches GPU equilibration and dynamically chained production MD chunks
    (`1..N` via Slurm `--dependency=afterok`, branch-isolated per `(MdSystem, replicate)`).
    """
    proj_dir = project_dir.expanduser().resolve()
    cfg_path = proj_dir / PROJECT_CONFIG_FILENAME
    base_cfg = ConfigRepository.load_project_config(cfg_path)
    raw_yaml_loaded = json.loads(ConfigRepository.load_project_yaml_json(cfg_path))
    raw_yaml: Mapping[str, JsonNode] | None = (
        raw_yaml_loaded if isinstance(raw_yaml_loaded, dict) else None
    )

    eng_registry = registry if registry is not None else EngineRegistry()
    if not eng_registry.has("md_run", GROMACS_EQUIL_ENGINE_NAME):
        register_gromacs_adapters(eng_registry, gromacs_bin=pipeline_cfg.tools.gromacs_bin)
    equil_adapter = eng_registry.get("md_run", GROMACS_EQUIL_ENGINE_NAME)
    prod_adapter = eng_registry.get("md_run", GROMACS_PROD_ENGINE_NAME)

    existing_manifest = proj_dir / DYNAMICS_MANIFEST_FILENAME
    if not force and not dry_run and existing_manifest.is_file():
        reconcile_dynamics_manifest(proj_dir, store, manifest_path=existing_manifest)

    db_engine, factory = open_project_db(proj_dir, create_if_missing=False)
    try:
        with session_scope(factory) as session:
            total_systems, planned_systems = _plan_all_systems(
                session,
                store,
                base_cfg=base_cfg,
                raw_yaml=raw_yaml,
                equil_adapter=equil_adapter,
                prod_adapter=prod_adapter,
                systems=systems,
                target=target,
                total_gpu_shards=pipeline_cfg.slurm.gpu_shards,
                manifest_path=existing_manifest,
                maxwarn=maxwarn,
                force=force,
                urgent=urgent,
                dry_run=dry_run,
            )
    finally:
        db_engine.dispose()

    branches = [b for ps in planned_systems for b in ps.branches]
    equil_entries = [ps.equil_entry for ps in planned_systems if ps.equil_entry is not None]
    chunk_entries = [c for b in branches for c in b.chunk_entries]

    if not planned_systems:
        return DynamicsRunResult(
            execution_mode="cache_hit",
            total_systems=total_systems,
            total_replicates_dispatched=0,
            total_equil_tasks=0,
            total_chunk_tasks=0,
        )

    if dry_run:
        return DynamicsRunResult(
            execution_mode="dry_run",
            total_systems=total_systems,
            total_replicates_dispatched=len(branches),
            total_equil_tasks=len(equil_entries),
            total_chunk_tasks=len(chunk_entries),
        )

    manifest_path = proj_dir / DYNAMICS_MANIFEST_FILENAME
    if local:
        manifest = DynamicsManifest(
            equil_tasks=tuple(equil_entries),
            chunk_tasks=tuple(chunk_entries),
        )
        manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        _execute_planned_systems_local(
            planned_systems,
            store=store,
            registry=eng_registry,
            scratch_root=scratch_root,
        )
        rec = reconcile_dynamics_manifest(proj_dir, store, manifest_path=manifest_path)
        return DynamicsRunResult(
            execution_mode="local",
            total_systems=total_systems,
            total_replicates_dispatched=len(branches),
            total_equil_tasks=len(equil_entries),
            total_chunk_tasks=len(chunk_entries),
            completed_chunks=rec.completed_chunks,
            grompp_audit_keys=rec.grompp_audit_keys,
            manifest_path=manifest_path,
        )

    slurm = (
        slurm_engine
        if slurm_engine is not None
        else SlurmEngine(cluster_config=pipeline_cfg.slurm)
    )
    log_dir = resolve_slurm_log_dir(pipeline_cfg)
    all_submissions, job_id_by_task = _submit_planned_systems_slurm(
        planned_systems,
        slurm=slurm,
        store=store,
        log_dir=log_dir,
        pipeline_config_path=pipeline_config_path,
    )

    updated_equil = tuple(
        e.model_copy(update={"slurm_job_id": job_id_by_task.get(e.task_id)})
        for e in equil_entries
    )
    updated_chunks = tuple(
        c.model_copy(update={"slurm_job_id": job_id_by_task.get(c.task_id)})
        for c in chunk_entries
    )
    manifest = DynamicsManifest(equil_tasks=updated_equil, chunk_tasks=updated_chunks)
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    db_engine2, factory2 = open_project_db(proj_dir, create_if_missing=False)
    try:
        with session_scope(factory2) as session:
            for c_entry in updated_chunks:
                _upsert_chunk_row(
                    session,
                    c_entry,
                    status="pending",
                    slurm_job_id=c_entry.slurm_job_id,
                )
    finally:
        db_engine2.dispose()

    return DynamicsRunResult(
        execution_mode="slurm",
        total_systems=total_systems,
        total_replicates_dispatched=len(branches),
        total_equil_tasks=len(updated_equil),
        total_chunk_tasks=len(updated_chunks),
        submitted_jobs=tuple(all_submissions),
        manifest_path=manifest_path,
        slurm_log_dir=log_dir,
    )
