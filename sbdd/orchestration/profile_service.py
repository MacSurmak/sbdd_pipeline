"""2D substance profiling service: RDKit physchem/LE backfill and CPU ADMET-AI 2.0.1 batching."""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import sys
import tempfile
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.orm import Session

from sbdd.config import ConfigRepository, PipelineConfig
from sbdd.db import (
    SQLITE_IN_BATCH_SIZE,
    DockingPose,
    DockingRun,
    DockingRunPose,
    Library,
    Substance,
    SubstanceAdmet,
    SubstanceAdmetBulkRow,
    SubstancePhyschem,
    SubstancePhyschemBulkRow,
    bulk_backfill_ligand_efficiency,
    bulk_upsert_substance_admet,
    bulk_upsert_substance_physchem,
    init_project_db,
    library_substances,
    register_artifact,
    session_scope,
)
from sbdd.domain.chem.descriptors import (
    ADMET_AI_ENGINE_NAME,
    ADMET_AI_MODEL_VERSION,
    compute_admet_ai_param_hash,
    compute_physchem_param_hash,
    compute_physchem_profile,
)
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.admet import (
    AdmetAiTaskConfig,
    parse_admet_predictions_csv,
    register_admet_adapters,
)
from sbdd.orchestration.contracts import TaskInputArtifact, TaskResult, TaskSpec
from sbdd.orchestration.import_service import PROJECT_CONFIG_FILENAME, PROJECT_DB_FILENAME
from sbdd.orchestration.registry import EngineRegistry
from sbdd.orchestration.slurm import SlurmEngine, SlurmJobSubmission
from sbdd.orchestration.worker import execute_registered_task
from sbdd.storage import ArtifactStore

PROFILE_MANIFEST_FILENAME: Final[str] = "profile_manifest.json"
DEFAULT_ADMET_BATCH_SIZE: Final[int] = 500


class ManifestAdmetTask(BaseModel):
    """Manifest entry for one CPU ADMET-AI batch task."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    param_hash: str
    model_version: str
    receipt_key: str
    substance_ids: tuple[int, ...]


class ProfileManifest(BaseModel):
    """Typed manifest bridging Slurm/local ADMET-AI execution and Single-Writer ACID reconcile."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: str = ADMET_AI_ENGINE_NAME
    model_version: str = ADMET_AI_MODEL_VERSION
    param_hash: str
    force: bool = False
    tasks: tuple[ManifestAdmetTask, ...]


@dataclass(frozen=True, slots=True)
class ProfileReconcileResult:
    """Outcome of reconciling a `profile_manifest.json` into 3NF `substance_admet`."""

    admet_ingested: int
    pending_tasks: tuple[str, ...]
    failed_tasks: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ProfileRunResult:
    """Summary returned by `run_profile` after physchem commit and optional ADMET-AI dispatch."""

    total_substances: int
    physchem_computed: int
    physchem_cached: int
    le_backfilled: int
    param_hash: str
    admet_execution_mode: Literal["skipped", "cache_hit", "local", "slurm"] = "skipped"
    admet_computed: int = 0
    admet_cached: int = 0
    admet_param_hash: str | None = None
    submitted_jobs: tuple[SlurmJobSubmission, ...] = ()
    manifest_path: Path | None = None
    slurm_log_dir: Path | None = None


def _split_csv_tokens(raw: str) -> list[str]:
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def _select_substances_by_run(
    session: Session,
    run_name: str,
    *,
    top_k: int | None,
) -> list[Substance]:
    run = session.scalar(select(DockingRun).where(DockingRun.name == run_name))
    if run is None:
        raise ValueError(f"FATAL: DockingRun '{run_name}' not found in project database.")

    pose_rows = session.execute(
        select(DockingPose.substance_id, DockingPose.vina_affinity)
        .join(DockingRunPose, DockingRunPose.docking_pose_id == DockingPose.id)
        .where(DockingRunPose.docking_run_id == run.id)
        .order_by(DockingPose.vina_affinity.asc(), DockingPose.mode_index.asc())
    ).all()

    ordered_ids: list[int] = []
    seen: set[int] = set()
    for sub_id_raw, _ in pose_rows:
        sub_id = int(sub_id_raw)
        if sub_id in seen:
            continue
        seen.add(sub_id)
        ordered_ids.append(sub_id)
        if top_k is not None and len(ordered_ids) >= top_k:
            break

    if not ordered_ids:
        return []

    sub_by_id: dict[int, Substance] = {}
    for start in range(0, len(ordered_ids), SQLITE_IN_BATCH_SIZE):
        chunk = ordered_ids[start : start + SQLITE_IN_BATCH_SIZE]
        for sub in session.scalars(select(Substance).where(Substance.id.in_(chunk))).all():
            sub_by_id[sub.id] = sub
    return [sub_by_id[sid] for sid in ordered_ids if sid in sub_by_id]


def _select_target_substances(
    session: Session,
    *,
    library: str | None,
    run_name: str | None,
    top_k: int | None,
    ligands: Sequence[str] | None,
) -> list[Substance]:
    if top_k is not None and top_k <= 0:
        raise ValueError(f"FATAL: --top must be a positive integer, got {top_k}.")
    if top_k is not None and run_name is None:
        raise ValueError("FATAL: --top requires --run <docking_run_name>.")

    if run_name is not None:
        return _select_substances_by_run(session, run_name, top_k=top_k)

    if library is not None:
        lib_names = _split_csv_tokens(library)
        libs = list(session.scalars(select(Library).where(Library.name.in_(lib_names))).all())
        found_names = {lib.name for lib in libs}
        missing = [n for n in lib_names if n not in found_names]
        if missing:
            raise ValueError(f"FATAL: Library not found: {', '.join(missing)}")
        lib_ids = [lib.id for lib in libs]
        return list(
            session.scalars(
                select(Substance)
                .join(library_substances, library_substances.c.substance_id == Substance.id)
                .where(library_substances.c.library_id.in_(lib_ids))
                .distinct()
                .order_by(Substance.id.asc())
            ).all()
        )

    if ligands:
        tokens = [t.strip() for t in ligands if t.strip()]
        return list(
            session.scalars(
                select(Substance)
                .where((Substance.name.in_(tokens)) | (Substance.inchikey.in_(tokens)))
                .order_by(Substance.id.asc())
            ).all()
        )

    return list(session.scalars(select(Substance).order_by(Substance.id.asc())).all())


def _fetch_cached_physchem_ids(
    session: Session,
    substance_ids: Sequence[int],
    param_hash: str,
) -> set[int]:
    cached: set[int] = set()
    for start in range(0, len(substance_ids), SQLITE_IN_BATCH_SIZE):
        chunk = substance_ids[start : start + SQLITE_IN_BATCH_SIZE]
        rows = session.execute(
            select(SubstancePhyschem.substance_id).where(
                SubstancePhyschem.substance_id.in_(chunk),
                SubstancePhyschem.param_hash == param_hash,
            )
        ).all()
        for r in rows:
            cached.add(int(r[0]))
    return cached


def _fetch_cached_admet_ids(
    session: Session,
    substance_ids: Sequence[int],
    param_hash: str,
) -> set[int]:
    cached: set[int] = set()
    for start in range(0, len(substance_ids), SQLITE_IN_BATCH_SIZE):
        chunk = substance_ids[start : start + SQLITE_IN_BATCH_SIZE]
        rows = session.execute(
            select(SubstanceAdmet.substance_id).where(
                SubstanceAdmet.substance_id.in_(chunk),
                SubstanceAdmet.engine == ADMET_AI_ENGINE_NAME,
                SubstanceAdmet.param_hash == param_hash,
            )
        ).all()
        for r in rows:
            cached.add(int(r[0]))
    return cached


def _encode_admet_batch_csv(chunk: Sequence[tuple[int, str, str]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["substance_id", "inchikey", "smiles"])
    for sub_id, ik, smi in chunk:
        writer.writerow([sub_id, ik, smi])
    return buf.getvalue().encode("utf-8")


def _build_admet_batch_specs(
    delta_subs: Sequence[tuple[int, str, str]],
    *,
    batch_size: int,
    admet_hash: str,
    project_id: str,
    store: ArtifactStore,
    registry: EngineRegistry,
    urgent: bool,
) -> tuple[list[TaskSpec], list[ManifestAdmetTask]]:
    adapter = registry.get("profiling", ADMET_AI_ENGINE_NAME)
    cfg = AdmetAiTaskConfig()
    specs: list[TaskSpec] = []
    entries: list[ManifestAdmetTask] = []

    for batch_idx, start in enumerate(range(0, len(delta_subs), batch_size)):
        chunk = delta_subs[start : start + batch_size]
        csv_bytes = _encode_admet_batch_csv(chunk)
        batch_hash = hashlib.sha256(csv_bytes + admet_hash.encode("utf-8")).hexdigest()
        task_id = f"admet_batch{batch_idx:03d}_{batch_hash[:12]}"

        input_key = f"_runs/{project_id}/profiling/batches/{task_id}_input.csv"
        in_ref = store.put_bytes(input_key, csv_bytes, overwrite=True)

        inputs = (
            TaskInputArtifact(
                logical_name="input_csv",
                artifact_key=in_ref.key,
                local_filename="input.csv",
                expected_sha256=in_ref.sha256,
            ),
        )
        staged_map = {"input_csv": Path("../in/input.csv")}
        cmd = adapter.build_command(staged_map, Path("."), cfg)
        if urgent:
            cmd = cmd.model_copy(
                update={"resources": cmd.resources.model_copy(update={"partition": "urgent"})}
            )

        out_prefix = f"profiling/admet/{admet_hash[:12]}/{task_id}"
        specs.append(
            TaskSpec(
                task_id=task_id,
                stage="profiling",
                engine=ADMET_AI_ENGINE_NAME,
                param_hash=admet_hash,
                command=cmd,
                inputs=inputs,
                output_prefix=out_prefix,
            )
        )
        entries.append(
            ManifestAdmetTask(
                task_id=task_id,
                param_hash=admet_hash,
                model_version=ADMET_AI_MODEL_VERSION,
                receipt_key=f"{out_prefix}/{task_id}_result.json",
                substance_ids=tuple(sub_id for sub_id, _, _ in chunk),
            )
        )
    return specs, entries


def reconcile_profile_manifest(
    project_dir: Path,
    store: ArtifactStore,
    *,
    manifest_path: Path | None = None,
) -> ProfileReconcileResult:
    """Single-Writer ACID ingestion of completed CPU ADMET-AI batch CSVs into 3NF SQLite."""
    resolved_dir = project_dir.expanduser().resolve()
    m_path = (
        manifest_path.expanduser().resolve()
        if manifest_path is not None
        else resolved_dir / PROFILE_MANIFEST_FILENAME
    )
    if not m_path.is_file():
        raise FileNotFoundError(f"FATAL: Profile manifest not found: {m_path}")

    manifest = ProfileManifest.model_validate_json(m_path.read_text(encoding="utf-8"))
    _, factory = init_project_db(resolved_dir / PROJECT_DB_FILENAME, create_if_missing=False)

    pending: list[str] = []
    failed: list[str] = []
    ingested = 0

    with session_scope(factory) as session:
        for entry in manifest.tasks:
            if not store.exists(entry.receipt_key):
                pending.append(entry.task_id)
                continue
            res_obj = TaskResult.model_validate_json(
                store.read_bytes(entry.receipt_key).decode("utf-8")
            )
            if res_obj.status != "succeeded":
                failed.append(entry.task_id)
                continue
            out_by_name = {o.logical_name: o for o in res_obj.outputs}
            if "admet_csv" not in out_by_name:
                raise OrchestrationError(
                    f"ADMET task {entry.task_id!r} missing required 'admet_csv' output."
                )
            csv_ref = store.stat(out_by_name["admet_csv"].artifact_key)
            register_artifact(
                session, csv_ref, kind="admet_predictions_csv", overwrite=manifest.force
            )
            detected_ver = (
                str(res_obj.metrics["model_version"])
                if "model_version" in res_obj.metrics
                else entry.model_version
            )
            with tempfile.TemporaryDirectory(prefix="sbdd_admet_rec_") as tmp_dir:
                local_csv = Path(tmp_dir) / "admet_predictions.csv"
                store.get_file(csv_ref.key, local_csv)
                parsed_rows = parse_admet_predictions_csv(local_csv)

            bulk_rows = [
                SubstanceAdmetBulkRow(
                    substance_id=sub_id,
                    engine=manifest.engine,
                    model_version=detected_ver,
                    param_hash=entry.param_hash,
                    artifact_key=csv_ref.key,
                    values=sql_vals,
                )
                for sub_id, _, sql_vals in parsed_rows
            ]
            ingested += bulk_upsert_substance_admet(
                session, bulk_rows, force=manifest.force
            )

    return ProfileReconcileResult(
        admet_ingested=ingested,
        pending_tasks=tuple(pending),
        failed_tasks=tuple(failed),
    )


def _execute_admet_phase(
    *,
    resolved_dir: Path,
    selected_tuples: Sequence[tuple[int, str, str]],
    admet_cached_ids: set[int],
    admet_hash: str,
    batch_size: int,
    force: bool,
    local: bool,
    urgent: bool,
    pipeline_cfg: PipelineConfig,
    store: ArtifactStore,
    pipeline_config_path: Path | None,
    registry: EngineRegistry | None,
    slurm_engine: SlurmEngine | None,
    scratch_root: Path | None,
) -> tuple[
    Literal["cache_hit", "local", "slurm"],
    int,
    int,
    tuple[SlurmJobSubmission, ...],
    Path | None,
    Path | None,
]:
    delta_subs = [row for row in selected_tuples if row[0] not in admet_cached_ids]
    admet_cached_count = len(selected_tuples) - len(delta_subs)
    if not delta_subs:
        return "cache_hit", 0, admet_cached_count, (), None, None

    project_cfg = ConfigRepository.load_project_config(resolved_dir / PROJECT_CONFIG_FILENAME)
    active_registry = registry if registry is not None else EngineRegistry()
    if registry is None:
        register_admet_adapters(active_registry)

    specs, entries = _build_admet_batch_specs(
        delta_subs,
        batch_size=batch_size,
        admet_hash=admet_hash,
        project_id=project_cfg.project_id,
        store=store,
        registry=active_registry,
        urgent=urgent,
    )
    manifest = ProfileManifest(
        engine=ADMET_AI_ENGINE_NAME,
        model_version=ADMET_AI_MODEL_VERSION,
        param_hash=admet_hash,
        force=force,
        tasks=tuple(entries),
    )
    manifest_path = resolved_dir / PROFILE_MANIFEST_FILENAME
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    if local:
        for spec in specs:
            execute_registered_task(
                spec,
                store=store,
                registry=active_registry,
                scratch_root=scratch_root,
            )
        rec = reconcile_profile_manifest(resolved_dir, store, manifest_path=manifest_path)
        return "local", rec.admet_ingested, admet_cached_count, (), manifest_path, None

    if pipeline_cfg.storage.nfs_root is None:
        raise OrchestrationError(
            "Slurm log directory requires pipeline_cfg.storage.nfs_root to be configured."
        )
    active_slurm = (
        slurm_engine
        if slurm_engine is not None
        else SlurmEngine(cluster_config=pipeline_cfg.slurm)
    )
    log_dir = pipeline_cfg.storage.nfs_root / "_runs" / project_cfg.project_id / "profiling" / "logs"
    submissions: list[SlurmJobSubmission] = []
    for spec in specs:
        spec_key = f"_runs/{project_cfg.project_id}/profiling/{spec.task_id}_spec.json"
        store.put_bytes(
            spec_key,
            spec.model_dump_json(indent=2).encode("utf-8"),
            overwrite=True,
        )
        worker_argv: list[str] = [
            sys.executable,
            "-m",
            "sbdd",
            "worker",
            f"store://{spec_key}",
        ]
        if pipeline_config_path is not None:
            worker_argv.extend(["--config", str(pipeline_config_path.resolve())])
        submissions.append(
            active_slurm.submit_task(spec, worker_argv=worker_argv, log_dir=log_dir)
        )
    return "slurm", 0, admet_cached_count, tuple(submissions), manifest_path, log_dir


def run_profile(
    project_dir: Path,
    *,
    library: str | None = None,
    run_name: str | None = None,
    top_k: int | None = None,
    ligands: Sequence[str] | None = None,
    physchem_only: bool = True,
    force: bool = False,
    batch_size: int = DEFAULT_ADMET_BATCH_SIZE,
    local: bool = False,
    urgent: bool = False,
    pipeline_cfg: PipelineConfig | None = None,
    store: ArtifactStore | None = None,
    pipeline_config_path: Path | None = None,
    registry: EngineRegistry | None = None,
    slurm_engine: SlurmEngine | None = None,
    scratch_root: Path | None = None,
) -> ProfileRunResult:
    """
    Computes 2D RDKit physchem/SA/alert profiles, backfills `docking_poses.ligand_efficiency`,
    and when `physchem_only=False` runs CPU-only ADMET-AI 2.0.1 inference into all 104
    typed `Float` columns of `substance_admet`.
    """
    if batch_size <= 0:
        raise ValueError(f"FATAL: --batch-size must be a positive integer, got {batch_size}.")

    resolved_dir = project_dir.expanduser().resolve()
    _, factory = init_project_db(resolved_dir / PROJECT_DB_FILENAME, create_if_missing=False)
    param_hash = compute_physchem_param_hash()
    admet_hash = compute_admet_ai_param_hash()

    with session_scope(factory) as session:
        selected = _select_target_substances(
            session,
            library=library,
            run_name=run_name,
            top_k=top_k,
            ligands=ligands,
        )
        if not selected:
            return ProfileRunResult(
                total_substances=0,
                physchem_computed=0,
                physchem_cached=0,
                le_backfilled=0,
                param_hash=param_hash,
            )

        selected_ids = [s.id for s in selected]
        selected_tuples = [(s.id, s.inchikey, s.smiles) for s in selected]
        cached_ids = (
            set()
            if force
            else _fetch_cached_physchem_ids(session, selected_ids, param_hash)
        )

        rows_to_write: list[SubstancePhyschemBulkRow] = []
        for sub in selected:
            if sub.id in cached_ids:
                continue
            profile = compute_physchem_profile(sub.smiles)
            rows_to_write.append(
                SubstancePhyschemBulkRow(
                    substance_id=sub.id,
                    param_hash=param_hash,
                    profile=profile,
                )
            )

        written = bulk_upsert_substance_physchem(session, rows_to_write, force=force)
        le_updated = bulk_backfill_ligand_efficiency(session, substance_ids=selected_ids)
        admet_cached_ids = (
            set()
            if (physchem_only or force)
            else _fetch_cached_admet_ids(session, selected_ids, admet_hash)
        )

    physchem_cached = len(selected_tuples) - len(rows_to_write)
    if physchem_only:
        return ProfileRunResult(
            total_substances=len(selected_tuples),
            physchem_computed=written,
            physchem_cached=physchem_cached,
            le_backfilled=le_updated,
            param_hash=param_hash,
        )

    if pipeline_cfg is None or store is None:
        raise ValueError(
            "FATAL: ADMET-AI profiling requires pipeline_cfg and store (or pass --physchem-only)."
        )

    admet_mode, admet_comp, admet_cache, jobs, m_path, log_dir = _execute_admet_phase(
        resolved_dir=resolved_dir,
        selected_tuples=selected_tuples,
        admet_cached_ids=admet_cached_ids,
        admet_hash=admet_hash,
        batch_size=batch_size,
        force=force,
        local=local,
        urgent=urgent,
        pipeline_cfg=pipeline_cfg,
        store=store,
        pipeline_config_path=pipeline_config_path,
        registry=registry,
        slurm_engine=slurm_engine,
        scratch_root=scratch_root,
    )
    return ProfileRunResult(
        total_substances=len(selected_tuples),
        physchem_computed=written,
        physchem_cached=physchem_cached,
        le_backfilled=le_updated,
        param_hash=param_hash,
        admet_execution_mode=admet_mode,
        admet_computed=admet_comp,
        admet_cached=admet_cache,
        admet_param_hash=admet_hash,
        submitted_jobs=jobs,
        manifest_path=m_path,
        slurm_log_dir=log_dir,
    )
