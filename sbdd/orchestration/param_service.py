"""On-demand ligand & cofactor parametrization service (3NF SubstanceState cache + Slurm/local)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import io
from pathlib import Path
import sys
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict
from rdkit import Chem
from sqlalchemy import select
from sqlalchemy.orm import Session

from sbdd.config import ConfigRepository, PipelineConfig, compute_param_hash
from sbdd.db import (
    MdSystem,
    StructuralPose,
    Substance,
    SubstanceState,
    init_project_db,
    md_system_cofactors,
    register_artifact,
    session_scope,
)
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.param import (
    LIGAND_PARAM_ENGINE_NAME,
    LigandParamTaskConfig,
    register_param_adapters,
    validate_param_combination,
)
from sbdd.orchestration.contracts import TaskInputArtifact, TaskResult, TaskSpec
from sbdd.orchestration.import_service import (
    PROJECT_CONFIG_FILENAME,
    PROJECT_DB_FILENAME,
)
from sbdd.orchestration.registry import EngineRegistry
from sbdd.orchestration.slurm import SlurmEngine, SlurmJobSubmission
from sbdd.orchestration.worker import execute_registered_task
from sbdd.storage import ArtifactStore

PARAM_MANIFEST_FILENAME: Final[str] = "param_manifest.json"
PRIMARY_LIGAND_PREFIX: Final[str] = "1"
COFACTOR_ATOM_TYPE_PREFIXES: Final[tuple[str, ...]] = ("6", "8", "0", "Q", "U", "Y")


class ManifestParamTask(BaseModel):
    """Manifest entry for one SubstanceState parametrization task."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    state_id: int
    state_hash: str
    inchikey: str
    forcefield: str
    charge_method: str
    atom_type_prefix: str
    receipt_key: str


class ParamManifest(BaseModel):
    """Typed manifest bridging Slurm/local parametrization execution and ACID reconcile."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: str = LIGAND_PARAM_ENGINE_NAME
    forcefield: str
    charge_method: str
    reparametrize: bool = False
    tasks: tuple[ManifestParamTask, ...]


@dataclass(frozen=True, slots=True)
class ParamReconcileResult:
    """Outcome of reconciling a `param_manifest.json` into 3NF `substance_states`."""

    parametrized_states: int
    pending_tasks: tuple[str, ...]
    failed_tasks: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ParamRunResult:
    """Summary returned by `run_param` after cache evaluation and optional Slurm/local dispatch."""

    execution_mode: Literal["cache_hit", "dry_run", "local", "slurm"]
    total_states: int
    cached_states: int
    missing_states: int
    reconciled_states: int
    forcefield: str
    charge_method: str
    submitted_jobs: tuple[SlurmJobSubmission, ...] = ()
    manifest_path: Path | None = None
    slurm_log_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class _TargetStateInfo:
    state_id: int
    state_hash: str
    inchikey: str
    substance_name: str
    res_name: str
    formal_charge: int
    sdf_artifact_key: str | None
    mol2_artifact_key: str | None
    frcmod_artifact_key: str | None
    cached_forcefield: str | None
    cached_charge_method: str | None


def _split_csv_tokens(raw: str | None) -> list[str]:
    if raw is None:
        return []
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def resolve_cofactor_state_order(session: Session) -> tuple[int, ...]:
    """
    Returns deterministic ordered non-ion organic cofactor SubstanceState IDs attached
    to any MdSystem, matching legacy disjoint AMBER atom-type namespace allocation.
    """
    rows = session.execute(
        select(SubstanceState.id)
        .join(Substance, SubstanceState.substance_id == Substance.id)
        .join(StructuralPose, StructuralPose.substance_state_id == SubstanceState.id)
        .join(
            md_system_cofactors,
            md_system_cofactors.c.structural_pose_id == StructuralPose.id,
        )
        .where(Substance.substance_type != "ion")
        .distinct()
        .order_by(SubstanceState.id)
    ).all()
    return tuple(int(r[0]) for r in rows)


def assign_atom_type_prefix(
    state_id: int, cofactor_state_order: Sequence[int]
) -> str:
    """
    Allocates disjoint AMBER atom-type namespace prefix:
    active ligands receive '1' (capacity 310), organic cofactors receive 2-prefix slots
    from `('6', '8', '0', 'Q', 'U', 'Y')` (capacity 124 each).
    """
    if state_id in cofactor_state_order:
        c_idx = cofactor_state_order.index(state_id)
        if c_idx >= len(COFACTOR_ATOM_TYPE_PREFIXES):
            raise OverflowError(
                f"FATAL: Exceeded maximum concurrent cofactors ({len(COFACTOR_ATOM_TYPE_PREFIXES)}) "
                "supported by disjoint AMBER namespaces!"
            )
        return COFACTOR_ATOM_TYPE_PREFIXES[c_idx]
    return PRIMARY_LIGAND_PREFIX


def _select_target_state_ids(
    session: Session,
    *,
    system_names: Sequence[str],
    state_hashes: Sequence[str],
) -> list[int]:
    if state_hashes:
        rows = session.execute(
            select(SubstanceState.id, SubstanceState.state_hash)
            .where(SubstanceState.state_hash.in_(state_hashes))
            .order_by(SubstanceState.id)
        ).all()
        found = {str(r[1]) for r in rows}
        missing = [h for h in state_hashes if h not in found]
        if missing:
            raise OrchestrationError(
                f"SubstanceState hash(es) not found in database: {', '.join(missing)}"
            )
        return [int(r[0]) for r in rows]

    sys_stmt = select(MdSystem).order_by(MdSystem.id)
    if system_names:
        sys_stmt = sys_stmt.where(MdSystem.name.in_(system_names))
    systems = list(session.scalars(sys_stmt).all())
    if system_names:
        found_sys = {s.name for s in systems}
        missing_sys = [n for n in system_names if n not in found_sys]
        if missing_sys:
            raise OrchestrationError(
                f"MdSystem(s) not found in database: {', '.join(missing_sys)}"
            )

    state_ids: set[int] = set()
    sys_ids = [s.id for s in systems]
    if sys_ids:
        lig_rows = session.scalars(
            select(SubstanceState.id)
            .join(MdSystem, MdSystem.ligand_state_id == SubstanceState.id)
            .join(Substance, Substance.id == SubstanceState.substance_id)
            .where(
                MdSystem.id.in_(sys_ids),
                Substance.substance_type != "ion",
            )
        ).all()
        state_ids.update(int(sid) for sid in lig_rows)
        cof_rows = session.scalars(
            select(SubstanceState.id)
            .join(StructuralPose, StructuralPose.substance_state_id == SubstanceState.id)
            .join(
                md_system_cofactors,
                md_system_cofactors.c.structural_pose_id == StructuralPose.id,
            )
            .join(Substance, Substance.id == SubstanceState.substance_id)
            .where(
                md_system_cofactors.c.md_system_id.in_(sys_ids),
                Substance.substance_type != "ion",
            )
        ).all()
        state_ids.update(int(sid) for sid in cof_rows)

    if not state_ids and not system_names:
        rows = session.execute(
            select(SubstanceState.id)
            .join(Substance, SubstanceState.substance_id == Substance.id)
            .where(
                Substance.substance_type != "ion",
                SubstanceState.sdf_artifact_key.is_not(None),
            )
            .order_by(SubstanceState.id)
        ).all()
        return [int(r[0]) for r in rows]

    return sorted(state_ids)


def _load_state_infos(
    session: Session, state_ids: Sequence[int]
) -> list[_TargetStateInfo]:
    if not state_ids:
        return []
    rows = session.execute(
        select(
            SubstanceState.id,
            SubstanceState.state_hash,
            Substance.inchikey,
            Substance.name,
            Substance.res_name,
            SubstanceState.formal_charge,
            SubstanceState.sdf_artifact_key,
            SubstanceState.mol2_artifact_key,
            SubstanceState.frcmod_artifact_key,
            SubstanceState.forcefield,
            SubstanceState.charge_method,
        )
        .join(Substance, SubstanceState.substance_id == Substance.id)
        .where(SubstanceState.id.in_(state_ids))
        .order_by(SubstanceState.id)
    ).all()
    return [
        _TargetStateInfo(
            state_id=int(r[0]),
            state_hash=str(r[1]),
            inchikey=str(r[2]),
            substance_name=str(r[3]),
            res_name=str(r[4]),
            formal_charge=int(r[5]),
            sdf_artifact_key=str(r[6]) if r[6] is not None else None,
            mol2_artifact_key=str(r[7]) if r[7] is not None else None,
            frcmod_artifact_key=str(r[8]) if r[8] is not None else None,
            cached_forcefield=str(r[9]) if r[9] is not None else None,
            cached_charge_method=str(r[10]) if r[10] is not None else None,
        )
        for r in rows
    ]


def _is_state_cached(
    info: _TargetStateInfo,
    *,
    store: ArtifactStore,
    target_ff: str,
    target_method: str,
    reparametrize: bool,
) -> bool:
    if reparametrize:
        return False
    if info.mol2_artifact_key is None or info.frcmod_artifact_key is None:
        return False
    if info.cached_forcefield is None or info.cached_charge_method is None:
        return False
    if info.cached_forcefield.strip().lower() != target_ff:
        return False
    if info.cached_charge_method.strip().lower() != target_method:
        return False
    return store.exists(info.mol2_artifact_key) and store.exists(
        info.frcmod_artifact_key
    )


def reconcile_param_manifest(
    project_dir: Path,
    store: ArtifactStore,
    *,
    manifest_path: Path | None = None,
) -> ParamReconcileResult:
    """Commits completed parametrization TaskResults into 3NF `substance_states`."""
    resolved_dir = project_dir.expanduser().resolve()
    m_path = (
        manifest_path.expanduser().resolve()
        if manifest_path is not None
        else (resolved_dir / PARAM_MANIFEST_FILENAME)
    )
    if not m_path.is_file():
        raise OrchestrationError(f"Param manifest not found: {m_path}")

    manifest = ParamManifest.model_validate_json(m_path.read_text(encoding="utf-8"))
    db_path = resolved_dir / PROJECT_DB_FILENAME
    engine, factory = init_project_db(db_path, create_if_missing=False)

    parametrized = 0
    pending: list[str] = []
    failed: list[str] = []

    try:
        with session_scope(factory) as session:
            for entry in manifest.tasks:
                if not store.exists(entry.receipt_key):
                    pending.append(entry.task_id)
                    continue
                result = TaskResult.model_validate_json(
                    store.read_bytes(entry.receipt_key).decode("utf-8")
                )
                if result.status != "succeeded":
                    failed.append(entry.task_id)
                    continue
                out_by_name = {o.logical_name: o for o in result.outputs}
                if "mol2" not in out_by_name or "frcmod" not in out_by_name:
                    raise OrchestrationError(
                        f"Param receipt {entry.receipt_key} missing 'mol2' or 'frcmod' output."
                    )
                mol2_ref = store.stat(out_by_name["mol2"].artifact_key)
                frcmod_ref = store.stat(out_by_name["frcmod"].artifact_key)
                register_artifact(
                    session,
                    mol2_ref,
                    kind="mol2",
                    overwrite=manifest.reparametrize,
                )
                register_artifact(
                    session,
                    frcmod_ref,
                    kind="frcmod",
                    overwrite=manifest.reparametrize,
                )
                state_obj = session.get(SubstanceState, entry.state_id)
                if state_obj is None:
                    raise OrchestrationError(
                        f"SubstanceState id={entry.state_id} ({entry.state_hash}) not found during reconcile."
                    )
                state_obj.mol2_artifact_key = mol2_ref.key
                state_obj.frcmod_artifact_key = frcmod_ref.key
                state_obj.forcefield = entry.forcefield
                state_obj.charge_method = entry.charge_method
                state_obj.state = "ready"
                parametrized += 1
    finally:
        engine.dispose()

    return ParamReconcileResult(
        parametrized_states=parametrized,
        pending_tasks=tuple(pending),
        failed_tasks=tuple(failed),
    )


def _validate_sdf_has_explicit_hydrogens(
    sdf_bytes: bytes,
    *,
    state_hash: str,
    artifact_key: str,
) -> None:
    """Fail-fast pre-flight check matching legacy `md_setup.py` for all charge methods."""
    suppl = Chem.ForwardSDMolSupplier(
        io.BytesIO(sdf_bytes), removeHs=False, sanitize=False
    )
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        raise ValueError(
            f"FATAL: Could not parse chemical structure for SubstanceState "
            f"'{state_hash}' from {artifact_key}."
        )
    if not any(atom.GetAtomicNum() == 1 for atom in mol.GetAtoms()):
        raise ValueError(
            f"FATAL: SubstanceState '{state_hash}' in {artifact_key} lacks explicit "
            "hydrogens! All hydrogens must be assigned deterministically by "
            "PrepWizard or LigPrep at target pH."
        )


def _build_param_specs_and_entries(
    missing_infos: Sequence[_TargetStateInfo],
    *,
    cofactor_order: Sequence[int],
    store: ArtifactStore,
    registry: EngineRegistry,
    eff_ff: Literal["openff-2.3.0", "openff-2.2.1", "gaff2", "gaff"],
    eff_method: Literal["resp", "ashgc", "bcc"],
    target_ff: str,
    target_method: str,
    orca_nprocs: int,
    orca_maxcore_mb: int,
    bcc_scfconv: str,
    bcc_grms_tol: float,
    urgent: bool,
) -> tuple[list[TaskSpec], list[ManifestParamTask]]:
    adapter = registry.get("param", LIGAND_PARAM_ENGINE_NAME)
    specs: list[TaskSpec] = []
    entries: list[ManifestParamTask] = []
    for info in missing_infos:
        if info.sdf_artifact_key is None or not store.exists(info.sdf_artifact_key):
            raise FileNotFoundError(
                f"FATAL: SubstanceState '{info.state_hash}' has no prepared reference SDF "
                f"in ArtifactStore ({info.sdf_artifact_key!r}). Run 'sbdd prep' first."
            )
        sdf_ref = store.stat(info.sdf_artifact_key)
        _validate_sdf_has_explicit_hydrogens(
            store.read_bytes(sdf_ref.key),
            state_hash=info.state_hash,
            artifact_key=sdf_ref.key,
        )
        prefix = assign_atom_type_prefix(info.state_id, cofactor_order)
        task_cfg = LigandParamTaskConfig(
            state_hash=info.state_hash,
            mol_id=f"{info.substance_name}_{info.state_hash}",
            res_name=info.res_name,
            formal_charge=info.formal_charge,
            forcefield=eff_ff,
            charge_method=eff_method,
            atom_type_prefix=prefix,
            orca_nprocs=orca_nprocs,
            orca_maxcore_mb=orca_maxcore_mb,
            bcc_scfconv=bcc_scfconv,
            bcc_grms_tol=bcc_grms_tol,
        )
        task_id = f"param_{info.state_hash}_{target_ff}_{target_method}".replace(
            ".", "_"
        )
        out_prefix = (
            f"substances/{info.inchikey}/states/{info.state_hash}"
            f"/param/{target_ff}_{target_method}"
        )
        receipt_key = f"{out_prefix}/{task_id}_result.json"
        cmd = adapter.build_command(
            {"ligand_sdf": Path("../in/input_ligand.sdf")},
            Path("."),
            task_cfg,
        )
        if urgent:
            cmd = cmd.model_copy(
                update={
                    "resources": cmd.resources.model_copy(
                        update={"partition": "urgent"}
                    )
                }
            )
        specs.append(
            TaskSpec(
                task_id=task_id,
                stage="param",
                engine=LIGAND_PARAM_ENGINE_NAME,
                param_hash=compute_param_hash(task_cfg),
                command=cmd,
                inputs=(
                    TaskInputArtifact(
                        logical_name="ligand_sdf",
                        artifact_key=sdf_ref.key,
                        local_filename="input_ligand.sdf",
                        expected_sha256=sdf_ref.sha256,
                    ),
                ),
                output_prefix=out_prefix,
            )
        )
        entries.append(
            ManifestParamTask(
                task_id=task_id,
                state_id=info.state_id,
                state_hash=info.state_hash,
                inchikey=info.inchikey,
                forcefield=target_ff,
                charge_method=target_method,
                atom_type_prefix=prefix,
                receipt_key=receipt_key,
            )
        )
    return specs, entries


def run_param(
    project_dir: Path,
    store: ArtifactStore,
    pipeline_cfg: PipelineConfig,
    *,
    system: str | None = None,
    state: str | None = None,
    forcefield: Literal["openff-2.3.0", "openff-2.2.1", "gaff2", "gaff"] | None = None,
    charge_method: Literal["resp", "ashgc", "bcc"] | None = None,
    reparametrize: bool = False,
    local: bool = False,
    urgent: bool = False,
    dry_run: bool = False,
    pipeline_config_path: Path | None = None,
    registry: EngineRegistry | None = None,
    slurm_engine: SlurmEngine | None = None,
    scratch_root: Path | None = None,
) -> ParamRunResult:
    """Plans, caches, and dispatches on-demand ligand/cofactor parametrization."""
    resolved_dir = project_dir.expanduser().resolve()
    project_cfg = ConfigRepository.load_project_config(
        resolved_dir / PROJECT_CONFIG_FILENAME
    )
    eff_ff = forcefield if forcefield is not None else project_cfg.md.ligand_forcefield
    eff_method = (
        charge_method if charge_method is not None else project_cfg.md.ligand_charges
    )
    target_ff, target_method = validate_param_combination(eff_ff, eff_method)

    db_path = resolved_dir / PROJECT_DB_FILENAME
    engine, factory = init_project_db(db_path, create_if_missing=False)
    try:
        with session_scope(factory) as session:
            target_ids = _select_target_state_ids(
                session,
                system_names=_split_csv_tokens(system),
                state_hashes=_split_csv_tokens(state),
            )
            infos = _load_state_infos(session, target_ids)
            cofactor_order = resolve_cofactor_state_order(session)
    finally:
        engine.dispose()

    missing_infos: list[_TargetStateInfo] = []
    cached_count = 0
    for info in infos:
        if _is_state_cached(
            info,
            store=store,
            target_ff=target_ff,
            target_method=target_method,
            reparametrize=reparametrize,
        ):
            cached_count += 1
        else:
            missing_infos.append(info)

    if not missing_infos:
        return ParamRunResult(
            execution_mode="cache_hit",
            total_states=len(infos),
            cached_states=cached_count,
            missing_states=0,
            reconciled_states=0,
            forcefield=target_ff,
            charge_method=target_method,
        )

    if dry_run:
        return ParamRunResult(
            execution_mode="dry_run",
            total_states=len(infos),
            cached_states=cached_count,
            missing_states=len(missing_infos),
            reconciled_states=0,
            forcefield=target_ff,
            charge_method=target_method,
        )

    active_registry = registry if registry is not None else EngineRegistry()
    if registry is None:
        register_param_adapters(
            active_registry, orca_bin=pipeline_cfg.tools.orca_bin
        )
    specs, entries = _build_param_specs_and_entries(
        missing_infos,
        cofactor_order=cofactor_order,
        store=store,
        registry=active_registry,
        eff_ff=eff_ff,
        eff_method=eff_method,
        target_ff=target_ff,
        target_method=target_method,
        orca_nprocs=project_cfg.md.orca_nprocs,
        orca_maxcore_mb=project_cfg.md.orca_maxcore_mb,
        bcc_scfconv=project_cfg.md.bcc_scfconv,
        bcc_grms_tol=project_cfg.md.bcc_grms_tol,
        urgent=urgent,
    )

    manifest = ParamManifest(
        forcefield=target_ff,
        charge_method=target_method,
        reparametrize=reparametrize,
        tasks=tuple(entries),
    )
    manifest_path = resolved_dir / PARAM_MANIFEST_FILENAME
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    if local:
        for spec in specs:
            execute_registered_task(
                spec,
                store=store,
                registry=active_registry,
                scratch_root=scratch_root,
            )
        rec = reconcile_param_manifest(
            resolved_dir, store, manifest_path=manifest_path
        )
        return ParamRunResult(
            execution_mode="local",
            total_states=len(infos),
            cached_states=cached_count,
            missing_states=len(missing_infos),
            reconciled_states=rec.parametrized_states,
            forcefield=target_ff,
            charge_method=target_method,
            manifest_path=manifest_path,
        )

    if pipeline_cfg.storage.nfs_root is None:
        raise OrchestrationError(
            "Slurm log directory requires pipeline_cfg.storage.nfs_root to be configured."
        )
    active_slurm = (
        slurm_engine
        if slurm_engine is not None
        else SlurmEngine(cluster_config=pipeline_cfg.slurm)
    )
    log_dir = (
        pipeline_cfg.storage.nfs_root
        / "_runs"
        / project_cfg.project_id
        / "param"
        / "logs"
    )
    submissions: list[SlurmJobSubmission] = []
    for spec in specs:
        spec_key = f"_runs/{project_cfg.project_id}/param/{spec.task_id}_spec.json"
        store.put_bytes(
            spec_key,
            spec.model_dump_json(indent=2).encode("utf-8"),
            overwrite=True,
        )
        worker_cmd = [sys.executable, "-m", "sbdd", "worker", f"store://{spec_key}"]
        if pipeline_config_path is not None:
            worker_cmd.extend(["--config", str(pipeline_config_path.resolve())])
        submissions.append(
            active_slurm.submit_task(
                spec,
                worker_argv=tuple(worker_cmd),
                log_dir=log_dir,
            )
        )

    return ParamRunResult(
        execution_mode="slurm",
        total_states=len(infos),
        cached_states=cached_count,
        missing_states=len(missing_infos),
        reconciled_states=0,
        forcefield=target_ff,
        charge_method=target_method,
        submitted_jobs=tuple(submissions),
        manifest_path=manifest_path,
        slurm_log_dir=log_dir,
    )
