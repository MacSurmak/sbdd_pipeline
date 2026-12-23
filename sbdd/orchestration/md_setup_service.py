"""MD system assembly orchestration service (lazy param + AMBER/Membrane/GROMACS + 3NF reconcile)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, joinedload

from sbdd.config import (
    ConfigRepository,
    PipelineConfig,
    ProjectConfig,
    compute_param_hash,
    load_membrane_preset,
    resolve_effective_config,
)
from sbdd.config.resolver import JsonNode
from sbdd.db import (
    DockingPose,
    MdSystem,
    ReceptorFrame,
    StructuralPose,
    SubstanceState,
    SystemRestraint,
    Target,
    init_project_db,
    md_system_cofactors,
    session_scope,
)
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.md_setup import (
    MD_SETUP_ENGINE_NAME,
    MdSetupTaskConfig,
    register_md_setup_adapters,
)
from sbdd.orchestration.contracts import TaskInputArtifact, TaskSpec
from sbdd.orchestration.import_service import (
    PROJECT_CONFIG_FILENAME,
    PROJECT_DB_FILENAME,
)
from sbdd.orchestration.param_service import ParamRunResult, run_param
from sbdd.orchestration.reconcile import reconcile_receipts
from sbdd.orchestration.registry import EngineAdapter, EngineRegistry
from sbdd.orchestration.slurm import SlurmEngine, SlurmJobSubmission
from sbdd.orchestration.worker import execute_registered_task
from sbdd.storage import ArtifactStore

MD_SETUP_MANIFEST_FILENAME: Final[str] = "md_setup_manifest.json"
DEFAULT_RESTRAINT_DURATION_PS: Final[float] = 200.0
DEFAULT_RESTRAINT_GROUP: Final[str] = "Heavy"


class ManifestMdSetupTask(BaseModel):
    """Manifest entry for one MdSystem topology assembly task."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    md_system_id: int
    system_name: str
    membrane: bool
    restraints_fc: tuple[float, ...]
    receipt_key: str


class MdSetupManifest(BaseModel):
    """Typed manifest bridging Slurm/local MD setup execution and ACID SQLite reconcile."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: str = MD_SETUP_ENGINE_NAME
    tasks: tuple[ManifestMdSetupTask, ...]


@dataclass(frozen=True, slots=True)
class MdSetupReconcileResult:
    """Outcome of reconciling `md_setup_manifest.json` into 3NF `md_systems` + `system_restraints`."""

    ready_systems: int
    pending_tasks: tuple[str, ...]
    failed_tasks: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MdSetupRunResult:
    """Summary returned by `run_md_setup` after lazy param check and Slurm/local dispatch."""

    execution_mode: Literal["cache_hit", "dry_run", "param_pending", "local", "slurm"]
    total_systems: int
    reconciled_systems: int
    missing_param_states: int = 0
    param_result: ParamRunResult | None = None
    submitted_jobs: tuple[SlurmJobSubmission, ...] = ()
    manifest_path: Path | None = None
    slurm_log_dir: Path | None = None


def _select_candidate_systems(
    session: Session,
    *,
    systems: Sequence[str] | None,
    target: str | None,
    force: bool,
) -> list[MdSystem]:
    stmt = select(MdSystem).order_by(MdSystem.id)
    if not force:
        stmt = stmt.where(MdSystem.state == "raw")
    if systems:
        cleaned = [s.strip() for s in systems if s.strip()]
        stmt = stmt.where(MdSystem.name.in_(cleaned))
    elif target:
        target_obj = session.scalar(select(Target).where(Target.name == target.strip()))
        if target_obj is None:
            raise OrchestrationError(f"Target '{target}' not found in project database.")
        stmt = stmt.where(MdSystem.target_id == target_obj.id)

    rows = list(session.scalars(stmt).all())
    if systems:
        requested = [s.strip() for s in systems if s.strip()]
        all_existing = set(
            session.scalars(
                select(MdSystem.name).where(MdSystem.name.in_(requested))
            ).all()
        )
        missing = [n for n in requested if n not in all_existing]
        if missing:
            raise OrchestrationError(
                f"MdSystem(s) not found in project database: {', '.join(missing)}"
            )
    return rows


def _require_store_artifact(store: ArtifactStore, key: str | None, label: str) -> str:
    if not key or not store.exists(key):
        raise OrchestrationError(
            f"Required artifact missing in ArtifactStore ({label}): {key!r}"
        )
    return key


def _resolve_active_ligand_pose(
    session: Session,
    store: ArtifactStore,
    *,
    sys_obj: MdSystem,
    frame: ReceptorFrame,
    lig_state: SubstanceState,
) -> tuple[str, str]:
    if sys_obj.ligand_pose_id is not None:
        pinned_pose = session.get(StructuralPose, sys_obj.ligand_pose_id)
        if pinned_pose is None:
            raise OrchestrationError(
                f"MdSystem '{sys_obj.name}' points to missing ligand_pose_id={sys_obj.ligand_pose_id}."
            )
        key = _require_store_artifact(
            store,
            pinned_pose.artifact_key,
            f"StructuralPose '{pinned_pose.name}'",
        )
        return key, pinned_pose.res_name

    struct_pose = session.scalar(
        select(StructuralPose)
        .where(
            StructuralPose.receptor_frame_id == frame.id,
            StructuralPose.substance_state_id == lig_state.id,
            StructuralPose.role == "ligand",
        )
        .order_by(StructuralPose.id)
    )
    if struct_pose is not None:
        key = _require_store_artifact(
            store,
            struct_pose.artifact_key,
            f"StructuralPose '{struct_pose.name}'",
        )
        return key, struct_pose.res_name

    dock_pose = session.scalar(
        select(DockingPose)
        .where(
            DockingPose.receptor_frame_id == frame.id,
            DockingPose.substance_state_id == lig_state.id,
        )
        .order_by(DockingPose.mode_index, DockingPose.id)
    )
    if dock_pose is not None:
        key = _require_store_artifact(
            store,
            dock_pose.artifact_key,
            f"DockingPose id={dock_pose.id}",
        )
        return key, lig_state.substance.res_name

    raise OrchestrationError(
        f"MdSystem '{sys_obj.name}' references ligand SubstanceState '{lig_state.state_hash}' "
        f"but has no StructuralPose or DockingPose in ReceptorFrame '{frame.name}'."
    )


def _make_input_artifact(
    store: ArtifactStore,
    *,
    logical_name: str,
    artifact_key: str,
    local_filename: str,
) -> TaskInputArtifact:
    ref = store.stat(artifact_key)
    return TaskInputArtifact(
        logical_name=logical_name,
        artifact_key=ref.key,
        local_filename=local_filename,
        expected_sha256=ref.sha256,
    )


def _collect_system_components(
    session: Session,
    store: ArtifactStore,
    *,
    sys_obj: MdSystem,
    frame: ReceptorFrame,
) -> tuple[
    list[TaskInputArtifact],
    bool,
    bool,
    str | None,
    tuple[str, ...],
    tuple[str, ...],
    int,
]:
    rec_key = _require_store_artifact(
        store,
        frame.artifact_key,
        f"ReceptorFrame '{frame.name}' PDB",
    )
    inputs: list[TaskInputArtifact] = [
        _make_input_artifact(
            store,
            logical_name="receptor_pdb",
            artifact_key=rec_key,
            local_filename="receptor.pdb",
        )
    ]

    has_ligand = False
    has_ligand_template = False
    lig_resname: str | None = None
    mol2_keys: list[str] = []
    frcmod_keys: list[str] = []

    if sys_obj.ligand_state_id is not None:
        lig_state = session.scalar(
            select(SubstanceState)
            .options(joinedload(SubstanceState.substance))
            .where(SubstanceState.id == sys_obj.ligand_state_id)
        )
        if lig_state is None:
            raise OrchestrationError(
                f"MdSystem '{sys_obj.name}' points to missing ligand_state_id={sys_obj.ligand_state_id}."
            )
        lig_pose_key, lig_resname = _resolve_active_ligand_pose(
            session, store, sys_obj=sys_obj, frame=frame, lig_state=lig_state
        )
        has_ligand = True
        inputs.append(
            _make_input_artifact(
                store,
                logical_name="ligand_sdf",
                artifact_key=lig_pose_key,
                local_filename="ligand_pose.sdf",
            )
        )
        if lig_state.substance.substance_type != "ion":
            tmpl_key = _require_store_artifact(
                store,
                lig_state.sdf_artifact_key,
                f"ligand SubstanceState '{lig_state.state_hash}' template SDF",
            )
            mol2_key = _require_store_artifact(
                store,
                lig_state.mol2_artifact_key,
                f"ligand SubstanceState '{lig_state.state_hash}' mol2",
            )
            frcmod_key = _require_store_artifact(
                store,
                lig_state.frcmod_artifact_key,
                f"ligand SubstanceState '{lig_state.state_hash}' frcmod",
            )
            has_ligand_template = True
            inputs.append(
                _make_input_artifact(
                    store,
                    logical_name="ligand_template_sdf",
                    artifact_key=tmpl_key,
                    local_filename="ligand_template.sdf",
                )
            )
            mol2_keys.append(mol2_key)
            frcmod_keys.append(frcmod_key)

    ion_resnames: list[str] = []
    cof_resnames: list[str] = []
    cofactor_poses = session.scalars(
        select(StructuralPose)
        .options(
            joinedload(StructuralPose.substance_state).joinedload(
                SubstanceState.substance
            )
        )
        .join(
            md_system_cofactors,
            md_system_cofactors.c.structural_pose_id == StructuralPose.id,
        )
        .where(md_system_cofactors.c.md_system_id == sys_obj.id)
        .order_by(StructuralPose.id.asc())
    ).all()
    for cof_pose in cofactor_poses:
        cof_key = _require_store_artifact(
            store,
            cof_pose.artifact_key,
            f"cofactor StructuralPose '{cof_pose.name}'",
        )
        cof_state = cof_pose.substance_state
        if cof_state.substance.substance_type == "ion":
            idx = len(ion_resnames)
            ion_resnames.append(cof_pose.res_name)
            inputs.append(
                _make_input_artifact(
                    store,
                    logical_name=f"ion_sdf_{idx}",
                    artifact_key=cof_key,
                    local_filename=f"ion_{idx}.sdf",
                )
            )
        else:
            idx = len(cof_resnames)
            cof_resnames.append(cof_pose.res_name)
            tmpl_key = _require_store_artifact(
                store,
                cof_state.sdf_artifact_key,
                f"cofactor SubstanceState '{cof_state.state_hash}' template SDF",
            )
            mol2_key = _require_store_artifact(
                store,
                cof_state.mol2_artifact_key,
                f"cofactor SubstanceState '{cof_state.state_hash}' mol2",
            )
            frcmod_key = _require_store_artifact(
                store,
                cof_state.frcmod_artifact_key,
                f"cofactor SubstanceState '{cof_state.state_hash}' frcmod",
            )
            inputs.append(
                _make_input_artifact(
                    store,
                    logical_name=f"cofactor_sdf_{idx}",
                    artifact_key=cof_key,
                    local_filename=f"cofactor_{idx}.sdf",
                )
            )
            inputs.append(
                _make_input_artifact(
                    store,
                    logical_name=f"cofactor_template_sdf_{idx}",
                    artifact_key=tmpl_key,
                    local_filename=f"cofactor_template_{idx}.sdf",
                )
            )
            mol2_keys.append(mol2_key)
            frcmod_keys.append(frcmod_key)

    for idx, (m_key, f_key) in enumerate(zip(mol2_keys, frcmod_keys, strict=True)):
        inputs.append(
            _make_input_artifact(
                store,
                logical_name=f"mol2_{idx}",
                artifact_key=m_key,
                local_filename=f"param_{idx}.mol2",
            )
        )
        inputs.append(
            _make_input_artifact(
                store,
                logical_name=f"frcmod_{idx}",
                artifact_key=f_key,
                local_filename=f"param_{idx}.frcmod",
            )
        )

    return (
        inputs,
        has_ligand,
        has_ligand_template,
        lig_resname,
        tuple(ion_resnames),
        tuple(cof_resnames),
        len(mol2_keys),
    )


def _build_md_setup_task_for_system(
    session: Session,
    store: ArtifactStore,
    *,
    adapter: EngineAdapter,
    proj_dir: Path,
    base_cfg: ProjectConfig,
    raw_yaml: Mapping[str, JsonNode] | None,
    sys_obj: MdSystem,
    urgent: bool,
) -> tuple[TaskSpec, ManifestMdSetupTask]:
    frame = session.get(ReceptorFrame, sys_obj.receptor_frame_id)
    if frame is None:
        raise OrchestrationError(
            f"ReceptorFrame id={sys_obj.receptor_frame_id} missing for MdSystem '{sys_obj.name}'."
        )
    effective_cfg, _ = resolve_effective_config(
        base_cfg,
        raw_yaml_dict=raw_yaml,
        session=session,
        system_name=sys_obj.name,
    )
    (
        inputs,
        has_ligand,
        has_ligand_template,
        lig_resname,
        ion_resnames,
        cof_resnames,
        param_count,
    ) = _collect_system_components(session, store, sys_obj=sys_obj, frame=frame)

    upper_lipids: str | None = None
    upper_ratio: str | None = None
    lower_lipids: str | None = None
    lower_ratio: str | None = None
    lipid_padding = 10.0
    mem_box_padding = 15.0
    packmol_nloop = 30
    packmol_nloop_all = 100
    if sys_obj.membrane:
        if not frame.membrane_preset:
            raise OrchestrationError(
                f"MdSystem '{sys_obj.name}' has membrane=True, but ReceptorFrame "
                f"'{frame.name}' has no membrane_preset configured."
            )
        preset, _ = load_membrane_preset(proj_dir, frame.membrane_preset)
        upper_lipids = preset.lipids.upper_leaflet.composition
        upper_ratio = preset.lipids.upper_leaflet.ratio
        lower_lipids = preset.lipids.lower_leaflet.composition
        lower_ratio = preset.lipids.lower_leaflet.ratio
        lipid_padding = preset.padding.lipid_padding
        mem_box_padding = preset.padding.box_padding
        packmol_nloop = preset.packing.nloop
        packmol_nloop_all = preset.packing.nloop_all

    md_cfg = effective_cfg.md
    cond_cfg = effective_cfg.conditions
    hmr_cfg = md_cfg.hmr_spectral
    dec_cfg = md_cfg.declash

    task_cfg = MdSetupTaskConfig(
        system_id=sys_obj.name,
        has_ligand=has_ligand,
        has_ligand_template=has_ligand_template,
        lig_resname=lig_resname,
        ion_resnames=ion_resnames,
        cofactor_resnames=cof_resnames,
        mol2_count=param_count,
        frcmod_count=param_count,
        water_leaprc=cond_cfg.water_leaprc,
        water_box=cond_cfg.water_box,
        box_type=md_cfg.box_type,
        box_padding=md_cfg.box_padding,
        ss_cutoff=md_cfg.ss_cutoff,
        salt_conc=cond_cfg.salt_conc,
        protein_ff=md_cfg.protein_forcefield,
        gaff_ff=md_cfg.gaff_forcefield,
        lipid_ff=md_cfg.lipid_forcefield,
        membrane=sys_obj.membrane,
        upper_lipids=upper_lipids,
        upper_ratio=upper_ratio,
        lower_lipids=lower_lipids,
        lower_ratio=lower_ratio,
        lipid_padding=lipid_padding,
        mem_box_padding=mem_box_padding,
        packmol_nloop=packmol_nloop,
        packmol_nloop_all=packmol_nloop_all,
        hmr=md_cfg.hmr,
        hmr_mode=md_cfg.hmr_mode,
        hmr_mass=hmr_cfg.hmr_mass,
        hmr_min_h_mass=hmr_cfg.hmr_min_h_mass,
        hmr_heavy_mass_floor=hmr_cfg.hmr_heavy_mass_floor,
        hmr_rayleigh_c_tail=hmr_cfg.hmr_rayleigh_c_tail,
        hmr_lincs_theta_crit_deg=hmr_cfg.hmr_lincs_theta_crit_deg,
        hmr_resonance_margin=hmr_cfg.hmr_resonance_margin,
        hmr_alpha_max=hmr_cfg.hmr_alpha_max,
        hmr_alpha_ceiling=hmr_cfg.hmr_alpha_ceiling,
        dt_ps=md_cfg.dt_ps,
        temperature_k=cond_cfg.temperature_k,
        declash_cutoff=dec_cfg.cutoff,
        declash_niter=dec_cfg.niter,
        declash_damping=dec_cfg.damping,
        declash_max_move=dec_cfg.max_move,
        declash_jitter=dec_cfg.jitter,
        declash_tol=dec_cfg.tolerance,
        restraints_fc=md_cfg.restraint_forces,
    )

    cfg_hash = compute_param_hash(task_cfg)
    task_id = f"md_setup_{sys_obj.name}_{cfg_hash[:10]}"
    output_prefix = f"systems/{sys_obj.name}/md_topology/{cfg_hash[:12]}"
    receipt_key = f"{output_prefix}/{task_id}_result.json"

    staged_placeholders = {
        art.logical_name: Path("../in") / art.local_filename for art in inputs
    }
    cmd = adapter.build_command(staged_placeholders, Path("."), task_cfg)
    if urgent:
        cmd = cmd.model_copy(
            update={"resources": cmd.resources.model_copy(update={"partition": "urgent"})}
        )

    spec = TaskSpec(
        task_id=task_id,
        stage="md_setup",
        engine=MD_SETUP_ENGINE_NAME,
        param_hash=cfg_hash,
        command=cmd,
        inputs=tuple(inputs),
        output_prefix=output_prefix,
    )
    entry = ManifestMdSetupTask(
        task_id=task_id,
        md_system_id=int(sys_obj.id),
        system_name=sys_obj.name,
        membrane=sys_obj.membrane,
        restraints_fc=task_cfg.restraints_fc,
        receipt_key=receipt_key,
    )
    return spec, entry


def reconcile_md_setup_manifest(
    project_dir: Path,
    store: ArtifactStore,
    *,
    manifest_path: Path | None = None,
) -> MdSetupReconcileResult:
    """Atomically commits completed MD setup receipts into 3NF `md_systems` + `system_restraints`."""
    proj_dir = project_dir.expanduser().resolve()
    m_path = (
        manifest_path.expanduser().resolve()
        if manifest_path is not None
        else proj_dir / MD_SETUP_MANIFEST_FILENAME
    )
    if not m_path.is_file():
        raise OrchestrationError(f"MD setup manifest not found: {m_path}")

    manifest = MdSetupManifest.model_validate_json(m_path.read_text(encoding="utf-8"))
    expected = {entry.task_id: entry.receipt_key for entry in manifest.tasks}
    entry_by_id = {entry.task_id: entry for entry in manifest.tasks}

    db_path = proj_dir / PROJECT_DB_FILENAME
    db_engine, factory = init_project_db(db_path, create_if_missing=False)
    ready_count = 0

    try:
        with session_scope(factory) as session:
            summary = reconcile_receipts(session, store, expected_receipts=expected)
            for res in summary.succeeded_results:
                entry = entry_by_id[res.task_id]
                sys_obj = session.get(MdSystem, entry.md_system_id)
                if sys_obj is None:
                    raise OrchestrationError(
                        f"MdSystem id={entry.md_system_id} ('{entry.system_name}') missing during reconcile."
                    )
                out_by_name = {o.logical_name: o.artifact_key for o in res.outputs}
                for req_key in ("gro", "top", "ndx", "dry_prmtop"):
                    if req_key not in out_by_name:
                        raise OrchestrationError(
                            f"MD setup receipt for '{entry.system_name}' missing required output {req_key!r}."
                        )
                sys_obj.gro_artifact_key = out_by_name["gro"]
                sys_obj.top_artifact_key = out_by_name["top"]
                sys_obj.ndx_artifact_key = out_by_name["ndx"]
                sys_obj.prmtop_artifact_key = out_by_name["dry_prmtop"]
                sys_obj.state = "ready"

                session.execute(
                    delete(SystemRestraint).where(
                        SystemRestraint.md_system_id == sys_obj.id
                    )
                )
                for idx, fc_val in enumerate(entry.restraints_fc, start=1):
                    session.add(
                        SystemRestraint(
                            md_system_id=sys_obj.id,
                            step_order=idx,
                            force_constant_kj=float(fc_val),
                            selection_group=DEFAULT_RESTRAINT_GROUP,
                            duration_ps=DEFAULT_RESTRAINT_DURATION_PS,
                        )
                    )
                ready_count += 1
    finally:
        db_engine.dispose()

    return MdSetupReconcileResult(
        ready_systems=ready_count,
        pending_tasks=summary.pending_task_ids,
        failed_tasks=tuple(r.task_id for r in summary.failed_results),
    )


def run_md_setup(
    project_dir: Path,
    store: ArtifactStore,
    pipeline_cfg: PipelineConfig,
    *,
    systems: Sequence[str] | None = None,
    target: str | None = None,
    force: bool = False,
    reparametrize: bool = False,
    local: bool = False,
    urgent: bool = False,
    dry_run: bool = False,
    pipeline_config_path: Path | None = None,
    slurm_engine: SlurmEngine | None = None,
    registry: EngineRegistry | None = None,
    scratch_root: Path | None = None,
) -> MdSetupRunResult:
    """
    Plans and executes MD system assembly (with automatic lazy ligand/cofactor parametrization).
    In Slurm mode, if any ligand/cofactor topologies are missing, submits parametrization first
    and returns `execution_mode="param_pending"` so the caller can wait + reconcile cleanly.
    """
    proj_dir = project_dir.expanduser().resolve()
    cfg_path = proj_dir / PROJECT_CONFIG_FILENAME
    db_path = proj_dir / PROJECT_DB_FILENAME
    base_cfg = ConfigRepository.load_project_config(cfg_path)
    raw_yaml_loaded = json.loads(ConfigRepository.load_project_yaml_json(cfg_path))
    raw_yaml: Mapping[str, JsonNode] | None = (
        raw_yaml_loaded if isinstance(raw_yaml_loaded, dict) else None
    )

    db_engine, factory = init_project_db(db_path, create_if_missing=False)
    try:
        with session_scope(factory) as session:
            candidates = _select_candidate_systems(
                session, systems=systems, target=target, force=force
            )
            candidate_names = [s.name for s in candidates]
    finally:
        db_engine.dispose()

    if not candidate_names:
        return MdSetupRunResult(
            execution_mode="cache_hit",
            total_systems=0,
            reconciled_systems=0,
        )

    param_csv = ",".join(candidate_names)
    param_check = run_param(
        proj_dir,
        store,
        pipeline_cfg,
        system=param_csv,
        reparametrize=reparametrize,
        local=local,
        urgent=urgent,
        dry_run=True,
        pipeline_config_path=pipeline_config_path,
        slurm_engine=slurm_engine,
    )
    if dry_run:
        return MdSetupRunResult(
            execution_mode="dry_run",
            total_systems=len(candidate_names),
            reconciled_systems=0,
            missing_param_states=param_check.missing_states,
            param_result=param_check,
        )

    if param_check.missing_states > 0:
        param_run = run_param(
            proj_dir,
            store,
            pipeline_cfg,
            system=param_csv,
            reparametrize=reparametrize,
            local=local,
            urgent=urgent,
            dry_run=False,
            pipeline_config_path=pipeline_config_path,
            slurm_engine=slurm_engine,
            scratch_root=scratch_root,
        )
        if param_run.execution_mode == "slurm":
            return MdSetupRunResult(
                execution_mode="param_pending",
                total_systems=len(candidate_names),
                reconciled_systems=0,
                missing_param_states=param_run.missing_states,
                param_result=param_run,
            )

    active_registry = registry if registry is not None else EngineRegistry()
    if registry is None:
        register_md_setup_adapters(
            active_registry,
            gromacs_bin=pipeline_cfg.tools.gromacs_bin,
            python_bin=sys.executable,
        )
    adapter = active_registry.get("md_setup", MD_SETUP_ENGINE_NAME)

    specs: list[TaskSpec] = []
    entries: list[ManifestMdSetupTask] = []
    db_engine2, factory2 = init_project_db(db_path, create_if_missing=False)
    try:
        with session_scope(factory2) as session:
            fresh_candidates = _select_candidate_systems(
                session, systems=candidate_names, target=None, force=True
            )
            for sys_obj in fresh_candidates:
                spec, entry = _build_md_setup_task_for_system(
                    session,
                    store,
                    adapter=adapter,
                    proj_dir=proj_dir,
                    base_cfg=base_cfg,
                    raw_yaml=raw_yaml,
                    sys_obj=sys_obj,
                    urgent=urgent,
                )
                specs.append(spec)
                entries.append(entry)
    finally:
        db_engine2.dispose()

    manifest = MdSetupManifest(tasks=tuple(entries))
    manifest_path = proj_dir / MD_SETUP_MANIFEST_FILENAME
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    if local:
        for spec in specs:
            res = execute_registered_task(
                spec,
                registry=active_registry,
                store=store,
                scratch_root=scratch_root,
            )
            if res.status != "succeeded":
                raise OrchestrationError(
                    f"Local MD setup task '{spec.task_id}' failed: {res.error_message}"
                )
        rec = reconcile_md_setup_manifest(proj_dir, store, manifest_path=manifest_path)
        return MdSetupRunResult(
            execution_mode="local",
            total_systems=len(entries),
            reconciled_systems=rec.ready_systems,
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
        / base_cfg.project_id
        / "md_setup"
        / "logs"
    )
    submissions: list[SlurmJobSubmission] = []
    for spec in specs:
        spec_key = f"_runs/{base_cfg.project_id}/md_setup/{spec.task_id}_spec.json"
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

    return MdSetupRunResult(
        execution_mode="slurm",
        total_systems=len(entries),
        reconciled_systems=0,
        submitted_jobs=tuple(submissions),
        manifest_path=manifest_path,
        slurm_log_dir=log_dir,
    )
