"""Full multi-step v2 preparation orchestrator (`sbdd prep` + `sbdd reconcile`).

100% scientific parity with v1-legacy:
  - Phase 1: Aqueous Epik microstate enumeration strictly once per bound organic Substance
    from 2D SMILES, cached in 3NF `epik_runs`/`epik_run_states` with physical store check.
  - Phase 2A: Population-filtered Cartesian branching + full PrepWizard DAG per branch:
    `extract_complex` -> [PPM 3.0 `ppm_immers` -> `orient_complex`] ->
    [`extract_heterogens` -> `transfer_heterogens`] -> `prepwizard` (-noepik) ->
    [`apply_membrane`] -> `split_prepared` -> [`prime_mmgbsa`].
  - Phase 2B: Interleaved batch LigPrep (`-g -epik`) for screening libraries.
  - Single-Writer ACID reconciliation with strict protonation-drift verification.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict
from rdkit import Chem
from sqlalchemy import exists, select
from sqlalchemy.orm import Session, joinedload, selectinload

from sbdd.config import (
    ConfigRepository,
    PipelineConfig,
    ProjectConfig,
    compute_param_hash,
    resolve_effective_config,
    resolve_frame_membrane,
)
from sbdd.config.project import PrepConfig
from sbdd.db import (
    SQLITE_IN_BATCH_SIZE,
    DockingPose,
    EpikRun,
    EpikRunState,
    MdSystem,
    ReceptorFrame,
    StructuralPose,
    Substance,
    SubstanceState,
    SubstanceStateReadyRow,
    Target,
    bulk_mark_substances_ready,
    bulk_register_artifacts,
    init_project_db,
    register_artifact,
    replace_md_system_cofactors,
    session_scope,
    upsert_substance_state,
)
from sbdd.domain.chem.identity import get_microstate_identity
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.prep.adapters import (
    EpikStatesTaskConfig,
    LigPrepTaskConfig,
    PpmImmersTaskConfig,
    PrepWizardTaskConfig,
    PrimeMmgbsaTaskConfig,
    TransferHeterogensTaskConfig,
    register_prep_adapters,
)
from sbdd.orchestration.contracts import (
    TaskInputArtifact,
    TaskOutputArtifact,
    TaskResult,
    TaskSpec,
)
from sbdd.orchestration.import_service import (
    PROJECT_CONFIG_FILENAME,
    PROJECT_DB_FILENAME,
)
from sbdd.orchestration.registry import EngineRegistry
from sbdd.orchestration.slurm import SlurmEngine, SlurmJobSubmission
from sbdd.orchestration.worker import execute_registered_task
from sbdd.storage.protocol import ArtifactRef, ArtifactStore

PREP_MANIFEST_FILENAME: Final[str] = "prep_manifest.json"
_EPIK_PH_EPS: Final[float] = 1e-4
_EPIK_RECEIPT_COLS: Final[int] = 7
_LIGPREP_RECEIPT_COLS: Final[int] = 3


class ManifestEpikTask(BaseModel):
    """Typed manifest record for one Phase 1 aqueous Epik task."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    substance_id: int
    inchikey: str
    res_name: str
    receipt_key: str


class Phase1EpikManifest(BaseModel):
    """Typed Phase 1 Epik manifest written to project_dir for Single-Writer reconcile."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: Literal["phase1_epik"] = "phase1_epik"
    target_ph: float
    ph_tolerance: float
    max_states: int
    epik_tasks: tuple[ManifestEpikTask, ...]


class ManifestPose(BaseModel):
    """Typed manifest record for one heterogen pose within a prepared branch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pose_name: str
    res_name: str
    inchikey: str
    substance_state_id: int
    expected_state_hash: str
    chain_id: str | None
    resnum: int | None
    is_ligand: bool
    is_ion: bool
    orig_pose_id: int
    orig_origin: str
    epik_state_penalty: float | None
    epik_population_pct: float | None


class ManifestBranch(BaseModel):
    """Typed manifest record for one Phase 2 receptor preparation branch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    orig_frame_id: int
    orig_system_id: int | None
    target_id: int
    target_name: str
    branch_frame_name: str
    branch_system_name: str
    source_type: str
    parent_frame_id: int | None
    source_cluster_id: int | None
    membrane: bool
    raw_artifact_key: str
    is_branched: bool
    has_ligand: bool
    split_receipt_key: str
    prime_receipt_key: str | None
    poses: tuple[ManifestPose, ...]


class ManifestLigPrepBatch(BaseModel):
    """Typed manifest record for one Phase 2 batch LigPrep task."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    receipt_key: str
    substance_names: tuple[str, ...]


class Phase2PrepManifest(BaseModel):
    """Typed Phase 2 preparation manifest written to project_dir for Single-Writer reconcile."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: Literal["phase2_prep"] = "phase2_prep"
    branches: tuple[ManifestBranch, ...]
    ligprep_batches: tuple[ManifestLigPrepBatch, ...]


@dataclass(frozen=True, slots=True)
class EpikStateEntry:
    """Run-scoped Epik microstate pairing a 3NF SubstanceState with its pH penalty."""

    state_id: int
    state_hash: str
    formal_charge: int
    sdf_artifact_key: str
    state_penalty: float
    population_pct: float
    substance_name: str


@dataclass(frozen=True, slots=True)
class PlannedPoseSpec:
    """Deterministic specification for one heterogen pose within a prepared branch."""

    pose_name: str
    res_name: str
    inchikey: str
    substance_state_id: int
    expected_state_hash: str
    chain_id: str | None
    resnum: int | None
    is_ligand: bool
    is_ion: bool
    orig_pose_id: int
    orig_origin: str
    epik_state_penalty: float | None
    epik_population_pct: float | None


@dataclass(frozen=True, slots=True)
class PlannedBranch:
    """Deterministic specification for one receptor/system preparation branch."""

    orig_frame_id: int
    orig_system_id: int | None
    target_id: int
    target_name: str
    branch_frame_name: str
    branch_system_name: str
    source_type: str
    parent_frame_id: int | None
    source_cluster_id: int | None
    membrane: bool
    raw_artifact_key: str
    is_branched: bool
    has_ligand: bool
    poses: tuple[PlannedPoseSpec, ...]
    poses_spec_key: str
    state_sdf_keys: tuple[str, ...]
    split_receipt_key: str
    prime_receipt_key: str | None
    membrane_ppm_type: str | None = None
    membrane_topo: Literal["in", "out"] | None = None
    membrane_chains: str | None = None


@dataclass(frozen=True, slots=True)
class PrepSummaryRow:
    """Summary metrics for one reconciled receptor preparation branch."""

    target: str
    system: str
    ligand_desc: str
    cofactors_desc: str
    epik_penalty: float | None
    epik_pop_pct: float | None
    prime_dg: float | None
    prime_strain: float | None
    prime_total_dg: float | None


@dataclass(frozen=True, slots=True)
class PrepReconcileResult:
    """Outcome of Single-Writer ACID reconciliation for a preparation manifest."""

    phase: Literal["phase1_epik", "phase2_prep"]
    reconciled_epik_substances: int
    reconciled_branches: int
    reconciled_ligprep_substances: int
    pending_tasks: tuple[str, ...]
    failed_tasks: tuple[str, ...]
    summary_rows: tuple[PrepSummaryRow, ...]


@dataclass(frozen=True, slots=True)
class PrepRunResult:
    """Outcome of `run_prep` (either local execution+reconcile or Slurm DAG submission)."""

    phase: Literal["up_to_date", "phase1_epik", "phase2_prep"]
    mode: Literal["local", "slurm"]
    submitted_jobs: tuple[SlurmJobSubmission, ...]
    manifest_path: Path | None
    reconciled_branches: int
    reconciled_substances: int
    summary_rows: tuple[PrepSummaryRow, ...]
    slurm_log_dir: Path | None = None


def filter_states_by_population(
    states_by_sub_id: dict[int, list[EpikStateEntry]],
    min_population_pct: float,
) -> dict[int, list[EpikStateEntry]]:
    """
    Filters enumerated Epik microstates per substance by minimum aqueous population (%).
    Always retains the most populated state so no bound substance is dropped.
    """
    filtered: dict[int, list[EpikStateEntry]] = {}
    for sub_id, entries in states_by_sub_id.items():
        if not entries:
            filtered[sub_id] = []
            continue
        ranked = sorted(
            entries,
            key=lambda e: (-e.population_pct, e.state_penalty, e.state_hash),
        )
        kept = [e for e in ranked if e.population_pct >= min_population_pct]
        filtered[sub_id] = kept if kept else [ranked[0]]
    return filtered


def format_branch_tag(
    branched_items: Sequence[tuple[str, EpikStateEntry, Sequence[EpikStateEntry]]],
) -> str:
    """Formats a deterministic, alphanumeric branch suffix safe for Schrodinger/Slurm job names."""
    tokens: list[str] = []
    for res_name, chosen_st, all_sts in branched_items:
        q_val = chosen_st.formal_charge
        same_q_count = sum(1 for s in all_sts if s.formal_charge == q_val)
        q_str = (
            f"qp{q_val}"
            if q_val > 0
            else (f"qm{abs(q_val)}" if q_val < 0 else "q0")
        )
        if same_q_count > 1:
            tokens.append(f"{res_name}_{q_str}_{chosen_st.state_hash[:4]}")
        else:
            tokens.append(f"{res_name}_{q_str}")
    return "_".join(tokens)


def parse_prime_prep_csv(csv_path: Path) -> tuple[float, float | None]:
    """Parses `(r_psp_MMGBSA_dG_Bind, r_psp_Lig_Strain_Energy)` from a single-pose Prime CSV."""
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Prime MM-GBSA CSV missing or empty: {csv_path}"
        )
    with csv_path.open("r", encoding="utf-8", errors="ignore") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(
            f"FATAL: Expected exactly 1 ligand row in {csv_path}, found {len(rows)}!"
        )
    row = rows[0]

    dg_val: float | None = None
    for key in ("r_psp_MMGBSA_dG_Bind", "MMGBSA dG Bind"):
        raw_v = row.get(key)
        if raw_v is not None and str(raw_v).strip() and str(raw_v).strip().lower() != "nan":
            dg_val = float(str(raw_v).strip())
            break
    if dg_val is None or not math.isfinite(dg_val):
        raise RuntimeError(
            f"FATAL: Prime MM-GBSA failed to produce a finite dG_Bind in {csv_path}!"
        )

    strain_val: float | None = None
    for key in ("r_psp_Lig_Strain_Energy", "Lig Strain Energy"):
        raw_s = row.get(key)
        if raw_s is not None and str(raw_s).strip() and str(raw_s).strip().lower() != "nan":
            cand = float(str(raw_s).strip())
            if math.isfinite(cand):
                strain_val = round(cand, 3)
            break
    return round(dg_val, 3), strain_val


def _require_prep_cfg(cfg: PrepConfig | None) -> PrepConfig:
    if cfg is None:
        raise OrchestrationError("ProjectConfig.prep is missing; configure `prep:` in project.yaml.")
    return cfg


def _make_input(
    logical_name: str,
    artifact_key: str,
    local_filename: str,
    *,
    expected_sha256: str | None = None,
) -> TaskInputArtifact:
    return TaskInputArtifact(
        logical_name=logical_name,
        artifact_key=artifact_key,
        local_filename=local_filename,
        expected_sha256=expected_sha256,
    )


class _TaskHashPayload(BaseModel):
    """Canonical typed payload for computing deterministic task parameter hashes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: str
    config_hash: str
    inputs: tuple[str, ...]


def _make_task_spec(
    *,
    registry: EngineRegistry,
    task_id: str,
    engine: str,
    config: BaseModel,
    inputs: Sequence[TaskInputArtifact],
    output_prefix: str,
    urgent: bool,
) -> TaskSpec:
    adapter = registry.get("prep", engine)
    validated_cfg = adapter.config_schema().model_validate(config.model_dump())
    staged_map = {art.logical_name: Path("../in") / art.local_filename for art in inputs}
    cmd = adapter.build_command(staged_map, Path("."), validated_cfg)
    if urgent:
        cmd = cmd.model_copy(
            update={"resources": cmd.resources.model_copy(update={"partition": "urgent"})}
        )
    p_hash = compute_param_hash(
        _TaskHashPayload(
            engine=engine,
            config_hash=compute_param_hash(validated_cfg),
            inputs=tuple(art.artifact_key for art in inputs),
        )
    )
    return TaskSpec(
        task_id=task_id,
        stage="prep",
        engine=engine,
        param_hash=p_hash,
        command=cmd,
        inputs=tuple(inputs),
        output_prefix=output_prefix,
    )


def _get_single_raw_system(session: Session, frame: ReceptorFrame) -> MdSystem | None:
    sys_list = list(
        session.scalars(
            select(MdSystem).where(MdSystem.receptor_frame_id == frame.id)
        ).all()
    )
    if len(sys_list) > 1:
        names = [s.name for s in sys_list]
        raise ValueError(
            f"FATAL: Raw ReceptorFrame '{frame.name}' is linked to {len(sys_list)} MdSystem records ({names}); "
            "expected at most 1 MdSystem per raw ReceptorFrame before preparation!"
        )
    return sys_list[0] if sys_list else None


def _cached_epik_states_for_substance(
    session: Session,
    store: ArtifactStore,
    sub_obj: Substance,
    *,
    target_ph: float,
    ph_tol: float,
    max_states: int,
) -> list[EpikStateEntry]:
    candidate_runs = list(
        session.scalars(
            select(EpikRun)
            .options(
                selectinload(EpikRun.run_states).joinedload(
                    EpikRunState.substance_state
                )
            )
            .where(
                EpikRun.substance_id == sub_obj.id,
                EpikRun.max_states == max_states,
            )
        ).all()
    )
    matched_run: EpikRun | None = None
    for run in candidate_runs:
        if (
            abs(run.target_ph - target_ph) <= _EPIK_PH_EPS
            and abs(run.ph_tolerance - ph_tol) <= _EPIK_PH_EPS
        ):
            matched_run = run
            break
    if matched_run is None or not matched_run.run_states:
        return []

    entries: list[EpikStateEntry] = []
    for ers in matched_run.run_states:
        st = ers.substance_state
        if (
            st is None
            or st.state != "ready"
            or st.sdf_artifact_key is None
            or not store.exists(st.sdf_artifact_key)
        ):
            return []
        entries.append(
            EpikStateEntry(
                state_id=st.id,
                state_hash=st.state_hash,
                formal_charge=st.formal_charge,
                sdf_artifact_key=st.sdf_artifact_key,
                state_penalty=float(ers.state_penalty),
                population_pct=float(ers.population_pct),
                substance_name=sub_obj.name,
            )
        )
    return sorted(entries, key=lambda e: (e.state_penalty, e.state_hash))


def _collect_bound_organic_substances(
    session: Session, raw_frames: Sequence[ReceptorFrame]
) -> dict[int, Substance]:
    bound: dict[int, Substance] = {}
    frame_ids: list[int] = []
    for frame in raw_frames:
        _get_single_raw_system(session, frame)
        frame_ids.append(frame.id)
    if not frame_ids:
        return bound
    subs = session.scalars(
        select(Substance)
        .join(SubstanceState, SubstanceState.substance_id == Substance.id)
        .join(StructuralPose, StructuralPose.substance_state_id == SubstanceState.id)
        .where(
            StructuralPose.receptor_frame_id.in_(frame_ids),
            Substance.substance_type != "ion",
        )
        .distinct()
    ).all()
    for sub in subs:
        bound[sub.id] = sub
    return bound


def build_epik_task_specs(
    *,
    substances: Sequence[Substance],
    store: ArtifactStore,
    registry: EngineRegistry,
    prep_cfg: PrepConfig,
    target_ph: float,
    urgent: bool,
) -> tuple[list[TaskSpec], list[ManifestEpikTask]]:
    """Builds Phase 1 aqueous Epik `TaskSpec`s and manifest entries for uncached substances."""
    specs: list[TaskSpec] = []
    manifest_entries: list[ManifestEpikTask] = []
    for sub in substances:
        spec_key = f"prep/epik/{sub.inchikey}/epik_spec.json"
        spec_payload = json.dumps(
            {
                "inchikey": sub.inchikey,
                "name": sub.name,
                "res_name": sub.res_name,
                "smiles": sub.smiles,
            },
            indent=2,
        ).encode("utf-8")
        spec_ref = store.put_bytes(spec_key, spec_payload, overwrite=True)

        task_id = f"epik_{sub.inchikey[:14]}"
        out_prefix = f"prep/epik/{sub.inchikey}/out"
        task_spec = _make_task_spec(
            registry=registry,
            task_id=task_id,
            engine="epik_states",
            config=EpikStatesTaskConfig(
                outdir=".",
                out_receipt="epik_states_receipt.tsv",
                target_ph=target_ph,
                ph_tolerance=prep_cfg.ph_tolerance,
                max_states=prep_cfg.epik_max_states,
            ),
            inputs=[
                _make_input(
                    "spec_json",
                    spec_ref.key,
                    "epik_spec.json",
                    expected_sha256=spec_ref.sha256,
                )
            ],
            output_prefix=out_prefix,
            urgent=urgent,
        )
        specs.append(task_spec)
        manifest_entries.append(
            ManifestEpikTask(
                task_id=task_id,
                substance_id=sub.id,
                inchikey=sub.inchikey,
                res_name=sub.res_name,
                receipt_key=f"{out_prefix}/{task_id}_result.json",
            )
        )
    return specs, manifest_entries


def _append_membrane_orient_steps(
    dag: list[tuple[TaskSpec, tuple[str, ...]]],
    *,
    branch: PlannedBranch,
    b_prefix: str,
    ext_id: str,
    ext_prefix: str,
    current_complex_key: str,
    registry: EngineRegistry,
    urgent: bool,
) -> tuple[str, str, str]:
    if (
        branch.membrane_ppm_type is None
        or branch.membrane_topo is None
        or branch.membrane_chains is None
    ):
        raise OrchestrationError(
            f"Membrane branch '{branch.branch_frame_name}' is missing PPM type/topo/chains."
        )
    ppm_id = f"ppm_{branch.branch_frame_name}"
    ppm_prefix = f"{b_prefix}/02_ppm"
    ppm_spec = _make_task_spec(
        registry=registry,
        task_id=ppm_id,
        engine="ppm_immers",
        config=PpmImmersTaskConfig(
            membrane_type=branch.membrane_ppm_type,
            membrane_topo=branch.membrane_topo,
            membrane_chains=branch.membrane_chains,
            out_id="ppm",
        ),
        inputs=[_make_input("pure_protein_pdb", f"{ext_prefix}/pure_protein.pdb", "pure_protein.pdb")],
        output_prefix=ppm_prefix,
        urgent=urgent,
    )
    dag.append((ppm_spec, (ext_id,)))

    ori_id = f"ori_{branch.branch_frame_name}"
    ori_prefix = f"{b_prefix}/03_orient"
    ori_spec = _make_task_spec(
        registry=registry,
        task_id=ori_id,
        engine="prepwizard",
        config=PrepWizardTaskConfig(subcommand="orient_complex", out_complex_mae="complex.mae"),
        inputs=[
            _make_input("raw_protein", f"{ext_prefix}/pure_protein.pdb", "pure_protein.pdb"),
            _make_input("oriented_protein", f"{ppm_prefix}/ppm_oriented.pdb", "ppm_oriented.pdb"),
            _make_input("complex_mae", current_complex_key, "complex.mae"),
        ],
        output_prefix=ori_prefix,
        urgent=urgent,
    )
    dag.append((ori_spec, (ext_id, ppm_id)))
    return f"{ori_prefix}/complex.mae", ori_id, f"{ppm_prefix}/ppm_membrane.txt"


def _append_heterogen_transfer_steps(
    dag: list[tuple[TaskSpec, tuple[str, ...]]],
    *,
    branch: PlannedBranch,
    b_prefix: str,
    current_complex_key: str,
    current_dep: str,
    organic_indices: Sequence[int],
    registry: EngineRegistry,
    urgent: bool,
) -> tuple[str, list[TaskInputArtifact]]:
    het_id = f"het_{branch.branch_frame_name}"
    het_prefix = f"{b_prefix}/04_het"
    het_spec = _make_task_spec(
        registry=registry,
        task_id=het_id,
        engine="prepwizard",
        config=PrepWizardTaskConfig(subcommand="extract_heterogens", out_dir="heterogens"),
        inputs=[
            _make_input("complex_mae", current_complex_key, "complex.mae"),
            _make_input("poses_spec_json", branch.poses_spec_key, "poses_spec.json"),
        ],
        output_prefix=het_prefix,
        urgent=urgent,
    )
    dag.append((het_spec, (current_dep,)))

    xfer_id = f"xfer_{branch.branch_frame_name}"
    xfer_prefix = f"{b_prefix}/05_transfer"
    xfer_inputs: list[TaskInputArtifact] = [
        _make_input("poses_spec_json", branch.poses_spec_key, "poses_spec.json")
    ]
    for idx in organic_indices:
        xfer_inputs.append(
            _make_input(
                f"raw_het_{idx}",
                f"{het_prefix}/heterogens/raw_het_{idx}.sdf",
                f"raw_het_{idx}.sdf",
            )
        )
    for st_idx, st_key in enumerate(branch.state_sdf_keys):
        xfer_inputs.append(
            _make_input(f"state_sdf_{st_idx:03d}", st_key, f"state_{st_idx:03d}.sdf")
        )
    xfer_spec = _make_task_spec(
        registry=registry,
        task_id=xfer_id,
        engine="transfer_heterogens",
        config=TransferHeterogensTaskConfig(out_dir="mapped"),
        inputs=xfer_inputs,
        output_prefix=xfer_prefix,
        urgent=urgent,
    )
    dag.append((xfer_spec, (het_id,)))
    mapped_inputs = [
        _make_input(
            f"mapped_het_{idx}",
            f"{xfer_prefix}/mapped/mapped_het_{idx}.sdf",
            f"mapped_het_{idx}.sdf",
        )
        for idx in organic_indices
    ]
    return xfer_id, mapped_inputs


def build_branch_dag_specs(
    branch: PlannedBranch,
    *,
    registry: EngineRegistry,
    prep_cfg: PrepConfig,
    target_ph: float,
    prime_job_type: Literal["REAL_MIN", "ENERGY", "MIN"],
    urgent: bool,
) -> list[tuple[TaskSpec, tuple[str, ...]]]:
    """Constructs the exact multi-step receptor preparation DAG for one branch."""
    b_prefix = f"prep/receptors/{branch.target_name}/{branch.branch_frame_name}"
    dag: list[tuple[TaskSpec, tuple[str, ...]]] = []

    ext_id = f"ext_{branch.branch_frame_name}"
    ext_prefix = f"{b_prefix}/01_extract"
    ext_spec = _make_task_spec(
        registry=registry,
        task_id=ext_id,
        engine="prepwizard",
        config=PrepWizardTaskConfig(
            subcommand="extract_complex",
            frame_index=1,
            out_complex_mae="complex.mae",
            out_pure_protein="pure_protein.pdb" if branch.membrane else "",
        ),
        inputs=[_make_input("input_structure", branch.raw_artifact_key, "raw_receptor.pdb")],
        output_prefix=ext_prefix,
        urgent=urgent,
    )
    dag.append((ext_spec, ()))
    current_complex_key = f"{ext_prefix}/complex.mae"
    current_dep = ext_id
    membrane_txt_key: str | None = None

    if branch.membrane:
        current_complex_key, current_dep, membrane_txt_key = _append_membrane_orient_steps(
            dag,
            branch=branch,
            b_prefix=b_prefix,
            ext_id=ext_id,
            ext_prefix=ext_prefix,
            current_complex_key=current_complex_key,
            registry=registry,
            urgent=urgent,
        )

    organic_indices = [idx for idx, pp in enumerate(branch.poses) if not pp.is_ion]
    mapped_inputs: list[TaskInputArtifact] = []
    if organic_indices:
        current_dep, mapped_inputs = _append_heterogen_transfer_steps(
            dag,
            branch=branch,
            b_prefix=b_prefix,
            current_complex_key=current_complex_key,
            current_dep=current_dep,
            organic_indices=organic_indices,
            registry=registry,
            urgent=urgent,
        )

    pw_id = f"pw_{branch.branch_frame_name}"
    pw_prefix = f"{b_prefix}/06_prepwizard"
    pw_spec = _make_task_spec(
        registry=registry,
        task_id=pw_id,
        engine="prepwizard",
        config=PrepWizardTaskConfig(
            subcommand="prepwizard",
            out_mae="prepared.mae",
            target_ph=target_ph,
            min_rmsd=prep_cfg.minimize_rmsd,
            cap_termini=prep_cfg.cap_termini,
        ),
        inputs=[
            _make_input("complex_mae", current_complex_key, "complex.mae"),
            _make_input("poses_spec_json", branch.poses_spec_key, "poses_spec.json"),
            *mapped_inputs,
        ],
        output_prefix=pw_prefix,
        urgent=urgent,
    )
    dag.append((pw_spec, (current_dep,)))
    final_complex_key = f"{pw_prefix}/prepared.mae"
    current_dep = pw_id

    if branch.membrane and membrane_txt_key is not None:
        mem_id = f"mem_{branch.branch_frame_name}"
        mem_prefix = f"{b_prefix}/07_membrane"
        mem_spec = _make_task_spec(
            registry=registry,
            task_id=mem_id,
            engine="prepwizard",
            config=PrepWizardTaskConfig(
                subcommand="apply_membrane", output="membrane_complex.mae"
            ),
            inputs=[
                _make_input("complex_mae", final_complex_key, "prepared.mae"),
                _make_input("membrane_info", membrane_txt_key, "ppm_membrane.txt"),
            ],
            output_prefix=mem_prefix,
            urgent=urgent,
        )
        dag.append((mem_spec, (pw_id,)))
        final_complex_key = f"{mem_prefix}/membrane_complex.mae"
        current_dep = mem_id

    spl_id = f"spl_{branch.branch_frame_name}"
    spl_prefix = f"{b_prefix}/08_split"
    spl_spec = _make_task_spec(
        registry=registry,
        task_id=spl_id,
        engine="prepwizard",
        config=PrepWizardTaskConfig(
            subcommand="split_prepared",
            out_receptor_mae="receptor.mae",
            out_receptor_pdb="receptor.pdb",
            out_holo_pv="holo_pv.maegz" if branch.has_ligand else "",
            out_manifest="extracted_poses.json",
            out_receipt="prep_poses_receipt.tsv",
        ),
        inputs=[
            _make_input("complex_mae", final_complex_key, "final_complex.mae"),
            _make_input("poses_spec_json", branch.poses_spec_key, "poses_spec.json"),
        ],
        output_prefix=spl_prefix,
        urgent=urgent,
    )
    dag.append((spl_spec, (current_dep,)))

    if branch.has_ligand:
        prm_id = f"prm_{branch.branch_frame_name}"
        prm_prefix = f"{b_prefix}/09_prime"
        prm_spec = _make_task_spec(
            registry=registry,
            task_id=prm_id,
            engine="prime_mmgbsa",
            config=PrimeMmgbsaTaskConfig(
                job_type=prime_job_type,
                job_id="prime",
                membrane=branch.membrane,
            ),
            inputs=[_make_input("holo_pv", f"{spl_prefix}/holo_pv.maegz", "holo_pv.maegz")],
            output_prefix=prm_prefix,
            urgent=urgent,
        )
        dag.append((prm_spec, (spl_id,)))

    return dag


def build_ligprep_batch_specs(
    *,
    substances: Sequence[Substance],
    store: ArtifactStore,
    registry: EngineRegistry,
    prep_cfg: PrepConfig,
    target_ph: float,
    urgent: bool,
) -> tuple[list[TaskSpec], list[ManifestLigPrepBatch]]:
    """Builds interleaved batch LigPrep `TaskSpec`s with exact `{"name", "inchikey"}` JSON contracts."""
    if not substances:
        return [], []
    ordered = list(substances)
    batch_size = prep_cfg.ligprep_batch_size
    if len(ordered) > 1:
        num_batches = max(1, (len(ordered) + batch_size - 1) // batch_size)
        ordered = [
            item
            for idx in range(num_batches)
            for item in ordered[idx::num_batches]
        ]

    specs: list[TaskSpec] = []
    manifest_batches: list[ManifestLigPrepBatch] = []
    for b_idx, start_i in enumerate(range(0, len(ordered), batch_size)):
        chunk = ordered[start_i : start_i + batch_size]
        spec_items: list[dict[str, str]] = []
        inputs: list[TaskInputArtifact] = []
        for item_idx, sub in enumerate(chunk):
            if not sub.artifact_key or not store.exists(sub.artifact_key):
                raise FileNotFoundError(
                    f"FATAL: Raw SDF artifact missing in store for substance '{sub.name}': {sub.artifact_key}"
                )
            spec_items.append({"name": sub.name, "inchikey": sub.inchikey})
            inputs.append(
                _make_input(
                    f"in_{item_idx:04d}",
                    sub.artifact_key,
                    f"in_{item_idx:04d}_{sub.inchikey[:14]}.sdf",
                )
            )

        spec_key = f"prep/ligprep/b{b_idx:04d}/ligprep_spec.json"
        spec_ref = store.put_bytes(
            spec_key,
            json.dumps(spec_items, indent=2).encode("utf-8"),
            overwrite=True,
        )
        inputs.insert(
            0,
            _make_input(
                "spec_json",
                spec_ref.key,
                "ligprep_spec.json",
                expected_sha256=spec_ref.sha256,
            ),
        )
        task_id = f"ligprep_b{b_idx:04d}"
        out_prefix = f"prep/ligprep/b{b_idx:04d}/out"
        task_spec = _make_task_spec(
            registry=registry,
            task_id=task_id,
            engine="ligprep",
            config=LigPrepTaskConfig(
                outdir=".",
                out_receipt="batch_prep_receipt.tsv",
                target_ph=target_ph,
                ph_tolerance=prep_cfg.ph_tolerance,
                ff_version=prep_cfg.ligprep_ff_version,
                max_states=prep_cfg.ligprep_max_states,
            ),
            inputs=inputs,
            output_prefix=out_prefix,
            urgent=urgent,
        )
        specs.append(task_spec)
        manifest_batches.append(
            ManifestLigPrepBatch(
                task_id=task_id,
                receipt_key=f"{out_prefix}/{task_id}_result.json",
                substance_names=tuple(s.name for s in chunk),
            )
        )
    return specs, manifest_batches


def _resolve_pose_choices(
    frame: ReceptorFrame,
    ordered_poses: Sequence[StructuralPose],
    states_by_sub_id: dict[int, list[EpikStateEntry]],
) -> list[list[EpikStateEntry]]:
    choices: list[list[EpikStateEntry]] = []
    for p_obj in ordered_poses:
        sub = p_obj.substance_state.substance
        if sub.substance_type == "ion":
            st = p_obj.substance_state
            choices.append(
                [
                    EpikStateEntry(
                        state_id=st.id,
                        state_hash=st.state_hash,
                        formal_charge=st.formal_charge,
                        sdf_artifact_key=st.sdf_artifact_key or p_obj.artifact_key,
                        state_penalty=0.0,
                        population_pct=100.0,
                        substance_name=sub.name,
                    )
                ]
            )
        else:
            if sub.id not in states_by_sub_id or not states_by_sub_id[sub.id]:
                raise RuntimeError(
                    f"FATAL: No Epik states available for bound substance '{sub.name}' on frame '{frame.name}'!"
                )
            choices.append(states_by_sub_id[sub.id])
    return choices


def _assert_unique_branch_names(
    session: Session,
    *,
    b_frame_name: str,
    b_sys_name: str,
    planned_frame_names: set[str],
    planned_sys_names: set[str],
) -> None:
    if (
        b_frame_name in planned_frame_names
        or session.scalar(select(ReceptorFrame).where(ReceptorFrame.name == b_frame_name))
        is not None
    ):
        raise ValueError(
            f"FATAL: Branched ReceptorFrame name collision: '{b_frame_name}' already exists!"
        )
    if (
        b_sys_name in planned_sys_names
        or session.scalar(select(MdSystem).where(MdSystem.name == b_sys_name)) is not None
    ):
        raise ValueError(
            f"FATAL: Branched MdSystem name collision: '{b_sys_name}' already exists!"
        )


def _build_one_planned_branch(
    session: Session,
    store: ArtifactStore,
    *,
    frame: ReceptorFrame,
    target_name: str,
    sys_obj: MdSystem | None,
    membrane: bool,
    membrane_ppm_type: str | None,
    membrane_topo: Literal["in", "out"] | None,
    membrane_chains: str | None,
    ordered_poses: Sequence[StructuralPose],
    combo: Sequence[EpikStateEntry],
    choices_per_pose: Sequence[Sequence[EpikStateEntry]],
    is_branched: bool,
    planned_frame_names: set[str],
    planned_sys_names: set[str],
    planned_pose_names: set[str],
) -> PlannedBranch:
    if is_branched:
        branched_items = [
            (p_obj.res_name, chosen, all_entries)
            for p_obj, chosen, all_entries in zip(
                ordered_poses, combo, choices_per_pose, strict=True
            )
            if len(all_entries) > 1
        ]
        b_tag = format_branch_tag(branched_items)
        b_frame_name = f"{frame.name}_{b_tag}"
        b_sys_name = f"{sys_obj.name}_{b_tag}" if sys_obj else f"{frame.name}_{b_tag}"
        _assert_unique_branch_names(
            session,
            b_frame_name=b_frame_name,
            b_sys_name=b_sys_name,
            planned_frame_names=planned_frame_names,
            planned_sys_names=planned_sys_names,
        )
    else:
        b_frame_name = frame.name
        b_sys_name = sys_obj.name if sys_obj else frame.name

    planned_frame_names.add(b_frame_name)
    planned_sys_names.add(b_sys_name)

    heterogens_json: list[dict[str, str | int | bool | None]] = []
    state_sdf_keys: list[str] = []
    planned_poses: list[PlannedPoseSpec] = []
    has_ligand = False

    for p_obj, chosen in zip(ordered_poses, combo, strict=True):
        sub = p_obj.substance_state.substance
        is_lig = p_obj.role == "ligand"
        is_ion = sub.substance_type == "ion"
        if is_lig:
            has_ligand = True

        if is_branched:
            b_pose_name = (
                f"{b_frame_name}_{p_obj.res_name}_{p_obj.chain_id}{p_obj.resnum}_{p_obj.origin}"
                if (p_obj.chain_id is not None and p_obj.resnum is not None)
                else f"{b_frame_name}_{p_obj.res_name}_{p_obj.origin}"
            )
            if (
                b_pose_name in planned_pose_names
                or session.scalar(
                    select(StructuralPose).where(StructuralPose.name == b_pose_name)
                )
                is not None
            ):
                raise ValueError(
                    f"FATAL: Branched StructuralPose name collision: '{b_pose_name}' already exists!"
                )
        else:
            b_pose_name = p_obj.name
        planned_pose_names.add(b_pose_name)

        st_sdf_idx: int | None = None
        if not is_ion:
            if not store.exists(chosen.sdf_artifact_key):
                raise FileNotFoundError(
                    f"FATAL: Canonical state SDF missing in store for '{sub.name}': {chosen.sdf_artifact_key}"
                )
            st_sdf_idx = len(state_sdf_keys)
            state_sdf_keys.append(chosen.sdf_artifact_key)

        heterogens_json.append(
            {
                "res_name": p_obj.res_name,
                "pose_name": b_pose_name,
                "inchikey": sub.inchikey,
                "chain_id": p_obj.chain_id,
                "resnum": p_obj.resnum,
                "is_ligand": is_lig,
                "is_ion": is_ion,
                "state_sdf_idx": st_sdf_idx,
            }
        )
        planned_poses.append(
            PlannedPoseSpec(
                pose_name=b_pose_name,
                res_name=p_obj.res_name,
                inchikey=sub.inchikey,
                substance_state_id=chosen.state_id,
                expected_state_hash=chosen.state_hash,
                chain_id=p_obj.chain_id,
                resnum=p_obj.resnum,
                is_ligand=is_lig,
                is_ion=is_ion,
                orig_pose_id=p_obj.id,
                orig_origin=p_obj.origin,
                epik_state_penalty=None if is_ion else chosen.state_penalty,
                epik_population_pct=None if is_ion else chosen.population_pct,
            )
        )

    b_prefix = f"prep/receptors/{target_name}/{b_frame_name}"
    poses_spec_ref = store.put_bytes(
        f"{b_prefix}/poses_spec.json",
        json.dumps(heterogens_json, indent=2).encode("utf-8"),
        overwrite=True,
    )
    return PlannedBranch(
        orig_frame_id=frame.id,
        orig_system_id=sys_obj.id if sys_obj else None,
        target_id=frame.target_id,
        target_name=target_name,
        branch_frame_name=b_frame_name,
        branch_system_name=b_sys_name,
        source_type=frame.source_type,
        parent_frame_id=frame.parent_frame_id,
        source_cluster_id=frame.source_cluster_id,
        membrane=membrane,
        membrane_ppm_type=membrane_ppm_type,
        membrane_topo=membrane_topo,
        membrane_chains=membrane_chains,
        raw_artifact_key=frame.artifact_key,
        is_branched=is_branched,
        has_ligand=has_ligand,
        poses=tuple(planned_poses),
        poses_spec_key=poses_spec_ref.key,
        state_sdf_keys=tuple(state_sdf_keys),
        split_receipt_key=f"{b_prefix}/08_split/spl_{b_frame_name}_result.json",
        prime_receipt_key=(
            f"{b_prefix}/09_prime/prm_{b_frame_name}_result.json" if has_ligand else None
        ),
    )


def _plan_receptor_branches(
    session: Session,
    store: ArtifactStore,
    *,
    project_dir: Path,
    raw_frames: Sequence[ReceptorFrame],
    project_cfg: ProjectConfig,
    states_by_sub_id: dict[int, list[EpikStateEntry]],
) -> list[PlannedBranch]:
    branches: list[PlannedBranch] = []
    planned_frame_names: set[str] = set()
    planned_sys_names: set[str] = set()
    planned_pose_names: set[str] = set()

    frame_ids = [f.id for f in raw_frames]
    target_ids = {f.target_id for f in raw_frames}
    target_names_by_id: dict[int, str] = (
        {
            int(tid): str(tname)
            for tid, tname in session.execute(
                select(Target.id, Target.name).where(Target.id.in_(target_ids))
            ).all()
        }
        if target_ids
        else {}
    )
    poses_by_frame: dict[int, list[StructuralPose]] = {}
    if frame_ids:
        all_poses = session.scalars(
            select(StructuralPose)
            .options(
                joinedload(StructuralPose.substance_state).joinedload(
                    SubstanceState.substance
                )
            )
            .where(StructuralPose.receptor_frame_id.in_(frame_ids))
        ).all()
        for pose in all_poses:
            poses_by_frame.setdefault(pose.receptor_frame_id, []).append(pose)

    for frame in raw_frames:
        resolved_cfg, _ = resolve_effective_config(
            project_cfg, session=session, frame_name=frame.name
        )
        t_prep = _require_prep_cfg(resolved_cfg.prep)
        mem_spec = resolve_frame_membrane(project_dir, frame, session=session)
        membrane = mem_spec.is_membrane
        sys_obj = _get_single_raw_system(session, frame)
        ordered_poses = sorted(
            poses_by_frame.get(frame.id, ()),
            key=lambda p: (0 if p.role == "ligand" else 1, p.name),
        )
        choices_per_pose = _resolve_pose_choices(frame, ordered_poses, states_by_sub_id)
        combos = list(itertools.product(*choices_per_pose)) if choices_per_pose else [()]
        if len(combos) > t_prep.max_state_combinations:
            raise ValueError(
                f"FATAL: Frame '{frame.name}' expands to {len(combos)} protonation state combinations, "
                f"exceeding prep.max_state_combinations={t_prep.max_state_combinations}!"
            )
        is_branched = len(combos) > 1
        for combo in combos:
            branches.append(
                _build_one_planned_branch(
                    session,
                    store,
                    frame=frame,
                    target_name=target_names_by_id.get(frame.target_id, "unknown"),
                    sys_obj=sys_obj,
                    membrane=membrane,
                    membrane_ppm_type=mem_spec.preset.ppm_type if mem_spec.preset is not None else None,
                    membrane_topo=mem_spec.topo,
                    membrane_chains=mem_spec.chains,
                    ordered_poses=ordered_poses,
                    combo=combo,
                    choices_per_pose=choices_per_pose,
                    is_branched=is_branched,
                    planned_frame_names=planned_frame_names,
                    planned_sys_names=planned_sys_names,
                    planned_pose_names=planned_pose_names,
                )
            )
    return branches


def _submit_slurm_dag(
    dag_items: Sequence[tuple[TaskSpec, tuple[str, ...]]],
    *,
    slurm_engine: SlurmEngine,
    store: ArtifactStore,
    project_id: str,
    log_dir: Path,
    pipeline_config_path: Path | None,
) -> list[SlurmJobSubmission]:
    job_id_by_task: dict[str, str] = {}
    submissions: list[SlurmJobSubmission] = []
    for spec, parent_ids in dag_items:
        spec_key = f"_runs/{project_id}/prep/{spec.task_id}_spec.json"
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
        dep_jobs = [job_id_by_task[pid] for pid in parent_ids]
        sub = slurm_engine.submit_task(
            spec,
            worker_argv=worker_argv,
            log_dir=log_dir,
            afterok_job_ids=dep_jobs,
        )
        job_id_by_task[spec.task_id] = sub.slurm_job_id
        submissions.append(sub)
    return submissions


def _load_task_result_if_ready(
    store: ArtifactStore, receipt_key: str
) -> TaskResult | None:
    if not store.exists(receipt_key):
        return None
    raw = store.read_bytes(receipt_key).decode("utf-8")
    return TaskResult.model_validate_json(raw)


def _reconcile_epik_manifest(
    session: Session,
    store: ArtifactStore,
    manifest: Phase1EpikManifest,
) -> PrepReconcileResult:
    pending: list[str] = []
    failed: list[str] = []
    reconciled_count = 0

    for entry in manifest.epik_tasks:
        res_obj = _load_task_result_if_ready(store, entry.receipt_key)
        if res_obj is None:
            pending.append(entry.task_id)
            continue
        if res_obj.status != "succeeded":
            failed.append(entry.task_id)
            continue

        out_by_name = {o.logical_name: o for o in res_obj.outputs}
        if "receipt" not in out_by_name:
            raise OrchestrationError(f"Epik task {entry.task_id!r} missing 'receipt' output.")
        tsv_text = store.read_bytes(out_by_name["receipt"].artifact_key).decode("utf-8")
        lines = [ln.strip() for ln in tsv_text.splitlines() if ln.strip()]
        if not lines:
            raise OrchestrationError(f"Epik task {entry.task_id!r} produced empty receipt TSV.")

        existing_runs = list(
            session.scalars(
                select(EpikRun).where(
                    EpikRun.substance_id == entry.substance_id,
                    EpikRun.max_states == manifest.max_states,
                )
            ).all()
        )
        for old_run in existing_runs:
            if (
                abs(old_run.target_ph - manifest.target_ph) <= _EPIK_PH_EPS
                and abs(old_run.ph_tolerance - manifest.ph_tolerance) <= _EPIK_PH_EPS
            ):
                session.delete(old_run)
        session.flush()

        new_run = EpikRun(
            substance_id=entry.substance_id,
            target_ph=manifest.target_ph,
            ph_tolerance=manifest.ph_tolerance,
            max_states=manifest.max_states,
        )
        session.add(new_run)
        session.flush()

        for row_idx, line in enumerate(lines):
            parts = line.split("\t")
            if len(parts) != _EPIK_RECEIPT_COLS:
                raise ValueError(
                    f"FATAL: Corrupted Epik receipt line (expected {_EPIK_RECEIPT_COLS} cols): {line!r}"
                )
            r_ikey, r_hash, r_charge_s, r_pen_s, r_pop_s, r_iso_smi, r_sdf = parts
            if r_ikey != entry.inchikey:
                raise KeyError(
                    f"FATAL: Epik receipt InChIKey mismatch: expected {entry.inchikey!r}, got {r_ikey!r}"
                )
            logical_k = f"state_{row_idx:04d}_{Path(r_sdf).stem}_{Path(r_sdf).suffix.lstrip('.').lower()}"
            if logical_k not in out_by_name:
                raise OrchestrationError(
                    f"Epik task {entry.task_id!r} missing published output {logical_k!r}"
                )
            ref = store.stat(out_by_name[logical_k].artifact_key)
            register_artifact(session, ref, kind="epik_state_sdf")
            st_row = upsert_substance_state(
                session,
                substance_id=entry.substance_id,
                state_hash=r_hash,
                isomeric_smiles=r_iso_smi,
                formal_charge=int(r_charge_s),
                state="ready",
                sdf_artifact_key=ref.key,
            )
            session.add(
                EpikRunState(
                    epik_run_id=new_run.id,
                    substance_state_id=st_row.id,
                    state_penalty=float(r_pen_s),
                    population_pct=float(r_pop_s),
                )
            )
        reconciled_count += 1

    return PrepReconcileResult(
        phase="phase1_epik",
        reconciled_epik_substances=reconciled_count,
        reconciled_branches=0,
        reconciled_ligprep_substances=0,
        pending_tasks=tuple(pending),
        failed_tasks=tuple(failed),
        summary_rows=(),
    )


def _verify_pose_protonation_no_drift(
    store: ArtifactStore,
    *,
    pose_name: str,
    sdf_key: str,
    expected_state_hash: str,
) -> None:
    with tempfile.TemporaryDirectory(prefix="sbdd_drift_chk_") as tmp_dir:
        tmp_sdf = Path(tmp_dir) / "pose.sdf"
        store.get_file(sdf_key, tmp_sdf)
        _, _, _, extracted_hash, _, _ = get_microstate_identity(tmp_sdf)
    if extracted_hash != expected_state_hash:
        raise ValueError(
            f"FATAL PROTONATION DRIFT: PrepWizard mutated microstate of pose '{pose_name}'! "
            f"Expected state_hash '{expected_state_hash}', got '{extracted_hash}'!"
        )


def _reconcile_branch_poses(
    session: Session,
    store: ArtifactStore,
    *,
    branch: ManifestBranch,
    frame_obj: ReceptorFrame,
    out_by_name: dict[str, TaskOutputArtifact],
) -> tuple[StructuralPose | None, list[StructuralPose], list[float], list[float], float | None]:
    lig_pose_obj: StructuralPose | None = None
    cof_pose_objs: list[StructuralPose] = []
    organic_penalties: list[float] = []
    cof_penalties: list[float] = []
    lig_pop_pct: float | None = None

    for pp in branch.poses:
        sdf_out_key = f"pose_{pp.pose_name}_sdf"
        mae_out_key = f"pose_{pp.pose_name}_mae"
        if sdf_out_key not in out_by_name or mae_out_key not in out_by_name:
            raise OrchestrationError(
                f"Branch '{branch.branch_frame_name}' missing pose deliverables for '{pp.pose_name}'!"
            )
        sdf_ref = store.stat(out_by_name[sdf_out_key].artifact_key)
        mae_ref = store.stat(out_by_name[mae_out_key].artifact_key)
        register_artifact(session, sdf_ref, kind="structural_pose_prepared_sdf")
        register_artifact(session, mae_ref, kind="structural_pose_prepared_mae")

        if not pp.is_ion:
            _verify_pose_protonation_no_drift(
                store,
                pose_name=pp.pose_name,
                sdf_key=sdf_ref.key,
                expected_state_hash=pp.expected_state_hash,
            )
            if pp.epik_state_penalty is not None:
                organic_penalties.append(pp.epik_state_penalty)
                if not pp.is_ligand:
                    cof_penalties.append(pp.epik_state_penalty)
            if pp.is_ligand and pp.epik_population_pct is not None:
                lig_pop_pct = pp.epik_population_pct

        if not branch.is_branched:
            pose_obj = session.scalar(
                select(StructuralPose).where(StructuralPose.id == pp.orig_pose_id)
            )
            if pose_obj is None:
                raise OrchestrationError(f"StructuralPose '{pp.pose_name}' missing in DB.")
            pose_obj.substance_state_id = pp.substance_state_id
            pose_obj.artifact_key = sdf_ref.key
            pose_obj.mae_artifact_key = mae_ref.key
            pose_obj.state = "ready"
        else:
            pose_obj = StructuralPose(
                substance_state_id=pp.substance_state_id,
                receptor_frame_id=frame_obj.id,
                name=pp.pose_name,
                role="ligand" if pp.is_ligand else ("ion" if pp.is_ion else "cofactor"),
                res_name=pp.res_name,
                chain_id=pp.chain_id,
                resnum=pp.resnum,
                origin=pp.orig_origin,
                state="ready",
                artifact_key=sdf_ref.key,
                mae_artifact_key=mae_ref.key,
            )
            session.add(pose_obj)
            session.flush()

        if pp.is_ligand:
            lig_pose_obj = pose_obj
        else:
            cof_pose_objs.append(pose_obj)

    return lig_pose_obj, cof_pose_objs, organic_penalties, cof_penalties, lig_pop_pct


def _format_branch_descriptions(
    session: Session,
    lig_pose_obj: StructuralPose | None,
    cof_pose_objs: Sequence[StructuralPose],
) -> tuple[str, str]:
    lig_desc = "(Apo)"
    if lig_pose_obj is not None:
        lig_st = session.scalar(
            select(SubstanceState).where(
                SubstanceState.id == lig_pose_obj.substance_state_id
            )
        )
        if lig_st is not None:
            q_lbl = f"q={lig_st.formal_charge:+d}" if lig_st.formal_charge != 0 else "q=0"
            lig_desc = f"{lig_pose_obj.res_name} ({lig_st.state_hash[:8]} / {q_lbl})"

    cof_tokens: list[str] = []
    for cp in cof_pose_objs:
        cp_st = session.scalar(
            select(SubstanceState).where(SubstanceState.id == cp.substance_state_id)
        )
        if cp_st is not None:
            cq_lbl = f"q={cp_st.formal_charge:+d}" if cp_st.formal_charge != 0 else "q=0"
            cof_tokens.append(f"{cp.res_name}({cq_lbl})")
    return lig_desc, (", ".join(cof_tokens) if cof_tokens else "-")


def _reconcile_one_branch(
    session: Session,
    store: ArtifactStore,
    branch: ManifestBranch,
    split_res: TaskResult,
    prime_res: TaskResult | None,
) -> tuple[PrepSummaryRow, int | None]:
    out_by_name = {o.logical_name: o for o in split_res.outputs}
    for req_k in ("receptor_mae", "receptor_pdb", "prep_poses_receipt"):
        if req_k not in out_by_name:
            raise OrchestrationError(
                f"Branch '{branch.branch_frame_name}' missing split output {req_k!r}"
            )

    rec_pdb_ref = store.stat(out_by_name["receptor_pdb"].artifact_key)
    rec_mae_ref = store.stat(out_by_name["receptor_mae"].artifact_key)
    register_artifact(session, rec_pdb_ref, kind="receptor_prepared_pdb")
    register_artifact(session, rec_mae_ref, kind="receptor_prepared_mae")

    if not branch.is_branched:
        frame_obj = session.scalar(
            select(ReceptorFrame).where(ReceptorFrame.id == branch.orig_frame_id)
        )
        if frame_obj is None:
            raise OrchestrationError(f"ReceptorFrame id={branch.orig_frame_id} missing in DB.")
        frame_obj.artifact_key = rec_pdb_ref.key
        frame_obj.mae_artifact_key = rec_mae_ref.key
        frame_obj.state = "ready"
        branched_orig_to_delete: int | None = None
    else:
        frame_obj = ReceptorFrame(
            target_id=branch.target_id,
            name=branch.branch_frame_name,
            source_type=branch.source_type,
            state="ready",
            parent_frame_id=branch.parent_frame_id,
            source_cluster_id=branch.source_cluster_id,
            artifact_key=rec_pdb_ref.key,
            mae_artifact_key=rec_mae_ref.key,
        )
        session.add(frame_obj)
        session.flush()
        branched_orig_to_delete = branch.orig_frame_id

    (
        lig_pose_obj,
        cof_pose_objs,
        organic_penalties,
        cof_penalties,
        lig_pop_pct,
    ) = _reconcile_branch_poses(
        session, store, branch=branch, frame_obj=frame_obj, out_by_name=out_by_name
    )

    sys_entity: MdSystem | None = None
    if not branch.is_branched and branch.orig_system_id is not None:
        sys_entity = session.scalar(
            select(MdSystem).where(MdSystem.id == branch.orig_system_id)
        )
        if sys_entity is not None:
            sys_entity.ligand_state_id = (
                lig_pose_obj.substance_state_id if lig_pose_obj else None
            )
            sys_entity.membrane = branch.membrane
            session.flush()
            replace_md_system_cofactors(
                session,
                md_system_id=sys_entity.id,
                cofactor_pose_ids=[c.id for c in cof_pose_objs],
            )
    elif branch.is_branched and branch.orig_system_id is not None:
        sys_entity = MdSystem(
            target_id=branch.target_id,
            receptor_frame_id=frame_obj.id,
            ligand_state_id=lig_pose_obj.substance_state_id if lig_pose_obj else None,
            name=branch.branch_system_name,
            state="raw",
            membrane=branch.membrane,
        )
        session.add(sys_entity)
        session.flush()
        replace_md_system_cofactors(
            session,
            md_system_id=sys_entity.id,
            cofactor_pose_ids=[c.id for c in cof_pose_objs],
        )

    epik_pen_val = round(sum(organic_penalties), 3) if organic_penalties else None
    has_nonzero_cof_pen = any(p > _EPIK_PH_EPS for p in cof_penalties)
    epik_pop_val = (
        lig_pop_pct if (lig_pose_obj is not None and not has_nonzero_cof_pen) else None
    )

    prime_dg: float | None = None
    prime_strain: float | None = None
    prime_tot: float | None = None
    if prime_res is not None:
        prm_outs = {o.logical_name: o for o in prime_res.outputs}
        if "mmgbsa_csv" not in prm_outs:
            raise OrchestrationError(
                f"Prime MM-GBSA task for '{branch.branch_frame_name}' missing 'mmgbsa_csv'."
            )
        with tempfile.TemporaryDirectory(prefix="sbdd_prime_csv_") as tmp_dir:
            csv_p = Path(tmp_dir) / "prime.csv"
            store.get_file(prm_outs["mmgbsa_csv"].artifact_key, csv_p)
            prime_dg, prime_strain = parse_prime_prep_csv(csv_p)
        pen_add = epik_pen_val if epik_pen_val is not None else 0.0
        prime_tot = round(prime_dg + pen_add, 3)

    if sys_entity is not None:
        sys_entity.epik_state_penalty = epik_pen_val
        sys_entity.prime_mmgbsa_dg = prime_dg
        sys_entity.prime_lig_strain = prime_strain
        sys_entity.prime_total_dg = prime_tot

    lig_desc, cof_desc = _format_branch_descriptions(session, lig_pose_obj, cof_pose_objs)
    return (
        PrepSummaryRow(
            target=branch.target_name,
            system=branch.branch_system_name,
            ligand_desc=lig_desc,
            cofactors_desc=cof_desc,
            epik_penalty=epik_pen_val,
            epik_pop_pct=epik_pop_val,
            prime_dg=prime_dg,
            prime_strain=prime_strain,
            prime_total_dg=prime_tot,
        ),
        branched_orig_to_delete,
    )


def _fetch_substance_ids_by_name(
    session: Session, names: Sequence[str]
) -> dict[str, int]:
    unique_names = sorted(set(names))
    result: dict[str, int] = {}
    for start in range(0, len(unique_names), SQLITE_IN_BATCH_SIZE):
        chunk = unique_names[start : start + SQLITE_IN_BATCH_SIZE]
        rows = session.execute(
            select(Substance.id, Substance.name).where(Substance.name.in_(chunk))
        ).all()
        for sub_id, sub_name in rows:
            result[str(sub_name)] = int(sub_id)
    return result


def _reconcile_ligprep_batch(
    session: Session,
    store: ArtifactStore,
    batch: ManifestLigPrepBatch,
    lp_res: TaskResult,
) -> int:
    out_by_name = {o.logical_name: o for o in lp_res.outputs}
    if "receipt" not in out_by_name:
        raise OrchestrationError(f"LigPrep batch {batch.task_id!r} missing 'receipt' output.")
    tsv_text = store.read_bytes(out_by_name["receipt"].artifact_key).decode("utf-8")
    lines = [ln.strip() for ln in tsv_text.splitlines() if ln.strip()]
    if not lines:
        raise OrchestrationError(f"LigPrep batch {batch.task_id!r} produced empty receipt.")

    parsed_rows: list[tuple[int, str, str, str]] = []
    for row_idx, line in enumerate(lines):
        parts = line.split("\t")
        if len(parts) < _LIGPREP_RECEIPT_COLS:
            raise ValueError(f"FATAL: Corrupted LigPrep receipt line: {line!r}")
        parsed_rows.append((row_idx, parts[0], parts[1], parts[2]))

    sub_ids_by_name = _fetch_substance_ids_by_name(
        session, [sub_name for _, sub_name, _, _ in parsed_rows]
    )
    mae_refs: list[ArtifactRef] = []
    sdf_refs: list[ArtifactRef] = []
    ready_rows: list[SubstanceStateReadyRow] = []

    with tempfile.TemporaryDirectory(prefix="sbdd_lp_rec_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for row_idx, sub_name, mae_str, sdf_str in parsed_rows:
            sub_id = sub_ids_by_name.get(sub_name)
            if sub_id is None:
                raise KeyError(f"FATAL: Prepared substance '{sub_name}' not found in 3NF DB!")
            mae_key_name = (
                f"state_{row_idx:04d}_{Path(mae_str).stem}_{Path(mae_str).suffix.lstrip('.').lower()}"
            )
            sdf_key_name = (
                f"state_{row_idx:04d}_{Path(sdf_str).stem}_{Path(sdf_str).suffix.lstrip('.').lower()}"
            )
            if mae_key_name not in out_by_name or sdf_key_name not in out_by_name:
                raise OrchestrationError(
                    f"LigPrep batch missing published artifacts for '{sub_name}'!"
                )
            mae_ref = store.stat(out_by_name[mae_key_name].artifact_key)
            sdf_ref = store.stat(out_by_name[sdf_key_name].artifact_key)
            mae_refs.append(mae_ref)
            sdf_refs.append(sdf_ref)

            local_sdf = tmp_root / f"lp_{row_idx}.sdf"
            store.get_file(sdf_ref.key, local_sdf)
            supplier = Chem.SDMolSupplier(str(local_sdf), removeHs=False, sanitize=True)
            state_count = 0
            for mol in supplier:
                if mol is None or mol.GetNumAtoms() == 0:
                    continue
                _, _, _, state_hash, iso_smi, formal_q = get_microstate_identity(mol)
                ready_rows.append(
                    SubstanceStateReadyRow(
                        substance_id=sub_id,
                        state_hash=state_hash,
                        isomeric_smiles=iso_smi,
                        formal_charge=formal_q,
                        sdf_artifact_key=sdf_ref.key,
                        mae_artifact_key=mae_ref.key,
                        sdf_sha256=sdf_ref.sha256,
                    )
                )
                state_count += 1
            if state_count == 0:
                raise ValueError(
                    f"FATAL: LigPrep SDF for '{sub_name}' yielded zero valid RDKit states!"
                )

    bulk_register_artifacts(session, mae_refs, kind="ligand_prepared_mae", overwrite=True)
    bulk_register_artifacts(session, sdf_refs, kind="ligand_prepared_sdf", overwrite=True)
    return bulk_mark_substances_ready(session, ready_rows)


def _cleanup_superseded_raw_entities(
    session: Session, branched_to_delete: set[int]
) -> None:
    for orig_fid in sorted(branched_to_delete):
        orig_f = session.scalar(select(ReceptorFrame).where(ReceptorFrame.id == orig_fid))
        if orig_f is not None:
            session.delete(orig_f)
    session.flush()

    orphan_raw_states = session.scalars(
        select(SubstanceState).where(
            SubstanceState.state == "raw",
            ~exists(
                select(StructuralPose.id).where(
                    StructuralPose.substance_state_id == SubstanceState.id
                )
            ),
            ~exists(
                select(DockingPose.id).where(
                    DockingPose.substance_state_id == SubstanceState.id
                )
            ),
        )
    ).all()
    for raw_st in orphan_raw_states:
        session.delete(raw_st)


def _reconcile_phase2_manifest(
    session: Session,
    store: ArtifactStore,
    manifest: Phase2PrepManifest,
) -> PrepReconcileResult:
    pending: list[str] = []
    failed: list[str] = []
    summaries: list[PrepSummaryRow] = []
    branched_to_delete: set[int] = set()
    reconciled_branches = 0
    reconciled_subs = 0

    for br in manifest.branches:
        split_res = _load_task_result_if_ready(store, br.split_receipt_key)
        if split_res is None:
            pending.append(f"spl_{br.branch_frame_name}")
            continue
        if split_res.status != "succeeded":
            failed.append(f"spl_{br.branch_frame_name}")
            continue

        prime_res: TaskResult | None = None
        if br.prime_receipt_key is not None:
            prime_res = _load_task_result_if_ready(store, br.prime_receipt_key)
            if prime_res is None:
                pending.append(f"prm_{br.branch_frame_name}")
                continue
            if prime_res.status != "succeeded":
                failed.append(f"prm_{br.branch_frame_name}")
                continue

        summary, orig_fid = _reconcile_one_branch(session, store, br, split_res, prime_res)
        summaries.append(summary)
        if orig_fid is not None:
            branched_to_delete.add(orig_fid)
        reconciled_branches += 1

    if not pending and not failed:
        _cleanup_superseded_raw_entities(session, branched_to_delete)

    for batch in manifest.ligprep_batches:
        lp_res = _load_task_result_if_ready(store, batch.receipt_key)
        if lp_res is None:
            pending.append(batch.task_id)
            continue
        if lp_res.status != "succeeded":
            failed.append(batch.task_id)
            continue
        reconciled_subs += _reconcile_ligprep_batch(session, store, batch, lp_res)

    return PrepReconcileResult(
        phase="phase2_prep",
        reconciled_epik_substances=0,
        reconciled_branches=reconciled_branches,
        reconciled_ligprep_substances=reconciled_subs,
        pending_tasks=tuple(pending),
        failed_tasks=tuple(failed),
        summary_rows=tuple(summaries),
    )


def reconcile_prep_manifest(
    project_dir: Path,
    store: ArtifactStore,
    *,
    manifest_path: Path | None = None,
) -> PrepReconcileResult:
    """Single-Writer ACID reconciliation of completed preparation receipts into 3NF SQLite."""
    resolved_dir = project_dir.expanduser().resolve()
    m_path = (
        manifest_path.expanduser().resolve()
        if manifest_path is not None
        else resolved_dir / PREP_MANIFEST_FILENAME
    )
    if not m_path.is_file():
        raise FileNotFoundError(f"Preparation manifest not found: {m_path}")

    raw_text = m_path.read_text(encoding="utf-8")
    header = json.loads(raw_text)
    if not isinstance(header, dict) or "phase" not in header:
        raise OrchestrationError(f"Invalid preparation manifest JSON at {m_path}")

    db_path = resolved_dir / PROJECT_DB_FILENAME
    _, factory = init_project_db(db_path, create_if_missing=False)
    with session_scope(factory) as session:
        if header["phase"] == "phase1_epik":
            return _reconcile_epik_manifest(
                session, store, Phase1EpikManifest.model_validate_json(raw_text)
            )
        if header["phase"] == "phase2_prep":
            return _reconcile_phase2_manifest(
                session, store, Phase2PrepManifest.model_validate_json(raw_text)
            )
    raise OrchestrationError(f"Unsupported manifest phase: {header['phase']!r}")


def _to_manifest_branch(b: PlannedBranch) -> ManifestBranch:
    return ManifestBranch(
        orig_frame_id=b.orig_frame_id,
        orig_system_id=b.orig_system_id,
        target_id=b.target_id,
        target_name=b.target_name,
        branch_frame_name=b.branch_frame_name,
        branch_system_name=b.branch_system_name,
        source_type=b.source_type,
        parent_frame_id=b.parent_frame_id,
        source_cluster_id=b.source_cluster_id,
        membrane=b.membrane,
        raw_artifact_key=b.raw_artifact_key,
        is_branched=b.is_branched,
        has_ligand=b.has_ligand,
        split_receipt_key=b.split_receipt_key,
        prime_receipt_key=b.prime_receipt_key,
        poses=tuple(
            ManifestPose(
                pose_name=pp.pose_name,
                res_name=pp.res_name,
                inchikey=pp.inchikey,
                substance_state_id=pp.substance_state_id,
                expected_state_hash=pp.expected_state_hash,
                chain_id=pp.chain_id,
                resnum=pp.resnum,
                is_ligand=pp.is_ligand,
                is_ion=pp.is_ion,
                orig_pose_id=pp.orig_pose_id,
                orig_origin=pp.orig_origin,
                epik_state_penalty=pp.epik_state_penalty,
                epik_population_pct=pp.epik_population_pct,
            )
            for pp in b.poses
        ),
    )


def _select_raw_frames(
    session: Session,
    *,
    target: str | None,
    frames: Sequence[str] | None,
) -> list[ReceptorFrame]:
    stmt = select(ReceptorFrame).where(
        ReceptorFrame.state == "raw",
        ReceptorFrame.source_type != "md_centroid",
    )
    if target is not None:
        t_obj = session.scalar(select(Target).where(Target.name == target))
        if t_obj is None:
            raise ValueError(f"FATAL: Target '{target}' not found in database.")
        stmt = stmt.where(ReceptorFrame.target_id == t_obj.id)
    elif frames:
        stmt = stmt.where(ReceptorFrame.name.in_(list(frames)))
    return list(session.scalars(stmt.order_by(ReceptorFrame.name)).all())


def run_prep(
    project_dir: Path,
    pipeline_cfg: PipelineConfig,
    store: ArtifactStore,
    *,
    target: str | None = None,
    frames: Sequence[str] | None = None,
    local: bool = False,
    urgent: bool = False,
    pipeline_config_path: Path | None = None,
    registry: EngineRegistry | None = None,
    slurm_engine: SlurmEngine | None = None,
    scratch_root: Path | None = None,
) -> PrepRunResult:
    """Executes or submits the full two-phase preparation workflow."""
    resolved_dir = project_dir.expanduser().resolve()
    project_cfg = ConfigRepository.load_project_config(resolved_dir / PROJECT_CONFIG_FILENAME)
    prep_cfg = _require_prep_cfg(project_cfg.prep)
    _, factory = init_project_db(resolved_dir / PROJECT_DB_FILENAME, create_if_missing=False)

    active_registry = registry if registry is not None else EngineRegistry()
    if registry is None:
        register_prep_adapters(
            active_registry,
            schrodinger_bin=pipeline_cfg.tools.schrodinger_bin,
            immers_bin=pipeline_cfg.tools.immers_bin,
        )
    active_slurm = (
        slurm_engine
        if slurm_engine is not None
        else SlurmEngine(cluster_config=pipeline_cfg.slurm)
    )
    manifest_path = resolved_dir / PREP_MANIFEST_FILENAME
    if pipeline_cfg.storage.nfs_root is None:
        raise OrchestrationError(
            "Slurm log directory requires pipeline_cfg.storage.nfs_root to be configured."
        )
    log_dir = pipeline_cfg.storage.nfs_root / "_runs" / project_cfg.project_id / "prep" / "logs"

    with session_scope(factory) as session:
        raw_frames = _select_raw_frames(session, target=target, frames=frames)
        raw_ligands = list(
            session.scalars(
                select(Substance)
                .where(Substance.state == "raw", Substance.substance_type == "ligand")
                .order_by(Substance.name)
            ).all()
        )
        if not raw_frames and not raw_ligands:
            return PrepRunResult(
                phase="up_to_date",
                mode="local" if local else "slurm",
                submitted_jobs=(),
                manifest_path=None,
                reconciled_branches=0,
                reconciled_substances=0,
                summary_rows=(),
            )

        bound_subs = _collect_bound_organic_substances(session, raw_frames)
        to_enumerate = [
            sub_obj
            for _, sub_obj in sorted(bound_subs.items())
            if not _cached_epik_states_for_substance(
                session,
                store,
                sub_obj,
                target_ph=project_cfg.conditions.ph,
                ph_tol=prep_cfg.ph_tolerance,
                max_states=prep_cfg.epik_max_states,
            )
        ]
        epik_specs, epik_manifest_entries = build_epik_task_specs(
            substances=to_enumerate,
            store=store,
            registry=active_registry,
            prep_cfg=prep_cfg,
            target_ph=project_cfg.conditions.ph,
            urgent=urgent,
        )

    if epik_specs:
        phase1_manifest = Phase1EpikManifest(
            target_ph=project_cfg.conditions.ph,
            ph_tolerance=prep_cfg.ph_tolerance,
            max_states=prep_cfg.epik_max_states,
            epik_tasks=tuple(epik_manifest_entries),
        )
        manifest_path.write_text(phase1_manifest.model_dump_json(indent=2), encoding="utf-8")
        if not local:
            subs = _submit_slurm_dag(
                [(spec, ()) for spec in epik_specs],
                slurm_engine=active_slurm,
                store=store,
                project_id=project_cfg.project_id,
                log_dir=log_dir,
                pipeline_config_path=pipeline_config_path,
            )
            return PrepRunResult(
                phase="phase1_epik",
                mode="slurm",
                submitted_jobs=tuple(subs),
                manifest_path=manifest_path,
                reconciled_branches=0,
                reconciled_substances=0,
                summary_rows=(),
                slurm_log_dir=log_dir,
            )
        for spec in epik_specs:
            execute_registered_task(
                spec,
                registry=active_registry,
                store=store,
                scratch_root=scratch_root,
            )
        reconcile_prep_manifest(resolved_dir, store, manifest_path=manifest_path)

    with session_scope(factory) as session:
        raw_frames = _select_raw_frames(session, target=target, frames=frames)
        raw_ligands = list(
            session.scalars(
                select(Substance)
                .where(Substance.state == "raw", Substance.substance_type == "ligand")
                .order_by(Substance.name)
            ).all()
        )
        bound_subs = _collect_bound_organic_substances(session, raw_frames)
        raw_states = {
            sub_id: _cached_epik_states_for_substance(
                session,
                store,
                sub_obj,
                target_ph=project_cfg.conditions.ph,
                ph_tol=prep_cfg.ph_tolerance,
                max_states=prep_cfg.epik_max_states,
            )
            for sub_id, sub_obj in sorted(bound_subs.items())
        }
        filtered_states = filter_states_by_population(
            raw_states, prep_cfg.min_state_population_pct
        )
        branches = _plan_receptor_branches(
            session,
            store,
            project_dir=resolved_dir,
            raw_frames=raw_frames,
            project_cfg=project_cfg,
            states_by_sub_id=filtered_states,
        )
        all_dag_items: list[tuple[TaskSpec, tuple[str, ...]]] = []
        for br in branches:
            br_cfg, _ = resolve_effective_config(
                project_cfg, session=session, target_name=br.target_name
            )
            t_prep = _require_prep_cfg(br_cfg.prep)
            all_dag_items.extend(
                build_branch_dag_specs(
                    br,
                    registry=active_registry,
                    prep_cfg=t_prep,
                    target_ph=br_cfg.conditions.ph,
                    prime_job_type=br_cfg.prime_mmgbsa.job_type,
                    urgent=urgent,
                )
            )
        lp_specs, lp_manifest_entries = build_ligprep_batch_specs(
            substances=raw_ligands,
            store=store,
            registry=active_registry,
            prep_cfg=prep_cfg,
            target_ph=project_cfg.conditions.ph,
            urgent=urgent,
        )
        all_dag_items.extend((lp_spec, ()) for lp_spec in lp_specs)

    phase2_manifest = Phase2PrepManifest(
        branches=tuple(_to_manifest_branch(b) for b in branches),
        ligprep_batches=tuple(lp_manifest_entries),
    )
    manifest_path.write_text(phase2_manifest.model_dump_json(indent=2), encoding="utf-8")

    if not local:
        subs = _submit_slurm_dag(
            all_dag_items,
            slurm_engine=active_slurm,
            store=store,
            project_id=project_cfg.project_id,
            log_dir=log_dir,
            pipeline_config_path=pipeline_config_path,
        )
        return PrepRunResult(
            phase="phase2_prep",
            mode="slurm",
            submitted_jobs=tuple(subs),
            manifest_path=manifest_path,
            reconciled_branches=0,
            reconciled_substances=0,
            summary_rows=(),
            slurm_log_dir=log_dir,
        )

    for spec, _deps in all_dag_items:
        execute_registered_task(
            spec,
            registry=active_registry,
            store=store,
            scratch_root=scratch_root,
        )
    rec_res = reconcile_prep_manifest(resolved_dir, store, manifest_path=manifest_path)
    return PrepRunResult(
        phase="phase2_prep",
        mode="local",
        submitted_jobs=(),
        manifest_path=manifest_path,
        reconciled_branches=rec_res.reconciled_branches,
        reconciled_substances=rec_res.reconciled_ligprep_substances,
        summary_rows=rec_res.summary_rows,
    )
