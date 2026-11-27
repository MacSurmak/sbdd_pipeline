"""
File: cli/commands/prep.py
Description: CLI handler for 'sbdd prep' using clean 3NF database lineage.
Phase 1 enumerates aqueous Epik microstates strictly once per organic Substance from 2D SMILES.
Phase 2 prepares all physiological state branches via PrepWizard (-noepik) + Prime MM-GBSA and
runs LigPrep in parallel for screening/redocking libraries.
"""

import csv
from dataclasses import dataclass
import itertools
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final
from rich.console import Console
from sqlalchemy.orm import Session
from cli.views.tables import render_prep_summary_table
from core.chem.identity import get_microstate_identity
from core.config import ConfigDict, build_nextflow_args, load_project_configs
from core.config.schemas.prep import build_prep_config_dict
from core.db import (
    EpikRun,
    EpikRunState,
    Pose,
    ReceptorFrame,
    Substance,
    SubstanceState,
    System,
    SubstanceReadyUpdate,
    Target,
    bulk_mark_substances_ready,
    get_session,
    load_existing_substance_lookups,
)
from core.runtime.cache import compute_file_sha256
from core.runtime.executor import assert_permanent_path
from core.runtime.orchestrator import execute_nextflow

console: Final[Console] = Console()


@dataclass(frozen=True)
class EpikStateEntry:
    """Run-scoped Epik microstate result pairing a 3NF SubstanceState with its pH penalty."""

    state: SubstanceState
    state_penalty: float
    population_pct: float


@dataclass(frozen=True)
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
    orig_parent_pose_id: int | None
    epik_state_penalty: float | None
    epik_population_pct: float | None


@dataclass(frozen=True)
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
    source_trajectory_id: int | None
    feature_group: str | None
    align_group: str | None
    dim_reduction_method: str | None
    cluster_rank: int | None
    population: float | None
    compactness_spread: float | None
    orig_sys_origin: str
    orig_sys_environment: str
    raw_path: str
    is_branched: bool
    has_ligand: bool
    poses: tuple[PlannedPoseSpec, ...]


def _get_single_raw_system(session: Session, frame: ReceptorFrame) -> System | None:
    """Fail-Fast lookup ensuring a raw ReceptorFrame owns at most one System record."""
    sys_list = session.query(System).filter_by(receptor_frame_id=frame.id).all()
    if len(sys_list) > 1:
        names = [s.name for s in sys_list]
        raise ValueError(
            f"FATAL: Raw ReceptorFrame '{frame.name}' is linked to {len(sys_list)} System records ({names}); "
            "expected at most 1 System per raw ReceptorFrame before preparation!"
        )
    return sys_list[0] if sys_list else None


def _cached_epik_states_for_substance(
    session: Session,
    sub_obj: Substance,
    target_ph: float,
    ph_tol: float,
    max_states: int,
) -> list[EpikStateEntry]:
    """
    Returns cached aqueous Epik states matching exact `(target_ph, ph_tol, max_states)`
    from the 3NF `epik_runs` / `epik_run_states` cache if all SDFs exist on disk.
    """
    candidate_runs = (
        session.query(EpikRun)
        .filter_by(substance_id=sub_obj.id, max_states=max_states)
        .all()
    )
    matched_run: EpikRun | None = None
    for run in candidate_runs:
        if (
            abs(run.target_ph - target_ph) <= 1e-4
            and abs(run.ph_tolerance - ph_tol) <= 1e-4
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
            or st.path_sdf is None
            or not Path(st.path_sdf).exists()
            or Path(st.path_sdf).stat().st_size == 0
        ):
            return []
        entries.append(
            EpikStateEntry(
                state=st,
                state_penalty=float(ers.state_penalty),
                population_pct=float(ers.population_pct),
            )
        )

    return sorted(entries, key=lambda e: (e.state_penalty, e.state.state_hash))


def _enumerate_bound_substances(
    session: Session,
    cwd: Path,
    raw_frames: list[ReceptorFrame],
    configs: ConfigDict,
    prep_cfg: ConfigDict,
    urgent: bool,
    local: bool,
    resume: bool,
) -> dict[int, list[EpikStateEntry]]:
    """
    Phase 1: Runs aqueous Epik strictly once per unique bound organic Substance
    (`ligand` and `cofactor` treated identically) from 2D `Substance.smiles`.
    """
    target_ph = float(str(prep_cfg["target_ph"]))
    ph_tol = float(str(prep_cfg["ph_tolerance"]))
    max_states = int(str(prep_cfg["epik_max_states"]))

    bound_subs: dict[int, Substance] = {}
    for frame in raw_frames:
        sys_obj = _get_single_raw_system(session, frame)
        if not sys_obj:
            continue
        if sys_obj.pose and sys_obj.pose.substance:
            if sys_obj.pose.substance.substance_type != "ion":
                bound_subs[sys_obj.pose.substance.id] = sys_obj.pose.substance
        for cof in sys_obj.cofactors:
            if cof.substance and cof.substance.substance_type != "ion":
                bound_subs[cof.substance.id] = cof.substance

    states_by_sub_id: dict[int, list[EpikStateEntry]] = {}
    to_enumerate: list[Substance] = []
    for sub_id, sub_obj in sorted(bound_subs.items()):
        cached = _cached_epik_states_for_substance(
            session, sub_obj, target_ph, ph_tol, max_states
        )
        if cached:
            states_by_sub_id[sub_id] = cached
        else:
            to_enumerate.append(sub_obj)

    if not to_enumerate:
        return states_by_sub_id

    specs_dir = cwd / "substances" / ".epik_specs"
    specs_dir.mkdir(parents=True, exist_ok=True)

    sub_items: list[dict[str, str]] = []
    sub_by_inchikey: dict[str, Substance] = {}
    for sub_obj in to_enumerate:
        spec_payload = {
            "inchikey": sub_obj.inchikey,
            "name": sub_obj.name,
            "res_name": sub_obj.res_name,
            "smiles": sub_obj.smiles,
        }
        spec_file = specs_dir / f"{sub_obj.inchikey}_epik_spec.json"
        spec_file.write_text(json.dumps(spec_payload, indent=2), encoding="utf-8")
        sub_items.append(
            {
                "inchikey": sub_obj.inchikey,
                "name": sub_obj.name,
                "res_name": sub_obj.res_name,
                "spec_json": str(spec_file.resolve()),
            }
        )
        sub_by_inchikey[sub_obj.inchikey] = sub_obj

    states_plan_file = cwd / "prep_states_plan.json"
    states_plan_file.write_text(
        json.dumps({"config": prep_cfg, "substances": sub_items}, indent=2),
        encoding="utf-8",
    )
    receipt_file = cwd / "prep_states_receipt.tsv"
    receipt_file.unlink(missing_ok=True)

    console.print(
        f"[bold cyan]Phase 1: Enumerating aqueous Epik microstates for {len(to_enumerate)} "
        f"bound organic substance(s) (pH {target_ph:.1f} +- {ph_tol:.1f}, max_states={max_states})...[/bold cyan]"
    )

    nf_args = build_nextflow_args(configs, cwd, entrypoint="prepare")
    nf_args.extend(["--states_plan", str(states_plan_file.resolve())])
    if urgent:
        nf_args.extend(["--queue", "urgent"])

    ret_code = execute_nextflow(
        "prepare",
        nf_args,
        cwd,
        profile="local" if local else "slurm",
        resume=resume,
        auto_clean=False,
        configs=configs,
    )
    if ret_code != 0:
        session.close()
        raise RuntimeError(
            f"FATAL: Nextflow aqueous Epik state enumeration failed with exit code {ret_code}."
        )

    if not receipt_file.exists() or receipt_file.stat().st_size == 0:
        session.close()
        raise FileNotFoundError(
            f"FATAL: Execution receipt {receipt_file} was not emitted by Nextflow!"
        )

    received_by_inchikey: dict[str, list[EpikStateEntry]] = {}
    for raw_line in receipt_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) != 7:
            session.close()
            raise ValueError(
                f"FATAL: Corrupted line in {receipt_file} (expected 7 columns): '{line}'"
            )
        r_ikey, r_hash, r_charge_s, r_pen_s, r_pop_s, r_iso_smi, r_sdf = parts
        if r_ikey not in sub_by_inchikey:
            session.close()
            raise KeyError(
                f"FATAL: Unexpected substance InChIKey '{r_ikey}' in {receipt_file}!"
            )
        sdf_p = assert_permanent_path(r_sdf, f"Epik State SDF {r_ikey}/{r_hash}")
        if not sdf_p.exists() or sdf_p.stat().st_size == 0:
            session.close()
            raise FileNotFoundError(
                f"FATAL: Published Epik state SDF missing or empty: {sdf_p}"
            )

        sub_obj = sub_by_inchikey[r_ikey]
        formal_q = int(r_charge_s)
        pen_val = float(r_pen_s)
        pop_val = float(r_pop_s)

        st_entity = (
            session.query(SubstanceState)
            .filter_by(substance_id=sub_obj.id, state_hash=r_hash)
            .first()
        )
        if not st_entity:
            st_entity = SubstanceState(
                substance_id=sub_obj.id,
                state_hash=r_hash,
                isomeric_smiles=r_iso_smi,
                formal_charge=formal_q,
                state="ready",
                path_sdf=str(sdf_p),
            )
            session.add(st_entity)
            session.flush()
        else:
            st_entity.isomeric_smiles = r_iso_smi
            st_entity.formal_charge = formal_q
            st_entity.state = "ready"
            st_entity.path_sdf = str(sdf_p)
            session.flush()

        if r_ikey not in received_by_inchikey:
            received_by_inchikey[r_ikey] = []
        received_by_inchikey[r_ikey].append(
            EpikStateEntry(
                state=st_entity,
                state_penalty=pen_val,
                population_pct=pop_val,
            )
        )

    missing_ikeys = sorted(set(sub_by_inchikey.keys()) - set(received_by_inchikey.keys()))
    if missing_ikeys:
        session.close()
        raise RuntimeError(
            f"FATAL: Incomplete Epik receipt {receipt_file}: missing substances {missing_ikeys}!"
        )

    for ikey, entry_list in received_by_inchikey.items():
        sub_obj = sub_by_inchikey[ikey]
        existing_runs = (
            session.query(EpikRun)
            .filter_by(substance_id=sub_obj.id, max_states=max_states)
            .all()
        )
        for old_run in existing_runs:
            if (
                abs(old_run.target_ph - target_ph) <= 1e-4
                and abs(old_run.ph_tolerance - ph_tol) <= 1e-4
            ):
                session.delete(old_run)
        session.flush()

        new_run = EpikRun(
            substance_id=sub_obj.id,
            target_ph=target_ph,
            ph_tolerance=ph_tol,
            max_states=max_states,
        )
        session.add(new_run)
        session.flush()

        entry_list_sorted = sorted(
            entry_list,
            key=lambda e: (e.state_penalty, e.state.state_hash),
        )
        for entry in entry_list_sorted:
            session.add(
                EpikRunState(
                    epik_run_id=new_run.id,
                    substance_state_id=entry.state.id,
                    state_penalty=entry.state_penalty,
                    population_pct=entry.population_pct,
                )
            )
        states_by_sub_id[sub_obj.id] = entry_list_sorted

    session.commit()
    for ikey in sorted(received_by_inchikey.keys()):
        sub_obj = sub_by_inchikey[ikey]
        entry_list_sorted = states_by_sub_id[sub_obj.id]
        states_desc = ", ".join(
            f"q={e.state.formal_charge:+d} (+{e.state_penalty:.2f} kcal/mol, {e.population_pct:.1f}%)"
            if e.state.formal_charge != 0
            else f"q=0 (+{e.state_penalty:.2f} kcal/mol, {e.population_pct:.1f}%)"
            for e in entry_list_sorted
        )
        console.print(
            f"  [green]✓[/green] {sub_obj.substance_type.upper()} [bold]{sub_obj.name}[/bold]: "
            f"{len(entry_list_sorted)} state(s) -> {states_desc}"
        )

    return states_by_sub_id


def _filter_states_by_population(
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
            key=lambda e: (-e.population_pct, e.state_penalty, e.state.state_hash),
        )
        kept = [e for e in ranked if e.population_pct >= min_population_pct]
        if not kept:
            kept = [ranked[0]]
        kept_ids = {e.state.id for e in kept}
        dropped = [e for e in ranked if e.state.id not in kept_ids]
        if dropped:
            sub_name = str(ranked[0].state.substance.name)
            dropped_desc = ", ".join(
                f"q={e.state.formal_charge:+d} ({e.population_pct:.1f}%)"
                if e.state.formal_charge != 0
                else f"q=0 ({e.population_pct:.1f}%)"
                for e in dropped
            )
            console.print(
                f"  [dim]Skipping {len(dropped)} minor state(s) for {sub_name} "
                f"(< {min_population_pct:.1f}%): {dropped_desc}[/dim]"
            )
        filtered[sub_id] = kept
    return filtered


def _format_branch_tag(
    branched_items: list[tuple[str, SubstanceState, list[SubstanceState]]],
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


def _parse_prime_prep_csv(csv_path: Path) -> tuple[float, float | None]:
    """Parses `(r_psp_MMGBSA_dG_Bind, r_psp_Lig_Strain_Energy)` from a single-pose Prime CSV."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Prime MM-GBSA CSV missing or empty: {csv_path}"
        )
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        raise ValueError(
            f"FATAL: Expected exactly 1 ligand row in {csv_path}, found {len(rows)}!"
        )
    row = rows[0]

    dg_val: float | None = None
    for k in ("r_psp_MMGBSA_dG_Bind", "MMGBSA dG Bind"):
        if k in row and row[k] is not None and str(row[k]).strip():
            raw_v = str(row[k]).strip()
            if raw_v.lower() != "nan":
                dg_val = float(raw_v)
                break
    if dg_val is None or not math.isfinite(dg_val):
        raise RuntimeError(
            f"FATAL: Prime MM-GBSA failed to produce a finite dG_Bind in {csv_path}!"
        )

    strain_val: float | None = None
    for k in ("r_psp_Lig_Strain_Energy", "Lig Strain Energy"):
        if k in row and row[k] is not None and str(row[k]).strip():
            raw_s = str(row[k]).strip()
            if raw_s.lower() != "nan":
                cand_s = float(raw_s)
                if math.isfinite(cand_s):
                    strain_val = round(cand_s, 3)
                break

    return round(dg_val, 3), strain_val


def run_prep(
    target: str | None,
    frames: list[str] | None,
    urgent: bool,
    local: bool,
    resume: bool,
) -> None:
    """
    Orchestrates two-phase preparation:
      Phase 1: Aqueous Epik microstate enumeration strictly once per bound organic Substance.
      Phase 2: Branched PrepWizard (-noepik) + Prime MM-GBSA on Holo complexes + LigPrep.
    """
    cwd = Path.cwd()
    session = get_session()

    query = session.query(ReceptorFrame).filter(
        ReceptorFrame.state == "raw",
        ReceptorFrame.source_type != "md_centroid",
    )
    if target:
        target_obj = session.query(Target).filter_by(name=target).first()
        if not target_obj:
            session.close()
            raise ValueError(
                f"FATAL: Target '{target}' not found in database."
            )
        query = query.filter(ReceptorFrame.target_id == target_obj.id)
    elif frames:
        query = query.filter(ReceptorFrame.name.in_(frames))

    raw_frames = query.order_by(ReceptorFrame.name).all()
    query_substances = (
        session.query(Substance).filter_by(state="raw", substance_type="ligand").all()
    )

    if not raw_frames and not query_substances:
        console.print(
            "[green]No raw frames or substances found to prepare. Everything is up to date![/green]"
        )
        session.close()
        return

    configs = load_project_configs(cwd)
    prep_cfg = build_prep_config_dict(configs)
    max_combos = int(str(prep_cfg["max_state_combinations"]))
    min_state_pop_pct = float(str(prep_cfg["min_state_population_pct"]))

    states_by_sub_id: dict[int, list[EpikStateEntry]] = {}
    if raw_frames:
        raw_states_by_sub_id = _enumerate_bound_substances(
            session=session,
            cwd=cwd,
            raw_frames=raw_frames,
            configs=configs,
            prep_cfg=prep_cfg,
            urgent=urgent,
            local=local,
            resume=resume,
        )
        states_by_sub_id = _filter_states_by_population(
            raw_states_by_sub_id,
            min_state_pop_pct,
        )

    rec_plan: list[dict[str, str | list[str] | list[dict[str, str | int | bool | None]]]] = []
    branch_map: dict[str, PlannedBranch] = {}
    planned_pose_map: dict[str, PlannedPoseSpec] = {}
    holo_branch_names: set[str] = set()
    planned_sys_names: set[str] = set()

    for frame in raw_frames:
        sys_obj = _get_single_raw_system(session, frame)
        ordered_poses: list[tuple[Pose, bool]] = []
        if sys_obj and sys_obj.pose:
            ordered_poses.append((sys_obj.pose, True))
        if sys_obj:
            for cof in sys_obj.cofactors:
                ordered_poses.append((cof, False))

        state_choices_per_pose: list[list[EpikStateEntry]] = []
        for p_obj, _is_lig in ordered_poses:
            sub = p_obj.substance
            if sub is None:
                session.close()
                raise ValueError(
                    f"FATAL: Pose '{p_obj.name}' has no parent Substance in 3NF DB!"
                )
            if sub.substance_type == "ion":
                state_choices_per_pose.append(
                    [
                        EpikStateEntry(
                            state=p_obj.substance_state,
                            state_penalty=0.0,
                            population_pct=100.0,
                        )
                    ]
                )
            else:
                if sub.id not in states_by_sub_id or not states_by_sub_id[sub.id]:
                    session.close()
                    raise RuntimeError(
                        f"FATAL: No Epik states available for bound substance '{sub.name}' on frame '{frame.name}'!"
                    )
                state_choices_per_pose.append(states_by_sub_id[sub.id])

        combos = (
            list(itertools.product(*state_choices_per_pose))
            if state_choices_per_pose
            else [()]
        )
        if len(combos) > max_combos:
            session.close()
            raise ValueError(
                f"FATAL: Frame '{frame.name}' expands to {len(combos)} protonation state combinations, "
                f"exceeding preparation.max_state_combinations={max_combos} in configs/project.yaml! "
                "Tighten preparation.ph_tolerance or raise max_state_combinations explicitly."
            )

        is_branched = len(combos) > 1
        for combo in combos:
            if is_branched:
                branched_items: list[tuple[str, SubstanceState, list[SubstanceState]]] = []
                for (p_obj, _is_lig), chosen_entry, all_entries in zip(
                    ordered_poses, combo, state_choices_per_pose
                ):
                    if len(all_entries) > 1:
                        branched_items.append(
                            (
                                p_obj.res_name,
                                chosen_entry.state,
                                [e.state for e in all_entries],
                            )
                        )
                b_tag = _format_branch_tag(branched_items)
                b_frame_name = f"{frame.name}_{b_tag}"
                b_sys_name = (
                    f"{sys_obj.name}_{b_tag}" if sys_obj else f"{frame.name}_{b_tag}"
                )
                if (
                    b_frame_name in branch_map
                    or session.query(ReceptorFrame).filter_by(name=b_frame_name).first()
                    is not None
                ):
                    session.close()
                    raise ValueError(
                        f"FATAL: Branched ReceptorFrame name collision detected before execution: '{b_frame_name}' already exists!"
                    )
                if (
                    b_sys_name in planned_sys_names
                    or session.query(System).filter_by(name=b_sys_name).first()
                    is not None
                ):
                    session.close()
                    raise ValueError(
                        f"FATAL: Branched System name collision detected before execution: '{b_sys_name}' already exists!"
                    )
            else:
                b_frame_name = frame.name
                b_sys_name = sys_obj.name if sys_obj else frame.name

            planned_sys_names.add(b_sys_name)
            heterogens_json: list[dict[str, str | int | bool | None]] = []
            state_sdfs_list: list[str] = []
            planned_poses: list[PlannedPoseSpec] = []
            has_ligand = False

            for (p_obj, is_lig), chosen_entry in zip(ordered_poses, combo):
                chosen_st = chosen_entry.state
                sub = p_obj.substance
                if sub is None:
                    session.close()
                    raise ValueError(f"FATAL: Pose '{p_obj.name}' missing Substance!")
                is_ion = sub.substance_type == "ion"
                if is_lig:
                    has_ligand = True

                p_meta = p_obj.scores_dict
                c_id_val = (
                    str(p_meta["chain_id"])
                    if ("chain_id" in p_meta and p_meta["chain_id"] is not None)
                    else None
                )
                r_num_val = (
                    int(str(p_meta["resnum"]))
                    if ("resnum" in p_meta and p_meta["resnum"] is not None)
                    else None
                )

                if is_branched:
                    b_pose_name = (
                        f"{b_frame_name}_{p_obj.res_name}_{c_id_val}{r_num_val}_{p_obj.origin}"
                        if (c_id_val is not None and r_num_val is not None)
                        else f"{b_frame_name}_{p_obj.res_name}_{p_obj.origin}"
                    )
                    if (
                        b_pose_name in planned_pose_map
                        or session.query(Pose).filter_by(name=b_pose_name).first()
                        is not None
                    ):
                        session.close()
                        raise ValueError(
                            f"FATAL: Branched Pose name collision detected before execution: '{b_pose_name}' already exists!"
                        )
                else:
                    b_pose_name = p_obj.name

                st_sdf_idx: int | None = None
                if not is_ion:
                    if not chosen_st.path_sdf or not Path(chosen_st.path_sdf).exists():
                        session.close()
                        raise FileNotFoundError(
                            f"FATAL: Canonical state SDF missing for '{sub.name}' ({chosen_st.state_hash})!"
                        )
                    st_sdf_idx = len(state_sdfs_list)
                    state_sdfs_list.append(str(Path(chosen_st.path_sdf).resolve()))

                heterogens_json.append(
                    {
                        "res_name": p_obj.res_name,
                        "pose_name": b_pose_name,
                        "inchikey": sub.inchikey,
                        "chain_id": c_id_val,
                        "resnum": r_num_val,
                        "is_ligand": is_lig,
                        "is_ion": is_ion,
                        "state_sdf_idx": st_sdf_idx,
                    }
                )
                pp_spec = PlannedPoseSpec(
                    pose_name=b_pose_name,
                    res_name=p_obj.res_name,
                    inchikey=sub.inchikey,
                    substance_state_id=chosen_st.id,
                    expected_state_hash=chosen_st.state_hash,
                    chain_id=c_id_val,
                    resnum=r_num_val,
                    is_ligand=is_lig,
                    is_ion=is_ion,
                    orig_pose_id=p_obj.id,
                    orig_origin=p_obj.origin,
                    orig_parent_pose_id=p_obj.parent_pose_id,
                    epik_state_penalty=(
                        None if is_ion else chosen_entry.state_penalty
                    ),
                    epik_population_pct=(
                        None if is_ion else chosen_entry.population_pct
                    ),
                )
                planned_poses.append(pp_spec)
                planned_pose_map[b_pose_name] = pp_spec

            frame_dir = cwd / "targets" / frame.target.name / "frames" / b_frame_name
            frame_dir.mkdir(parents=True, exist_ok=True)
            frame_spec_file = frame_dir / f"{b_frame_name}_poses_spec.json"
            frame_spec_file.write_text(
                json.dumps(heterogens_json, indent=2), encoding="utf-8"
            )

            native_lig_code = (
                sys_obj.pose.res_name if (sys_obj and sys_obj.pose) else ""
            )
            cofactor_names = [
                str(h["res_name"]) for h in heterogens_json if not bool(h["is_ligand"])
            ]

            branch_map[b_frame_name] = PlannedBranch(
                orig_frame_id=frame.id,
                orig_system_id=sys_obj.id if sys_obj else None,
                target_id=frame.target_id,
                target_name=frame.target.name,
                branch_frame_name=b_frame_name,
                branch_system_name=b_sys_name,
                source_type=frame.source_type,
                parent_frame_id=frame.parent_frame_id,
                source_trajectory_id=frame.source_trajectory_id,
                feature_group=frame.feature_group,
                align_group=frame.align_group,
                dim_reduction_method=frame.dim_reduction_method,
                cluster_rank=frame.cluster_rank,
                population=frame.population,
                compactness_spread=frame.compactness_spread,
                orig_sys_origin=sys_obj.origin if sys_obj else "crystal",
                orig_sys_environment=sys_obj.environment if sys_obj else "{}",
                raw_path=str(Path(frame.path).resolve()),
                is_branched=is_branched,
                has_ligand=has_ligand,
                poses=tuple(planned_poses),
            )
            if has_ligand:
                holo_branch_names.add(b_frame_name)

            rec_plan.append(
                {
                    "name": b_frame_name,
                    "target_name": frame.target.name,
                    "path": str(Path(frame.path).resolve()),
                    "prep_mode": "full",
                    "cofactors": cofactor_names,
                    "native_ligand": native_lig_code,
                    "heterogens": heterogens_json,
                    "state_sdfs": state_sdfs_list,
                    "spec_json": str(frame_spec_file.resolve()),
                }
            )

    sub_plan: list[dict[str, str]] = []
    if query_substances:
        for sub in query_substances:
            if not sub.path_sdf:
                session.close()
                raise ValueError(
                    f"FATAL: Substance '{sub.name}' has no registered path_sdf. Database lineage is corrupted."
                )
            sub_sdf = Path(sub.path_sdf).resolve()
            if not sub_sdf.exists() or sub_sdf.stat().st_size == 0:
                session.close()
                raise FileNotFoundError(
                    f"FATAL: Registered reference SDF for substance '{sub.name}' is missing or empty on disk: {sub_sdf}"
                )
            sub_plan.append(
                {
                    "name": sub.name,
                    "inchikey": sub.inchikey,
                    "path": str(sub_sdf),
                    "status": "unprepared",
                }
            )

    nf_args = build_nextflow_args(configs, cwd, entrypoint="prepare")

    ligprep_batches: list[dict[str, int | str | list[str]]] = []
    if sub_plan:
        glide_cfg = configs["glide"]
        if (
            not isinstance(glide_cfg, dict)
            or "ligprep" not in glide_cfg
            or not isinstance(glide_cfg["ligprep"], dict)
        ):
            session.close()
            raise ValueError("FATAL: 'glide.ligprep' section missing in glide.yaml!")
        lp_batch_size = int(str(glide_cfg["ligprep"]["batch_size"]))
        if len(sub_plan) > 1:
            num_lp_batches = max(
                1, (len(sub_plan) + lp_batch_size - 1) // lp_batch_size
            )
            sub_plan = [
                item
                for idx in range(num_lp_batches)
                for item in sub_plan[idx::num_lp_batches]
            ]
        specs_dir = cwd / "substances" / ".ligprep_specs"
        specs_dir.mkdir(parents=True, exist_ok=True)
        for b_idx, start_i in enumerate(range(0, len(sub_plan), lp_batch_size)):
            b_items = sub_plan[start_i : start_i + lp_batch_size]
            b_spec_file = specs_dir / f"ligprep_b{b_idx}_spec.json"
            b_spec_file.write_text(
                json.dumps(b_items, indent=2), encoding="utf-8"
            )
            ligprep_batches.append(
                {
                    "batch_idx": b_idx,
                    "spec_json": str(b_spec_file.resolve()),
                    "sdfs": [str(x["path"]) for x in b_items],
                }
            )

    plan_data = {
        "config": prep_cfg,
        "receptors": rec_plan,
        "ligands": sub_plan,
        "ligprep_batches": ligprep_batches,
    }
    plan_file = cwd / "prep_plan.json"
    plan_file.write_text(json.dumps(plan_data, indent=2), encoding="utf-8")

    console.print(
        f"[bold cyan]Phase 2: Generated prep_plan.json ({len(rec_plan)} receptor branch(es), "
        f"{len(holo_branch_names)} Prime MM-GBSA task(s), {len(sub_plan)} LigPrep substance(s) "
        f"across {len(ligprep_batches)} batch(es)).[/bold cyan]"
    )

    (cwd / "prep_receipt.tsv").unlink(missing_ok=True)
    (cwd / "prep_poses_receipt.tsv").unlink(missing_ok=True)
    (cwd / "prep_mmgbsa_receipt.tsv").unlink(missing_ok=True)
    (cwd / "prep_ligand_receipt.tsv").unlink(missing_ok=True)

    nf_args.extend(["--plan", str(plan_file.resolve())])
    if urgent:
        nf_args.extend(["--queue", "urgent"])

    ret_code = execute_nextflow(
        "prepare",
        nf_args,
        cwd,
        profile="local" if local else "slurm",
        resume=resume,
        auto_clean=False,
        configs=configs,
    )
    if ret_code != 0:
        session.close()
        raise RuntimeError(
            f"FATAL: Nextflow preparation failed with exit code {ret_code}. Database not updated."
        )

    rec_paths_by_branch: dict[str, tuple[Path, Path]] = {}
    rec_receipt = cwd / "prep_receipt.tsv"
    if rec_plan:
        if not rec_receipt.exists() or rec_receipt.stat().st_size == 0:
            session.close()
            raise FileNotFoundError(
                f"FATAL: Planned {len(rec_plan)} receptor branch(es), but {rec_receipt} is missing or empty!"
            )
        for line in rec_receipt.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                session.close()
                raise ValueError(
                    f"FATAL: Corrupted line in {rec_receipt}: '{line}'. Expected 3 columns."
                )
            b_name, r_mae, r_pdb = parts[0], parts[1], parts[2]
            if b_name not in branch_map:
                session.close()
                raise KeyError(
                    f"FATAL: Prepared branch '{b_name}' in receipt was not in plan!"
                )
            mae_p = assert_permanent_path(r_mae, f"Receptor MAE {b_name}")
            pdb_p = assert_permanent_path(r_pdb, f"Receptor PDB {b_name}")
            if not mae_p.exists() or mae_p.stat().st_size == 0:
                session.close()
                raise FileNotFoundError(
                    f"FATAL: Prepared receptor MAE missing: {mae_p}"
                )
            if not pdb_p.exists() or pdb_p.stat().st_size == 0:
                session.close()
                raise FileNotFoundError(
                    f"FATAL: Prepared receptor PDB missing: {pdb_p}"
                )
            rec_paths_by_branch[b_name] = (mae_p, pdb_p)

        missing_recs = sorted(set(branch_map.keys()) - set(rec_paths_by_branch.keys()))
        if missing_recs:
            session.close()
            raise RuntimeError(
                f"FATAL: Incomplete receptor preparation receipt {rec_receipt}: missing {missing_recs}!"
            )

    pose_paths_by_name: dict[str, tuple[Path, Path]] = {}
    poses_receipt = cwd / "prep_poses_receipt.tsv"
    if planned_pose_map:
        if not poses_receipt.exists() or poses_receipt.stat().st_size == 0:
            session.close()
            raise FileNotFoundError(
                f"FATAL: Planned {len(planned_pose_map)} heterogen pose(s), but {poses_receipt} is missing or empty!"
            )
        for line in poses_receipt.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 6:
                session.close()
                raise ValueError(
                    f"FATAL: Corrupted line in {poses_receipt}: '{line}'. Expected 6 columns."
                )
            p_name, _ikey, _res_clean, _q_str, rel_sdf, rel_mae = parts[:6]
            if p_name not in planned_pose_map:
                session.close()
                raise KeyError(
                    f"FATAL: Prepared pose '{p_name}' in {poses_receipt} was not in plan!"
                )
            sdf_p = assert_permanent_path(
                cwd / rel_sdf if not Path(rel_sdf).is_absolute() else Path(rel_sdf),
                f"Pose SDF {p_name}",
            )
            mae_p = assert_permanent_path(
                cwd / rel_mae if not Path(rel_mae).is_absolute() else Path(rel_mae),
                f"Pose MAE {p_name}",
            )
            if not sdf_p.exists() or sdf_p.stat().st_size == 0:
                session.close()
                raise FileNotFoundError(f"FATAL: Prepared pose SDF missing: {sdf_p}")
            if not mae_p.exists() or mae_p.stat().st_size == 0:
                session.close()
                raise FileNotFoundError(f"FATAL: Prepared pose MAE missing: {mae_p}")

            pp_spec = planned_pose_map[p_name]
            if not pp_spec.is_ion:
                _, _, _, extracted_hash, _, _ = get_microstate_identity(sdf_p)
                if extracted_hash != pp_spec.expected_state_hash:
                    session.close()
                    raise ValueError(
                        f"FATAL PROTONATION DRIFT: PrepWizard mutated microstate of pose '{p_name}'! "
                        f"Expected state_hash '{pp_spec.expected_state_hash}', got '{extracted_hash}'!"
                    )
            pose_paths_by_name[p_name] = (sdf_p, mae_p)

        missing_poses = sorted(
            set(planned_pose_map.keys()) - set(pose_paths_by_name.keys())
        )
        if missing_poses:
            session.close()
            raise RuntimeError(
                f"FATAL: Incomplete pose receipt {poses_receipt}: missing {missing_poses}!"
            )

    prime_scores_by_branch: dict[str, tuple[float, float | None]] = {}
    mmgbsa_receipt = cwd / "prep_mmgbsa_receipt.tsv"
    if holo_branch_names:
        if not mmgbsa_receipt.exists() or mmgbsa_receipt.stat().st_size == 0:
            session.close()
            raise FileNotFoundError(
                f"FATAL: Planned {len(holo_branch_names)} Prime MM-GBSA task(s), but {mmgbsa_receipt} is missing or empty!"
            )
        for line in mmgbsa_receipt.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                session.close()
                raise ValueError(
                    f"FATAL: Corrupted line in {mmgbsa_receipt}: '{line}'. Expected 2 columns."
                )
            b_name, csv_str = parts
            if b_name not in holo_branch_names:
                session.close()
                raise KeyError(
                    f"FATAL: Unexpected Prime MM-GBSA branch '{b_name}' in {mmgbsa_receipt}!"
                )
            csv_p = assert_permanent_path(csv_str, f"Prime MM-GBSA CSV {b_name}")
            prime_scores_by_branch[b_name] = _parse_prime_prep_csv(csv_p)

        missing_prime = sorted(holo_branch_names - set(prime_scores_by_branch.keys()))
        if missing_prime:
            session.close()
            raise RuntimeError(
                f"FATAL: Incomplete Prime MM-GBSA receipt {mmgbsa_receipt}: missing {missing_prime}!"
            )

    # Atomic 3NF DB synchronization for all receptor/system branches
    branched_orig_frame_ids: set[int] = set()
    summary_rows: list[dict[str, str | int | float | None]] = []

    for b_name in sorted(branch_map.keys()):
        b_spec = branch_map[b_name]
        mae_p, pdb_p = rec_paths_by_branch[b_name]

        if not b_spec.is_branched:
            frame_obj = (
                session.query(ReceptorFrame)
                .filter(ReceptorFrame.id == b_spec.orig_frame_id)
                .one()
            )
            frame_obj.path_mae = str(mae_p)
            frame_obj.path_pdb = str(pdb_p)
            frame_obj.path = str(pdb_p)
            frame_obj.state = "ready"

            lig_pose_obj: Pose | None = None
            cof_pose_objs: list[Pose] = []
            for pp in b_spec.poses:
                sdf_p, p_mae_p = pose_paths_by_name[pp.pose_name]
                pose_obj = (
                    session.query(Pose).filter(Pose.id == pp.orig_pose_id).one()
                )
                pose_obj.substance_state_id = pp.substance_state_id
                pose_obj.path_sdf = str(sdf_p)
                pose_obj.path = str(sdf_p)
                pose_obj.path_mae = str(p_mae_p)
                pose_obj.state = "ready"
                if pp.is_ligand:
                    lig_pose_obj = pose_obj
                else:
                    cof_pose_objs.append(pose_obj)

            sys_entity = (
                session.query(System)
                .filter(System.id == b_spec.orig_system_id)
                .one()
                if b_spec.orig_system_id is not None
                else None
            )
        else:
            branched_orig_frame_ids.add(b_spec.orig_frame_id)
            frame_obj = ReceptorFrame(
                target_id=b_spec.target_id,
                name=b_spec.branch_frame_name,
                source_type=b_spec.source_type,
                state="ready",
                parent_frame_id=b_spec.parent_frame_id,
                source_trajectory_id=b_spec.source_trajectory_id,
                feature_group=b_spec.feature_group,
                align_group=b_spec.align_group,
                dim_reduction_method=b_spec.dim_reduction_method,
                cluster_rank=b_spec.cluster_rank,
                population=b_spec.population,
                compactness_spread=b_spec.compactness_spread,
                path=str(pdb_p),
                path_pdb=str(pdb_p),
                path_mae=str(mae_p),
            )
            session.add(frame_obj)
            session.flush()

            lig_pose_obj = None
            cof_pose_objs = []
            for pp in b_spec.poses:
                sdf_p, p_mae_p = pose_paths_by_name[pp.pose_name]
                new_pose = Pose(
                    substance_state_id=pp.substance_state_id,
                    receptor_frame_id=frame_obj.id,
                    name=pp.pose_name,
                    res_name=pp.res_name,
                    origin=pp.orig_origin,
                    parent_pose_id=pp.orig_parent_pose_id,
                    state="ready",
                    path=str(sdf_p),
                    path_sdf=str(sdf_p),
                    path_mae=str(p_mae_p),
                )
                new_pose.scores_dict = {
                    "chain_id": pp.chain_id,
                    "resnum": pp.resnum,
                }
                session.add(new_pose)
                session.flush()
                if pp.is_ligand:
                    lig_pose_obj = new_pose
                else:
                    cof_pose_objs.append(new_pose)

            if b_spec.orig_system_id is not None:
                sys_entity = System(
                    target_id=b_spec.target_id,
                    receptor_frame_id=frame_obj.id,
                    pose_id=lig_pose_obj.id if lig_pose_obj else None,
                    name=b_spec.branch_system_name,
                    state="raw",
                    origin=b_spec.orig_sys_origin,
                    environment=b_spec.orig_sys_environment,
                )
                sys_entity.cofactors = cof_pose_objs
                session.add(sys_entity)
                session.flush()
            else:
                sys_entity = None

        lig_spec = next((pp for pp in b_spec.poses if pp.is_ligand), None)
        organic_penalties = [
            pp.epik_state_penalty
            for pp in b_spec.poses
            if not pp.is_ion and pp.epik_state_penalty is not None
        ]
        cof_penalties = [
            pp.epik_state_penalty
            for pp in b_spec.poses
            if not pp.is_ligand and not pp.is_ion and pp.epik_state_penalty is not None
        ]
        epik_pen_val: float | None = (
            round(sum(organic_penalties), 3) if organic_penalties else None
        )
        has_nonzero_cof_pen = any(p > 1e-4 for p in cof_penalties)
        epik_pop_val: float | None = (
            lig_spec.epik_population_pct
            if (lig_spec is not None and not has_nonzero_cof_pen)
            else None
        )

        lig_desc = "(Apo)"
        if lig_pose_obj is not None:
            lig_st = (
                session.query(SubstanceState)
                .filter(SubstanceState.id == lig_pose_obj.substance_state_id)
                .one()
            )
            q_lbl = f"q={lig_st.formal_charge:+d}" if lig_st.formal_charge != 0 else "q=0"
            lig_desc = f"{lig_pose_obj.res_name} ({lig_st.state_hash[:8]} / {q_lbl})"

        cof_tokens: list[str] = []
        for cp in cof_pose_objs:
            cp_st = (
                session.query(SubstanceState)
                .filter(SubstanceState.id == cp.substance_state_id)
                .one()
            )
            cq_lbl = f"q={cp_st.formal_charge:+d}" if cp_st.formal_charge != 0 else "q=0"
            cof_tokens.append(f"{cp.res_name}({cq_lbl})")
        cof_desc = ", ".join(cof_tokens) if cof_tokens else "-"

        if sys_entity is not None:
            sys_entity.epik_state_penalty = epik_pen_val

        prime_dg_val: float | None = None
        prime_strain_val: float | None = None
        prime_tot_val: float | None = None
        if b_name in prime_scores_by_branch and sys_entity is not None:
            prime_dg_val, prime_strain_val = prime_scores_by_branch[b_name]
            pen_add = epik_pen_val if epik_pen_val is not None else 0.0
            prime_tot_val = round(prime_dg_val + pen_add, 3)
            sys_entity.prime_mmgbsa_dg = prime_dg_val
            sys_entity.prime_lig_strain = prime_strain_val
            sys_entity.prime_total_dg = prime_tot_val

        summary_rows.append(
            {
                "target": b_spec.target_name,
                "system": b_spec.branch_system_name,
                "ligand_desc": lig_desc,
                "cofactors_desc": cof_desc,
                "epik_penalty": epik_pen_val,
                "epik_pop_pct": epik_pop_val,
                "prime_dg": prime_dg_val,
                "prime_strain": prime_strain_val,
                "prime_total_dg": prime_tot_val,
            }
        )

    for orig_fid in sorted(branched_orig_frame_ids):
        orig_f = (
            session.query(ReceptorFrame).filter(ReceptorFrame.id == orig_fid).first()
        )
        if orig_f is not None:
            session.delete(orig_f)
    session.flush()

    for raw_st in session.query(SubstanceState).filter_by(state="raw").all():
        if len(raw_st.poses) == 0 and len(raw_st.docked_poses) == 0:
            session.delete(raw_st)

    prep_sub_names: set[str] = set()
    sub_receipt = cwd / "prep_ligand_receipt.tsv"
    if sub_plan:
        planned_sub_names = {str(x["name"]) for x in sub_plan}
        if not sub_receipt.exists() or sub_receipt.stat().st_size == 0:
            session.close()
            raise FileNotFoundError(
                f"FATAL: Planned {len(sub_plan)} substance(s), but execution receipt {sub_receipt} is missing or empty!"
            )
        _, existing_name_to_ik = load_existing_substance_lookups(session)
        verified_triples: list[tuple[str, Path, Path]] = []
        for line in sub_receipt.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                session.close()
                raise ValueError(
                    f"FATAL: Corrupted line in {sub_receipt}: '{line}'. Expected 3 tab-separated fields."
                )
            sub_name, rel_mae, rel_sdf = parts[0], parts[1], parts[2]
            if sub_name not in planned_sub_names:
                session.close()
                raise KeyError(
                    f"FATAL: Prepared substance '{sub_name}' in receipt was not in prep plan!"
                )
            if sub_name not in existing_name_to_ik:
                session.close()
                raise KeyError(
                    f"FATAL: Prepared substance '{sub_name}' in receipt is not registered in DB!"
                )

            mae_path = assert_permanent_path(rel_mae, f"LigPrep MAE {sub_name}")
            sdf_path = assert_permanent_path(rel_sdf, f"LigPrep SDF {sub_name}")
            if not mae_path.exists() or mae_path.stat().st_size == 0:
                session.close()
                raise FileNotFoundError(
                    f"FATAL: Prepared ligand MAE missing: {mae_path}"
                )
            if not sdf_path.exists() or sdf_path.stat().st_size == 0:
                session.close()
                raise FileNotFoundError(
                    f"FATAL: Prepared ligand SDF missing: {sdf_path}"
                )
            verified_triples.append((sub_name, mae_path, sdf_path))
            prep_sub_names.add(sub_name)

        with ThreadPoolExecutor(max_workers=8) as hash_pool:
            sdf_hashes = list(
                hash_pool.map(compute_file_sha256, [t[2] for t in verified_triples])
            )
        ready_updates = [
            SubstanceReadyUpdate(
                name=sub_n,
                path_mae=str(mae_p),
                path_sdf=str(sdf_p),
                sdf_sha256=digest,
            )
            for (sub_n, mae_p, sdf_p), digest in zip(
                verified_triples, sdf_hashes, strict=True
            )
        ]
        bulk_mark_substances_ready(session, ready_updates)
        missing_subs = sorted(planned_sub_names - prep_sub_names)
        if missing_subs:
            session.close()
            raise RuntimeError(
                f"FATAL: Incomplete ligand preparation receipt {sub_receipt}: missing {missing_subs[:20]}!"
            )

    session.commit()
    session.close()

    console.print(
        f"\n[bold green]✓ Verified deliverables via receipts: {len(rec_paths_by_branch)} receptor branch(es), "
        f"{len(prime_scores_by_branch)} Prime MM-GBSA evaluation(s), {len(prep_sub_names)} LigPrep substance(s) prepared![/bold green]"
    )
    render_prep_summary_table(summary_rows)
