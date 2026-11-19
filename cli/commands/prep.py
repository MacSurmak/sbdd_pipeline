"""
File: cli/commands/prep.py
Description: CLI handler for 'sbdd prep' using clean 3NF database lineage.
Prepares raw ReceptorFrames and in-situ Poses into ready states without mutating raw records.
"""

import json
from pathlib import Path
import shutil
import sys
from typing import Final
from rich.console import Console
from core.chem.identity import get_microstate_identity
from core.config import build_nextflow_args, load_project_configs
from core.config.schemas.prep import build_prep_config_dict
from core.db import (
    Pose,
    ReceptorFrame,
    Substance,
    SubstanceState,
    System,
    Target,
    get_session,
)
from core.runtime.orchestrator import execute_nextflow

console: Final[Console] = Console()


def run_prep(
    target: str | None,
    frames: list[str] | None,
    urgent: bool,
    local: bool,
    resume: bool,
) -> None:
    """Orchestrates Tri-partite preparation: Receptors (PrepWizard), Substances (LigPrep), and Poses (Antechamber)."""
    cwd = Path.cwd()
    session = get_session()

    # 1. Fetch Receptors needing PrepWizard (Strictly exclude already equilibrated MD centroids)
    query = session.query(ReceptorFrame).filter(
        ReceptorFrame.state == "raw",
        ReceptorFrame.source_type != "md_centroid",
    )
    if target:
        target_obj = session.query(Target).filter_by(name=target).first()
        if not target_obj:
            console.print(
                f"[bold red]FATAL: Target '{target}' not found in database.[/bold red]"
            )
            sys.exit(1)
        query = query.filter(ReceptorFrame.target_id == target_obj.id)
    elif frames:
        query = query.filter(ReceptorFrame.name.in_(frames))

    raw_frames = query.all()

    # 2. Fetch abstract library Substances needing LigPrep (only type = 'ligand')
    query_substances = (
        session.query(Substance).filter_by(state="raw", substance_type="ligand").all()
    )

    if not raw_frames and not query_substances:
        console.print(
            "[green]No raw frames or substances found to prepare. Everything is up to date![/green]"
        )
        session.close()
        return

    # Build Plan
    rec_plan = []
    frame_map = {}
    for frame in raw_frames:
        frame_map[frame.name] = frame
        system = session.query(System).filter_by(receptor_frame_id=frame.id).first()
        heterogens = []
        if system and system.pose:
            p_meta = system.pose.scores_dict
            heterogens.append(
                {
                    "res_name": system.pose.res_name,
                    "pose_name": system.pose.name,
                    "inchikey": system.pose.substance.inchikey,
                    "chain_id": p_meta.get("chain_id"),
                    "resnum": p_meta.get("resnum"),
                    "is_ligand": True,
                    "is_ion": False,
                }
            )
        if system:
            for cof in system.cofactors:
                c_meta = cof.scores_dict
                heterogens.append(
                    {
                        "res_name": cof.res_name,
                        "pose_name": cof.name,
                        "inchikey": cof.substance.inchikey,
                        "chain_id": c_meta.get("chain_id"),
                        "resnum": c_meta.get("resnum"),
                        "is_ligand": False,
                        "is_ion": (cof.substance.substance_type == "ion"),
                    }
                )

        native_lig_code = system.pose.res_name if (system and system.pose) else ""
        cofactor_names = [h["res_name"] for h in heterogens if not h["is_ligand"]]

        frame_dir = cwd / "targets" / frame.target.name / "frames" / frame.name
        frame_dir.mkdir(parents=True, exist_ok=True)
        frame_spec_file = frame_dir / f"{frame.name}_poses_spec.json"
        frame_spec_file.write_text(
            json.dumps(heterogens, indent=2), encoding="utf-8"
        )

        rec_plan.append(
            {
                "name": frame.name,
                "target_name": frame.target.name,
                "path": str(Path(frame.path).resolve()),
                "prep_mode": "full",
                "cofactors": cofactor_names,
                "native_ligand": native_lig_code,
                "heterogens": heterogens,
                "spec_json": str(frame_spec_file.resolve()),
            }
        )

    sub_plan = []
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

    configs = load_project_configs(cwd)
    nf_args = build_nextflow_args(configs, cwd, entrypoint="prepare")

    ligprep_batches = []
    if sub_plan:
        glide_cfg = configs["glide"]
        if not isinstance(glide_cfg, dict) or "ligprep" not in glide_cfg or not isinstance(glide_cfg["ligprep"], dict):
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
        "config": build_prep_config_dict(configs),
        "receptors": rec_plan,
        "ligands": sub_plan,
        "ligprep_batches": ligprep_batches,
    }
    plan_file = cwd / "prep_plan.json"
    with open(plan_file, "w", encoding="utf-8") as f:
        json.dump(plan_data, f, indent=2)

    console.print(
        f"[bold cyan]Generated prep_plan.json ({len(rec_plan)} receptors, {len(sub_plan)} substances across {len(ligprep_batches)} batch(es)).[/bold cyan]"
    )

    # Execute Nextflow (Purge stale receipts to prevent cross-run pollution)
    (cwd / "prep_receipt.tsv").unlink(missing_ok=True)
    (cwd / "prep_poses_receipt.tsv").unlink(missing_ok=True)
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
        console.print(
            "[bold red]Nextflow preparation failed. Database not updated.[/bold red]"
        )
        sys.exit(ret_code)

    # Read Receipts strictly for components actually included in this plan execution
    prep_rec_names: set[str] = set()
    prep_sub_names: set[str] = set()
    rec_receipt = cwd / "prep_receipt.tsv"
    if rec_plan:
        if not rec_receipt.exists() or rec_receipt.stat().st_size == 0:
            session.close()
            raise FileNotFoundError(
                f"FATAL: Planned {len(rec_plan)} receptor(s), but execution receipt {rec_receipt} is missing or empty!"
            )
        for line in rec_receipt.read_text().strip().splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                raise ValueError(
                    f"FATAL: Corrupted line in {rec_receipt}: '{line}'. Expected 3 tab-separated fields."
                )
            orig_name, r_mae, r_pdb = parts
            frame = frame_map.get(orig_name)
            if not frame:
                raise KeyError(
                    f"FATAL: Prepared frame '{orig_name}' in receipt is not present in plan!"
                )

            mae_path = Path(r_mae).resolve()
            pdb_path = Path(r_pdb).resolve()
            if not mae_path.exists() or mae_path.stat().st_size == 0:
                raise FileNotFoundError(
                    f"FATAL: Prepared receptor MAE missing on disk: {mae_path}"
                )
            if not pdb_path.exists() or pdb_path.stat().st_size == 0:
                raise FileNotFoundError(
                    f"FATAL: Prepared receptor PDB missing on disk: {pdb_path}"
                )

            frame.path_mae = str(mae_path)
            frame.path_pdb = str(pdb_path)
            frame.path = str(pdb_path)
            frame.state = "ready"
            prep_rec_names.add(orig_name)
        missing_recs = sorted(set(frame_map.keys()) - prep_rec_names)
        if missing_recs:
            session.close()
            raise RuntimeError(
                f"FATAL: Incomplete receptor preparation receipt {rec_receipt}: missing {missing_recs}!"
            )

    # Synchronize microstates and poses prepared by PrepWizard
    poses_receipt = cwd / "prep_poses_receipt.tsv"
    expects_heterogens = any(bool(r["heterogens"]) for r in rec_plan)
    if expects_heterogens and (
        not poses_receipt.exists() or poses_receipt.stat().st_size == 0
    ):
        session.close()
        raise FileNotFoundError(
            f"FATAL: Planned holo heterogen poses, but {poses_receipt} is missing or empty!"
        )
    if rec_plan and poses_receipt.exists() and poses_receipt.stat().st_size > 0:
        for line in poses_receipt.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 6:
                raise ValueError(
                    f"FATAL: Corrupted line in {poses_receipt}: '{line}'. Expected 6 tab-separated fields."
                )
            p_name, inchikey, res_clean, _charge_str, rel_sdf, rel_mae = parts
            sdf_path = (
                (cwd / rel_sdf).resolve()
                if not Path(rel_sdf).is_absolute()
                else Path(rel_sdf).resolve()
            )
            mae_path = (
                (cwd / rel_mae).resolve()
                if not Path(rel_mae).is_absolute()
                else Path(rel_mae).resolve()
            )

            if not sdf_path.exists() or sdf_path.stat().st_size == 0:
                raise FileNotFoundError(
                    f"FATAL: Prepared pose SDF missing or empty for '{p_name}': {sdf_path}"
                )
            if not mae_path.exists() or mae_path.stat().st_size == 0:
                raise FileNotFoundError(
                    f"FATAL: Prepared pose MAE missing or empty for '{p_name}': {mae_path}"
                )

            (
                parent_inchikey,
                _parent_smiles,
                _mol_name,
                state_hash,
                isomeric_smiles,
                formal_charge,
            ) = get_microstate_identity(sdf_path)

            sub_obj = (
                session.query(Substance).filter_by(inchikey=parent_inchikey).first()
            )
            if not sub_obj:
                sub_obj = session.query(Substance).filter_by(inchikey=inchikey).first()
            if not sub_obj:
                raise KeyError(
                    f"FATAL: Prepared pose '{p_name}' references unknown Substance InChIKey '{parent_inchikey}' / '{inchikey}'!"
                )

            state_dir = (
                cwd / "substances" / sub_obj.inchikey / "states" / state_hash
            )
            state_dir.mkdir(parents=True, exist_ok=True)
            state_sdf_file = state_dir / f"{res_clean}_state.sdf"
            state_sdf_resolved = str(state_sdf_file.resolve())

            state_entity = (
                session.query(SubstanceState)
                .filter_by(substance_id=sub_obj.id, state_hash=state_hash)
                .first()
            )
            if not state_entity:
                shutil.copy2(str(sdf_path), str(state_sdf_file))
                state_entity = SubstanceState(
                    substance_id=sub_obj.id,
                    state_hash=state_hash,
                    isomeric_smiles=isomeric_smiles,
                    formal_charge=formal_charge,
                    state="ready",
                    path_sdf=state_sdf_resolved,
                )
                session.add(state_entity)
                session.flush()
            elif (
                state_entity.state == "raw"
                or state_entity.path_sdf != state_sdf_resolved
                or not state_sdf_file.exists()
            ):
                shutil.copy2(str(sdf_path), str(state_sdf_file))
                state_entity.isomeric_smiles = isomeric_smiles
                state_entity.formal_charge = formal_charge
                state_entity.path_sdf = state_sdf_resolved
                state_entity.state = "ready"
                session.flush()

            pose_obj = session.query(Pose).filter_by(name=p_name).first()
            if not pose_obj:
                raise KeyError(
                    f"FATAL: Prepared pose '{p_name}' in {poses_receipt} is not registered in 3NF database!"
                )
            pose_obj.substance_state_id = state_entity.id
            pose_obj.path_sdf = str(sdf_path)
            pose_obj.path = str(sdf_path)
            pose_obj.path_mae = str(mae_path)
            pose_obj.state = "ready"

        session.flush()
        for raw_st in session.query(SubstanceState).filter_by(state="raw").all():
            if len(raw_st.poses) == 0 and len(raw_st.docked_poses) == 0:
                session.delete(raw_st)

    sub_receipt = cwd / "prep_ligand_receipt.tsv"
    if sub_plan:
        planned_sub_names = {str(x["name"]) for x in sub_plan}
        if not sub_receipt.exists() or sub_receipt.stat().st_size == 0:
            session.close()
            raise FileNotFoundError(
                f"FATAL: Planned {len(sub_plan)} substance(s), but execution receipt {sub_receipt} is missing or empty!"
            )
        for line in sub_receipt.read_text().strip().splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                raise ValueError(
                    f"FATAL: Corrupted line in {sub_receipt}: '{line}'. Expected 3 tab-separated fields."
                )
            sub_name, rel_mae, rel_sdf = parts
            if sub_name not in planned_sub_names:
                raise KeyError(
                    f"FATAL: Prepared substance '{sub_name}' in receipt was not in prep plan!"
                )
            sub_obj = session.query(Substance).filter_by(name=sub_name).first()
            if not sub_obj:
                raise KeyError(
                    f"FATAL: Prepared substance '{sub_name}' in receipt is not registered in DB!"
                )

            mae_path = Path(rel_mae).resolve()
            sdf_path = Path(rel_sdf).resolve()
            if not mae_path.exists() or mae_path.stat().st_size == 0:
                raise FileNotFoundError(
                    f"FATAL: Prepared ligand MAE missing: {mae_path}"
                )
            if not sdf_path.exists() or sdf_path.stat().st_size == 0:
                raise FileNotFoundError(
                    f"FATAL: Prepared ligand SDF missing: {sdf_path}"
                )

            sub_obj.path_mae = str(mae_path)
            sub_obj.path_sdf = str(sdf_path)
            sub_obj.state = "ready"
            prep_sub_names.add(sub_name)
        missing_subs = sorted(planned_sub_names - prep_sub_names)
        if missing_subs:
            session.close()
            raise RuntimeError(
                f"FATAL: Incomplete ligand preparation receipt {sub_receipt}: missing {missing_subs[:20]}!"
            )

    session.commit()
    session.close()

    console.print(
        f"\n[bold green]✓ Verified deliverables via receipts: {len(prep_rec_names)} receptor(s), "
        f"{len(prep_sub_names)} substance(s) prepared![/bold green]"
    )
