"""
File: cli/commands/md_setup.py
Description: CLI handler for 'sbdd md-setup'.
Gathers 'raw' Systems, generates topologies, and atomically registers them as 'ready'.
"""

import json
from pathlib import Path
import sys
from typing import Final
from rdkit import Chem
from rich.console import Console
from core.config import (
    build_nextflow_args,
    load_project_configs,
    validate_ligand_parametrization_config,
)
from core.config.schemas.md import (
    build_md_setup_config_dict,
    build_parametrize_config_dict,
)
from core.db import (
    Pose,
    Substance,
    SubstanceState,
    System,
    Target,
    get_session,
    system_cofactors,
)
from core.runtime.orchestrator import execute_nextflow

console: Final[Console] = Console()


def run_md_setup(
    systems: list[str] | None,
    target: str | None,
    force: bool,
    reparametrize: bool,
    urgent: bool,
    local: bool,
    resume: bool,
) -> None:
    cwd = Path.cwd()
    session = get_session()
    configs = load_project_configs(cwd)

    query = session.query(System)
    if not force:
        query = query.filter_by(state="raw")
    if systems:
        query = query.filter(System.name.in_(systems))
    elif target:
        target_obj = session.query(Target).filter_by(name=target).first()
        if not target_obj:
            console.print(f"[bold red]FATAL: Target '{target}' not found.[/bold red]")
            sys.exit(1)
        query = query.filter_by(target_id=target_obj.id)

    raw_systems = query.all()
    if not raw_systems:
        console.print(
            "[green]No raw Systems found to setup. Topologies are up to date![/green]"
        )
        session.close()
        return

    # 1. Collect all unique non-ion chemical microstates required across candidate systems
    unique_states = {}
    for s in raw_systems:
        if s.pose and s.pose.substance.substance_type != "ion":
            state = s.pose.substance_state
            if state:
                unique_states[state.id] = state
        for c in s.cofactors:
            if c.substance.substance_type != "ion":
                state = c.substance_state
                if state:
                    unique_states[state.id] = state

    # 2. Check cache strictly via 3NF SubstanceState columns (forcefield & charge_method)
    param_cfg = validate_ligand_parametrization_config(configs)
    target_ff = str(param_cfg["forcefield"]).lower()
    target_method = str(param_cfg["method"]).lower()

    missing_states: list[SubstanceState] = []
    for state in unique_states.values():
        if reparametrize:
            missing_states.append(state)
            continue
        mol2_ok = bool(
            state.path_mol2
            and Path(state.path_mol2).exists()
            and Path(state.path_mol2).stat().st_size > 0
        )
        frcmod_ok = bool(
            state.path_frcmod
            and Path(state.path_frcmod).exists()
            and Path(state.path_frcmod).stat().st_size > 0
        )
        db_ff_match = (
            state.forcefield is not None
            and state.forcefield.strip().lower() == target_ff
        )
        db_method_match = (
            state.charge_method is not None
            and state.charge_method.strip().lower() == target_method
        )
        cache_valid = mol2_ok and frcmod_ok and db_ff_match and db_method_match

        if not cache_valid:
            missing_states.append(state)

    # 3. Lazy On-Demand Parametrization: dispatch quantum calculations strictly for missing microstates
    if missing_states:
        method_label = (
            "ORCA RESP"
            if target_method == "resp"
            else ("AshGC GNN" if target_method == "ashgc" else "AM1-BCC")
        )
        console.print(
            f"[bold cyan]Lazy Parametrization ({method_label}): {len(missing_states)} chemical state(s) require {target_ff.upper()} topology...[/bold cyan]"
        )
        param_plan = []

        # Resolve deterministic non-ion organic cofactor slots from 3NF database
        cofactor_states_query = (
            session.query(SubstanceState.id)
            .join(Substance, SubstanceState.substance_id == Substance.id)
            .join(Pose, Pose.substance_state_id == SubstanceState.id)
            .join(system_cofactors, system_cofactors.c.pose_id == Pose.id)
            .filter(Substance.substance_type != "ion")
            .order_by(SubstanceState.id)
            .distinct()
            .all()
        )
        cofactor_order = [r[0] for r in cofactor_states_query]
        # Ahead-of-time immune prefix slots: active ligand gets '1' (cap: 310), cofactors get 2-prefix slots (cap: 124)
        cofactor_prefixes = ["6", "8", "0", "Q", "U", "Y"]

        for state in missing_states:
            is_cofactor = state.id in cofactor_order
            if is_cofactor:
                c_idx = cofactor_order.index(state.id)
                if c_idx >= len(cofactor_prefixes):
                    raise OverflowError(
                        f"FATAL: Exceeded maximum concurrent cofactors ({len(cofactor_prefixes)}) supported by disjoint AMBER namespaces!"
                    )
                assigned_prefix = cofactor_prefixes[c_idx]
            else:
                assigned_prefix = "1"
            # Strict Fail-Fast: reference 3D conformer must exist with physical hydrogens from PrepWizard/LigPrep
            raw_state_sdf = str(state.path_sdf) if state.path_sdf is not None else ""
            if (
                not raw_state_sdf
                or not Path(raw_state_sdf).exists()
                or Path(raw_state_sdf).stat().st_size == 0
            ):
                session.close()
                raise FileNotFoundError(
                    f"FATAL: SubstanceState '{state.state_hash}' has no valid prepared reference SDF: {state.path_sdf}. "
                    "Molecule must be prepared via PrepWizard or LigPrep before topology setup."
                )

            state_sdf = Path(raw_state_sdf).resolve()
            suppl = Chem.SDMolSupplier(str(state_sdf), removeHs=False, sanitize=False)
            m = next((mol for mol in suppl if mol is not None), None)
            if m is None:
                session.close()
                raise ValueError(
                    f"FATAL: Could not parse chemical structure from {state_sdf}"
                )

            if not any(a.GetAtomicNum() == 1 for a in m.GetAtoms()):
                session.close()
                raise ValueError(
                    f"FATAL: SubstanceState '{state.state_hash}' in {state_sdf} lacks explicit hydrogens! "
                    "All hydrogens must be assigned deterministically by PrepWizard or LigPrep at target pH."
                )

            param_plan.append(
                {
                    "name": f"{state.substance.name}_{state.state_hash}",
                    "res_name": state.substance.res_name,
                    "inchikey": state.substance.inchikey,
                    "state_hash": state.state_hash,
                    "charge": state.formal_charge,
                    "method": param_cfg["method"],
                    "forcefield": param_cfg["forcefield"],
                    "atom_type_prefix": assigned_prefix,
                    "sdf": str(state_sdf),
                }
            )

        param_plan_payload = {
            "config": build_parametrize_config_dict(configs),
            "items": param_plan,
        }
        param_plan_file = cwd / "param_plan.json"
        param_plan_file.write_text(
            json.dumps(param_plan_payload, indent=2), encoding="utf-8"
        )
        (cwd / "substance_param_receipt.tsv").unlink(missing_ok=True)

        nf_param_args = build_nextflow_args(configs, cwd, entrypoint="parametrize")
        nf_param_args.extend(["--param_plan", str(param_plan_file.resolve())])
        if urgent:
            nf_param_args.extend(["--queue", "urgent"])

        profile_name = "local" if local else "slurm"
        resume_param = resume and not reparametrize
        ret = execute_nextflow(
            "parametrize",
            nf_param_args,
            cwd,
            profile=profile_name,
            resume=resume_param,
            auto_clean=False,
            configs=configs,
        )
        if ret != 0:
            session.close()
            console.print(
                "[bold red]FATAL: On-demand state parametrization failed.[/bold red]"
            )
            sys.exit(ret)

        param_receipt = cwd / "substance_param_receipt.tsv"
        if not param_receipt.exists() or param_receipt.stat().st_size == 0:
            session.close()
            raise FileNotFoundError(
                f"FATAL: Expected substance parametrization receipt {param_receipt} not found."
            )

        missing_by_hash: dict[str, SubstanceState] = {
            st.state_hash: st for st in missing_states
        }
        updated_hashes: set[str] = set()
        for line in param_receipt.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.strip().split("\t")
            if len(parts) != 3:
                session.close()
                raise ValueError(
                    f"FATAL: Corrupted line in {param_receipt} (expected 3 columns): '{line}'"
                )
            r_hash, r_mol2, r_frcmod = parts
            if r_hash not in missing_by_hash:
                session.close()
                raise KeyError(
                    f"FATAL: State hash '{r_hash}' from {param_receipt} was not in parametrization plan!"
                )
            mol2_p = Path(r_mol2).resolve()
            frcmod_p = Path(r_frcmod).resolve()
            if not mol2_p.exists() or not frcmod_p.exists():
                session.close()
                raise FileNotFoundError(
                    f"FATAL: Parametrization deliverables missing for state '{r_hash}': {mol2_p}, {frcmod_p}"
                )
            state_to_update = missing_by_hash[r_hash]
            state_to_update.path_mol2 = str(mol2_p)
            state_to_update.path_frcmod = str(frcmod_p)
            state_to_update.forcefield = target_ff
            state_to_update.charge_method = target_method
            state_to_update.state = "ready"
            updated_hashes.add(r_hash)

        missing_hashes = sorted(set(missing_by_hash.keys()) - updated_hashes)
        if missing_hashes:
            session.close()
            raise RuntimeError(
                f"FATAL: {len(missing_hashes)} chemical state(s) missing from {param_receipt}: {missing_hashes}"
            )

        session.commit()
        console.print(
            f"[bold green]✓ Parametrized {len(missing_states)} chemical state(s). Cached for lifetime of project![/bold green]"
        )

    plan_list = []
    for s in raw_systems:
        frame = s.receptor_frame
        if not frame.path_pdb:
            console.print(
                f"[bold red]FATAL: ReceptorFrame '{frame.name}' missing path_pdb. Run 'sbdd prep' first.[/bold red]"
            )
            sys.exit(1)

        rec_pdb = Path(frame.path_pdb).resolve()
        if not rec_pdb.exists():
            raise FileNotFoundError(f"Prepared receptor PDB missing: {rec_pdb}")

        lig_sdf = None
        lig_template_sdf = None
        lig_resname = None
        ion_sdfs = []
        ion_resnames = []
        cofactor_sdfs = []
        cofactor_template_sdfs = []
        cofactor_resnames = []
        mol2_paths = []
        frcmod_paths = []

        # 1. Active ligand (topology resolved strictly from SubstanceState SSOT)
        if s.pose:
            if s.pose.substance.substance_type != "ion":
                state = s.pose.substance_state
                state_mol2 = state.path_mol2
                state_frcmod = state.path_frcmod
                if (
                    not state_mol2
                    or not state_frcmod
                    or not Path(str(state_mol2)).exists()
                    or not Path(str(state_frcmod)).exists()
                ):
                    session.close()
                    raise FileNotFoundError(
                        f"FATAL: SubstanceState '{state.state_hash}' missing topology files (mol2/frcmod)."
                    )
                if not state.path_sdf or not Path(str(state.path_sdf)).exists():
                    session.close()
                    raise FileNotFoundError(
                        f"FATAL: SubstanceState '{state.state_hash}' missing template SDF."
                    )
                lig_template_sdf = str(Path(str(state.path_sdf)).resolve())
                mol2_paths.append(str(Path(str(state_mol2)).resolve()))
                frcmod_paths.append(str(Path(str(state_frcmod)).resolve()))

            p_sdf = s.pose.path_sdf if s.pose.path_sdf else s.pose.path
            if not p_sdf:
                session.close()
                raise ValueError(
                    f"FATAL: Pose '{s.pose.name}' missing path_sdf."
                )
            lig_sdf = str(Path(str(p_sdf)).resolve())
            lig_resname = s.pose.res_name

        # 2. Strictly separate Ions and Organic Cofactors preserving 3NF entity types
        for c in s.cofactors:
            c_sdf = c.path_sdf if c.path_sdf else c.path
            if not c_sdf or not Path(str(c_sdf)).exists():
                session.close()
                raise FileNotFoundError(
                    f"FATAL: System '{s.name}' component '{c.name}' missing SDF deliverable."
                )

            sdf_path_resolved = str(Path(str(c_sdf)).resolve())

            if c.substance.substance_type == "ion":
                ion_sdfs.append(sdf_path_resolved)
                ion_resnames.append(c.res_name)
            else:
                cofactor_sdfs.append(sdf_path_resolved)
                cofactor_resnames.append(c.res_name)
                state = c.substance_state
                c_mol2 = state.path_mol2
                c_frcmod = state.path_frcmod
                if (
                    not c_mol2
                    or not c_frcmod
                    or not Path(str(c_mol2)).exists()
                    or not Path(str(c_frcmod)).exists()
                ):
                    session.close()
                    raise FileNotFoundError(
                        f"FATAL: Cofactor SubstanceState '{state.state_hash}' missing topology files (mol2/frcmod)."
                    )
                if not state.path_sdf or not Path(str(state.path_sdf)).exists():
                    session.close()
                    raise FileNotFoundError(
                        f"FATAL: Cofactor SubstanceState '{state.state_hash}' missing template SDF."
                    )
                cofactor_template_sdfs.append(str(Path(str(state.path_sdf)).resolve()))
                mol2_paths.append(str(Path(str(c_mol2)).resolve()))
                frcmod_paths.append(str(Path(str(c_frcmod)).resolve()))

        plan_list.append(
            {
                "id": s.name,
                "rec_pdb": str(rec_pdb),
                "lig_sdf": lig_sdf,
                "lig_template_sdf": lig_template_sdf,
                "lig_resname": lig_resname,
                "ion_sdfs": ion_sdfs,
                "ion_resnames": ion_resnames,
                "cofactor_sdfs": cofactor_sdfs,
                "cofactor_template_sdfs": cofactor_template_sdfs,
                "cofactor_resnames": cofactor_resnames,
                "mol2_paths": mol2_paths,
                "frcmod_paths": frcmod_paths,
            }
        )

    md_setup_payload = {
        "config": build_md_setup_config_dict(configs),
        "systems": plan_list,
    }
    plan_file = cwd / "md_setup_plan.json"
    with open(plan_file, "w", encoding="utf-8") as f:
        json.dump(md_setup_payload, f, indent=2)
    (cwd / "md_setup_receipt.tsv").unlink(missing_ok=True)

    console.print(
        f"[bold cyan]Dispatching topology setup for {len(plan_list)} System(s)...[/bold cyan]"
    )

    nf_args = build_nextflow_args(configs, cwd, entrypoint="md-setup")
    nf_args.extend(["--md_plan", str(plan_file.resolve())])

    if urgent:
        nf_args.extend(["--queue", "urgent"])

    profile_name = "local" if local else "slurm"
    ret_code = execute_nextflow(
        "md-setup",
        nf_args,
        cwd,
        profile=profile_name,
        resume=resume,
        auto_clean=False,
        configs=configs,
    )

    if ret_code != 0:
        console.print("[bold red]Nextflow MD setup failed.[/bold red]")
        sys.exit(ret_code)

    receipt_file = cwd / "md_setup_receipt.tsv"
    if not receipt_file.exists():
        console.print("[bold red]FATAL: md_setup_receipt.tsv not found.[/bold red]")
        sys.exit(1)

    sys_map: dict[str, System] = {str(s.name): s for s in raw_systems}
    registered_ids: set[str] = set()
    lines = receipt_file.read_text().strip().splitlines()
    for line in lines:
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) >= 6:
            sys_id, gro, top, ndx, posre_str, dry_prmtop = parts[:6]
            posre_files = posre_str.split(",") if posre_str else []
        elif len(parts) == 5:
            sys_id, gro, top, ndx, posre_str = parts
            posre_files = posre_str.split(",") if posre_str else []
            dry_prmtop = None
        else:
            session.close()
            raise ValueError(
                f"FATAL: Corrupted line in {receipt_file} (expected 5-6 columns): '{line}'"
            )

        if sys_id not in sys_map:
            session.close()
            raise KeyError(
                f"FATAL: System '{sys_id}' from {receipt_file} was not in md_setup plan!"
            )
        for p_str in (gro, top, ndx):
            p_chk = Path(p_str).resolve()
            if not p_chk.exists() or p_chk.stat().st_size == 0:
                session.close()
                raise FileNotFoundError(
                    f"FATAL: Published MD setup deliverable missing or empty for '{sys_id}': {p_chk}"
                )
        s = sys_map[sys_id]
        s.path_gro = gro
        s.path_top = top
        s.path_ndx = ndx
        if dry_prmtop:
            dry_p = Path(dry_prmtop).resolve()
            if not dry_p.exists() or dry_p.stat().st_size == 0:
                session.close()
                raise FileNotFoundError(
                    f"FATAL: Published dry topology missing or empty for '{sys_id}': {dry_p}"
                )
            s.path_dry_prmtop = dry_prmtop

        env = s.environment_dict
        env["posre_files"] = posre_files
        s.environment_dict = env

        s.state = "ready"
        registered_ids.add(sys_id)

    missing_sys_ids = sorted(set(sys_map.keys()) - registered_ids)
    if missing_sys_ids:
        session.close()
        raise RuntimeError(
            f"FATAL: Incomplete MD setup receipt {receipt_file}: missing system(s) {missing_sys_ids}!"
        )
    registered = len(registered_ids)

    session.commit()
    session.close()

    console.print(
        f"\n[bold green]✓ MD Setup completed! {registered} System(s) transitioned to 'ready'.[/bold green]"
    )
    console.print(
        "[dim]Topologies compiled. Run 'sbdd md' to launch production dynamics.[/dim]"
    )
