"""
=========================================================================================
MODULE: cli.commands.analysis.free_energy
=========================================================================================
ARCHITECTURAL ROLE:
  CLI handlers for standalone continuum MM-PBSA binding free-energy evaluation
  (`sbdd traj-mmpbsa`) and conformation-conditioned plateau stratification
  (`sbdd traj-stratify`).
=========================================================================================
"""

import json
from pathlib import Path
from typing import Final
import numpy as np
import pandas as pd
from rich.console import Console
from cli.views.tables import render_stratification_table
from core.chem.formats.mae import extract_mae_ct_float_property
from core.config import (
    ConfigDict,
    build_nextflow_args,
    load_project_configs,
    validate_analysis_sampling_config,
    validate_clustering_config,
    validate_mmpbsa_config,
)
from core.config.schemas.analysis import build_mmpbsa_config_dict
from core.db import (
    ClusteringRun,
    MmpbsaRun,
    System,
    Trajectory,
    get_session,
    query_trajectories,
)
from core.runtime.executor import assert_permanent_path
from core.runtime.orchestrator import execute_nextflow
from workers.analysis.stratify import stratify_system_mmpbsa

console: Final[Console] = Console()


def _resolve_system_membrane_thickness(
    sys_obj: System, configs: ConfigDict
) -> float | None:
    """
    Resolves physical membrane thickness (A) for a System by checking
    `System.environment_dict['membrane_thickness']`, walking `ReceptorFrame -> parent_frame`
    to read `r_psp_Prime_Membrane_Thickness` from `.mae`, or reading `membrane.yaml`.
    """
    mem_cfg = (
        configs["membrane"]
        if ("membrane" in configs and isinstance(configs["membrane"], dict))
        else {}
    )
    is_mem = bool(mem_cfg["enabled"]) if "enabled" in mem_cfg else False
    if not is_mem:
        return None

    env_dict = sys_obj.environment_dict
    if "membrane_thickness" in env_dict and isinstance(
        env_dict["membrane_thickness"], (int, float, str)
    ):
        return float(env_dict["membrane_thickness"])

    curr_frame = sys_obj.receptor_frame
    visited: set[int] = set()
    while curr_frame and curr_frame.id not in visited:
        visited.add(curr_frame.id)
        if curr_frame.path_mae:
            thick = extract_mae_ct_float_property(
                Path(str(curr_frame.path_mae)).resolve(),
                "r_psp_Prime_Membrane_Thickness",
            )
            if thick is not None and thick > 0.0:
                return thick
        curr_frame = curr_frame.parent_frame

    if "thickness" in mem_cfg and isinstance(
        mem_cfg["thickness"], (int, float, str)
    ):
        return float(mem_cfg["thickness"])

    raise ValueError(
        f"FATAL: Membrane is enabled for system '{sys_obj.name}', but membrane thickness could not be "
        f"found in prepared receptor MAE ('{sys_obj.receptor_frame.path_mae}') or configs/membrane.yaml!"
    )


def run_mmpbsa(
    systems: list[str] | None,
    target: str | None,
    traj_names: list[str] | None,
    urgent: bool,
    local: bool,
    resume: bool,
) -> None:
    """CLI handler for `sbdd traj-mmpbsa`: standalone free-energy calculations."""
    cwd = Path.cwd()
    session = get_session()
    configs = load_project_configs(cwd)
    trajs = query_trajectories(
        session, systems, target, traj_names, target_statuses=("cleaned",)
    )

    if not trajs:
        console.print(
            "[yellow]No cleaned trajectories found for MM-PBSA. Run 'sbdd traj-clean' first![/yellow]"
        )
        session.close()
        return

    plan_items: list[dict[str, str | int | float | None]] = []
    expected_pairs: set[tuple[str, int]] = set()
    for t in trajs:
        if t.path_clean_xtc is None or t.path_ref_pdb is None:
            session.close()
            raise FileNotFoundError(
                f"FATAL: Cleaned trajectory '{t.name}' is missing path_clean_xtc or path_ref_pdb in 3NF DB!"
            )

        sys_obj = t.system
        if not sys_obj.pose:
            session.close()
            raise ValueError(
                f"FATAL: System '{sys_obj.name}' is an Apo system. "
                "MM-PBSA binding free energy requires a Holo system with a bound ligand!"
            )

        if (
            not sys_obj.path_dry_prmtop
            or not Path(str(sys_obj.path_dry_prmtop)).exists()
        ):
            session.close()
            raise FileNotFoundError(
                f"FATAL: System '{sys_obj.name}' is missing dry AMBER topology (path_dry_prmtop)!"
            )

        dry_prmtop_path = Path(str(sys_obj.path_dry_prmtop)).resolve()
        clean_xtc_p = Path(str(t.path_clean_xtc)).resolve()
        ref_pdb_p = Path(str(t.path_ref_pdb)).resolve()
        clean_dir = clean_xtc_p.parent
        clean_ndx_path = clean_dir / "complex_clean.ndx"

        if not clean_ndx_path.exists():
            session.close()
            raise FileNotFoundError(
                f"FATAL: Clean index file '{clean_ndx_path}' not found for trajectory '{t.name}'."
            )

        mem_thick = _resolve_system_membrane_thickness(sys_obj, configs)
        rec_name_str = str(sys_obj.name)
        rep_int = int(str(t.replicate))
        expected_pairs.add((rec_name_str, rep_int))

        plan_items.append(
            {
                "name": str(t.name),
                "rec_id": rec_name_str,
                "rep": rep_int,
                "clean_xtc": str(clean_xtc_p),
                "ref_pdb": str(ref_pdb_p),
                "clean_ndx": str(clean_ndx_path.resolve()),
                "dry_prmtop": str(dry_prmtop_path),
                "ligand": str(sys_obj.pose.res_name),
                "membrane_thickness": mem_thick,
            }
        )

    if not plan_items:
        console.print(
            "[yellow]No valid trajectories with topologies found for MM-PBSA.[/yellow]"
        )
        session.close()
        return

    plan_payload = {
        "config": build_mmpbsa_config_dict(configs),
        "items": plan_items,
    }
    plan_file = cwd / "mmpbsa_plan.json"
    plan_file.write_text(json.dumps(plan_payload, indent=2), encoding="utf-8")

    receipt_file = cwd / "mmpbsa_receipt.tsv"
    receipt_file.unlink(missing_ok=True)

    console.print(
        f"[bold cyan]Running standalone MM-PBSA on {len(plan_items)} clean trajectory(ies)...[/bold cyan]"
    )

    val_mmpbsa_cfg = validate_mmpbsa_config(configs)
    nf_args = build_nextflow_args(configs, cwd, entrypoint="md-analyze")
    if "--mmpbsa_cpus" not in nf_args:
        nf_args.extend(
            [
                "--mmpbsa_cpus",
                str(val_mmpbsa_cfg["cpus"]),
                "--mmpbsa_mem_gb",
                str(val_mmpbsa_cfg["memory_gb"]),
            ]
        )
    nf_args.extend(["--mmpbsa_plan", str(plan_file.resolve())])
    if urgent:
        nf_args.extend(["--queue", "urgent"])

    profile_name = "local" if local else "slurm"
    ret_code = execute_nextflow(
        "md-analyze",
        nf_args,
        cwd,
        profile=profile_name,
        resume=resume,
        auto_clean=False,
        configs=configs,
    )
    if ret_code != 0:
        session.close()
        raise RuntimeError(
            f"FATAL: Nextflow MM-PBSA failed with exit code {ret_code}."
        )

    if not receipt_file.exists() or receipt_file.stat().st_size == 0:
        session.close()
        raise FileNotFoundError(
            f"FATAL: Execution receipt {receipt_file} was not emitted by Nextflow."
        )

    reports_dir = cwd / "reports" / "mmpbsa"
    reports_dir.mkdir(parents=True, exist_ok=True)

    receipt_by_sys: dict[str, list[tuple[int, Path]]] = {}
    for line in receipt_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.strip().split("\t")
        if len(parts) != 3:
            session.close()
            raise ValueError(f"FATAL: Corrupted line in {receipt_file}: '{line}'")
        r_sys, r_rep_str, r_csv_path = parts
        if r_sys not in receipt_by_sys:
            receipt_by_sys[r_sys] = []
        receipt_by_sys[r_sys].append(
            (int(r_rep_str), assert_permanent_path(r_csv_path, "MM-PBSA CSV"))
        )

    unique_sys_names = sorted(list(set(str(item["rec_id"]) for item in plan_items)))
    registered_runs = 0
    eff_temp = float(str(val_mmpbsa_cfg["temperature"]))
    eff_salt = float(str(val_mmpbsa_cfg["salt_conc"]))
    val_sampling = validate_analysis_sampling_config(configs)
    eff_start_ns = float(val_sampling["start_ns"])
    eff_interval_ps = float(val_sampling["sample_interval_ps"])

    for sys_name in unique_sys_names:
        sys_obj = session.query(System).filter_by(name=sys_name).first()
        if not sys_obj:
            session.close()
            raise ValueError(
                f"FATAL: Target System '{sys_name}' is not registered in SQLite database!"
            )

        raw_rep_entries = (
            receipt_by_sys[sys_name] if sys_name in receipt_by_sys else []
        )
        sys_rep_entries = sorted(raw_rep_entries, key=lambda x: x[0])
        if not sys_rep_entries:
            session.close()
            raise FileNotFoundError(
                f"FATAL: No replicate deliverables recorded in {receipt_file} for '{sys_name}'!"
            )

        all_frames_dg: list[float] = []
        rep_means: list[float] = []

        for rep_idx, csv_f in sys_rep_entries:
            if not csv_f.exists() or csv_f.stat().st_size == 0:
                session.close()
                raise FileNotFoundError(
                    f"FATAL: Missing or empty MM-PBSA deliverable for replicate {rep_idx} at {csv_f}!"
                )

            df = pd.read_csv(csv_f)
            target_col = next((c for c in df.columns if "TOTAL" in c.upper()), None)
            if not target_col:
                session.close()
                raise KeyError(
                    f"FATAL: Required 'TOTAL' column missing in {csv_f}!"
                )

            raw_arr = np.asarray(
                pd.to_numeric(pd.Series(df[target_col]), errors="coerce"),
                dtype=np.float64,
            )
            numeric_vals = raw_arr[np.isfinite(raw_arr)]
            if len(numeric_vals) == 0:
                session.close()
                raise ValueError(
                    f"FATAL: Zero valid numeric energy values extracted from {csv_f}!"
                )

            rep_means.append(float(np.mean(numeric_vals)))
            all_frames_dg.extend(float(v) for v in numeric_vals)

        planned_reps = sorted(
            rep_i for r_sys_n, rep_i in expected_pairs if r_sys_n == sys_name
        )
        received_reps = sorted(rep_i for rep_i, _ in sys_rep_entries)
        if received_reps != planned_reps:
            session.close()
            raise RuntimeError(
                f"FATAL: MM-PBSA receipt incomplete for '{sys_name}': "
                f"expected replicates {planned_reps}, received {received_reps}!"
            )

        sys_mean = float(np.mean(all_frames_dg))
        if len(rep_means) > 1:
            sys_sem = float(np.std(rep_means, ddof=1) / np.sqrt(len(rep_means)))
        elif len(all_frames_dg) > 1:
            sys_sem = float(np.std(all_frames_dg, ddof=1) / np.sqrt(len(all_frames_dg)))
        else:
            session.close()
            raise ValueError(
                f"FATAL: System '{sys_name}' yielded only {len(all_frames_dg)} MM-PBSA sample(s); "
                "at least 2 independent samples are required to estimate statistical SEM!"
            )

        consolidated_csv = reports_dir / f"{sys_name}_consolidated_mmpbsa.csv"
        pd.DataFrame({"Delta_G": all_frames_dg}).to_csv(consolidated_csv, index=False)

        ex_run = session.query(MmpbsaRun).filter_by(system_id=sys_obj.id).first()
        if not ex_run:
            m_run = MmpbsaRun(
                system_id=sys_obj.id,
                start_ns=eff_start_ns,
                sample_interval_ps=eff_interval_ps,
                temperature=eff_temp,
                salt_conc=eff_salt,
                path_csv=str(consolidated_csv.resolve()),
                delta_g_overall_mean=round(sys_mean, 3),
                delta_g_overall_sem=round(sys_sem, 3),
            )
            session.add(m_run)
        else:
            setattr(ex_run, "start_ns", eff_start_ns)
            setattr(ex_run, "sample_interval_ps", eff_interval_ps)
            setattr(ex_run, "temperature", eff_temp)
            setattr(ex_run, "salt_conc", eff_salt)
            setattr(ex_run, "delta_g_overall_mean", round(sys_mean, 3))
            setattr(ex_run, "delta_g_overall_sem", round(sys_sem, 3))
            setattr(ex_run, "path_csv", str(consolidated_csv.resolve()))

        session.flush()
        registered_runs += 1

    session.commit()
    session.close()

    console.print(
        f"\n[bold green]✓ MM-PBSA calculations completed! Registered thermodynamic profiles for {registered_runs} System(s) in SQLite 3NF.[/bold green]"
    )


def run_stratify(
    system: str | None,
    all_systems: bool,
    clustering: str | None,
) -> None:
    """Projects independent MM-PBSA measurements `dG(t)` onto conformational macro-basins `C(t)`."""
    cwd = Path.cwd()
    session = get_session()
    configs = load_project_configs(cwd)
    cluster_cfg = validate_clustering_config(configs)
    plateau_cfg = cluster_cfg["plateau_detection"]
    if not isinstance(plateau_cfg, dict):
        session.close()
        raise ValueError("FATAL: 'plateau_detection' config must be a dictionary!")

    if system and not all_systems:
        sys_obj = session.query(System).filter_by(name=system).first()
        if not sys_obj:
            session.close()
            raise ValueError(f"FATAL: System '{system}' not found in database!")
        target_systems = [sys_obj]
    else:
        target_systems = (
            session.query(System)
            .filter(System.mmpbsa_runs.any(), System.clustering_runs.any())
            .order_by(System.name)
            .all()
        )
        if not target_systems:
            session.close()
            raise FileNotFoundError(
                "FATAL: No physical Systems found having both MM-PBSA and Clustering runs!"
            )

    console.print(
        f"[bold cyan]Stratifying free energy across {len(target_systems)} physical system(s)...[/bold cyan]\n"
    )
    mmpbsa_reports_dir = cwd / "reports" / "mmpbsa"

    for sys_obj in target_systems:
        m_run = (
            session.query(MmpbsaRun)
            .filter_by(system_id=sys_obj.id)
            .order_by(MmpbsaRun.created_at.desc())
            .first()
        )
        c_runs = (
            session.query(ClusteringRun)
            .filter_by(system_id=sys_obj.id)
            .order_by(ClusteringRun.created_at.desc())
            .all()
        )
        if not m_run or not c_runs:
            continue

        if clustering and len(target_systems) == 1:
            target_c_run = next(
                (cr for cr in c_runs if cr.name == clustering.strip()), None
            )
            if not target_c_run:
                session.close()
                raise ValueError(
                    f"FATAL: ClusteringRun '{clustering}' not found for '{sys_obj.name}'!"
                )
        else:
            target_c_run = c_runs[0]

        if (
            abs(float(str(m_run.start_ns)) - float(str(target_c_run.start_ns))) > 1e-3
            or abs(
                float(str(m_run.sample_interval_ps))
                - float(str(target_c_run.sample_interval_ps))
            )
            > 1e-3
        ):
            session.close()
            raise ValueError(
                f"FATAL SSOT PROVENANCE CONFLICT for '{sys_obj.name}': MM-PBSA grid ({m_run.start_ns} ns, {m_run.sample_interval_ps} ps) "
                f"diverges from ClusteringRun ({target_c_run.start_ns} ns, {target_c_run.sample_interval_ps} ps)!"
            )

        labels_p = Path(str(target_c_run.path_labels)).resolve()
        time_map_p = Path(str(target_c_run.path_time_map)).resolve()
        task_dir = labels_p.parent
        out_json = task_dir / "stratification_summary.json"
        out_plot = task_dir / f"{target_c_run.name}_stratified_rmsd.png"
        out_ts = task_dir / "stratified_timeseries.tsv"

        clean_trajs = (
            session.query(Trajectory)
            .filter_by(system_id=sys_obj.id, status="cleaned")
            .order_by(Trajectory.replicate, Trajectory.id)
            .all()
        )
        rep_manifest_data = [
            {
                "replicate": f"rep_{tr.replicate}",
                "mmpbsa_csv": str(
                    (
                        mmpbsa_reports_dir
                        / f"{tr.name}_rep_{tr.replicate}"
                        / "thermodynamics_mmpbsa_pb.csv"
                    ).resolve()
                ),
                "rmsd_csv": str(
                    (Path(str(tr.raw_dir)).parent / "metrics" / "rmsd.csv").resolve()
                ),
            }
            for tr in clean_trajs
        ]
        rep_manifest_file = task_dir / "stratify_replicates_manifest.json"
        rep_manifest_file.write_text(
            json.dumps(rep_manifest_data, indent=2), encoding="utf-8"
        )

        strat_data = stratify_system_mmpbsa(
            system_name=str(sys_obj.name),
            labels_path=labels_p,
            time_map_path=time_map_p,
            manifest_records=rep_manifest_data,
            plateau_enabled=bool(plateau_cfg["enabled"]),
            paradigm=str(plateau_cfg["paradigm"]),
            smoothing_tau_ns=float(str(plateau_cfg["smoothing_tau_ns"])),
            significance_z_crit=float(str(plateau_cfg["significance_z_crit"])),
            dilation_buffer_ns=float(str(plateau_cfg["dilation_buffer_ns"])),
            min_dwell_ns=float(str(plateau_cfg["min_dwell_ns"])),
            enforce_cluster_continuity=bool(
                plateau_cfg["enforce_cluster_continuity"]
            ),
            out_json=out_json.resolve(),
            out_plot=out_plot.resolve(),
            out_timeseries=out_ts.resolve(),
        )

        eq_mean = float(str(strat_data["equilibrium_mean_delta_g"]))
        eq_sem = float(str(strat_data["equilibrium_sem_delta_g"]))
        eq_samples = int(str(strat_data["equilibrium_samples"]))
        total_samples = int(str(strat_data["total_independent_samples"]))
        m_run.delta_g_equilibrium_mean = eq_mean
        m_run.delta_g_equilibrium_sem = eq_sem

        clusters_list = (
            strat_data["clusters"]
            if (
                "clusters" in strat_data
                and isinstance(strat_data["clusters"], list)
            )
            else []
        )
        cluster_stats_map = {
            int(str(item["cluster_id"])): item for item in clusters_list
        }
        for tc in target_c_run.clusters:
            tc_idx = int(tc.cluster_index)
            if tc_idx in cluster_stats_map:
                c_info = cluster_stats_map[tc_idx]
                if c_info["delta_g_mean"] is None:
                    tc.delta_g_mean = None
                    tc.delta_g_sem = None
                    tc.delta_g_std = None
                else:
                    tc.delta_g_mean = float(str(c_info["delta_g_mean"]))
                    tc.delta_g_sem = float(str(c_info["delta_g_sem"]))
                    tc.delta_g_std = float(str(c_info["delta_g_std"]))

        session.commit()
        render_stratification_table(
            sys_name=str(sys_obj.name),
            clustering_name=str(target_c_run.name),
            eq_mean=eq_mean,
            eq_sem=eq_sem,
            eq_samples=eq_samples,
            total_samples=total_samples,
            clusters_list=clusters_list,
            out_plot=out_plot,
            out_ts=out_ts,
        )

    session.close()
