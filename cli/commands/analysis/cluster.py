"""
=========================================================================================
MODULE: cli.commands.analysis.cluster
=========================================================================================
ARCHITECTURAL ROLE:
  CLI handlers for conformational macro-basin clustering (`sbdd traj-cluster`) and
  distributed 3D medoid structure extraction (`sbdd traj-extract-medoids`).
=========================================================================================
"""

import json
from pathlib import Path
import re
import sys
from typing import Final
from rich.console import Console
from sqlalchemy.orm import Session
from cli.views.tables import render_clustering_basin_table
from core.config import (
    build_nextflow_args,
    load_project_configs,
    validate_analysis_sampling_config,
    validate_clustering_config,
)
from core.config.schemas.analysis import build_cluster_config_dict
from core.db import (
    ClusteringRun,
    Pose,
    ReceptorFrame,
    SubstanceState,
    System,
    Target,
    Trajectory,
    TrajectoryCluster,
    get_session,
    query_trajectories,
)
from core.runtime.executor import assert_permanent_path
from core.runtime.orchestrator import execute_nextflow

console: Final[Console] = Console()


def _validate_unique_replicates(
    trajectories: list[Trajectory], system_name: str
) -> list[str]:
    """Validates replicate uniqueness within a System and returns canonical rep_N labels."""
    rep_names: list[str] = []
    seen_reps: set[str] = set()
    duplicates: list[str] = []
    for traj in trajectories:
        rep_label = f"rep_{traj.replicate}"
        if rep_label in seen_reps:
            duplicates.append(rep_label)
        seen_reps.add(rep_label)
        rep_names.append(rep_label)
    if duplicates:
        dup_str = ", ".join(sorted(set(duplicates)))
        raise ValueError(
            f"FATAL: Duplicate cleaned trajectory replicate(s) [{dup_str}] "
            f"registered for System '{system_name}' in 3NF DB!"
        )
    return rep_names


def save_clustering_to_db(
    session: Session,
    sys_obj: System,
    manifest_path: Path,
    custom_name: str | None,
    overwrite: bool,
) -> ClusteringRun:
    """Atomically registers an analytical `ClusteringRun` and its `TrajectoryCluster` basins in 3NF."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    task_dir = manifest_path.parent
    eff_align = str(manifest["align_group"])
    eff_cluster = str(manifest["cluster_group"])
    eff_dim = str(manifest["dim_reduction"])
    if "algorithm" not in manifest:
        raise KeyError(
            f"FATAL: Required 'algorithm' key missing in manifest {manifest_path}!"
        )
    eff_algo = str(manifest["algorithm"])

    configs = load_project_configs(Path.cwd())
    val_sampling = validate_analysis_sampling_config(configs)
    start_ns = float(val_sampling["start_ns"])
    interval_ps = float(val_sampling["sample_interval_ps"])

    clean_group_tag = re.sub(r"[^a-zA-Z0-9_]", "_", eff_cluster).strip("_")
    run_name = custom_name.strip() if custom_name else f"{clean_group_tag}_{eff_algo}"

    labels_p = assert_permanent_path(
        task_dir / "cluster_labels.npy", "Cluster Labels Array"
    )
    time_map_p = assert_permanent_path(
        task_dir / "frame_time_map.json", "Frame Time Map JSON"
    )

    if not labels_p.exists() or not time_map_p.exists():
        session.close()
        raise FileNotFoundError(
            f"FATAL: Required clustering deliverables missing in {task_dir}!"
        )

    ex_run = (
        session.query(ClusteringRun)
        .filter_by(system_id=sys_obj.id, name=run_name)
        .first()
    )
    if ex_run:
        if not overwrite:
            session.close()
            raise ValueError(
                f"FATAL: ClusteringRun '{run_name}' already exists for system '{sys_obj.name}'! "
                "Use --overwrite to replace it."
            )
        session.delete(ex_run)
        session.flush()

    feat_meta = (
        manifest["feature_metadata"]
        if (
            "feature_metadata" in manifest
            and isinstance(manifest["feature_metadata"], dict)
        )
        else {}
    )
    c_run = ClusteringRun(
        system_id=sys_obj.id,
        name=run_name,
        feature_group=eff_cluster,
        align_group=eff_align,
        algorithm=eff_algo,
        dim_reduction=eff_dim,
        start_ns=start_ns,
        sample_interval_ps=interval_ps,
        parameters_dict=feat_meta,
        path_labels=str(labels_p.resolve()),
        path_time_map=str(time_map_p.resolve()),
    )
    session.add(c_run)
    session.flush()

    basins = (
        manifest["basins"]
        if ("basins" in manifest and isinstance(manifest["basins"], list))
        else []
    )
    for b in basins:
        tc = TrajectoryCluster(
            clustering_run_id=c_run.id,
            cluster_index=int(b["raw_cluster_id"]),
            cluster_rank=int(b["rank"]),
            population_fraction=round(float(b["population_pct"]) / 100.0, 4),
            frame_count=int(b["population_count"]),
            medoid_replicate=str(b["medoid_replicate"]),
            medoid_frame=int(b["medoid_frame"]),
            medoid_time_ns=float(b["medoid_time_ns"]),
            compactness_spread=float(b["compactness_spread"]),
        )
        session.add(tc)

    session.commit()
    console.print(
        f"[bold green]✓ Saved analytical ClusteringRun '{run_name}' with {len(basins)} basin(s) into SQLite 3NF.[/bold green]"
    )
    return c_run


def run_extract_medoids(
    clustering: str,
    system: str | None,
    ranks: str | None,
    urgent: bool,
    local: bool,
    resume: bool,
) -> None:
    """Orchestrates distributed 3D medoid complex extraction on Slurm nodes."""
    cwd = Path.cwd()
    session = get_session()

    query = session.query(ClusteringRun).filter_by(name=clustering.strip())
    if system:
        sys_obj = session.query(System).filter_by(name=system.strip()).first()
        if not sys_obj:
            session.close()
            raise ValueError(f"FATAL: System '{system}' not found in database!")
        query = query.filter_by(system_id=sys_obj.id)

    matched_runs = query.all()
    if not matched_runs:
        avail_runs = sorted(
            list(set(r.name for r in session.query(ClusteringRun.name).all()))
        )
        session.close()
        raise ValueError(
            f"FATAL: ClusteringRun '{clustering}' not found in database!\n"
            f"Available clustering runs: {avail_runs}"
        )

    plan_tasks = []
    planned_task_ids: set[str] = set()
    planned_frame_names: set[str] = set()
    planned_system_names: set[str] = set()
    for c_run in matched_runs:
        sys_obj = c_run.system
        target_obj = sys_obj.target
        parent_frame = sys_obj.receptor_frame
        parent_pose = sys_obj.pose

        if ranks:
            target_ranks = [
                int(x.strip().replace("#", ""))
                for x in ranks.split(",")
                if x.strip()
            ]
        else:
            target_ranks = [tc.cluster_rank for tc in c_run.clusters]

        selected_clusters = [
            tc for tc in c_run.clusters if tc.cluster_rank in target_ranks
        ]
        if not selected_clusters:
            continue

        all_trajs = (
            session.query(Trajectory)
            .filter_by(system_id=sys_obj.id, status="cleaned")
            .order_by(Trajectory.replicate, Trajectory.id)
            .all()
        )
        if not all_trajs:
            session.close()
            raise FileNotFoundError(
                f"FATAL: No cleaned trajectories found for system '{sys_obj.name}'!"
            )

        if all_trajs[0].path_ref_pdb is None:
            session.close()
            raise FileNotFoundError(
                f"FATAL: Trajectory '{all_trajs[0].name}' is missing path_ref_pdb in 3NF DB!"
            )
        ref_pdb_path = Path(all_trajs[0].path_ref_pdb).resolve()
        clean_xtcs: list[str] = []
        for t in all_trajs:
            if t.path_clean_xtc is None:
                session.close()
                raise FileNotFoundError(
                    f"FATAL: Trajectory '{t.name}' is missing path_clean_xtc in 3NF DB!"
                )
            clean_xtcs.append(str(Path(t.path_clean_xtc).resolve()))
        try:
            rep_names = _validate_unique_replicates(all_trajs, str(sys_obj.name))
        except ValueError:
            session.close()
            raise

        clusters_spec = [
            {
                "rank": tc.cluster_rank,
                "medoid_frame": tc.medoid_frame,
                "medoid_replicate": tc.medoid_replicate,
                "medoid_time_ns": tc.medoid_time_ns,
                "population": tc.population_fraction,
                "spread": tc.compactness_spread,
            }
            for tc in selected_clusters
        ]

        resname_totals: dict[str, int] = {}
        if parent_pose:
            p_res = str(parent_pose.res_name).strip().upper()
            resname_totals[p_res] = (
                resname_totals[p_res] + 1 if p_res in resname_totals else 1
            )
        for c in sys_obj.cofactors:
            c_res = str(c.res_name).strip().upper()
            resname_totals[c_res] = (
                resname_totals[c_res] + 1 if c_res in resname_totals else 1
            )
        resname_seen: dict[str, int] = {}

        template_sdfs: list[str] = []
        lig_spec = None
        if parent_pose:
            p_res = str(parent_pose.res_name).strip().upper()
            p_copy_idx = resname_seen[p_res] if p_res in resname_seen else 0
            resname_seen[p_res] = p_copy_idx + 1
            lig_tmpl = str(Path(str(parent_pose.substance_state.path_sdf)).resolve())
            lig_tmpl_idx = len(template_sdfs)
            template_sdfs.append(lig_tmpl)
            lig_spec = {
                "res_name": parent_pose.res_name,
                "inchikey": parent_pose.substance.inchikey,
                "template_sdf": lig_tmpl,
                "template_idx": lig_tmpl_idx,
                "state_id": parent_pose.substance_state_id,
                "copy_idx": p_copy_idx,
                "copy_count": resname_totals[p_res],
            }

        cofactors_spec = []
        for c in sys_obj.cofactors:
            c_res = str(c.res_name).strip().upper()
            c_copy_idx = resname_seen[c_res] if c_res in resname_seen else 0
            resname_seen[c_res] = c_copy_idx + 1
            c_tmpl = str(Path(str(c.substance_state.path_sdf)).resolve())
            c_tmpl_idx = len(template_sdfs)
            template_sdfs.append(c_tmpl)
            cofactors_spec.append(
                {
                    "res_name": c.res_name,
                    "inchikey": c.substance.inchikey,
                    "template_sdf": c_tmpl,
                    "template_idx": c_tmpl_idx,
                    "state_id": c.substance_state_id,
                    "is_ion": (c.substance.substance_type == "ion"),
                    "copy_idx": c_copy_idx,
                    "copy_count": resname_totals[c_res],
                }
            )

        task_id = f"{sys_obj.name}_{c_run.name}"
        if task_id in planned_task_ids:
            session.close()
            raise ValueError(
                f"FATAL: Duplicate medoid extraction task_id '{task_id}' detected in plan!"
            )
        planned_task_ids.add(task_id)

        lig_res_clean = (
            str(parent_pose.res_name).strip().upper() if parent_pose else ""
        )
        for tc in selected_clusters:
            expected_frame = f"{sys_obj.name}_{c_run.name}_c{tc.cluster_rank}"
            if expected_frame in planned_frame_names:
                session.close()
                raise ValueError(
                    f"FATAL: Medoid ReceptorFrame name collision '{expected_frame}' in extraction plan!"
                )
            planned_frame_names.add(expected_frame)
            expected_sys = (
                f"{expected_frame}_{lig_res_clean}" if lig_res_clean else expected_frame
            )
            if expected_sys in planned_system_names:
                session.close()
                raise ValueError(
                    f"FATAL: Medoid System name collision '{expected_sys}' in extraction plan!"
                )
            planned_system_names.add(expected_sys)

        task_payload = {
            "task_id": task_id,
            "system_name": str(sys_obj.name),
            "target_name": str(target_obj.name),
            "clustering_name": str(c_run.name),
            "parent_frame_name": str(parent_frame.name),
            "parent_frame_id": parent_frame.id,
            "feature_group": str(c_run.feature_group),
            "align_group": str(c_run.align_group),
            "dim_reduction": str(c_run.dim_reduction),
            "ref_pdb": str(ref_pdb_path),
            "clean_xtcs": clean_xtcs,
            "template_sdfs": template_sdfs,
            "replicate_names": rep_names,
            "clusters": clusters_spec,
            "ligand": lig_spec,
            "cofactors": cofactors_spec,
        }
        specs_dir = cwd / "reports" / "clusters" / sys_obj.name
        specs_dir.mkdir(parents=True, exist_ok=True)
        spec_file = specs_dir / f"{task_id}_medoids_spec.json"
        spec_file.write_text(json.dumps(task_payload, indent=2), encoding="utf-8")
        task_payload["spec_json"] = str(spec_file.resolve())
        plan_tasks.append(task_payload)

    if not plan_tasks:
        session.close()
        console.print(
            "[yellow]No matching systems or clusters found to extract.[/yellow]"
        )
        return

    plan_file = cwd / "extract_medoids_plan.json"
    plan_file.write_text(
        json.dumps({"items": plan_tasks}, indent=2), encoding="utf-8"
    )

    receipt_file = cwd / "extract_medoids_receipt.tsv"
    receipt_file.unlink(missing_ok=True)

    console.print(
        f"[bold cyan]Dispatching extraction of medoid complexes across {len(plan_tasks)} system(s) to Slurm cluster...[/bold cyan]"
    )

    configs = load_project_configs(cwd)
    nf_args = build_nextflow_args(configs, cwd, entrypoint="md-analyze")
    nf_args.extend(["--extract_medoids_plan", str(plan_file.resolve())])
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
            f"FATAL: Nextflow medoid extraction failed on cluster with exit code {ret_code}."
        )

    if not receipt_file.exists() or receipt_file.stat().st_size == 0:
        session.close()
        raise FileNotFoundError(
            f"FATAL: Execution receipt {receipt_file} was not emitted by Nextflow."
        )

    frames_created = 0
    poses_created = 0
    systems_created = 0

    frame_lines: list[list[str]] = []
    pose_lines: list[list[str]] = []
    system_lines: list[list[str]] = []

    expected_arity: dict[str, int] = {
        "FRAME": 12,
        "POSE": 9,
        "SYSTEM": 6,
    }

    with open(receipt_file, "r", encoding="utf-8") as rf:
        for line_num, raw_line in enumerate(rf, start=1):
            line_str = raw_line.rstrip("\r\n")
            parts = line_str.split("\t")
            record_type = parts[0]
            if record_type not in expected_arity:
                session.close()
                raise ValueError(
                    f"FATAL: Unknown or malformed receipt record type '{record_type}' "
                    f"at line {line_num} of {receipt_file}!"
                )
            req_cols = expected_arity[record_type]
            if len(parts) != req_cols:
                session.close()
                raise ValueError(
                    f"FATAL: Receipt record '{record_type}' at line {line_num} of {receipt_file} "
                    f"has {len(parts)} column(s), expected {req_cols}!"
                )
            if record_type == "FRAME":
                frame_lines.append(parts)
            elif record_type == "POSE":
                pose_lines.append(parts)
            elif record_type == "SYSTEM":
                system_lines.append(parts)

    frame_cache: dict[str, ReceptorFrame] = {}
    for parts in frame_lines:
        (
            _,
            t_name,
            f_name,
            rel_pdb,
            rel_mae,
            p_id_str,
            r_str,
            pop_str,
            sp_str,
            f_grp,
            a_grp,
            d_red,
        ) = parts
        abs_pdb = assert_permanent_path(cwd / rel_pdb, f"Receptor PDB {f_name}")
        abs_mae = (
            assert_permanent_path(cwd / rel_mae, f"Receptor MAE {f_name}")
            if rel_mae != "None"
            else None
        )

        t_obj = session.query(Target).filter_by(name=t_name).first()
        if not t_obj:
            session.close()
            raise ValueError(
                f"FATAL: Target '{t_name}' referenced by frame '{f_name}' not found!"
            )
        ex_f = session.query(ReceptorFrame).filter_by(name=f_name).first()
        if not ex_f:
            new_frame = ReceptorFrame(
                target_id=t_obj.id,
                name=f_name,
                source_type="md_centroid",
                parent_frame_id=int(p_id_str) if p_id_str != "None" else None,
                feature_group=f_grp,
                align_group=a_grp,
                dim_reduction_method=d_red,
                cluster_rank=int(r_str),
                population=float(pop_str),
                compactness_spread=float(sp_str),
                state="ready",
                path=str(abs_pdb),
                path_pdb=str(abs_pdb),
                path_mae=str(abs_mae) if abs_mae else None,
            )
            session.add(new_frame)
            frame_cache[f_name] = new_frame
            frames_created += 1
        else:
            ex_f.target_id = t_obj.id
            ex_f.parent_frame_id = int(p_id_str) if p_id_str != "None" else None
            ex_f.feature_group = f_grp
            ex_f.align_group = a_grp
            ex_f.dim_reduction_method = d_red
            ex_f.cluster_rank = int(r_str)
            ex_f.path = str(abs_pdb)
            ex_f.path_pdb = str(abs_pdb)
            ex_f.path_mae = str(abs_mae) if abs_mae else None
            ex_f.state = "ready"
            ex_f.population = float(pop_str)
            ex_f.compactness_spread = float(sp_str)
            frame_cache[f_name] = ex_f

    session.flush()

    pose_cache: dict[str, Pose] = {}
    for parts in pose_lines:
        (
            _,
            f_name,
            p_name,
            _inchikey,
            res_name,
            st_id_str,
            rel_sdf,
            rel_mae,
            _lig_flag,
        ) = parts
        abs_sdf = assert_permanent_path(cwd / rel_sdf, f"Pose SDF {p_name}")
        abs_mae = (
            assert_permanent_path(cwd / rel_mae, f"Pose MAE {p_name}")
            if rel_mae != "None"
            else None
        )

        frame_obj = (
            frame_cache[f_name]
            if f_name in frame_cache
            else session.query(ReceptorFrame).filter_by(name=f_name).first()
        )
        if not frame_obj:
            session.close()
            raise ValueError(
                f"FATAL: ReceptorFrame '{f_name}' referenced by pose '{p_name}' not found!"
            )

        state_obj = (
            session.query(SubstanceState).filter_by(id=int(st_id_str)).first()
        )
        if not state_obj:
            session.close()
            raise ValueError(
                f"FATAL: SubstanceState ID {st_id_str} referenced by pose '{p_name}' not found!"
            )

        ex_p = session.query(Pose).filter_by(name=p_name).first()
        if not ex_p:
            new_p = Pose(
                substance_state_id=state_obj.id,
                receptor_frame_id=frame_obj.id,
                name=p_name,
                res_name=res_name,
                origin="md_centroid",
                state="ready",
                path=str(abs_sdf),
                path_sdf=str(abs_sdf),
                path_mae=str(abs_mae) if abs_mae else None,
            )
            session.add(new_p)
            pose_cache[p_name] = new_p
            poses_created += 1
        else:
            ex_p.substance_state_id = state_obj.id
            ex_p.receptor_frame_id = frame_obj.id
            ex_p.res_name = res_name
            ex_p.path = str(abs_sdf)
            ex_p.path_sdf = str(abs_sdf)
            ex_p.path_mae = str(abs_mae) if abs_mae else None
            ex_p.state = "ready"
            pose_cache[p_name] = ex_p

    session.flush()

    for parts in system_lines:
        _, t_name, s_name, f_name, lig_pname, cof_names_str = parts
        t_obj = session.query(Target).filter_by(name=t_name).first()
        if not t_obj:
            session.close()
            raise ValueError(
                f"FATAL: Target '{t_name}' referenced by system '{s_name}' not found!"
            )
        frame_obj = (
            frame_cache[f_name]
            if f_name in frame_cache
            else session.query(ReceptorFrame).filter_by(name=f_name).first()
        )
        if not frame_obj:
            session.close()
            raise ValueError(
                f"FATAL: ReceptorFrame '{f_name}' referenced by system '{s_name}' not found!"
            )

        lig_pose = (
            pose_cache[lig_pname]
            if lig_pname in pose_cache
            else (
                session.query(Pose).filter_by(name=lig_pname).first()
                if lig_pname
                else None
            )
        )
        cofactor_poses: list[Pose] = []
        if cof_names_str:
            for cp in cof_names_str.split(","):
                c_name_clean = cp.strip()
                if c_name_clean:
                    found_cof = (
                        pose_cache[c_name_clean]
                        if c_name_clean in pose_cache
                        else session.query(Pose)
                        .filter_by(name=c_name_clean)
                        .first()
                    )
                    if found_cof:
                        cofactor_poses.append(found_cof)

        ex_sys = session.query(System).filter_by(name=s_name).first()
        if not ex_sys:
            new_sys = System(
                target_id=t_obj.id,
                receptor_frame_id=frame_obj.id,
                pose_id=lig_pose.id if lig_pose else None,
                name=s_name,
                state="raw",
                origin="md_centroid",
            )
            new_sys.cofactors = cofactor_poses
            session.add(new_sys)
            systems_created += 1
        else:
            ex_sys.target_id = t_obj.id
            ex_sys.receptor_frame_id = frame_obj.id
            ex_sys.pose_id = lig_pose.id if lig_pose else None
            ex_sys.cofactors = cofactor_poses
            ex_sys.state = "raw"

    session.commit()
    session.close()

    console.print(
        f"\n[bold green]✓ Cluster extraction completed via Slurm! Synchronized with SQLite 3NF:[/bold green]\n"
        f"  - Receptor Frames: {frames_created} created/updated (PDB v3.3 + MAE)\n"
        f"  - Small Molecule Poses: {poses_created} created/updated\n"
        f"  - Complete Physical Systems: {systems_created} created/updated\n"
    )


def run_cluster(
    systems: list[str] | None,
    target: str | None,
    traj_names: list[str] | None,
    align_group: str | None,
    cluster_group: str | None,
    dim_reduction: str | None,
    algorithm: str | None,
    n_clusters: int | None,
    rmsd_cutoff: float | None,
    min_population: float | None,
    name: str | None,
    save: bool,
    overwrite: bool,
    auto: bool,
    force: bool,
    urgent: bool,
    local: bool,
    resume: bool,
) -> None:
    """Orchestrates conformational macro-basin clustering via PCA/TICA + UMAP."""
    cwd = Path.cwd()
    session = get_session()
    configs = load_project_configs(cwd)
    cluster_cfg = validate_clustering_config(configs)

    eff_align = (
        align_group
        if align_group is not None
        else str(cluster_cfg["align_group"])
    )
    eff_cluster = (
        cluster_group
        if cluster_group is not None
        else str(cluster_cfg["cluster_group"])
    )
    eff_dim = (
        dim_reduction
        if dim_reduction is not None
        else str(cluster_cfg["dim_reduction"])
    )
    eff_algo = (
        algorithm if algorithm is not None else str(cluster_cfg["algorithm"])
    )
    eff_k = (
        n_clusters if n_clusters is not None else int(str(cluster_cfg["n_clusters"]))
    )
    eff_cutoff = (
        rmsd_cutoff
        if rmsd_cutoff is not None
        else float(str(cluster_cfg["rmsd_cutoff"]))
    )
    eff_min_pop = (
        min_population
        if min_population is not None
        else float(str(cluster_cfg["min_cluster_population"]))
    )

    md_sim_raw = configs["md_simulation"]
    if not isinstance(md_sim_raw, dict):
        session.close()
        raise ValueError("FATAL: 'md_simulation' section missing in configs/md.yaml!")
    md_clust_raw = md_sim_raw["clustering"]
    if not isinstance(md_clust_raw, dict):
        session.close()
        raise ValueError(
            "FATAL: 'md_simulation.clustering' section missing in configs/md.yaml!"
        )
    eff_clust_dict = dict(md_clust_raw)
    eff_clust_dict["align_group"] = eff_align
    eff_clust_dict["cluster_group"] = eff_cluster
    eff_clust_dict["dim_reduction"] = eff_dim
    eff_clust_dict["algorithm"] = eff_algo
    eff_clust_dict["rmsd_cutoff"] = eff_cutoff
    eff_clust_dict["n_clusters"] = eff_k
    eff_clust_dict["min_cluster_population"] = eff_min_pop

    eff_md_sim = dict(md_sim_raw)
    eff_md_sim["clustering"] = eff_clust_dict
    eff_configs = dict(configs)
    eff_configs["md_simulation"] = eff_md_sim

    trajs = query_trajectories(
        session, systems, target, traj_names, target_statuses=("cleaned",)
    )
    if not trajs:
        console.print(
            "[yellow]No cleaned trajectories found to cluster. Run 'sbdd traj-clean' first![/yellow]"
        )
        session.close()
        return

    by_sys: dict[int, list[Trajectory]] = {}
    for t in trajs:
        t_sys_id = int(str(t.system_id))
        if t_sys_id not in by_sys:
            by_sys[t_sys_id] = []
        by_sys[t_sys_id].append(t)

    plan_items = []
    for sys_id, t_list in by_sys.items():
        sys_obj = session.query(System).filter(System.id == sys_id).one()
        clean_xtcs: list[str] = []
        for t in t_list:
            if t.path_clean_xtc is None:
                session.close()
                raise FileNotFoundError(
                    f"FATAL: Trajectory '{t.name}' is missing path_clean_xtc in 3NF DB!"
                )
            clean_xtcs.append(str(Path(t.path_clean_xtc).resolve()))
        try:
            rep_names = _validate_unique_replicates(t_list, str(sys_obj.name))
        except ValueError:
            session.close()
            raise
        if t_list[0].path_ref_pdb is None:
            session.close()
            raise FileNotFoundError(
                f"FATAL: Trajectory '{t_list[0].name}' is missing path_ref_pdb in 3NF DB!"
            )
        ref_pdb = str(Path(t_list[0].path_ref_pdb).resolve())
        ndx_raw = str(sys_obj.path_ndx) if sys_obj.path_ndx is not None else ""
        ndx_path = (
            str(Path(ndx_raw).resolve())
            if ndx_raw and Path(ndx_raw).exists()
            else ""
        )
        lig_code = str(sys_obj.pose.res_name) if sys_obj.pose else ""

        if eff_cluster.lower() == "pocket" and not lig_code:
            session.close()
            raise ValueError(
                f"FATAL: System '{sys_obj.name}' has no registered ligand pose! "
                "Cannot resolve pocket without reference ligand."
            )

        plan_items.append(
            {
                "task_id": f"{sys_obj.name}_{eff_align}_{eff_cluster}",
                "system": str(sys_obj.name),
                "clean_xtcs": clean_xtcs,
                "replicate_names": rep_names,
                "ref_pdb": ref_pdb,
                "ndx": ndx_path,
                "align_group": eff_align,
                "cluster_group": eff_cluster,
                "ligand": lig_code,
            }
        )

    plan_payload = {
        "config": build_cluster_config_dict(eff_configs),
        "items": plan_items,
    }
    plan_file = cwd / "cluster_plan.json"
    plan_file.write_text(json.dumps(plan_payload, indent=2), encoding="utf-8")

    console.print(
        f"[bold cyan]Dispatching macro-basin clustering (Align: {eff_align}, Features: {eff_cluster}, K={eff_k})...[/bold cyan]"
    )

    receipt_file = cwd / "cluster_receipt.tsv"
    receipt_file.unlink(missing_ok=True)

    nf_args = build_nextflow_args(configs, cwd, entrypoint="md-analyze")
    nf_args.extend(["--cluster_plan", str(plan_file.resolve())])
    if urgent:
        nf_args.extend(["--queue", "urgent"])

    profile_name = "local" if local else "slurm"
    ret_code = execute_nextflow(
        "md-analyze",
        nf_args,
        cwd,
        profile=profile_name,
        resume=(resume and not force),
        auto_clean=False,
        configs=configs,
    )
    if ret_code != 0:
        session.close()
        raise RuntimeError(
            f"FATAL: Nextflow clustering execution failed with exit code {ret_code}."
        )

    if not receipt_file.exists() or receipt_file.stat().st_size == 0:
        session.close()
        raise FileNotFoundError(
            f"FATAL: Execution receipt {receipt_file} was not emitted by Nextflow."
        )

    receipt_records: list[dict[str, str | Path]] = []
    with open(receipt_file, "r", encoding="utf-8") as rf:
        for line in rf:
            l_str = line.strip()
            if not l_str:
                continue
            parts = l_str.split("\t")
            if len(parts) == 4:
                receipt_records.append(
                    {
                        "system": parts[0],
                        "align_group": parts[1],
                        "cluster_group": parts[2],
                        "manifest_path": Path(parts[3]).resolve(),
                    }
                )

    session.close()

    for rec_meta in receipt_records:
        sys_name = str(rec_meta["system"])
        m_path = Path(rec_meta["manifest_path"])
        if not m_path.exists() or m_path.stat().st_size == 0:
            raise FileNotFoundError(
                f"FATAL: Published cluster manifest missing on disk: {m_path}"
            )

        with open(m_path, "r", encoding="utf-8") as jf:
            manifest = json.load(jf)

        basins = (
            manifest["basins"]
            if ("basins" in manifest and isinstance(manifest["basins"], list))
            else []
        )
        if not basins:
            console.print(
                f"[yellow]Warning: No basins found in manifest for system '{sys_name}'.[/yellow]"
            )
            continue

        html_report_name = (
            Path(str(manifest["html_report"])).name
            if "html_report" in manifest
            else ""
        )
        pml_session_name = (
            Path(str(manifest["pymol_session"])).name
            if "pymol_session" in manifest
            else ""
        )
        html_report_path = assert_permanent_path(
            m_path.parent / html_report_name, "Interactive Landscape HTML"
        )
        pml_session_path = assert_permanent_path(
            m_path.parent / pml_session_name, "Portable PyMOL Session"
        )

        render_clustering_basin_table(
            sys_name=sys_name,
            eff_align=eff_align,
            eff_cluster=eff_cluster,
            eff_min_pop=eff_min_pop,
            basins=basins,
            html_report_path=html_report_path,
            pml_session_path=pml_session_path,
        )

        should_save = save if save else auto
        chosen_name = name
        if not should_save and sys.stdin.isatty():
            try:
                user_input = (
                    input(f"Save clustering for '{sys_name}' to database? [y/N]: ")
                    .strip()
                    .lower()
                )
                should_save = user_input in ("y", "yes")
                if should_save and not chosen_name:
                    def_name = f"{re.sub(r'[^a-zA-Z0-9_]', '_', eff_cluster).strip('_')}_{manifest['algorithm']}"
                    name_input = input(
                        f"Enter identifier name for this clustering run [default: {def_name}]: "
                    ).strip()
                    chosen_name = name_input if name_input else def_name
            except (EOFError, KeyboardInterrupt):
                console.print(
                    "\n[yellow]Preview closed. Database not modified.[/yellow]"
                )
                sys.exit(0)

        if should_save:
            session_save = get_session()
            sys_db_obj = session_save.query(System).filter_by(name=sys_name).first()
            if sys_db_obj:
                save_clustering_to_db(
                    session=session_save,
                    sys_obj=sys_db_obj,
                    manifest_path=m_path,
                    custom_name=chosen_name,
                    overwrite=overwrite,
                )
            session_save.close()
        else:
            console.print(
                f"[dim]Preview mode: reports preserved in {m_path.parent}. "
                "Database not modified. Pass --save to commit this analysis.[/dim]"
            )
