"""
=========================================================================================
MODULE: cli.views.tree
=========================================================================================
ARCHITECTURAL ROLE:
  Renders the complete Third Normal Form (3NF) SQLite relational lineage tree (`sbdd tree`)
  using Rich `Tree` components.

DESIGN INVARIANT:
  Every status badge (`[ready]`, `[raw]`, `+RESP(OPENFF-2.3.0)`) and parent-child link
  is queried strictly from typed 3NF columns in `core.db` without inspecting filenames
  or scanning directories on disk.
=========================================================================================
"""

from pathlib import Path
from typing import Final
from rich.console import Console
from rich.markup import escape
from rich.tree import Tree
from sqlalchemy import case, func
from sqlalchemy.orm import Session
from core.db import (
    ClusteringRun,
    DockedPose,
    DockingRun,
    DockingRunPose,
    EpikRunState,
    Library,
    MmpbsaRun,
    Pose,
    ReceptorFrame,
    Substance,
    SubstanceState,
    System,
    Target,
    Trajectory,
    get_session,
    library_substances,
)

console: Final[Console] = Console()


def _format_param_status(st: SubstanceState) -> str:
    if not (st.path_mol2 and st.path_frcmod):
        return ""
    if not st.forcefield or not st.forcefield.strip():
        raise ValueError(
            f"FATAL: SubstanceState '{st.state_hash}' has topology files but is missing 'forcefield' in 3NF DB!"
        )
    if not st.charge_method or not st.charge_method.strip():
        raise ValueError(
            f"FATAL: SubstanceState '{st.state_hash}' has topology files but is missing 'charge_method' in 3NF DB!"
        )
    return f" [bold green]+{st.charge_method.strip().upper()}({st.forcefield.strip().upper()})[/bold green]"


def _render_detailed_substance_node(
    parent_node: Tree, sub: Substance, session: Session
) -> None:
    type_badge = f"[bold]{sub.substance_type.upper()}[/bold]"
    sub_color = "green" if sub.state == "ready" else "yellow"
    states = (
        session.query(SubstanceState)
        .filter_by(substance_id=sub.id)
        .order_by(SubstanceState.state_hash)
        .all()
    )
    smi_suffix = f" [dim]SMILES: {escape(sub.smiles)}[/dim]" if not states else ""
    sub_node = parent_node.add(
        f"{type_badge}: [bold cyan]{escape(sub.name)}[/bold cyan] [{sub_color}]\\[{sub.state}][/{sub_color}] [dim]({sub.inchikey})[/dim]{smi_suffix}"
    )

    for st in states:
        st_color = "green" if st.state == "ready" else "yellow"
        q_label = f"q={st.formal_charge:+d}" if st.formal_charge != 0 else "neutral"
        epik_info = ""
        latest_ers = (
            session.query(EpikRunState)
            .filter_by(substance_state_id=st.id)
            .order_by(EpikRunState.id.desc())
            .first()
        )
        if latest_ers is not None:
            ph_tag = f"pH{latest_ers.epik_run.target_ph:.1f}"
            epik_info = (
                f" [dim](Epik@{ph_tag}: +{latest_ers.state_penalty:.2f} kcal/mol, "
                f"{latest_ers.population_pct:.1f}%)[/dim]"
            )
        param_status = _format_param_status(st)
        state_node = sub_node.add(
            f"State: [magenta]{st.state_hash}[/magenta] [{st_color}]\\[{st.state}][/{st_color}] [cyan]({q_label})[/cyan]{epik_info}{param_status} [dim]SMILES: {escape(st.isomeric_smiles)}[/dim]"
        )

        poses = (
            session.query(Pose)
            .filter_by(substance_state_id=st.id)
            .order_by(Pose.name)
            .all()
        )
        for p in poses:
            p_color = "green" if p.state == "ready" else "yellow"
            state_node.add(
                f"Pose: [{p_color}]{p.name}[/{p_color}] [dim]({p.origin}, state={p.state})[/dim] in [cyan]{p.receptor_frame.name}[/cyan] -> {Path(p.path).name}"
            )


def print_tree(
    library: str | None,
    substance: str | None,
) -> None:
    """Renders the hierarchical 3NF project tree or targeted substance lineage."""
    session = get_session()

    if substance:
        query_val = substance.strip()
        sub_obj = (
            session.query(Substance)
            .filter((Substance.name == query_val) | (Substance.inchikey == query_val))
            .first()
        )
        if not sub_obj:
            console.print(
                f"[bold red]FATAL: Substance '{query_val}' not found in database.[/bold red]"
            )
            session.close()
            return

        sub_root = Tree(
            f"[bold blue]Substance Lineage Inspection: {escape(sub_obj.name)}[/bold blue] [dim]({sub_obj.inchikey})[/dim]"
        )
        lib_names = sorted(lib.name for lib in sub_obj.libraries)
        lib_prov = ", ".join(lib_names) if lib_names else "none"
        sub_root.add(f"Libraries: [bold cyan]{escape(lib_prov)}[/bold cyan]")
        _render_detailed_substance_node(sub_root, sub_obj, session)

        d_poses = (
            session.query(DockedPose)
            .filter_by(substance_id=sub_obj.id)
            .order_by(
                DockedPose.receptor_frame_id,
                DockedPose.engine,
                DockedPose.param_hash,
                DockedPose.mode_index,
            )
            .all()
        )
        if d_poses:
            dock_branch = sub_root.add(
                "[bold magenta]Cached Docking Evaluations (3NF)[/bold magenta]"
            )
            by_cache_key: dict[tuple[str, str], list[DockedPose]] = {}
            for dp in d_poses:
                c_key = (dp.receptor_frame.name, dp.param_hash[:12])
                if c_key not in by_cache_key:
                    by_cache_key[c_key] = []
                by_cache_key[c_key].append(dp)
            for (f_name, p_short), modes in by_cache_key.items():
                u_modes = [m for m in modes if m.engine == "unidock"]
                g_modes = [m for m in modes if m.engine == "glide"]
                u_best = (
                    f"Vina: {u_modes[0].vina_affinity:.2f}"
                    if u_modes and u_modes[0].vina_affinity is not None
                    else ""
                )
                g_best = (
                    f"GScore: {g_modes[0].glide_score:.2f}"
                    if g_modes and g_modes[0].glide_score is not None
                    else ""
                )
                stats_str = ", ".join(s for s in (u_best, g_best) if s)
                stats_label = f" [dim]({stats_str})[/dim]" if stats_str else ""
                dock_branch.add(
                    f"Frame [cyan]{f_name}[/cyan] [dim][hash={p_short}][/dim]: "
                    f"{len(modes)} mode(s) (UniDock: {len(u_modes)}, Glide: {len(g_modes)}){stats_label}"
                )

        session.close()
        console.print(sub_root)
        return

    root_tree = Tree("[bold blue]SBDD Project Relational Database (3NF)[/bold blue]")

    targets = session.query(Target).order_by(Target.name).all()
    if targets:
        t_branch = root_tree.add(
            "[bold green]Biological Targets & Systems[/bold green]"
        )
        for target in targets:
            target_node = t_branch.add(
                f"[bold magenta]Target:[/bold magenta] {target.name}"
            )

            frames = (
                session.query(ReceptorFrame)
                .filter_by(target_id=target.id)
                .order_by(ReceptorFrame.name)
                .all()
            )
            if frames:
                f_branch = target_node.add(
                    "[bold cyan]Receptor Frames (3D)[/bold cyan]"
                )
                for f in frames:
                    f_color = "green" if f.state == "ready" else "yellow"
                    lineage = (
                        f" [dim](derived from #{f.parent_frame_id})[/dim]"
                        if f.parent_frame_id
                        else ""
                    )
                    f_branch.add(
                        f"[{f_color}]{f.name}[/{f_color}] [dim]({f.source_type}, state={f.state})[/dim]{lineage}"
                    )

            systems = (
                session.query(System)
                .filter_by(target_id=target.id)
                .order_by(System.name)
                .all()
            )
            if systems:
                s_branch = target_node.add("[bold blue]Physical Systems[/bold blue]")
                for s in systems:
                    s_color = "green" if s.state == "ready" else "yellow"
                    pose_label = (
                        f" + Ligand [cyan]{s.pose.name}[/cyan]"
                        if s.pose
                        else " [dim](Apo)[/dim]"
                    )
                    cofs = [escape(c.substance.name) for c in s.cofactors if c.substance]
                    cofs_label = (
                        f" [yellow]+[{','.join(cofs)}][/yellow]" if cofs else ""
                    )
                    prime_label = ""
                    if s.prime_mmgbsa_dg is not None:
                        epik_str = (
                            f", Epik=+{s.epik_state_penalty:.2f}"
                            if s.epik_state_penalty is not None
                            else ""
                        )
                        tot_str = (
                            f", Total={s.prime_total_dg:.2f}"
                            if s.prime_total_dg is not None
                            else ""
                        )
                        str_str = (
                            f", Strain={s.prime_lig_strain:.2f}"
                            if s.prime_lig_strain is not None
                            else ""
                        )
                        prime_label = f" [bold magenta][Prime dG={s.prime_mmgbsa_dg:.2f}{epik_str}{tot_str}{str_str} kcal/mol][/bold magenta]"
                    sys_node = s_branch.add(
                        f"[{s_color}]{s.name}[/{s_color}] [dim](state={s.state})[/dim] on [cyan]{s.receptor_frame.name}[/cyan]{pose_label}{cofs_label}{prime_label}"
                    )

                    trajs = (
                        session.query(Trajectory)
                        .filter_by(system_id=s.id)
                        .order_by(Trajectory.replicate)
                        .all()
                    )
                    if trajs:
                        tr_branch = sys_node.add("[dim]Trajectories[/dim]")
                        for t in trajs:
                            if t.status == "cleaned":
                                t_color = "green"
                            elif t.status in ("drifted", "failed", "disabled"):
                                t_color = "bold red"
                            else:
                                t_color = "yellow"
                            tr_branch.add(
                                f"[magenta]{t.name}[/magenta] [{t_color}]({t.status})[/{t_color}] - {t.length_ns} ns"
                            )

                    mmpbsa_runs = (
                        session.query(MmpbsaRun)
                        .filter_by(system_id=s.id)
                        .order_by(MmpbsaRun.created_at)
                        .all()
                    )
                    if mmpbsa_runs:
                        mmpbsa_branch = sys_node.add(
                            "[bold magenta]MM-PBSA Thermodynamic Runs[/bold magenta]"
                        )
                        for m_run in mmpbsa_runs:
                            boltz_str = (
                                f", Boltzmann dG={m_run.delta_g_boltzmann_total:.2f} kcal/mol"
                                if m_run.delta_g_boltzmann_total is not None
                                else ""
                            )
                            mmpbsa_branch.add(
                                f"[magenta]Run #{m_run.id}[/magenta]: [green]dG={m_run.delta_g_overall_mean:.2f} +- {m_run.delta_g_overall_sem:.2f} kcal/mol[/green]"
                                f"{boltz_str} [dim](interval={m_run.sample_interval_ps} ps, T={m_run.temperature} K)[/dim]"
                            )

                    c_runs = (
                        session.query(ClusteringRun)
                        .filter_by(system_id=s.id)
                        .order_by(ClusteringRun.created_at)
                        .all()
                    )
                    if c_runs:
                        c_branch = sys_node.add(
                            "[bold cyan]Conformational Clusterings[/bold cyan]"
                        )
                        for cr in c_runs:
                            cr_node = c_branch.add(
                                f"[cyan]{cr.name}[/cyan] [dim]({cr.algorithm}, {cr.feature_group} on {cr.align_group}, {len(cr.clusters)} basins)[/dim]"
                            )
                            for cl in cr.clusters:
                                dg_str = (
                                    f" -> [bold green]dG={cl.delta_g_mean:.2f} +- {cl.delta_g_sem:.2f} kcal/mol[/bold green]"
                                    if cl.delta_g_mean is not None
                                    else ""
                                )
                                cr_node.add(
                                    f"Basin #{cl.cluster_rank} ({cl.population_fraction * 100:.1f}%, {cl.frame_count} frames, medoid: {cl.medoid_replicate}@{cl.medoid_time_ns:.1f}ns){dg_str}"
                                )

    dock_runs = session.query(DockingRun).order_by(DockingRun.created_at).all()
    if dock_runs:
        d_branch = root_tree.add(
            "[bold magenta]Analytical Docking Runs (3NF)[/bold magenta]"
        )
        for dr in dock_runs:
            dr_poses = dr.docked_poses
            total_poses = len(dr_poses)
            frames_set = sorted(
                list({dp.receptor_frame.name for dp in dr_poses})
            )
            subs_set = sorted(list({dp.substance.name for dp in dr_poses}))
            dr_node = d_branch.add(
                f"[bold cyan]{dr.name}[/bold cyan] [dim](mode={dr.mode}, {len(frames_set)} frame(s) x {len(subs_set)} substance(s), {total_poses} total modes)[/dim]"
            )
            for f_name in frames_set:
                f_poses = [
                    dp for dp in dr_poses if dp.receptor_frame.name == f_name
                ]
                u_count = sum(1 for dp in f_poses if dp.engine == "unidock")
                g_count = sum(1 for dp in f_poses if dp.engine == "glide")
                dr_node.add(
                    f"Frame [cyan]{f_name}[/cyan]: {len({dp.substance_id for dp in f_poses})} substance(s) "
                    f"[dim](UniDock: {u_count} modes, Glide: {g_count} modes)[/dim]"
                )

    sub_branch = root_tree.add(
        "[bold yellow]Chemical Substances & Microstates (3NF)[/bold yellow]"
    )

    structural_substances = (
        session.query(Substance)
        .filter(
            Substance.id.in_(
                session.query(SubstanceState.substance_id).join(
                    Pose, Pose.substance_state_id == SubstanceState.id
                )
            )
        )
        .order_by(Substance.name)
        .all()
    )
    if structural_substances:
        struct_branch = sub_branch.add(
            f"[bold green]Structural & Bound Entities[/bold green] [dim]({len(structural_substances)} entity(ies))[/dim]"
        )
        for sub in structural_substances:
            _render_detailed_substance_node(struct_branch, sub, session)

    lib_filter = library.strip() if library else None

    lib_stats_query = (
        session.query(
            Library.id,
            Library.name,
            func.count(Substance.id).label("total"),
            func.sum(case((Substance.state == "ready", 1), else_=0)).label("ready_cnt"),
            func.sum(case((Substance.state == "raw", 1), else_=0)).label("raw_cnt"),
        )
        .outerjoin(library_substances, Library.id == library_substances.c.library_id)
        .outerjoin(Substance, Substance.id == library_substances.c.substance_id)
        .group_by(Library.id, Library.name)
    )
    if lib_filter:
        lib_stats_query = lib_stats_query.filter(Library.name == lib_filter)

    lib_stats = lib_stats_query.order_by(Library.name).all()

    if lib_stats:
        pool_branch = sub_branch.add(
            f"[bold cyan]Screening Libraries (M2M)[/bold cyan] [dim]({len(lib_stats)} library(ies))[/dim]"
        )

        for lib_id, lib_name, total_subs, ready_subs, raw_subs in lib_stats:
            total_cnt = int(total_subs) if total_subs is not None else 0
            ready_cnt = int(ready_subs) if ready_subs is not None else 0
            raw_cnt = int(raw_subs) if raw_subs is not None else 0
            all_ready = ready_cnt == total_cnt and total_cnt > 0
            b_style = "green" if all_ready else "yellow"
            b_status_str = (
                f"[{b_style}]\\[{'ready' if all_ready else 'raw'}][/{b_style}]"
            )

            docking_summary = (
                session.query(
                    DockingRun.name,
                    func.count(func.distinct(DockedPose.substance_id)),
                    func.count(DockedPose.id),
                )
                .join(DockingRunPose, DockingRunPose.docking_run_id == DockingRun.id)
                .join(DockedPose, DockedPose.id == DockingRunPose.docked_pose_id)
                .join(
                    library_substances,
                    library_substances.c.substance_id == DockedPose.substance_id,
                )
                .filter(library_substances.c.library_id == lib_id)
                .group_by(DockingRun.name)
                .all()
            )

            should_expand = bool(lib_filter) or (total_cnt <= 5)

            lib_node = pool_branch.add(
                f"[bold cyan]Library: {escape(lib_name)}[/bold cyan] {b_status_str} "
                f"[dim]({total_cnt} substance(s): {ready_cnt} ready, {raw_cnt} raw)[/dim]"
            )

            if docking_summary:
                d_info = ", ".join(
                    f"'{run_n}' ({s_cnt}/{total_cnt} subs, {m_cnt} modes)"
                    for run_n, s_cnt, m_cnt in docking_summary
                )
                lib_node.add(f"[magenta]Docking Evaluation:[/magenta] {d_info}")
            else:
                lib_node.add("[dim]Docking Evaluation: not evaluated[/dim]")

            if should_expand:
                subs_in_lib = (
                    session.query(Substance)
                    .join(
                        library_substances,
                        library_substances.c.substance_id == Substance.id,
                    )
                    .filter(library_substances.c.library_id == lib_id)
                    .order_by(Substance.name)
                    .all()
                )
                for sub in subs_in_lib:
                    _render_detailed_substance_node(lib_node, sub, session)
            else:
                lib_node.add(
                    f"[dim]Run 'sbdd tree --library {escape(lib_name)}' to inspect all {total_cnt} substances "
                    f"or 'sbdd tree --substance <name>' for a specific molecule.[/dim]"
                )

    session.close()
    console.print(root_tree)
