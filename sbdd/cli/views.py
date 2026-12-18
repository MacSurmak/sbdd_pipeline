"""Rich terminal views for v2 3NF project tree, status, prep summary, and split docking tables."""

from __future__ import annotations

from collections.abc import Sequence
import math
import statistics

from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.tree import Tree

from sbdd.config import CONCISE_DISPLAY_KEYS, ResolvedConfigEntry
from sbdd.db import (
    MdSystemTreeSummary,
    ProjectTreeSnapshot,
    SubstanceLineageSnapshot,
    SubstanceStateTreeSummary,
    SubstanceTreeSummary,
)
from sbdd.orchestration.docking_service import DockingTableRow
from sbdd.orchestration.manage_service import SlurmQueueStatus
from sbdd.orchestration.prep_service import PrepSummaryRow

_RMSD_EXCELLENT_THRESHOLD: float = 2.0
_RMSD_ACCEPTABLE_THRESHOLD: float = 3.0
_SCREENING_TOP_K_DEFAULT: int = 25


def _format_param_badge(st: SubstanceStateTreeSummary) -> str:
    if not st.has_topology:
        return ""
    if st.charge_method and st.forcefield:
        return (
            f" [bold green]+{st.charge_method.strip().upper()}"
            f"({st.forcefield.strip().upper()})[/bold green]"
        )
    return " [bold green]+TOPO[/bold green]"


def _render_substance_node(parent: Tree, sub: SubstanceTreeSummary) -> None:
    type_badge = f"[bold]{sub.substance_type.upper()}[/bold]"
    sub_color = "green" if sub.state == "ready" else "yellow"
    smi_suffix = f" [dim]SMILES: {escape(sub.smiles)}[/dim]" if not sub.states else ""
    sub_node = parent.add(
        f"{type_badge}: [bold cyan]{escape(sub.name)}[/bold cyan] "
        f"[{sub_color}]\\[{sub.state}][/{sub_color}] "
        f"[dim]({sub.inchikey})[/dim]{smi_suffix}"
    )
    for st in sub.states:
        st_color = "green" if st.state == "ready" else "yellow"
        q_label = f"q={st.formal_charge:+d}" if st.formal_charge != 0 else "neutral"
        epik_info = ""
        if (
            st.epik_target_ph is not None
            and st.epik_penalty is not None
            and st.epik_pop_pct is not None
        ):
            epik_info = (
                f" [dim](Epik@pH{st.epik_target_ph:.1f}: "
                f"+{st.epik_penalty:.2f} kcal/mol, {st.epik_pop_pct:.1f}%)[/dim]"
            )
        param_badge = _format_param_badge(st)
        st_node = sub_node.add(
            f"State: [magenta]{st.state_hash}[/magenta] "
            f"[{st_color}]\\[{st.state}][/{st_color}] "
            f"[cyan]({q_label})[/cyan]{epik_info}{param_badge} "
            f"[dim]SMILES: {escape(st.isomeric_smiles)}[/dim]"
        )
        for pose_lbl in st.pose_labels:
            st_node.add(f"Pose: [green]{escape(pose_lbl)}[/green]")


def _format_prime_badge(sys_info: MdSystemTreeSummary) -> str:
    if sys_info.prime_mmgbsa_dg is None:
        return ""
    parts = [f"Prime dG={sys_info.prime_mmgbsa_dg:.2f}"]
    if sys_info.epik_state_penalty is not None:
        parts.append(f"Epik=+{sys_info.epik_state_penalty:.2f}")
    if sys_info.prime_total_dg is not None:
        parts.append(f"Total={sys_info.prime_total_dg:.2f}")
    if sys_info.prime_lig_strain is not None:
        parts.append(f"Strain={sys_info.prime_lig_strain:.2f}")
    return f" [bold magenta]\\[{', '.join(parts)} kcal/mol][/bold magenta]"


def _render_md_system_node(parent: Tree, sys_info: MdSystemTreeSummary) -> None:
    s_color = "green" if sys_info.state == "ready" else "yellow"
    pose_label = (
        f" + Ligand [cyan]{escape(sys_info.ligand_desc)}[/cyan]"
        if sys_info.ligand_desc is not None
        else " [dim](Apo)[/dim]"
    )
    cofs_label = (
        f" [yellow]+\\[{','.join(escape(c) for c in sys_info.cofactor_names)}][/yellow]"
        if sys_info.cofactor_names
        else ""
    )
    prime_label = _format_prime_badge(sys_info)
    sys_node = parent.add(
        f"[{s_color}]{escape(sys_info.name)}[/{s_color}] "
        f"[dim](state={sys_info.state})[/dim] on "
        f"[cyan]{escape(sys_info.frame_name)}[/cyan]{pose_label}{cofs_label}{prime_label}"
    )

    if sys_info.trajectories:
        tr_branch = sys_node.add("[dim]Trajectories[/dim]")
        for tr in sys_info.trajectories:
            if tr.latest_status in ("completed", "cleaned"):
                t_color = "green"
            elif tr.latest_status in ("drifted", "failed", "disabled"):
                t_color = "bold red"
            else:
                t_color = "yellow"
            tr_branch.add(
                f"[magenta]rep{tr.replicate}[/magenta] "
                f"[{t_color}]({tr.latest_status})[/{t_color}] "
                f"- {tr.total_ns:.1f} ns ({tr.chunk_count} chunk(s))"
            )

    if sys_info.mmpbsa_replicates:
        mp_branch = sys_node.add("[bold magenta]MM-PBSA Replicates[/bold magenta]")
        for mp in sys_info.mmpbsa_replicates:
            mp_branch.add(
                f"[magenta]Rep #{mp.replicate}[/magenta]: "
                f"[green]dG={mp.delta_g_mean:.2f} +- {mp.delta_g_sem:.2f} kcal/mol[/green]"
            )

    if sys_info.clustering_runs:
        c_branch = sys_node.add("[bold cyan]Conformational Clusterings[/bold cyan]")
        for cr in sys_info.clustering_runs:
            cr_node = c_branch.add(
                f"[cyan]{escape(cr.name)}[/cyan] "
                f"[dim]({cr.algorithm}, {cr.feature_group} on {cr.align_group}, "
                f"{len(cr.clusters)} basin(s))[/dim]"
            )
            for cl in cr.clusters:
                cr_node.add(
                    f"Basin #{cl.cluster_rank} ({cl.population_fraction * 100:.1f}%, "
                    f"{cl.frame_count} frames, medoid: rep{cl.medoid_replicate}@{cl.medoid_time_ns:.1f}ns)"
                )


def render_substance_lineage(
    lineage: SubstanceLineageSnapshot,
    *,
    console: Console,
) -> None:
    """Renders targeted 3NF lineage for `sbdd tree --substance <name|inchikey>`."""
    sub = lineage.substance
    root = Tree(
        f"[bold blue]Substance Lineage Inspection: {escape(sub.name)}[/bold blue] "
        f"[dim]({sub.inchikey})[/dim]"
    )
    lib_prov = ", ".join(lineage.library_names) if lineage.library_names else "none"
    root.add(f"Libraries: [bold cyan]{escape(lib_prov)}[/bold cyan]")
    _render_substance_node(root, sub)

    if lineage.docking_entries:
        dock_branch = root.add("[bold magenta]Cached Docking Evaluations (3NF)[/bold magenta]")
        for entry in lineage.docking_entries:
            rmsd_part = (
                f", RMSD: {entry.best_insitu_rmsd:.2f} A"
                if entry.best_insitu_rmsd is not None
                else ""
            )
            dock_branch.add(
                f"Frame [cyan]{escape(entry.frame_name)}[/cyan] "
                f"[dim]\\[{entry.engine} hash={entry.param_hash_short}][/dim]: "
                f"{entry.mode_count} mode(s) "
                f"[dim](Best Vina: {entry.best_vina_affinity:.2f} kcal/mol{rmsd_part})[/dim]"
            )

    console.print(root)


def _render_targets_branch(root: Tree, snapshot: ProjectTreeSnapshot) -> None:
    t_branch = root.add(
        f"[bold green]Biological Targets & Systems ({len(snapshot.targets)})[/bold green]"
    )
    if not snapshot.targets:
        t_branch.add("[dim](none)[/dim]")
        return

    for t in snapshot.targets:
        seq_badge = (
            "[green]FASTA[/green]"
            if t.has_reference_sequence
            else "[yellow]pending FASTA[/yellow]"
        )
        if t.membrane_preset is not None:
            mem_badge = (
                f"[blue]membrane: {t.membrane_preset} | "
                f"chains: {t.membrane_chains} | topo: {t.membrane_topo}[/blue]"
            )
        else:
            mem_badge = "[dim]soluble[/dim]"
        t_node = t_branch.add(
            f"[bold magenta]Target:[/bold magenta] [bold green]{escape(t.name)}[/bold green] "
            f"({seq_badge}, {mem_badge})"
        )

        f_branch = t_node.add("[bold cyan]Receptor Frames (3D)[/bold cyan]")
        if not t.frames:
            f_branch.add("[dim](no frames)[/dim]")
        for f in t.frames:
            state_color = "red" if f.state == "broken" else (
                "green" if f.state == "ready" else "cyan"
            )
            lineage_tag = (
                f" [dim](derived from #{f.parent_frame_id})[/dim]"
                if f.parent_frame_id is not None
                else ""
            )
            f_node = f_branch.add(
                f"{escape(f.name)} [{state_color}]({f.state}, {f.source_type})[/{state_color}]"
                f"{lineage_tag}"
            )
            for p in f.structural_poses:
                loc = (
                    f"{p.chain_id}:{p.resnum}"
                    if (p.chain_id is not None and p.resnum is not None)
                    else "unspecified"
                )
                q_str = f"q={p.formal_charge:+d}" if p.formal_charge != 0 else "neutral"
                f_node.add(
                    f"[magenta]{p.role}[/magenta] {escape(p.name)} "
                    f"[dim]({p.res_name} {loc}, {q_str})[/dim]"
                )

        if t.md_systems:
            s_branch = t_node.add("[bold blue]Physical Systems (MD & Analysis)[/bold blue]")
            for sys_info in t.md_systems:
                _render_md_system_node(s_branch, sys_info)


def _render_docking_runs_branch(root: Tree, snapshot: ProjectTreeSnapshot) -> None:
    r_branch = root.add(
        f"[bold magenta]Analytical Docking Runs ({len(snapshot.docking_runs)})[/bold magenta]"
    )
    if not snapshot.docking_runs:
        r_branch.add("[dim](none)[/dim]")
        return

    for r in snapshot.docking_runs:
        dr_node = r_branch.add(
            f"#{r.run_id} [bold cyan]{escape(r.name)}[/bold cyan] "
            f"[dim](mode={r.mode}, {r.frame_count} frame(s) x {r.substance_count} substance(s), "
            f"{r.pose_count} poses)[/dim]"
        )
        for fs in r.frame_stats:
            dr_node.add(
                f"Frame [cyan]{escape(fs.frame_name)}[/cyan]: "
                f"{fs.substance_count} substance(s) [dim]({fs.mode_count} modes)[/dim]"
            )


def _render_substances_and_libraries_branch(
    root: Tree,
    snapshot: ProjectTreeSnapshot,
    *,
    library_filter: str | None,
) -> None:
    sub_branch = root.add(
        f"[bold yellow]Chemical Substances & Libraries[/bold yellow] "
        f"[dim]({len(snapshot.libraries)} library(ies), "
        f"{snapshot.total_substances} unique substances, "
        f"{snapshot.total_substance_states} states)[/dim]"
    )

    if snapshot.structural_substances:
        struct_branch = sub_branch.add(
            f"[bold green]Structural & Bound Entities[/bold green] "
            f"[dim]({len(snapshot.structural_substances)} entity(ies))[/dim]"
        )
        for sub in snapshot.structural_substances:
            _render_substance_node(struct_branch, sub)

    if not snapshot.libraries:
        if library_filter:
            sub_branch.add(f"[yellow]Library '{escape(library_filter)}' not found.[/yellow]")
        else:
            sub_branch.add("[dim](no screening libraries)[/dim]")
        return

    pool_branch = sub_branch.add(
        f"[bold cyan]Screening Libraries (M2M)[/bold cyan] "
        f"[dim]({len(snapshot.libraries)} library(ies))[/dim]"
    )
    for lib in snapshot.libraries:
        all_ready = lib.ready_count == lib.substance_count and lib.substance_count > 0
        b_style = "green" if all_ready else "yellow"
        b_status = f"[{b_style}]\\[{'ready' if all_ready else 'raw'}][/{b_style}]"
        lib_node = pool_branch.add(
            f"[bold yellow]{escape(lib.name)}[/bold yellow] {b_status} "
            f"[dim]({lib.substance_count} substance(s): "
            f"{lib.ready_count} ready, {lib.raw_count} raw)[/dim]"
        )

        if lib.docking_evals:
            d_info = ", ".join(
                f"'{ev.run_name}' ({ev.substance_count}/{lib.substance_count} subs, {ev.mode_count} modes)"
                for ev in lib.docking_evals
            )
            lib_node.add(f"[magenta]Docking Evaluation:[/magenta] {escape(d_info)}")
        else:
            lib_node.add("[dim]Docking Evaluation: not evaluated[/dim]")

        if lib.substances:
            for sub in lib.substances:
                _render_substance_node(lib_node, sub)
        elif lib.substance_count > 0:
            lib_node.add(
                f"[dim]Run 'sbdd tree --library {escape(lib.name)}' to inspect all "
                f"{lib.substance_count} substances or 'sbdd tree --substance <name>' "
                f"for a specific molecule.[/dim]"
            )


def render_project_tree(
    snapshot: ProjectTreeSnapshot,
    *,
    project_name: str,
    console: Console,
    library_filter: str | None = None,
) -> None:
    """Renders the complete 3NF relational lineage tree (targets, frames, systems, libraries, runs)."""
    root = Tree(f"[bold cyan]SBDD v2 Project: {escape(project_name)}[/bold cyan]")
    _render_targets_branch(root, snapshot)
    _render_docking_runs_branch(root, snapshot)
    _render_substances_and_libraries_branch(
        root, snapshot, library_filter=library_filter
    )
    console.print(root)


def render_project_status(
    snapshot: ProjectTreeSnapshot,
    *,
    project_name: str,
    console: Console,
) -> None:
    """Renders a compact 3NF project entity-count status table."""
    tbl = Table(title=f"SBDD v2 Status — {project_name}")
    tbl.add_column("Entity", style="bold")
    tbl.add_column("Count", justify="right")
    frame_count = sum(len(t.frames) for t in snapshot.targets)
    pose_count = sum(len(f.structural_poses) for t in snapshot.targets for f in t.frames)
    tbl.add_row("Targets", str(len(snapshot.targets)))
    tbl.add_row("ReceptorFrames", str(frame_count))
    tbl.add_row("StructuralPoses", str(pose_count))
    tbl.add_row("MdSystems", str(snapshot.total_md_systems))
    tbl.add_row("Libraries", str(len(snapshot.libraries)))
    tbl.add_row("Substances (Unique InChIKey)", str(snapshot.total_substances))
    tbl.add_row("SubstanceStates", str(snapshot.total_substance_states))
    tbl.add_row("DockingRuns", str(len(snapshot.docking_runs)))
    tbl.add_row("Artifacts (Store Registry)", str(snapshot.total_artifacts))
    console.print(tbl)


def _fmt_opt_float(val: float | None, *, fmt: str = ".2f", suffix: str = "") -> str:
    return f"{val:{fmt}}{suffix}" if val is not None else "-"


def render_prep_summary_table(
    rows: Sequence[PrepSummaryRow],
    *,
    console: Console,
) -> None:
    """Renders prepared receptor branch summary table, strictly suppressing empty optional columns."""
    if not rows:
        return

    optional_specs: list[tuple[str, str, str, bool]] = [
        ("Cofactors", "left", "yellow", any(r.cofactors_desc.strip() not in ("", "-") for r in rows)),
        ("Epik Pen", "right", "", any(r.epik_penalty is not None for r in rows)),
        ("Pop %", "right", "", any(r.epik_pop_pct is not None for r in rows)),
        ("Prime dG", "right", "bold green", any(r.prime_dg is not None for r in rows)),
        ("Strain", "right", "", any(r.prime_strain is not None for r in rows)),
        ("Total dG", "right", "bold magenta", any(r.prime_total_dg is not None for r in rows)),
    ]
    active_cols = [spec for spec in optional_specs if spec[3]]

    tbl = Table(title="SBDD v2 Preparation Summary")
    tbl.add_column("Target", style="bold green")
    tbl.add_column("System", style="cyan")
    tbl.add_column("Ligand")
    for header, justify, style, _ in active_cols:
        tbl.add_column(header, justify=justify, style=style)  # type: ignore[arg-type]

    for r in rows:
        opt_values = {
            "Cofactors": r.cofactors_desc,
            "Epik Pen": _fmt_opt_float(r.epik_penalty),
            "Pop %": _fmt_opt_float(r.epik_pop_pct, fmt=".1f", suffix="%"),
            "Prime dG": _fmt_opt_float(r.prime_dg),
            "Strain": _fmt_opt_float(r.prime_strain),
            "Total dG": _fmt_opt_float(r.prime_total_dg),
        }
        cells = [r.target, r.system, r.ligand_desc] + [
            opt_values[header] for header, _, _, _ in active_cols
        ]
        tbl.add_row(*cells)
    console.print(tbl)


def _format_colored_rmsd(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    if val <= _RMSD_EXCELLENT_THRESHOLD:
        return f"[bold green]{val:.2f}[/bold green]"
    if val <= _RMSD_ACCEPTABLE_THRESHOLD:
        return f"[bold yellow]{val:.2f}[/bold yellow]"
    return f"[bold red]{val:.2f}[/bold red]"


def _redocking_verdict(rmsd: float | None) -> str:
    if rmsd is None or not math.isfinite(rmsd):
        return "[dim]-[/dim]"
    if rmsd <= _RMSD_EXCELLENT_THRESHOLD:
        return "[bold green]SUCCESS[/bold green]"
    return "[bold yellow]DRIFT[/bold yellow]"


def render_redocking_table(
    rows: Sequence[DockingTableRow],
    *,
    title: str | None = None,
    console: Console | None = None,
) -> None:
    """Renders 1-to-1 redocking validation table with Best Mode, In-Situ RMSD, and Verdict."""
    out = console if console is not None else Console()
    if not rows:
        out.print("[yellow]No redocking results found.[/yellow]")
        return

    unique_runs = {r.run_name for r in rows}
    multi_run = len(unique_runs) > 1
    eff_title = (
        title
        if title is not None
        else (
            f"Redocking Validation Summary ({next(iter(unique_runs))})"
            if not multi_run
            else "Redocking Validation Summary"
        )
    )

    table = Table(title=eff_title, show_header=True)
    if multi_run:
        table.add_column("Run", style="dim")
    table.add_column("Target", style="bold cyan")
    table.add_column("Frame", style="bold")
    table.add_column("Native Ligand", style="green")
    table.add_column("Best Mode", justify="center")
    table.add_column("Vina (kcal/mol)", justify="right", style="bold magenta")
    table.add_column("Ref RMSD (A)", justify="center")
    table.add_column("Verdict", justify="center")
    table.add_column("Hash", style="dim")

    for r in rows:
        cells: list[str] = []
        if multi_run:
            cells.append(r.run_name)
        cells.extend(
            [
                r.target_name,
                r.frame_name,
                r.substance_name,
                f"#{r.best_mode_index}/{r.n_modes}",
                f"{r.best_vina_affinity:.2f}",
                _format_colored_rmsd(r.insitu_rmsd),
                _redocking_verdict(r.insitu_rmsd),
                r.param_hash[:12],
            ]
        )
        table.add_row(*cells)
    out.print(table)



def _format_physchem_cells(
    phy: dict[str, float | int | bool | str | None] | None,
) -> list[str]:
    if phy is None:
        return ["-", "-", "-"]
    qed_v = phy.get("qed")
    sa_v = phy.get("sa_score")
    pains_ok = phy.get("pains_passed")
    return [
        f"{float(qed_v):.2f}" if isinstance(qed_v, (int, float)) else "-",
        f"{float(sa_v):.2f}" if isinstance(sa_v, (int, float)) else "-",
        "[green]OK[/green]" if pains_ok else "[red]ALERT[/red]",
    ]


def _build_screening_top_table(
    shown: Sequence[DockingTableRow],
    *,
    title: str,
    multi_run: bool,
) -> Table:
    has_le = any(r.ligand_efficiency is not None for r in shown)
    has_phy = any(r.physchem is not None for r in shown)
    top_tbl = Table(title=title, show_header=True)
    top_tbl.add_column("Rank", justify="right", style="bold")
    if multi_run:
        top_tbl.add_column("Run", style="dim")
    top_tbl.add_column("Best Frame", style="cyan")
    top_tbl.add_column("Substance", style="bold green")
    top_tbl.add_column("UniDock Vina (kcal/mol)", justify="right", style="bold magenta")
    if has_le:
        top_tbl.add_column("LE", justify="right", style="cyan")
    if has_phy:
        top_tbl.add_column("QED", justify="right")
        top_tbl.add_column("SA", justify="right")
        top_tbl.add_column("PAINS", justify="center")
    top_tbl.add_column("Hash", style="dim")

    for rank_idx, r in enumerate(shown, start=1):
        row_cells: list[str] = [str(rank_idx)]
        if multi_run:
            row_cells.append(r.run_name)
        row_cells.extend([r.frame_name, r.substance_name, f"{r.best_vina_affinity:.2f}"])
        if has_le:
            row_cells.append(
                f"{r.ligand_efficiency:.3f}" if r.ligand_efficiency is not None else "-"
            )
        if has_phy:
            row_cells.extend(_format_physchem_cells(dict(r.physchem) if r.physchem is not None else None))
        row_cells.append(r.param_hash[:12])
        top_tbl.add_row(*row_cells)
    return top_tbl

def render_screening_tables(
    rows: Sequence[DockingTableRow],
    *,
    title: str | None = None,
    console: Console | None = None,
    top_k: int = _SCREENING_TOP_K_DEFAULT,
) -> None:
    """
    Renders split virtual screening tables without empty RMSD/Best Mode columns:
      1. Per-frame campaign overview (Substances Docked, Best / Median Vina)
      2. Top-K deduplicated unique substances ranked by lowest physical Vina energy.
    """
    out = console if console is not None else Console()
    if not rows:
        out.print("[yellow]No screening results found.[/yellow]")
        return

    unique_runs = {r.run_name for r in rows}
    multi_run = len(unique_runs) > 1
    run_label = next(iter(unique_runs)) if not multi_run else "All Runs"

    by_frame: dict[tuple[str, str, str], list[float]] = {}
    for r in rows:
        by_frame.setdefault((r.run_name, r.target_name, r.frame_name), []).append(
            r.best_vina_affinity
        )

    overview = Table(
        title=f"Virtual Screening Campaign Overview ({run_label})",
        show_header=True,
    )
    if multi_run:
        overview.add_column("Run", style="dim")
    overview.add_column("Target", style="bold cyan")
    overview.add_column("Frame", style="bold")
    overview.add_column("Substances Docked", justify="center")
    overview.add_column("UniDock Vina (Best / Median)", justify="right", style="bold green")

    for (r_name, t_name, f_name), scores in sorted(by_frame.items()):
        ov_cells: list[str] = []
        if multi_run:
            ov_cells.append(r_name)
        ov_cells.extend(
            [
                t_name,
                f_name,
                str(len(scores)),
                f"{min(scores):.2f} / {statistics.median(scores):.2f}",
            ]
        )
        overview.add_row(*ov_cells)

    best_by_sub: dict[str, DockingTableRow] = {}
    for r in rows:
        key = r.inchikey
        prev = best_by_sub.get(key)
        if prev is None or r.best_vina_affinity < prev.best_vina_affinity:
            best_by_sub[key] = r

    dedup = sorted(
        best_by_sub.values(),
        key=lambda item: (item.best_vina_affinity, item.frame_name, item.substance_name),
    )
    shown = dedup[: min(top_k, len(dedup))]
    top_title = (
        title
        if title is not None
        else f"Top-{len(shown)} Unique Substances in Best Frame ({run_label})"
    )

    top_tbl = _build_screening_top_table(shown, title=top_title, multi_run=multi_run)

    out.print(overview)
    out.print(top_tbl)


def render_docking_table(
    rows: Sequence[DockingTableRow],
    *,
    title: str | None = None,
    console: Console | None = None,
) -> None:
    """Routes docking rows into separate redocking validation and virtual screening tables."""
    out = console if console is not None else Console()
    if not rows:
        out.print("[yellow]No docking results found.[/yellow]")
        return

    redock_rows = [r for r in rows if r.mode == "redocking"]
    screen_rows = [r for r in rows if r.mode != "redocking"]

    if redock_rows:
        render_redocking_table(redock_rows, title=title, console=out)
    if screen_rows:
        render_screening_tables(screen_rows, title=title, console=out)


def render_resolved_config_table(
    entries: Sequence[ResolvedConfigEntry],
    *,
    title: str,
    show_all: bool,
    console: Console,
) -> None:
    """Renders effective resolved configuration parameters with their source attribution."""
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("Parameter", style="bold")
    table.add_column("Value")
    table.add_column("Source", style="dim")

    for entry in entries:
        if (
            not show_all
            and entry.dotted_key not in CONCISE_DISPLAY_KEYS
            and entry.source == "default"
        ):
            continue
        src_style = (
            "green"
            if entry.source.startswith("db:")
            else ("yellow" if entry.source == "project.yaml" else "dim")
        )
        table.add_row(
            entry.dotted_key,
            str(entry.value),
            f"[{src_style}]{entry.source}[/{src_style}]",
        )
    console.print(table)


def render_slurm_queue_status(
    status: SlurmQueueStatus,
    *,
    console: Console,
) -> None:
    """Renders live Slurm `squeue` output beneath the 3NF project status table."""
    console.rule("[bold cyan]Cluster & Slurm Status[/bold cyan]")
    if status.available:
        if status.output.strip():
            console.print(status.output)
        else:
            console.print("[dim](no active Slurm jobs)[/dim]")
    else:
        reason = status.error if status.error is not None else "squeue unavailable"
        console.print(f"[dim]Slurm squeue unavailable: {escape(reason)}[/dim]")
