"""Rich terminal views for v2 3NF project tree, status, and prep summary tables."""

from __future__ import annotations

from collections.abc import Sequence

from rich.console import Console
from rich.table import Table
from rich.tree import Tree

from sbdd.config import CONCISE_DISPLAY_KEYS, ResolvedConfigEntry
from sbdd.db import ProjectTreeSnapshot
from sbdd.orchestration.docking_service import DockingTableRow
from sbdd.orchestration.prep_service import PrepSummaryRow


def render_project_tree(
    snapshot: ProjectTreeSnapshot,
    *,
    project_name: str,
    console: Console,
) -> None:
    """Renders the 3NF relational lineage tree (targets, frames, poses, libraries, runs)."""
    root = Tree(f"[bold cyan]SBDD v2 Project: {project_name}[/bold cyan]")

    t_branch = root.add(f"[bold]Targets ({len(snapshot.targets)})[/bold]")
    if not snapshot.targets:
        t_branch.add("[dim](none)[/dim]")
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
        t_node = t_branch.add(f"[bold green]{t.name}[/bold green] ({seq_badge}, {mem_badge})")
        if not t.frames:
            t_node.add("[dim](no frames)[/dim]")
        for f in t.frames:
            state_color = "red" if f.state == "broken" else "cyan"
            f_node = t_node.add(
                f"{f.name} [{state_color}]({f.state}, {f.source_type})[/{state_color}]"
            )
            for p in f.structural_poses:
                loc = (
                    f"{p.chain_id}:{p.resnum}"
                    if (p.chain_id is not None and p.resnum is not None)
                    else "unspecified"
                )
                q_str = f"q={p.formal_charge:+d}" if p.formal_charge != 0 else "neutral"
                f_node.add(
                    f"[magenta]{p.role}[/magenta] {p.name} "
                    f"[dim]({p.res_name} {loc}, {q_str})[/dim]"
                )

    l_branch = root.add(
        f"[bold]Libraries ({len(snapshot.libraries)}, "
        f"{snapshot.total_substances} unique substances, "
        f"{snapshot.total_substance_states} states)[/bold]"
    )
    if not snapshot.libraries:
        l_branch.add("[dim](none)[/dim]")
    for lib in snapshot.libraries:
        l_branch.add(f"[yellow]{lib.name}[/yellow] ({lib.substance_count} substances)")

    r_branch = root.add(f"[bold]Docking Runs ({len(snapshot.docking_runs)})[/bold]")
    if not snapshot.docking_runs:
        r_branch.add("[dim](none)[/dim]")
    for r in snapshot.docking_runs:
        r_branch.add(
            f"#{r.run_id} [magenta]{r.name}[/magenta] ({r.mode}, {r.pose_count} poses)"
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


def render_prep_summary_table(
    rows: Sequence[PrepSummaryRow],
    *,
    console: Console,
) -> None:
    """Renders the prepared receptor branch summary table (Epik penalties + Prime MM-GBSA)."""
    if not rows:
        return
    tbl = Table(title="SBDD v2 Preparation Summary")
    tbl.add_column("Target", style="bold green")
    tbl.add_column("System", style="cyan")
    tbl.add_column("Ligand")
    tbl.add_column("Cofactors")
    tbl.add_column("Epik Pen", justify="right")
    tbl.add_column("Pop %", justify="right")
    tbl.add_column("Prime dG", justify="right")
    tbl.add_column("Strain", justify="right")
    tbl.add_column("Total dG", justify="right", style="bold")
    for r in rows:
        tbl.add_row(
            r.target,
            r.system,
            r.ligand_desc,
            r.cofactors_desc,
            f"{r.epik_penalty:.2f}" if r.epik_penalty is not None else "-",
            f"{r.epik_pop_pct:.1f}%" if r.epik_pop_pct is not None else "-",
            f"{r.prime_dg:.2f}" if r.prime_dg is not None else "-",
            f"{r.prime_strain:.2f}" if r.prime_strain is not None else "-",
            f"{r.prime_total_dg:.2f}" if r.prime_total_dg is not None else "-",
        )
    console.print(tbl)


_RMSD_EXCELLENT_THRESHOLD: float = 2.0
_RMSD_ACCEPTABLE_THRESHOLD: float = 3.0


def _format_colored_rmsd(val: float | None) -> str:
    if val is None:
        return "-"
    if val < _RMSD_EXCELLENT_THRESHOLD:
        return f"[green]{val:.3f}[/green]"
    if val <= _RMSD_ACCEPTABLE_THRESHOLD:
        return f"[yellow]{val:.3f}[/yellow]"
    return f"[red]{val:.3f}[/red]"


def render_docking_table(
    rows: Sequence[DockingTableRow],
    *,
    title: str = "Docking Results (Uni-Dock)",
    console: Console | None = None,
) -> None:
    """Renders ranked screening or redocking top-1 table sorted by physical Vina energy."""
    out = console if console is not None else Console()
    if not rows:
        out.print("[yellow]No docking results found.[/yellow]")
        return
    table = Table(title=title, show_lines=False)
    table.add_column("Run", style="dim")
    table.add_column("Target", style="bold cyan")
    table.add_column("Frame", style="bold")
    table.add_column("Ligand", style="green")
    table.add_column("Best Mode", justify="center")
    table.add_column("Vina (kcal/mol)", justify="right", style="bold magenta")
    table.add_column("In-Situ RMSD (A)", justify="right")
    table.add_column("Hash", style="dim")
    for r in rows:
        table.add_row(
            r.run_name,
            r.target_name,
            r.frame_name,
            r.substance_name,
            f"#{r.best_mode_index}/{r.n_modes}",
            f"{r.best_vina_affinity:.3f}",
            _format_colored_rmsd(r.insitu_rmsd),
            r.param_hash[:12],
        )
    out.print(table)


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
        if not show_all and entry.dotted_key not in CONCISE_DISPLAY_KEYS and entry.source == "default":
            continue
        src_style = "green" if entry.source.startswith("db:") else (
            "yellow" if entry.source == "project.yaml" else "dim"
        )
        table.add_row(
            entry.dotted_key,
            str(entry.value),
            f"[{src_style}]{entry.source}[/{src_style}]",
        )
    console.print(table)
