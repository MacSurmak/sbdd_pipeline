"""Rich terminal views for v2 3NF project tree and status."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table
from rich.tree import Tree

from sbdd.db import ProjectTreeSnapshot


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
        seq_badge = "[green]FASTA[/green]" if t.has_reference_sequence else "[yellow]pending FASTA[/yellow]"
        t_node = t_branch.add(f"[bold green]{t.name}[/bold green] ({seq_badge})")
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
        r_branch.add(f"#{r.run_id} [magenta]{r.name}[/magenta] ({r.mode}, {r.pose_count} poses)")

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
