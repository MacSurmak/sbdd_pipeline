"""
=========================================================================================
MODULE: cli.views.tables
=========================================================================================
ARCHITECTURAL ROLE:
  Provides deterministic Rich table renderers for all analytical and dynamical stages
  of the SBDD pipeline:
    1. Virtual Screening campaign overview and Top-K deduplicated hits (`render_screening_tables`)
    2. 1-to-1 Redocking validation summary (`render_redocking_table`)
    3. Post-rescore Prime MM-GBSA summary (`render_rescore_table`)
    4. MD trajectory RMSD/RMSF/Contact metrics (`render_md_metrics_table`)
    5. Conformational macro-basin clustering (`render_clustering_basin_table`)
    6. Conformation-conditioned MM-PBSA stratification (`render_stratification_table`)
=========================================================================================
"""

import json
import math
from pathlib import Path
import statistics
from typing import Final
from rich.console import Console
from rich.table import Table

console: Final[Console] = Console()


def format_metric(val: float | str | None) -> str:
    """Formats a numeric metric to 2 decimal places or '-' if absent/NaN."""
    if val is None or val == "" or str(val).lower() == "nan":
        return "-"
    f_val = float(val)
    if not math.isfinite(f_val):
        return "-"
    return f"{f_val:.2f}"


def color_rmsd(val: float | None) -> str:
    """Formats an RMSD value in Angstroms with traffic-light Rich color markup."""
    if val is None or not math.isfinite(val):
        return "-"
    if val <= 2.0:
        return f"[bold green]{val:.2f}[/bold green]"
    if val <= 3.0:
        return f"[bold yellow]{val:.2f}[/bold yellow]"
    return f"[bold red]{val:.2f}[/bold red]"


def _has_row_value(
    rows: list[dict[str, float | int | str | None]], key: str
) -> bool:
    return any(key in r and r[key] is not None for r in rows)


def _primary_docking_energy(
    row: dict[str, float | int | str | None], prefer_unidock: bool
) -> float:
    if prefer_unidock:
        if "u_vina" in row and row["u_vina"] is not None:
            return float(row["u_vina"])
        if "g_score" in row and row["g_score"] is not None:
            return float(row["g_score"])
        return float("inf")
    if "g_score" in row and row["g_score"] is not None:
        return float(row["g_score"])
    if "u_vina" in row and row["u_vina"] is not None:
        return float(row["u_vina"])
    return float("inf")


def render_screening_tables(
    run_name: str,
    receptors_plan: list[dict[str, str | list[str]]],
    summary_rows: list[dict[str, float | int | str | None]],
    total_modes_saved: int,
    ranking_csv_path: Path,
) -> None:
    """
    Renders per-frame overview and Top-25 unique substances ranked strictly by
    physical docking energy (UniDock Vina ascending; GlideScore for Glide-only runs).
    Strictly suppresses all empty optional columns.
    """
    has_glide = _has_row_value(summary_rows, "g_score")
    has_unidock = _has_row_value(summary_rows, "u_vina")
    dual_engine = has_glide and has_unidock
    has_g_cnn_sc = _has_row_value(summary_rows, "g_cnn_sc")
    has_g_cnn_aff = _has_row_value(summary_rows, "g_cnn_aff")
    has_u_cnn_sc = _has_row_value(summary_rows, "u_cnn_sc")
    has_u_cnn_aff = _has_row_value(summary_rows, "u_cnn_aff")
    has_any_cnn_sc = has_g_cnn_sc or has_u_cnn_sc
    has_any_cnn_aff = has_g_cnn_aff or has_u_cnn_aff
    has_g_mmgbsa = _has_row_value(summary_rows, "g_mmgbsa")
    has_u_mmgbsa = _has_row_value(summary_rows, "u_mmgbsa")
    has_any_mmgbsa = has_g_mmgbsa or has_u_mmgbsa
    has_pair_rmsd = dual_engine and _has_row_value(summary_rows, "pair_rmsd")

    overview_table = Table(
        title=f"Virtual Screening Campaign Overview ('{run_name}')",
        show_header=True,
    )
    overview_table.add_column("Frame", style="bold cyan")
    overview_table.add_column(
        "Docked (Glide / UniDock)" if dual_engine else "Substances Docked",
        justify="center",
    )
    if has_pair_rmsd:
        overview_table.add_column(
            "dRMSD <= 2.0 A (Info)", justify="center", style="bold green"
        )
    if has_unidock:
        overview_table.add_column("UniDock Vina (Best / Median)", justify="right")
    if has_glide:
        overview_table.add_column("GlideScore (Best / Median)", justify="right")
    if has_any_cnn_sc:
        overview_table.add_column(
            "CNNscore (Best / Median)", justify="right", style="magenta"
        )
    if has_any_cnn_aff:
        overview_table.add_column("CNNaffinity (Best / Median)", justify="right")
    if has_any_mmgbsa:
        overview_table.add_column(
            "MM-GBSA (Best / Median)", justify="right", style="bold yellow"
        )

    for rec in receptors_plan:
        f_name = str(rec["name"])
        f_rows = [r for r in summary_rows if r["frame"] == f_name]
        g_vals = [float(r["g_score"]) for r in f_rows if r["g_score"] is not None]
        u_vals = [float(r["u_vina"]) for r in f_rows if r["u_vina"] is not None]
        rmsd_vals = [
            float(r["pair_rmsd"]) for r in f_rows if r["pair_rmsd"] is not None
        ]
        cnn_sc_vals = [
            float(v)
            for r in f_rows
            for v in (r["g_cnn_sc"], r["u_cnn_sc"])
            if v is not None
        ]
        cnn_aff_vals = [
            float(v)
            for r in f_rows
            for v in (r["g_cnn_aff"], r["u_cnn_aff"])
            if v is not None
        ]
        mmgbsa_vals = [
            float(v)
            for r in f_rows
            for v in (
                r["g_mmgbsa"] if "g_mmgbsa" in r else None,
                r["u_mmgbsa"] if "u_mmgbsa" in r else None,
            )
            if v is not None
        ]

        ov_cells: list[str] = [
            f_name,
            f"{len(g_vals)} / {len(u_vals)}"
            if dual_engine
            else str(len(u_vals) if has_unidock else len(g_vals)),
        ]
        if has_pair_rmsd:
            consensus_cnt = sum(1 for v in rmsd_vals if v <= 2.0)
            consensus_pct = (
                (100.0 * consensus_cnt / len(rmsd_vals)) if rmsd_vals else 0.0
            )
            ov_cells.append(
                f"{consensus_cnt}/{len(rmsd_vals)} ({consensus_pct:.1f}%)"
                if rmsd_vals
                else "-"
            )
        if has_unidock:
            ov_cells.append(
                f"{min(u_vals):.2f} / {statistics.median(u_vals):.2f}"
                if u_vals
                else "-"
            )
        if has_glide:
            ov_cells.append(
                f"{min(g_vals):.2f} / {statistics.median(g_vals):.2f}"
                if g_vals
                else "-"
            )
        if has_any_cnn_sc:
            ov_cells.append(
                f"{max(cnn_sc_vals):.2f} / {statistics.median(cnn_sc_vals):.2f}"
                if cnn_sc_vals
                else "-"
            )
        if has_any_cnn_aff:
            ov_cells.append(
                f"{max(cnn_aff_vals):.2f} / {statistics.median(cnn_aff_vals):.2f}"
                if cnn_aff_vals
                else "-"
            )
        if has_any_mmgbsa:
            ov_cells.append(
                f"{min(mmgbsa_vals):.2f} / {statistics.median(mmgbsa_vals):.2f}"
                if mmgbsa_vals
                else "-"
            )
        overview_table.add_row(*ov_cells)

    best_by_title: dict[str, dict[str, float | int | str | None]] = {}
    for r in summary_rows:
        t_str = str(r["title"])
        e_val = _primary_docking_energy(r, prefer_unidock=has_unidock)
        if t_str not in best_by_title:
            best_by_title[t_str] = r
        else:
            prev_e = _primary_docking_energy(
                best_by_title[t_str], prefer_unidock=has_unidock
            )
            if e_val < prev_e:
                best_by_title[t_str] = r

    dedup_rows = sorted(
        list(best_by_title.values()),
        key=lambda x: _primary_docking_energy(x, prefer_unidock=has_unidock),
    )

    top_k = min(25, len(dedup_rows))
    top_rows = dedup_rows[:top_k]

    top_has_u_cnn_sc = _has_row_value(top_rows, "u_cnn_sc")
    top_has_u_cnn_aff = _has_row_value(top_rows, "u_cnn_aff")
    top_has_u_mmgbsa = _has_row_value(top_rows, "u_mmgbsa")
    top_has_g_cnn_sc = _has_row_value(top_rows, "g_cnn_sc")
    top_has_g_cnn_aff = _has_row_value(top_rows, "g_cnn_aff")
    top_has_g_mmgbsa = _has_row_value(top_rows, "g_mmgbsa")
    top_has_rmsd = dual_engine and _has_row_value(top_rows, "pair_rmsd")

    table = Table(
        title=f"Top-{top_k} Unique Substances in Best Frame (Total DB Modes: {total_modes_saved})",
        show_header=True,
    )
    table.add_column("Rank", justify="right", style="bold")
    table.add_column("Best Frame", style="cyan")
    table.add_column("Substance", style="bold")

    if has_unidock:
        table.add_column("UniDock Vina (kcal/mol)", justify="right", style="bold green")
        if top_has_u_cnn_sc:
            table.add_column(
                "UniDock CNNscore" if dual_engine else "CNNscore",
                justify="right",
                style="magenta",
            )
        if top_has_u_cnn_aff:
            table.add_column(
                "UniDock CNNaffinity" if dual_engine else "CNNaffinity (pKd)",
                justify="right",
            )
        if top_has_u_mmgbsa:
            table.add_column(
                "UniDock MM-GBSA" if dual_engine else "MM-GBSA (kcal/mol)",
                justify="right",
                style="bold yellow",
            )
    if has_glide:
        table.add_column("GlideScore (kcal/mol)", justify="right")
        if top_has_g_cnn_sc:
            table.add_column(
                "Glide CNNscore" if dual_engine else "CNNscore",
                justify="right",
                style="magenta",
            )
        if top_has_g_cnn_aff:
            table.add_column(
                "Glide CNNaffinity" if dual_engine else "CNNaffinity (pKd)",
                justify="right",
            )
        if top_has_g_mmgbsa:
            table.add_column(
                "Glide MM-GBSA" if dual_engine else "MM-GBSA (kcal/mol)",
                justify="right",
                style="bold yellow",
            )
    if top_has_rmsd:
        table.add_column("dRMSD (A)", justify="center")

    for rank_idx, r in enumerate(top_rows, start=1):
        row_cells = [str(rank_idx), str(r["frame"]), str(r["title"])]
        if has_unidock:
            row_cells.append(format_metric(r["u_vina"]))
            if top_has_u_cnn_sc:
                row_cells.append(format_metric(r["u_cnn_sc"]))
            if top_has_u_cnn_aff:
                row_cells.append(format_metric(r["u_cnn_aff"]))
            if top_has_u_mmgbsa:
                row_cells.append(
                    format_metric(r["u_mmgbsa"] if "u_mmgbsa" in r else None)
                )
        if has_glide:
            row_cells.append(format_metric(r["g_score"]))
            if top_has_g_cnn_sc:
                row_cells.append(format_metric(r["g_cnn_sc"]))
            if top_has_g_cnn_aff:
                row_cells.append(format_metric(r["g_cnn_aff"]))
            if top_has_g_mmgbsa:
                row_cells.append(
                    format_metric(r["g_mmgbsa"] if "g_mmgbsa" in r else None)
                )
        if top_has_rmsd:
            pair_rmsd_val = (
                float(r["pair_rmsd"]) if r["pair_rmsd"] is not None else None
            )
            row_cells.append(color_rmsd(pair_rmsd_val))
        table.add_row(*row_cells)

    console.print(
        f"\n[bold green]✓ Virtual Screening Run '{run_name}' saved to 3NF DB ({total_modes_saved} records across {len(summary_rows)} pair(s), 0 Systems spammed).[/bold green]\n"
    )
    console.print(overview_table)
    console.print()
    console.print(table)
    console.print(
        f"\n[dim]Full ranked table ({len(summary_rows)} rows): {ranking_csv_path}[/dim]"
    )


def render_redocking_table(
    run_name: str,
    summary_rows: list[dict[str, float | int | str | None]],
    total_modes_saved: int,
) -> None:
    """
    Renders the 1-to-1 redocking validation table with In-Situ RMSD verdicts.
    Strictly suppresses any empty optional columns (Glide, CNN, MM-GBSA, dRMSD).
    """
    has_glide = _has_row_value(summary_rows, "g_score")
    has_unidock = _has_row_value(summary_rows, "u_vina")
    dual_engine = has_glide and has_unidock
    has_g_cnn = _has_row_value(summary_rows, "g_cnn_aff") or _has_row_value(
        summary_rows, "g_cnn_sc"
    )
    has_u_cnn = _has_row_value(summary_rows, "u_cnn_aff") or _has_row_value(
        summary_rows, "u_cnn_sc"
    )
    has_g_mmgbsa = _has_row_value(summary_rows, "g_mmgbsa")
    has_u_mmgbsa = _has_row_value(summary_rows, "u_mmgbsa")
    has_pair_rmsd = dual_engine and _has_row_value(summary_rows, "pair_rmsd")

    table = Table(
        title=f"Redocking Validation Run '{run_name}' Summary (Best In-Situ RMSD Poses | Total Modes in DB: {total_modes_saved})",
        show_header=True,
    )
    table.add_column("Frame", style="cyan")
    table.add_column("Native Ligand", style="bold")
    if has_unidock:
        table.add_column("UniDock Best Mode", justify="center")
        table.add_column("UniDock Vina", justify="right")
        if has_u_cnn:
            table.add_column("UniDock CNNaff (p)", justify="right")
        if has_u_mmgbsa:
            table.add_column("UniDock MM-GBSA", justify="right", style="bold yellow")
        table.add_column("UniDock Ref RMSD (A)", justify="center")
    if has_glide:
        table.add_column("Glide Best Mode", justify="center")
        table.add_column("Glide Score", justify="right")
        if has_g_cnn:
            table.add_column("Glide CNNaff (p)", justify="right")
        if has_g_mmgbsa:
            table.add_column("Glide MM-GBSA", justify="right", style="bold yellow")
        table.add_column("Glide Ref RMSD (A)", justify="center")
    if has_pair_rmsd:
        table.add_column("G<->U dRMSD (A)", justify="center")
    table.add_column("Verdict", justify="center")

    for r in summary_rows:
        g_mode_str = f"#{r['g_mode']}/{r['n_glide']}" if r["g_mode"] else "-"
        u_mode_str = f"#{r['u_mode']}/{r['n_unidock']}" if r["u_mode"] else "-"
        g_cnn_str = (
            f"{float(r['g_cnn_aff']):.2f} ({float(r['g_cnn_sc']):.2f})"
            if (r["g_cnn_aff"] is not None and r["g_cnn_sc"] is not None)
            else format_metric(r["g_cnn_aff"])
        )
        u_cnn_str = (
            f"{float(r['u_cnn_aff']):.2f} ({float(r['u_cnn_sc']):.2f})"
            if (r["u_cnn_aff"] is not None and r["u_cnn_sc"] is not None)
            else format_metric(r["u_cnn_aff"])
        )

        vg = float(r["g_rmsd"]) if r["g_rmsd"] is not None else None
        vu = float(r["u_rmsd"]) if r["u_rmsd"] is not None else None
        best_r = min(
            vg if vg is not None else float("inf"),
            vu if vu is not None else float("inf"),
        )
        if best_r <= 2.0:
            verdict = "[bold green]✓ SUCCESS[/bold green]"
        elif math.isfinite(best_r):
            verdict = "[bold yellow]DRIFT[/bold yellow]"
        else:
            verdict = "[dim]-[/dim]"

        row_cells = [
            str(r["frame"]),
            str(r["title"]),
        ]
        if has_unidock:
            row_cells.extend([u_mode_str, format_metric(r["u_vina"])])
            if has_u_cnn:
                row_cells.append(u_cnn_str)
            if has_u_mmgbsa:
                row_cells.append(
                    format_metric(r["u_mmgbsa"] if "u_mmgbsa" in r else None)
                )
            row_cells.append(color_rmsd(vu))
        if has_glide:
            row_cells.extend([g_mode_str, format_metric(r["g_score"])])
            if has_g_cnn:
                row_cells.append(g_cnn_str)
            if has_g_mmgbsa:
                row_cells.append(
                    format_metric(r["g_mmgbsa"] if "g_mmgbsa" in r else None)
                )
            row_cells.append(color_rmsd(vg))
        if has_pair_rmsd:
            pair_rmsd_val = (
                float(r["pair_rmsd"]) if r["pair_rmsd"] is not None else None
            )
            row_cells.append(color_rmsd(pair_rmsd_val))
        row_cells.append(verdict)
        table.add_row(*row_cells)

    console.print(
        f"\n[bold green]✓ Redocking Run '{run_name}' saved to 3NF DB ({total_modes_saved} modes across {len(summary_rows)} frame(s), 0 Systems spammed).[/bold green]\n"
    )
    console.print(table)


def render_md_metrics_table(
    plan_list: list[dict[str, str | int | list[str]]], cwd: Path
) -> None:
    """Renders MD trajectory stability metrics, hiding any empty columns."""
    parsed_rows: list[tuple[str, str, str, str, str]] = []

    for item in plan_list:
        metrics_dir = Path(str(item["metrics_dir"]))
        summary_f = metrics_dir / "md_metrics_summary.json"
        plot_f = metrics_dir / "rmsd_plot.png"
        if summary_f.exists():
            data = json.loads(summary_f.read_text(encoding="utf-8"))
            p_mean = (
                str(data["Prot_BB_RMSD_Mean_A"])
                if "Prot_BB_RMSD_Mean_A" in data
                else "-"
            )
            p_std = (
                str(data["Prot_BB_RMSD_Std_A"])
                if "Prot_BB_RMSD_Std_A" in data
                else "-"
            )
            prot_str = f"{p_mean} +- {p_std}" if p_mean != "-" else "-"

            lig_str = ""
            cof_strs: list[str] = []
            mols_dict = (
                data["Molecules"]
                if ("Molecules" in data and isinstance(data["Molecules"], dict))
                else {}
            )
            for m_key, m_val in mols_dict.items():
                if not isinstance(m_val, dict):
                    continue
                mean_v = str(m_val["Mean_A"]) if "Mean_A" in m_val else "-"
                std_v = str(m_val["Std_A"]) if "Std_A" in m_val else "-"
                if m_key.startswith("Lig_"):
                    lig_str = f"{mean_v} +- {std_v}"
                elif m_key.startswith("Cofactor_"):
                    c_name = m_key.replace("Cofactor_", "").replace("_RMSD_A", "")
                    cof_strs.append(f"{c_name}: {mean_v}")

            cof_display = ", ".join(cof_strs)
            if plot_f.exists():
                rel_plot = (
                    str(plot_f.relative_to(cwd))
                    if plot_f.is_relative_to(cwd)
                    else str(plot_f)
                )
            else:
                rel_plot = ""
            parsed_rows.append(
                (str(item["name"]), prot_str, lig_str, cof_display, rel_plot)
            )

    if not parsed_rows:
        return

    has_lig = any(r[2] != "" for r in parsed_rows)
    has_cof = any(r[3] != "" for r in parsed_rows)
    has_plot = any(r[4] != "" for r in parsed_rows)

    table = Table(title="Molecular Dynamics Trajectory Metrics", show_header=True)
    table.add_column("Trajectory", style="cyan")
    table.add_column("Prot BB RMSD (A)", justify="center")
    if has_lig:
        table.add_column("Ligand RMSD (A)", justify="center", style="green")
    if has_cof:
        table.add_column("Cofactors RMSD (A)", justify="center", style="yellow")
    if has_plot:
        table.add_column("Plot Deliverable", style="dim")

    for name_s, prot_s, lig_s, cof_s, plot_s in parsed_rows:
        cells = [name_s, prot_s]
        if has_lig:
            cells.append(lig_s if lig_s else "-")
        if has_cof:
            cells.append(cof_s if cof_s else "-")
        if has_plot:
            cells.append(plot_s if plot_s else "-")
        table.add_row(*cells)

    console.print(table)


def render_clustering_basin_table(
    sys_name: str,
    eff_align: str,
    eff_cluster: str,
    eff_min_pop: float,
    basins: list[dict[str, int | float | str | list[float] | dict[str, int]]],
    html_report_path: Path,
    pml_session_path: Path,
) -> list[int]:
    """
    Renders the conformational macro-basin summary table and links to interactive
    Plotly HTML and portable PyMOL sessions. Returns the list of recommended basin ranks.
    """
    table = Table(
        title=f"Conformational Macro-Basins: {sys_name} [Align: {eff_align}, Features: {eff_cluster}]",
        show_header=True,
    )
    table.add_column("Selection", justify="center")
    table.add_column("Rank", style="bold cyan", justify="center")
    table.add_column("Population (%)", justify="right")
    table.add_column("Frame / Time (ns)", justify="center")
    table.add_column("Source Replicate", justify="center")
    table.add_column("Compactness (A)", justify="right")
    table.add_column("Recommendation Verdict", justify="left")

    recommended_ranks: list[int] = []
    for b in basins:
        rank = int(str(b["rank"]))
        pop = float(str(b["population_pct"]))
        m_frame = int(str(b["medoid_frame"]))
        m_time = float(str(b["medoid_time_ns"]))
        m_rep = str(b["medoid_replicate"])
        spread = float(str(b["compactness_spread"]))
        is_rec = pop >= float(eff_min_pop)

        if is_rec:
            recommended_ranks.append(rank)
            sel_box = "[bold green][✓][/bold green]"
            verdict = (
                "[bold green]Recommended (Major Basin)[/bold green]"
                if rank == 1
                else "[green]Recommended[/green]"
            )
        else:
            sel_box = "[dim][ ][/dim]"
            verdict = f"[dim]Low population (< {eff_min_pop}%)[/dim]"

        table.add_row(
            sel_box,
            f"#{rank}",
            f"{pop:.1f}%",
            f"{m_frame} ({m_time:.1f} ns)",
            m_rep,
            f"{spread:.2f} A",
            verdict,
        )

    if not recommended_ranks and basins:
        recommended_ranks.append(1)

    console.print(table)
    console.print(
        f"[bold cyan]Interactive Landscape (FES):[/bold cyan] {html_report_path}"
    )
    console.print(
        f"[bold cyan]Portable PyMOL 3D Session:[/bold cyan] pymol {pml_session_path}\n"
    )
    return recommended_ranks


def render_stratification_table(
    sys_name: str,
    clustering_name: str,
    eq_mean: float,
    eq_sem: float,
    eq_samples: int,
    total_samples: int,
    clusters_list: list[dict[str, int | float | str | None]],
    out_plot: Path,
    out_ts: Path,
) -> None:
    """Renders the conformation-conditioned free energy stratification table."""
    table = Table(
        title=f"Conformation-Conditioned Free Energy Stratification: {clustering_name}",
        show_header=True,
    )
    table.add_column("Basin", style="bold cyan", justify="center")
    table.add_column("Plateau Pts", justify="right")
    table.add_column("Total Pts", justify="right")
    table.add_column("Population", justify="right")
    table.add_column("dG Mean +- SEM (kcal/mol)", style="bold green", justify="center")
    table.add_column("Std Dev (kcal/mol)", justify="right")

    for c_info in clusters_list:
        if c_info["delta_g_mean"] is None:
            dg_cell = "[dim]transient (excluded)[/dim]"
            std_cell = "-"
        else:
            dg_cell = f"{float(str(c_info['delta_g_mean'])):.2f} +- {float(str(c_info['delta_g_sem'])):.2f}"
            std_cell = f"{float(str(c_info['delta_g_std'])):.2f}"
        table.add_row(
            f"Basin #{int(str(c_info['cluster_id']))}",
            str(int(str(c_info["plateau_samples"]))),
            str(int(str(c_info["total_samples"]))),
            f"{float(str(c_info['population_fraction'])) * 100.0:.1f}%",
            dg_cell,
            std_cell,
        )

    console.print(table)
    console.print(
        f"===========================================================================\n"
        f" [bold magenta]{sys_name} (Equilibrium dG_eq):[/bold magenta] "
        f"[bold green]{eq_mean:.2f} +- {eq_sem:.2f} kcal/mol[/bold green] "
        f"[dim]({eq_samples}/{total_samples} equilibrium frames)[/dim]\n"
        f"==========================================================================="
    )
    console.print(f"[dim]Plot:[/dim] {out_plot}")
    console.print(f"[dim]Timeseries:[/dim] {out_ts}\n")


def render_prep_summary_table(
    prep_rows: list[dict[str, str | int | float | None]],
) -> None:
    """Renders post-preparation summary table, strictly suppressing empty optional columns."""
    if not prep_rows:
        return

    has_cofs = any(
        r["cofactors_desc"] is not None and str(r["cofactors_desc"]).strip() not in ("", "-")
        for r in prep_rows
    )
    has_epik = _has_row_value(prep_rows, "epik_penalty")
    has_prime_dg = _has_row_value(prep_rows, "prime_dg")
    has_prime_strain = _has_row_value(prep_rows, "prime_strain")
    has_prime_total = _has_row_value(prep_rows, "prime_total_dg")

    table = Table(
        title="Prepared Systems Summary",
        show_header=True,
    )
    table.add_column("Target", style="magenta")
    table.add_column("System", style="bold cyan")
    table.add_column("Ligand (State / q)", style="bold")
    if has_cofs:
        table.add_column("Cofactors", style="yellow")
    if has_epik:
        table.add_column("Epik Pen (Pop %)", justify="right")
    if has_prime_dg:
        table.add_column("Prime dG_bind", justify="right", style="bold green")
    if has_prime_strain:
        table.add_column("Lig Strain", justify="right")
    if has_prime_total:
        table.add_column("Total dG (Bind+Epik)", justify="right", style="bold magenta")

    for r in prep_rows:
        cells: list[str] = [
            str(r["target"]),
            str(r["system"]),
            str(r["ligand_desc"]),
        ]
        if has_cofs:
            cells.append(str(r["cofactors_desc"]))
        if has_epik:
            pen_v = r["epik_penalty"]
            pop_v = r["epik_pop_pct"]
            if pen_v is not None and pop_v is not None:
                cells.append(f"+{float(pen_v):.2f} ({float(pop_v):.1f}%)")
            elif pen_v is not None:
                cells.append(f"+{float(pen_v):.2f}")
            else:
                cells.append("-")
        if has_prime_dg:
            cells.append(format_metric(r["prime_dg"]))
        if has_prime_strain:
            cells.append(format_metric(r["prime_strain"]))
        if has_prime_total:
            cells.append(format_metric(r["prime_total_dg"]))
        table.add_row(*cells)

    console.print()
    console.print(table)
    console.print()
