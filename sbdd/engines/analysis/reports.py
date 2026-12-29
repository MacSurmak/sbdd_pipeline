"""Thermodynamic 2D Boltzmann FES, static PNG landscape, interactive HTML, and PyMOL session."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import shutil
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy.ndimage import gaussian_filter

from sbdd.domain.chem.constants import BOLTZMANN_KCAL_MOL_K
from sbdd.engines.analysis.basins import BasinStatPayload
from sbdd.engines.analysis.manifold import FeatureMetaPayload, FrameTimeEntry

_FES_BINS: Final[int] = 80
_FES_GAUSSIAN_SIGMA: Final[float] = 1.0
_FES_EMPTY_PROB_CUTOFF: Final[float] = 1e-4
_CONTOUR_LEVELS: Final[int] = 18
_MAX_HTML_POINTS: Final[int] = 10000
_MIN_PROJ_COLS: Final[int] = 2

_BASIN_PALETTE: Final[tuple[str, ...]] = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
)


class ClustersManifestPayload(BaseModel):
    """Canonical validated manifest emitted by the conformational clustering pipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    system: str = Field(min_length=1)
    n_frames: int = Field(ge=1)
    n_clusters: int = Field(ge=1)
    align_group: str = Field(min_length=1)
    cluster_group: str = Field(min_length=1)
    dim_reduction: str = Field(min_length=1)
    algorithm: str = Field(min_length=1)
    html_report: str = Field(min_length=1)
    png_overview: str = Field(min_length=1)
    pymol_session: str = Field(min_length=1)
    basins: tuple[BasinStatPayload, ...]
    feature_metadata: FeatureMetaPayload


def compute_fes_2d(
    c1: NDArray[np.float64],
    c2: NDArray[np.float64],
    temp_k: float,
    bins: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Computes physical `dG(x, y) = -k_B * T * ln(P(x, y) / P_max)` in kcal/mol.
    Strictly masks unvisited phase space as `NaN` to avoid artificial energy plateaus.
    """
    hist, xedges, yedges = np.histogram2d(c1, c2, bins=bins, density=True)
    hist_t = hist.T

    smoothed_hist = np.asarray(
        gaussian_filter(hist_t, sigma=_FES_GAUSSIAN_SIGMA), dtype=np.float64
    )
    max_val = float(np.max(smoothed_hist))
    if max_val <= 0.0:
        raise ValueError("FATAL: Maximum probability density for FES is zero!")

    prob = smoothed_hist / max_val
    empty_mask = prob < _FES_EMPTY_PROB_CUTOFF
    prob_clean = np.where(empty_mask, np.nan, prob)

    with np.errstate(invalid="ignore"):
        dg = -BOLTZMANN_KCAL_MOL_K * temp_k * np.log(prob_clean)
        dg = dg - float(np.nanmin(dg))

    xc = 0.5 * (xedges[:-1] + xedges[1:])
    yc = 0.5 * (yedges[:-1] + yedges[1:])
    return (
        np.asarray(xc, dtype=np.float64),
        np.asarray(yc, dtype=np.float64),
        np.asarray(dg, dtype=np.float64),
    )


def _render_static_landscape_png(
    *,
    umap_2d: NDArray[np.float64],
    proj: NDArray[np.float64],
    labels: NDArray[np.int64],
    medoids: list[BasinStatPayload],
    time_map: list[FrameTimeEntry],
    temp_k: float,
    png_path: Path,
) -> None:
    u_xc, u_yc, u_dg = compute_fes_2d(umap_2d[:, 0], umap_2d[:, 1], temp_k, _FES_BINS)
    p_xc, p_yc, p_dg = compute_fes_2d(proj[:, 0], proj[:, 1], temp_k, _FES_BINS)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=250)

    ax1 = axes[0, 0]
    cp1 = ax1.contourf(u_xc, u_yc, u_dg, levels=_CONTOUR_LEVELS, cmap="viridis")
    cbar1 = fig.colorbar(cp1, ax=ax1)
    cbar1.set_label("dG (kcal/mol)")
    for m in medoids:
        f_idx = m.medoid_frame
        ax1.scatter(
            umap_2d[f_idx, 0],
            umap_2d[f_idx, 1],
            marker="*",
            s=180,
            color="red",
            edgecolors="black",
            zorder=5,
        )
        ax1.text(
            umap_2d[f_idx, 0] + 0.2,
            umap_2d[f_idx, 1] + 0.2,
            f"#{m.rank} ({m.population_pct}%)",
            color="white",
            fontweight="bold",
            fontsize=9,
        )
    ax1.set_title("1. Free Energy Surface dG on UMAP (kcal/mol)", fontweight="bold")
    ax1.set_xlabel("UMAP 1")
    ax1.set_ylabel("UMAP 2")

    ax2 = axes[0, 1]
    for m in medoids:
        mask = labels == m.raw_cluster_id
        col = _BASIN_PALETTE[(m.rank - 1) % len(_BASIN_PALETTE)]
        ax2.scatter(
            umap_2d[mask, 0],
            umap_2d[mask, 1],
            s=3,
            alpha=0.5,
            color=col,
            label=f"Basin #{m.rank} ({m.population_pct}%)",
        )
    ax2.set_title(f"2. Partitioned Macro-Basins (K={len(medoids)})", fontweight="bold")
    ax2.set_xlabel("UMAP 1")
    ax2.set_ylabel("UMAP 2")
    ax2.legend(markerscale=4, frameon=True)

    ax3 = axes[1, 0]
    cp3 = ax3.contourf(p_xc, p_yc, p_dg, levels=_CONTOUR_LEVELS, cmap="viridis")
    cbar3 = fig.colorbar(cp3, ax=ax3)
    cbar3.set_label("dG (kcal/mol)")
    for m in medoids:
        f_idx = m.medoid_frame
        ax3.scatter(
            proj[f_idx, 0],
            proj[f_idx, 1],
            marker="*",
            s=180,
            color="red",
            edgecolors="black",
            zorder=5,
        )
        ax3.text(
            proj[f_idx, 0] + 0.8,
            proj[f_idx, 1] + 0.8,
            f"#{m.rank}",
            color="white",
            fontweight="bold",
            fontsize=9,
        )
    ax3.set_title("3. Free Energy Surface dG on Component Space", fontweight="bold")
    ax3.set_xlabel("Component 1")
    ax3.set_ylabel("Component 2")

    ax4 = axes[1, 1]
    unique_reps = sorted({entry.replicate for entry in time_map})
    bottom_vals = np.zeros(len(medoids), dtype=np.float64)
    for rep in unique_reps:
        counts = [int(m.replicate_breakdown.get(rep, 0)) for m in medoids]
        ax4.bar(
            [f"Basin #{m.rank}" for m in medoids],
            counts,
            bottom=bottom_vals,
            label=rep,
            width=0.5,
        )
        bottom_vals += np.asarray(counts, dtype=np.float64)
    ax4.set_title("4. Replicate Breakdown per Basin", fontweight="bold")
    ax4.set_ylabel("Frame Count")
    ax4.legend(frameon=True)

    fig.subplots_adjust(hspace=0.3, wspace=0.3)
    plt.savefig(png_path)
    plt.close(fig)


def _render_interactive_html(
    *,
    umap_2d: NDArray[np.float64],
    proj: NDArray[np.float64],
    labels: NDArray[np.int64],
    medoids: list[BasinStatPayload],
    html_path: Path,
) -> None:
    go = importlib.import_module("plotly.graph_objects")
    subplots_mod = importlib.import_module("plotly.subplots")

    n_frames = int(umap_2d.shape[0])
    step = max(1, n_frames // _MAX_HTML_POINTS)
    sub = slice(0, n_frames, step)

    fig_html = subplots_mod.make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "UMAP Basins & Energy Medoids",
            "Component Representation of Basins",
        ),
    )
    for m in medoids:
        mask = labels == m.raw_cluster_id
        sub_mask = mask[sub]
        col = _BASIN_PALETTE[(m.rank - 1) % len(_BASIN_PALETTE)]
        fig_html.add_trace(
            go.Scatter(
                x=umap_2d[sub][sub_mask, 0],
                y=umap_2d[sub][sub_mask, 1],
                mode="markers",
                name=f"Basin #{m.rank} ({m.population_pct}%)",
                marker={"size": 3, "color": col, "opacity": 0.6},
            ),
            row=1,
            col=1,
        )
        fig_html.add_trace(
            go.Scatter(
                x=proj[sub][sub_mask, 0],
                y=proj[sub][sub_mask, 1],
                mode="markers",
                name=f"Basin #{m.rank} ({m.population_pct}%)",
                marker={"size": 3, "color": col, "opacity": 0.6},
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    for m in medoids:
        f_idx = m.medoid_frame
        star_marker = {
            "size": 14,
            "color": "red",
            "symbol": "star",
            "line": {"color": "black", "width": 1.5},
        }
        fig_html.add_trace(
            go.Scatter(
                x=[umap_2d[f_idx, 0]],
                y=[umap_2d[f_idx, 1]],
                mode="markers+text",
                text=[f"#{m.rank}"],
                textposition="top center",
                marker=star_marker,
                name=f"Medoid #{m.rank}",
            ),
            row=1,
            col=1,
        )
        fig_html.add_trace(
            go.Scatter(
                x=[proj[f_idx, 0]],
                y=[proj[f_idx, 1]],
                mode="markers+text",
                text=[f"#{m.rank}"],
                textposition="top center",
                marker=star_marker,
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig_html.update_layout(
        height=650,
        width=1300,
        template="plotly_dark",
        title_text="Conformational Macro-Basin Landscape Dashboard",
    )
    fig_html.write_html(str(html_path))


def _write_pymol_session(medoids: list[BasinStatPayload], pml_path: Path) -> None:
    pml_lines = [
        "# PyMOL Reference Inspection Session (Portable)",
        "# Run 'sbdd extract-medoids --clustering <name>' to materialize 3D medoid PDB/MAE frames.",
        "reinitialize",
        "load reference.pdb, reference_pdb",
        "color gray70, reference_pdb",
        "show cartoon, reference_pdb",
        "show sticks, reference_pdb and not protein and not (resname HOH or resname TIP3 or resname WAT)",
        "",
    ]
    for m in medoids:
        pml_lines.append(
            f"# Basin #{m.rank}: pop={m.population_pct:.1f}%, "
            f"medoid={m.medoid_replicate} @ {m.medoid_time_ns:.2f} ns, spread={m.compactness_spread:.2f} A"
        )
    pml_lines.extend(["zoom reference_pdb, buffer=5.0", "util.cnc"])
    pml_path.write_text("\n".join(pml_lines) + "\n", encoding="utf-8")


def render_cluster_reports(
    *,
    struct_path: Path,
    umap_path: Path,
    projections_path: Path,
    labels_path: Path,
    medoids_json_path: Path,
    time_map_path: Path,
    feature_meta_path: Path,
    align_group: str,
    cluster_group: str,
    dim_reduction: str,
    algorithm: str,
    system_name: str,
    temp_k: float,
    outdir: Path,
) -> ClustersManifestPayload:
    """Generates PNG landscape, Plotly HTML dashboard, PyMOL script, and manifest JSON."""
    out_resolved = outdir.resolve()
    out_resolved.mkdir(parents=True, exist_ok=True)

    feat_meta = FeatureMetaPayload.model_validate_json(
        feature_meta_path.resolve().read_text(encoding="utf-8")
    )
    umap_2d = np.asarray(np.load(umap_path.resolve()), dtype=np.float64)
    proj = np.asarray(np.load(projections_path.resolve()), dtype=np.float64)
    labels = np.asarray(np.load(labels_path.resolve()), dtype=np.int64)
    if proj.ndim != _MIN_PROJ_COLS or proj.shape[1] < _MIN_PROJ_COLS:
        raise ValueError(
            f"FATAL: Projection matrix in {projections_path} must have at least 2 components, "
            f"got shape {proj.shape}!"
        )

    raw_medoids = json.loads(medoids_json_path.resolve().read_text(encoding="utf-8"))
    medoids = [BasinStatPayload.model_validate(item) for item in raw_medoids]
    raw_time_map = json.loads(time_map_path.resolve().read_text(encoding="utf-8"))
    time_map = [FrameTimeEntry.model_validate(item) for item in raw_time_map]

    ref_pdb = out_resolved / "reference.pdb"
    if struct_path.resolve() != ref_pdb:
        shutil.copy2(struct_path.resolve(), ref_pdb)

    png_path = out_resolved / "macro_clustering_landscape.png"
    _render_static_landscape_png(
        umap_2d=umap_2d,
        proj=proj,
        labels=labels,
        medoids=medoids,
        time_map=time_map,
        temp_k=temp_k,
        png_path=png_path,
    )

    html_path = out_resolved / "macro_clustering_interactive.html"
    _render_interactive_html(
        umap_2d=umap_2d,
        proj=proj,
        labels=labels,
        medoids=medoids,
        html_path=html_path,
    )

    pml_path = out_resolved / "inspect_clusters.pml"
    _write_pymol_session(medoids, pml_path)

    manifest = ClustersManifestPayload(
        system=system_name,
        n_frames=int(umap_2d.shape[0]),
        n_clusters=len(medoids),
        align_group=align_group,
        cluster_group=cluster_group,
        dim_reduction=dim_reduction,
        algorithm=algorithm,
        html_report=html_path.name,
        png_overview=png_path.name,
        pymol_session=pml_path.name,
        basins=tuple(medoids),
        feature_metadata=feat_meta,
    )
    (out_resolved / "clusters_manifest.json").write_text(
        manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    """CLI entrypoint for `python -m sbdd.engines.analysis.reports`."""
    parser = argparse.ArgumentParser(
        description="Render thermodynamic reports and portable PyMOL sessions"
    )
    parser.add_argument("--struct", required=True)
    parser.add_argument("--umap", required=True)
    parser.add_argument("--projections", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--medoids_json", required=True)
    parser.add_argument("--time_map", required=True)
    parser.add_argument("--feature_meta", required=True)
    parser.add_argument("--align_group", required=True)
    parser.add_argument("--cluster_group", required=True)
    parser.add_argument("--dim_reduction", required=True)
    parser.add_argument("--algorithm", required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--temp_k", type=float, required=True)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    render_cluster_reports(
        struct_path=Path(args.struct),
        umap_path=Path(args.umap),
        projections_path=Path(args.projections),
        labels_path=Path(args.labels),
        medoids_json_path=Path(args.medoids_json),
        time_map_path=Path(args.time_map),
        feature_meta_path=Path(args.feature_meta),
        align_group=str(args.align_group),
        cluster_group=str(args.cluster_group),
        dim_reduction=str(args.dim_reduction),
        algorithm=str(args.algorithm),
        system_name=str(args.system),
        temp_k=float(args.temp_k),
        outdir=Path(args.outdir),
    )


if __name__ == "__main__":
    main()
