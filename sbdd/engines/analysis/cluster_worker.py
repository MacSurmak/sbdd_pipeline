"""Single-job scratch worker chaining manifold -> basins -> reports inside `$SLURM_TMPDIR`."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

from sbdd.engines.analysis.basins import ClusteringAlgorithm, run_basins
from sbdd.engines.analysis.manifold import run_manifold
from sbdd.engines.analysis.reports import render_cluster_reports


def main() -> None:
    """CLI entrypoint for `python -m sbdd.engines.analysis.cluster_worker`."""
    parser = argparse.ArgumentParser(
        description="Execute full conformational clustering (manifold + basins + reports) in scratch"
    )
    parser.add_argument("--system", required=True)
    parser.add_argument("--struct", required=True)
    parser.add_argument("--xtc", nargs="+", required=True)
    parser.add_argument("--rep_names", nargs="+", required=True)
    parser.add_argument("--ndx", default="")
    parser.add_argument("--align_group", required=True)
    parser.add_argument("--cluster_group", required=True)
    parser.add_argument("--ligand_resname", default="")
    parser.add_argument("--pocket_radius", type=float, required=True)
    parser.add_argument("--dim_reduction", choices=["pca", "tica"], required=True)
    parser.add_argument(
        "--algorithm",
        choices=["hdbscan", "hierarchical", "auto_kmeans", "kmeans"],
        required=True,
    )
    parser.add_argument("--n_clusters", type=int, required=True)
    parser.add_argument("--rmsd_cutoff", type=float, required=True)
    parser.add_argument("--min_cluster_pop_pct", type=float, required=True)
    parser.add_argument("--start_ns", type=float, required=True)
    parser.add_argument("--sample_interval_ps", type=float, required=True)
    parser.add_argument("--tica_lag_ns", type=float, required=True)
    parser.add_argument("--variance_cutoff", type=float, required=True)
    parser.add_argument("--temp_k", type=float, required=True)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    dim_red: Literal["pca", "tica"] = "pca" if args.dim_reduction == "pca" else "tica"
    algo_map: dict[str, ClusteringAlgorithm] = {
        "hdbscan": "hdbscan",
        "hierarchical": "hierarchical",
        "auto_kmeans": "auto_kmeans",
        "kmeans": "kmeans",
    }
    algo = algo_map[str(args.algorithm).lower()]

    run_manifold(
        struct_path=Path(args.struct),
        xtc_paths=[Path(x) for x in args.xtc],
        rep_names=[str(r) for r in args.rep_names],
        ndx_path=Path(args.ndx) if args.ndx else None,
        align_group=str(args.align_group),
        cluster_group=str(args.cluster_group),
        ligand_resname=str(args.ligand_resname),
        pocket_radius=float(args.pocket_radius),
        dim_reduction=dim_red,
        start_ns=float(args.start_ns),
        sample_interval_ps=float(args.sample_interval_ps),
        tica_lag_ns=float(args.tica_lag_ns),
        variance_cutoff=float(args.variance_cutoff),
        outdir=outdir,
    )

    run_basins(
        umap_path=outdir / "umap_2d.npy",
        projections_path=outdir / "projections.npy",
        coords_path=outdir / "aligned_coords.npy",
        time_map_path=outdir / "frame_time_map.json",
        algorithm=algo,
        n_clusters=int(args.n_clusters),
        rmsd_cutoff=float(args.rmsd_cutoff),
        min_cluster_fraction=None,
        min_cluster_pop_pct=float(args.min_cluster_pop_pct),
        out_json=outdir / "medoids.json",
        out_labels=outdir / "cluster_labels.npy",
    )

    render_cluster_reports(
        struct_path=Path(args.struct),
        umap_path=outdir / "umap_2d.npy",
        projections_path=outdir / "projections.npy",
        labels_path=outdir / "cluster_labels.npy",
        medoids_json_path=outdir / "medoids.json",
        time_map_path=outdir / "frame_time_map.json",
        feature_meta_path=outdir / "feature_meta.json",
        align_group=str(args.align_group),
        cluster_group=str(args.cluster_group),
        dim_reduction=dim_red,
        algorithm=algo,
        system_name=str(args.system),
        temp_k=float(args.temp_k),
        outdir=outdir,
    )


if __name__ == "__main__":
    main()
