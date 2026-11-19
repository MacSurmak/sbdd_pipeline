#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.analysis.basins
=========================================================================================
ARCHITECTURAL ROLE:
  Atomic Stage 2 of Conformational Clustering: partitions the top-k TICA/PCA phase space
  into conformational macro-basins (`hdbscan`, `hierarchical`, `auto_kmeans`, `kmeans`)
  with 0% artificial noise discard and identifies the exact physical Fréchet medoid
  frame for each basin in O(N) memory.
=========================================================================================
"""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, HDBSCAN, KMeans
from sklearn.metrics import silhouette_score


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Partition trajectory phase space into macro-basins and identify medoids"
    )
    parser.add_argument("--umap", required=True)
    parser.add_argument("--projections", required=True)
    parser.add_argument("--coords", required=True)
    parser.add_argument("--time_map", required=True)
    parser.add_argument(
        "--algorithm",
        required=True,
        choices=["hdbscan", "hierarchical", "auto_kmeans", "kmeans"],
    )
    parser.add_argument("--n_clusters", type=int, required=True)
    parser.add_argument("--rmsd_cutoff", type=float, required=True)
    parser.add_argument("--min_cluster_fraction", type=float, default=None)
    parser.add_argument("--min_cluster_pop_pct", type=float, default=None)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--out_labels", required=True)
    args = parser.parse_args()

    umap_p = Path(args.umap).resolve()
    proj_p = Path(args.projections).resolve()
    coords_p = Path(args.coords).resolve()
    time_p = Path(args.time_map).resolve()

    if (
        not umap_p.exists()
        or not proj_p.exists()
        or not coords_p.exists()
        or not time_p.exists()
    ):
        raise FileNotFoundError(
            "FATAL: Required input array(s) or time mapping missing for basins clustering!"
        )

    umap_2d = np.load(umap_p)
    proj = np.load(proj_p)
    coords = np.load(coords_p)
    with open(time_p, "r", encoding="utf-8") as f:
        time_map = json.load(f)

    n_frames = umap_2d.shape[0]
    if (
        n_frames != proj.shape[0]
        or n_frames != coords.shape[0]
        or n_frames != len(time_map)
    ):
        raise ValueError("FATAL: Inconsistent sample sizes across manifold arrays!")

    reps_list = [str(item["replicate"]) for item in time_map]
    time_list = [float(item["time_ns"]) for item in time_map]
    reps_arr = np.array(reps_list)
    unique_reps = sorted(list(set(reps_list)))
    n_heavy_atoms = coords.shape[1] // 3

    algo = args.algorithm.lower()
    if args.min_cluster_pop_pct is not None:
        min_frac = float(args.min_cluster_pop_pct) / 100.0
    elif args.min_cluster_fraction is not None:
        min_frac = float(args.min_cluster_fraction)
    else:
        raise ValueError(
            "FATAL: Either --min_cluster_pop_pct or --min_cluster_fraction must be explicitly provided!"
        )
    min_size = max(5, int(round(n_frames * min_frac)))

    if algo == "hdbscan":
        k_components = min(proj.shape[1], 6)
        clusterer = HDBSCAN(
            min_cluster_size=min_size, min_samples=min_size, metric="euclidean"
        )
        labels = clusterer.fit_predict(proj[:, :k_components])
        valid_cids = sorted([c for c in set(labels) if c >= 0])
        if not valid_cids:
            raise RuntimeError(
                f"FATAL: HDBSCAN failed to resolve any dense conformational clusters "
                f"(all frames assigned as noise -1 at min_cluster_size={min_size})."
            )
    elif algo == "hierarchical":
        if n_frames > 15000:
            raise ValueError(
                f"FATAL: Hierarchical clustering requires {((n_frames**2) * 8) / 1e9:.1f} GB RAM for {n_frames} frames!"
            )
        dists = cdist(coords, coords, metric="euclidean") / np.sqrt(
            float(n_heavy_atoms)
        )
        agg = AgglomerativeClustering(
            metric="precomputed",
            linkage="average",
            distance_threshold=float(args.rmsd_cutoff),
        )
        agg.set_params(n_clusters=None)
        labels = agg.fit_predict(dists)
    elif algo == "auto_kmeans":
        if n_frames < 3:
            raise ValueError(
                f"FATAL: auto_kmeans silhouette selection requires at least 3 frames, got: {n_frames}!"
            )
        k_components = min(proj.shape[1], 6)
        max_k = min(8, n_frames - 1, max(2, n_frames // min_size))
        best_k = 2
        best_score = -1.0
        for k_cand in range(2, max_k + 1):
            km = KMeans(n_clusters=k_cand, n_init="auto", random_state=42)
            km.set_params(n_init=10)
            c_labels = km.fit_predict(proj[:, :k_components])
            score = float(silhouette_score(proj[:, :k_components], c_labels))
            if score > best_score:
                best_score = score
                best_k = k_cand
        kmeans = KMeans(n_clusters=best_k, n_init="auto", random_state=42)
        kmeans.set_params(n_init=30)
        labels = kmeans.fit_predict(proj[:, :k_components])
    else:
        k = max(1, min(int(args.n_clusters), n_frames))
        k_components = min(proj.shape[1], 6)
        kmeans = KMeans(n_clusters=k, n_init="auto", random_state=42)
        kmeans.set_params(n_init=30)
        labels = kmeans.fit_predict(proj[:, :k_components])

    raw_unique_cids = sorted([int(c) for c in set(labels) if c >= 0])
    if not raw_unique_cids:
        raise RuntimeError("FATAL: Clustering produced zero valid non-noise clusters!")

    initial_stats: list[dict[str, int | float]] = []
    for cid in raw_unique_cids:
        mask = labels == cid
        if int(np.sum(mask)) == 0:
            continue
        orig_indices = np.where(mask)[0]
        coords_sub = coords[mask]
        mean_coords = np.mean(coords_sub, axis=0)
        dists_to_mean = np.linalg.norm(coords_sub - mean_coords, axis=1) / np.sqrt(
            float(n_heavy_atoms)
        )
        best_local_idx = int(np.argmin(dists_to_mean))
        medoid_frame = int(orig_indices[best_local_idx])
        initial_stats.append(
            {
                "cid": cid,
                "medoid_frame": medoid_frame,
                "spread": float(np.mean(dists_to_mean)),
            }
        )

    noise_mask = labels == -1
    if np.any(noise_mask) and initial_stats:
        noise_indices = np.where(noise_mask)[0]
        medoid_frames = [int(s["medoid_frame"]) for s in initial_stats]
        medoid_coords = coords[medoid_frames]
        noise_coords = coords[noise_indices]

        dists_to_medoids = cdist(
            noise_coords, medoid_coords, metric="euclidean"
        ) / np.sqrt(float(n_heavy_atoms))
        best_basin_indices = np.argmin(dists_to_medoids, axis=1)
        for idx, n_idx in enumerate(noise_indices):
            labels[n_idx] = int(initial_stats[int(best_basin_indices[idx])]["cid"])

    cluster_stats: list[
        dict[str, int | float | str | list[float] | dict[str, int]]
    ] = []
    for cid in sorted(list(set(int(c) for c in labels))):
        mask = labels == cid
        pop_count = int(np.sum(mask))
        if pop_count == 0:
            continue
        pop_pct = round((pop_count / n_frames) * 100.0, 2)
        orig_indices = np.where(mask)[0]

        rep_breakdown = {
            r: int(np.sum((reps_arr == r) & mask)) for r in unique_reps
        }

        coords_sub = coords[mask]
        mean_coords = np.mean(coords_sub, axis=0)
        dists_to_mean = np.linalg.norm(coords_sub - mean_coords, axis=1) / np.sqrt(
            float(n_heavy_atoms)
        )
        best_local_idx = int(np.argmin(dists_to_mean))
        medoid_frame = int(orig_indices[best_local_idx])
        spread = float(np.mean(dists_to_mean))

        cluster_stats.append(
            {
                "raw_cluster_id": int(cid),
                "population_count": pop_count,
                "population_pct": pop_pct,
                "medoid_frame": medoid_frame,
                "medoid_time_ns": time_list[medoid_frame],
                "medoid_replicate": reps_list[medoid_frame],
                "compactness_spread": round(spread, 3),
                "replicate_breakdown": rep_breakdown,
                "umap_coords": [
                    round(float(umap_2d[medoid_frame, 0]), 2),
                    round(float(umap_2d[medoid_frame, 1]), 2),
                ],
                "pca_coords": [
                    round(float(proj[medoid_frame, 0]), 2),
                    round(float(proj[medoid_frame, 1]), 2),
                ],
            }
        )

    cluster_stats.sort(key=lambda x: float(str(x["population_pct"])), reverse=True)
    for rank, stat in enumerate(cluster_stats, start=1):
        stat["rank"] = rank

    np.save(Path(args.out_labels).resolve(), labels)
    with open(Path(args.out_json).resolve(), "w", encoding="utf-8") as f:
        json.dump(cluster_stats, f, indent=2)


if __name__ == "__main__":
    main()
