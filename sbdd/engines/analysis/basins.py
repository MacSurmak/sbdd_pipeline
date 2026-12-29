"""Conformational macro-basin partitioning and O(N) Fréchet medoid identification."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Final, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy.spatial.distance import cdist

from sbdd.engines.analysis.manifold import FrameTimeEntry

ClusteringAlgorithm: TypeAlias = Literal["hdbscan", "hierarchical", "auto_kmeans", "kmeans"]

_MAX_HIERARCHICAL_FRAMES: Final[int] = 15000
_MIN_AUTO_KMEANS_FRAMES: Final[int] = 3
_MIN_CLUSTER_SIZE_FLOOR: Final[int] = 5
_MAX_PHASE_COMPONENTS: Final[int] = 6
_MAX_AUTO_K: Final[int] = 8
_KMEANS_RANDOM_STATE: Final[int] = 42


class BasinStatPayload(BaseModel):
    """Validated summary of one ranked conformational macro-basin."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rank: int = Field(ge=1)
    raw_cluster_id: int = Field(ge=0)
    population_count: int = Field(ge=1)
    population_pct: float = Field(ge=0.0, le=100.0)
    medoid_frame: int = Field(ge=0)
    medoid_time_ns: float
    medoid_replicate: str = Field(min_length=1)
    compactness_spread: float = Field(ge=0.0)
    replicate_breakdown: dict[str, int]
    umap_coords: tuple[float, float]
    pca_coords: tuple[float, float]


def reassign_noise_to_nearest_medoid(
    labels: NDArray[np.int64],
    coords: NDArray[np.float64],
) -> NDArray[np.int64]:
    """
    Reassigns HDBSCAN noise frames (`label == -1`) to the nearest valid basin Fréchet
    medoid in RMSD space, enforcing 0% artificial frame discard.
    """
    n_heavy_atoms = coords.shape[1] // 3
    if n_heavy_atoms <= 0:
        raise ValueError("FATAL: Coordinate matrix must contain at least 3 columns (1 atom).")

    out_labels = labels.astype(np.int64, copy=True)
    raw_unique_cids = sorted({int(c) for c in out_labels if int(c) >= 0})
    if not raw_unique_cids:
        raise RuntimeError("FATAL: Clustering produced zero valid non-noise clusters!")

    medoid_cids: list[int] = []
    medoid_frames: list[int] = []
    for cid in raw_unique_cids:
        mask = out_labels == cid
        if int(np.sum(mask)) == 0:
            continue
        orig_indices = np.where(mask)[0]
        coords_sub = coords[mask]
        mean_coords = np.mean(coords_sub, axis=0)
        dists_to_mean = np.linalg.norm(coords_sub - mean_coords, axis=1) / np.sqrt(
            float(n_heavy_atoms)
        )
        best_local_idx = int(np.argmin(dists_to_mean))
        medoid_cids.append(cid)
        medoid_frames.append(int(orig_indices[best_local_idx]))

    noise_mask = out_labels == -1
    if bool(np.any(noise_mask)) and medoid_frames:
        noise_indices = np.where(noise_mask)[0]
        medoid_coords = coords[medoid_frames]
        noise_coords = coords[noise_indices]
        dists_to_medoids = cdist(
            noise_coords, medoid_coords, metric="euclidean"
        ) / np.sqrt(float(n_heavy_atoms))
        best_basin_indices = np.argmin(dists_to_medoids, axis=1)
        for idx, n_idx in enumerate(noise_indices):
            out_labels[n_idx] = medoid_cids[int(best_basin_indices[idx])]

    return out_labels


def compute_basin_statistics(
    *,
    labels: NDArray[np.int64],
    coords: NDArray[np.float64],
    umap_2d: NDArray[np.float64],
    proj: NDArray[np.float64],
    time_map: list[FrameTimeEntry],
) -> list[BasinStatPayload]:
    """Computes population-ranked O(N) Fréchet medoids and replicate breakdowns per basin."""
    n_frames = int(umap_2d.shape[0])
    n_heavy_atoms = coords.shape[1] // 3
    reps_list = [entry.replicate for entry in time_map]
    time_list = [entry.time_ns for entry in time_map]
    reps_arr = np.array(reps_list)
    unique_reps = sorted(set(reps_list))

    raw_records: list[tuple[float, dict[str, int | float | str | tuple[float, float] | dict[str, int]]]] = []
    for cid in sorted({int(c) for c in labels}):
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

        raw_records.append(
            (
                pop_pct,
                {
                    "raw_cluster_id": int(cid),
                    "population_count": pop_count,
                    "population_pct": pop_pct,
                    "medoid_frame": medoid_frame,
                    "medoid_time_ns": time_list[medoid_frame],
                    "medoid_replicate": reps_list[medoid_frame],
                    "compactness_spread": round(spread, 3),
                    "replicate_breakdown": rep_breakdown,
                    "umap_coords": (
                        round(float(umap_2d[medoid_frame, 0]), 2),
                        round(float(umap_2d[medoid_frame, 1]), 2),
                    ),
                    "pca_coords": (
                        round(float(proj[medoid_frame, 0]), 2),
                        round(float(proj[medoid_frame, 1]), 2),
                    ),
                },
            )
        )

    raw_records.sort(key=lambda item: item[0], reverse=True)
    ranked: list[BasinStatPayload] = []
    for rank, (_, payload) in enumerate(raw_records, start=1):
        ranked.append(BasinStatPayload.model_validate({"rank": rank, **payload}))
    return ranked


def _partition_labels(
    *,
    algorithm: ClusteringAlgorithm,
    proj: NDArray[np.float64],
    coords: NDArray[np.float64],
    n_clusters: int,
    rmsd_cutoff: float,
    min_size: int,
) -> NDArray[np.int64]:
    n_frames = int(proj.shape[0])
    n_heavy_atoms = coords.shape[1] // 3
    sk_cluster = importlib.import_module("sklearn.cluster")
    sk_metrics = importlib.import_module("sklearn.metrics")

    if algorithm == "hdbscan":
        k_components = min(int(proj.shape[1]), _MAX_PHASE_COMPONENTS)
        clusterer = sk_cluster.HDBSCAN(
            min_cluster_size=min_size, min_samples=min_size, metric="euclidean"
        )
        labels = np.asarray(clusterer.fit_predict(proj[:, :k_components]), dtype=np.int64)
        valid_cids = sorted(int(c) for c in set(labels.tolist()) if int(c) >= 0)
        if not valid_cids:
            raise RuntimeError(
                f"FATAL: HDBSCAN failed to resolve any dense conformational clusters "
                f"(all frames assigned as noise -1 at min_cluster_size={min_size})."
            )
        return labels

    if algorithm == "hierarchical":
        if n_frames > _MAX_HIERARCHICAL_FRAMES:
            ram_gb = ((n_frames**2) * 8) / 1e9
            raise ValueError(
                f"FATAL: Hierarchical clustering requires {ram_gb:.1f} GB RAM for {n_frames} frames!"
            )
        dists = cdist(coords, coords, metric="euclidean") / np.sqrt(float(n_heavy_atoms))
        agg = sk_cluster.AgglomerativeClustering(
            metric="precomputed",
            linkage="average",
            distance_threshold=float(rmsd_cutoff),
        )
        agg.set_params(n_clusters=None)
        return np.asarray(agg.fit_predict(dists), dtype=np.int64)

    if algorithm == "auto_kmeans":
        if n_frames < _MIN_AUTO_KMEANS_FRAMES:
            raise ValueError(
                f"FATAL: auto_kmeans silhouette selection requires at least 3 frames, got: {n_frames}!"
            )
        k_components = min(int(proj.shape[1]), _MAX_PHASE_COMPONENTS)
        max_k = min(_MAX_AUTO_K, n_frames - 1, max(2, n_frames // min_size))
        best_k = 2
        best_score = -1.0
        for k_cand in range(2, max_k + 1):
            km = sk_cluster.KMeans(
                n_clusters=k_cand, n_init="auto", random_state=_KMEANS_RANDOM_STATE
            )
            km.set_params(n_init=10)
            c_labels = km.fit_predict(proj[:, :k_components])
            score = float(sk_metrics.silhouette_score(proj[:, :k_components], c_labels))
            if score > best_score:
                best_score = score
                best_k = k_cand
        kmeans = sk_cluster.KMeans(
            n_clusters=best_k, n_init="auto", random_state=_KMEANS_RANDOM_STATE
        )
        kmeans.set_params(n_init=30)
        return np.asarray(kmeans.fit_predict(proj[:, :k_components]), dtype=np.int64)

    k = max(1, min(int(n_clusters), n_frames))
    k_components = min(int(proj.shape[1]), _MAX_PHASE_COMPONENTS)
    kmeans = sk_cluster.KMeans(
        n_clusters=k, n_init="auto", random_state=_KMEANS_RANDOM_STATE
    )
    kmeans.set_params(n_init=30)
    return np.asarray(kmeans.fit_predict(proj[:, :k_components]), dtype=np.int64)


def run_basins(
    *,
    umap_path: Path,
    projections_path: Path,
    coords_path: Path,
    time_map_path: Path,
    algorithm: ClusteringAlgorithm,
    n_clusters: int,
    rmsd_cutoff: float,
    min_cluster_fraction: float | None,
    min_cluster_pop_pct: float | None,
    out_json: Path,
    out_labels: Path,
) -> list[BasinStatPayload]:
    """Partitions phase space into macro-basins and writes `cluster_labels.npy` + medoids JSON."""
    umap_p = umap_path.resolve()
    proj_p = projections_path.resolve()
    coords_p = coords_path.resolve()
    time_p = time_map_path.resolve()

    for required in (umap_p, proj_p, coords_p, time_p):
        if not required.exists():
            raise FileNotFoundError(
                f"FATAL: Required input missing for basins clustering: {required}"
            )

    umap_2d = np.asarray(np.load(umap_p), dtype=np.float64)
    proj = np.asarray(np.load(proj_p), dtype=np.float64)
    coords = np.asarray(np.load(coords_p), dtype=np.float64)
    raw_time_map = json.loads(time_p.read_text(encoding="utf-8"))
    time_map = [FrameTimeEntry.model_validate(item) for item in raw_time_map]

    n_frames = int(umap_2d.shape[0])
    if (
        n_frames != int(proj.shape[0])
        or n_frames != int(coords.shape[0])
        or n_frames != len(time_map)
    ):
        raise ValueError("FATAL: Inconsistent sample sizes across manifold arrays!")

    if min_cluster_pop_pct is not None:
        min_frac = float(min_cluster_pop_pct) / 100.0
    elif min_cluster_fraction is not None:
        min_frac = float(min_cluster_fraction)
    else:
        raise ValueError(
            "FATAL: Either min_cluster_pop_pct or min_cluster_fraction must be provided!"
        )
    min_size = max(_MIN_CLUSTER_SIZE_FLOOR, int(round(n_frames * min_frac)))

    raw_labels = _partition_labels(
        algorithm=algorithm,
        proj=proj,
        coords=coords,
        n_clusters=n_clusters,
        rmsd_cutoff=rmsd_cutoff,
        min_size=min_size,
    )
    clean_labels = reassign_noise_to_nearest_medoid(raw_labels, coords)
    stats = compute_basin_statistics(
        labels=clean_labels,
        coords=coords,
        umap_2d=umap_2d,
        proj=proj,
        time_map=time_map,
    )

    np.save(out_labels.resolve(), clean_labels)
    out_json.resolve().write_text(
        json.dumps([s.model_dump() for s in stats], indent=2),
        encoding="utf-8",
    )
    return stats


def main() -> None:
    """CLI entrypoint for `python -m sbdd.engines.analysis.basins`."""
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

    algo_map: dict[str, ClusteringAlgorithm] = {
        "hdbscan": "hdbscan",
        "hierarchical": "hierarchical",
        "auto_kmeans": "auto_kmeans",
        "kmeans": "kmeans",
    }
    run_basins(
        umap_path=Path(args.umap),
        projections_path=Path(args.projections),
        coords_path=Path(args.coords),
        time_map_path=Path(args.time_map),
        algorithm=algo_map[str(args.algorithm).lower()],
        n_clusters=int(args.n_clusters),
        rmsd_cutoff=float(args.rmsd_cutoff),
        min_cluster_fraction=args.min_cluster_fraction,
        min_cluster_pop_pct=args.min_cluster_pop_pct,
        out_json=Path(args.out_json),
        out_labels=Path(args.out_labels),
    )


if __name__ == "__main__":
    main()
