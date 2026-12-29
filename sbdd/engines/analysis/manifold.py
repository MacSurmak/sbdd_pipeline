"""Conformational manifold projection: Kabsch alignment, SVD-whitened TICA/PCA, and 2D UMAP."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy import linalg

from sbdd.domain.analysis.atom_selection import AtomSelectionParser

_SINGULAR_VALUE_EPS: Final[float] = 1e-4
_MAX_WHITENED_COMPONENTS: Final[int] = 50
_MAX_OUTPUT_COMPONENTS: Final[int] = 10
_UMAP_MIN_NEIGHBORS: Final[int] = 5
_UMAP_MAX_NEIGHBORS: Final[int] = 30
_UMAP_MIN_DIST: Final[float] = 0.1
_UMAP_RANDOM_STATE: Final[int] = 42
_MIN_RAW_FRAMES: Final[int] = 2


class FrameTimeEntry(BaseModel):
    """Per-frame mapping from concatenated manifold index back to raw replicate trajectory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    global_frame: int = Field(ge=0)
    raw_frame: int = Field(ge=0)
    replicate: str = Field(min_length=1)
    time_ns: float


class FeatureMetaPayload(BaseModel):
    """Structured metadata describing alignment and clustering feature atoms."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    align_group: str = Field(min_length=1)
    cluster_group: str = Field(min_length=1)
    dim_reduction: Literal["pca", "tica"]
    n_frames: int = Field(ge=1)
    n_features: int = Field(ge=3)
    n_align_atoms: int = Field(ge=1)
    n_cluster_atoms: int = Field(ge=1)
    cluster_atom_indices: tuple[int, ...]
    cluster_atom_names: tuple[str, ...]
    cluster_resnames: tuple[str, ...]
    k_components: int = Field(ge=2)
    variance_explained: tuple[float, ...]


def parse_ndx_zero_based(ndx_path: Path) -> dict[str, list[int]]:
    """Parses a GROMACS 1-based NDX file into 0-based atom index lists for MDAnalysis."""
    groups: dict[str, list[int]] = {}
    current_group: str | None = None
    with ndx_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line_str = raw_line.strip()
            if not line_str:
                continue
            if line_str.startswith("[") and line_str.endswith("]"):
                current_group = line_str[1:-1].strip()
                groups[current_group] = []
            elif current_group is not None:
                groups[current_group].extend(int(tok) - 1 for tok in line_str.split())
    return groups


def compute_tica(
    rep_coords_list: list[NDArray[np.float64]],
    lag_steps: int,
    variance_cutoff: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """
    Computes SVD-whitened Time-lagged Independent Component Analysis (TICA) across
    multi-replicate ensembles with strict per-replicate lag boundaries (zero cross-boundary
    correlation across independent replicates).
    """
    if not rep_coords_list:
        raise ValueError("FATAL: TICA requires at least one replicate coordinate array.")
    total_samples = sum(len(r) for r in rep_coords_list)

    all_coords = np.vstack(rep_coords_list).astype(np.float64, copy=False)
    mean_vec = np.mean(all_coords, axis=0)
    all_centered = all_coords - mean_vec

    _, s_vals, vt_mat = linalg.svd(all_centered, full_matrices=False)
    var_all = (s_vals**2) / float(max(1, total_samples - 1))
    sum_var = float(np.sum(var_all))
    cum_var = np.cumsum(var_all) / sum_var if sum_var > 0.0 else np.zeros_like(var_all)

    valid_sing = s_vals > _SINGULAR_VALUE_EPS
    m_cand = int(np.searchsorted(cum_var, variance_cutoff) + 1)
    m_components = max(
        2,
        min(
            m_cand,
            int(np.sum(valid_sing)),
            _MAX_WHITENED_COMPONENTS,
            total_samples - 1,
        ),
    )

    v_white = vt_mat[:m_components, :].T
    s_white = s_vals[:m_components]

    white_scale = np.sqrt(float(max(1, total_samples - 1))) / s_white
    w_operator = v_white * white_scale[np.newaxis, :]

    c_tau_accum = np.zeros((m_components, m_components), dtype=np.float64)
    total_tau_pairs = 0

    for r_coords in rep_coords_list:
        if len(r_coords) <= lag_steps:
            continue
        r_centered = r_coords - mean_vec
        r_whitened = np.dot(r_centered, w_operator)

        y_t0 = r_whitened[:-lag_steps]
        y_tau = r_whitened[lag_steps:]
        c_tau_accum += np.dot(y_t0.T, y_tau)
        total_tau_pairs += len(y_t0)

    if total_tau_pairs == 0:
        raise ValueError(
            f"FATAL: All individual replicates are shorter than TICA lag steps ({lag_steps})!"
        )

    c_tau = c_tau_accum / float(total_tau_pairs)
    c_tau = 0.5 * (c_tau + c_tau.T)

    eigvals, eigvecs = linalg.eigh(c_tau)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    pos_vals = np.maximum(eigvals, 0.0)
    sum_vals = float(np.sum(pos_vals))
    var_exp = (pos_vals / sum_vals) if sum_vals > 0.0 else pos_vals

    k = max(2, min(_MAX_OUTPUT_COMPONENTS, m_components))
    all_whitened = np.dot(all_centered, w_operator)
    proj = np.asarray(np.dot(all_whitened, eigvecs[:, :k]), dtype=np.float64)

    return proj, np.asarray(var_exp, dtype=np.float64), k


def compute_pca(
    data: NDArray[np.float64],
    variance_cutoff: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Computes Principal Component Analysis (PCA) via SVD decomposition."""
    n_samples, n_features = data.shape
    mean_vec = np.mean(data, axis=0)
    centered = data - mean_vec

    _, s_vals, vt_mat = linalg.svd(centered, full_matrices=False)
    var_exp = (s_vals**2) / float(max(1, n_samples - 1))
    sum_var = float(np.sum(var_exp))
    if sum_var > 0.0:
        var_exp = var_exp / sum_var

    cum_var = np.cumsum(var_exp)
    k_cand = int(np.searchsorted(cum_var, variance_cutoff) + 1)
    k = max(2, min(_MAX_OUTPUT_COMPONENTS, k_cand, n_features, n_samples - 1))

    eigvecs = vt_mat.T
    proj = np.asarray(np.dot(centered, eigvecs[:, :k]), dtype=np.float64)
    return proj, np.asarray(var_exp, dtype=np.float64), k


def _flatten_cli_paths(raw_args: list[str]) -> list[Path]:
    paths: list[Path] = []
    for raw_arg in raw_args:
        for chunk in raw_arg.split():
            cleaned = chunk.strip()
            if cleaned:
                resolved = Path(cleaned).resolve()
                if not resolved.exists() or resolved.stat().st_size == 0:
                    raise FileNotFoundError(
                        f"FATAL: Trajectory file missing or empty: {resolved}"
                    )
                paths.append(resolved)
    return paths


def _flatten_cli_tokens(raw_args: list[str]) -> list[str]:
    tokens: list[str] = []
    for raw_arg in raw_args:
        for chunk in raw_arg.split():
            cleaned = chunk.strip()
            if cleaned:
                tokens.append(cleaned)
    return tokens


def _stream_aligned_replicates(
    *,
    struct_path: Path,
    xtc_paths: list[Path],
    rep_names: list[str],
    align_indices: NDArray[np.int64],
    cluster_indices: NDArray[np.int64],
    ref_align_com: NDArray[np.float64],
    ref_align_centered: NDArray[np.float64],
    start_ns: float,
    sample_interval_ps: float,
) -> tuple[list[NDArray[np.float64]], list[FrameTimeEntry]]:
    mda = importlib.import_module("MDAnalysis")
    align_mod = importlib.import_module("MDAnalysis.analysis.align")
    rotation_matrix = align_mod.rotation_matrix

    coords_by_rep: list[NDArray[np.float64]] = []
    frame_time_map: list[FrameTimeEntry] = []
    global_frame = 0
    seen_rep_names: set[str] = set()

    for xtc_p, rep_name in zip(xtc_paths, rep_names, strict=True):
        if rep_name in seen_rep_names:
            raise ValueError(
                f"FATAL: Duplicate replicate identifier '{rep_name}' passed to manifold!"
            )
        seen_rep_names.add(rep_name)

        universe = mda.Universe(str(struct_path), str(xtc_p))
        total_raw_frames = len(universe.trajectory)
        if total_raw_frames < _MIN_RAW_FRAMES:
            raise ValueError(
                f"FATAL: Trajectory {xtc_p.name} for replicate '{rep_name}' has fewer than 2 frames!"
            )

        t0_ps = float(universe.trajectory[0].time)
        rep_dt_ps = float(universe.trajectory[1].time) - t0_ps
        if rep_dt_ps <= 0.0:
            raise ValueError(
                f"FATAL: Non-physical trajectory timestamp interval for '{rep_name}': dt={rep_dt_ps} ps!"
            )

        traj_end_ns = float(universe.trajectory[-1].time) / 1000.0
        if traj_end_ns <= start_ns:
            raise ValueError(
                f"FATAL: Replicate '{rep_name}' ends at {traj_end_ns:.3f} ns, "
                f"which does not exceed start_ns={start_ns:.3f} ns!"
            )

        start_idx = max(0, int(round((start_ns * 1000.0 - t0_ps) / rep_dt_ps)))
        if start_idx >= total_raw_frames:
            raise ValueError(
                f"FATAL: Computed start_idx={start_idx} out of range for '{rep_name}' "
                f"(total_raw_frames={total_raw_frames}, t0_ps={t0_ps}, dt_ps={rep_dt_ps})!"
            )
        step_frames = max(1, int(round(sample_interval_ps / rep_dt_ps)))
        trajectory_slice = universe.trajectory[start_idx::step_frames]
        if len(trajectory_slice) == 0:
            raise ValueError(
                f"FATAL: Empty trajectory slice for '{rep_name}' at start_ns={start_ns}!"
            )

        rep_frames_coords: list[NDArray[np.float64]] = []
        for ts in trajectory_slice:
            mob_align = np.asarray(universe.atoms[align_indices].positions, dtype=np.float64)
            mob_align_com = mob_align.mean(axis=0)
            mob_align_centered = mob_align - mob_align_com

            r_mat, _ = rotation_matrix(mob_align_centered, ref_align_centered)
            mob_cluster = np.asarray(universe.atoms[cluster_indices].positions, dtype=np.float64)
            aligned_cluster = np.dot(mob_cluster - mob_align_com, r_mat.T) + ref_align_com

            rep_frames_coords.append(aligned_cluster.reshape(-1))
            frame_time_map.append(
                FrameTimeEntry(
                    global_frame=global_frame,
                    raw_frame=int(ts.frame),
                    replicate=rep_name,
                    time_ns=round(float(ts.time) / 1000.0, 4),
                )
            )
            global_frame += 1

        coords_by_rep.append(np.asarray(rep_frames_coords, dtype=np.float64))

    return coords_by_rep, frame_time_map


def run_manifold(
    *,
    struct_path: Path,
    xtc_paths: list[Path],
    rep_names: list[str],
    ndx_path: Path | None,
    align_group: str,
    cluster_group: str,
    ligand_resname: str,
    pocket_radius: float,
    dim_reduction: Literal["pca", "tica"],
    start_ns: float,
    sample_interval_ps: float,
    tica_lag_ns: float,
    variance_cutoff: float,
    outdir: Path,
) -> FeatureMetaPayload:
    """Runs Kabsch alignment, TICA/PCA projection, and 2D UMAP embedding into `outdir`."""
    resolved_struct = struct_path.resolve()
    if not resolved_struct.exists() or resolved_struct.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Reference structure missing or empty: {resolved_struct}"
        )
    if len(xtc_paths) != len(rep_names):
        raise ValueError(
            f"FATAL: Trajectory files count ({len(xtc_paths)}) does not match "
            f"replicate names count ({len(rep_names)})!"
        )

    out_resolved = outdir.resolve()
    out_resolved.mkdir(parents=True, exist_ok=True)

    ndx_groups = (
        parse_ndx_zero_based(ndx_path.resolve())
        if ndx_path is not None and ndx_path.exists()
        else {}
    )

    mda = importlib.import_module("MDAnalysis")
    umap_mod = importlib.import_module("umap")

    ref_u = mda.Universe(str(resolved_struct))
    selection_parser = AtomSelectionParser(
        universe=ref_u,
        ligand_resname=ligand_resname,
        pocket_radius=pocket_radius,
        ndx_groups=ndx_groups,
    )

    ref_align_atoms = selection_parser.parse(align_group, desc="Alignment Basis")
    ref_cluster_atoms = selection_parser.parse(cluster_group, desc="Clustering Feature")

    ref_align_pos = np.asarray(
        getattr(ref_align_atoms, "positions").copy(), dtype=np.float64
    )
    ref_align_com = ref_align_pos.mean(axis=0)
    ref_align_centered = ref_align_pos - ref_align_com

    align_indices = np.asarray(getattr(ref_align_atoms, "indices"), dtype=np.int64)
    cluster_indices = np.asarray(getattr(ref_cluster_atoms, "indices"), dtype=np.int64)
    unique_resnames = tuple(sorted({str(r) for r in getattr(ref_cluster_atoms, "resnames")}))

    coords_by_rep, frame_time_map = _stream_aligned_replicates(
        struct_path=resolved_struct,
        xtc_paths=xtc_paths,
        rep_names=rep_names,
        align_indices=align_indices,
        cluster_indices=cluster_indices,
        ref_align_com=ref_align_com,
        ref_align_centered=ref_align_centered,
        start_ns=start_ns,
        sample_interval_ps=sample_interval_ps,
    )

    all_coords_matrix = np.vstack(coords_by_rep)
    n_frames, n_features = all_coords_matrix.shape
    dt_effective_ns = sample_interval_ps / 1000.0
    lag_steps = max(1, int(round(tica_lag_ns / dt_effective_ns)))

    if dim_reduction == "pca":
        proj, var_exp, k = compute_pca(all_coords_matrix, variance_cutoff)
    else:
        proj, var_exp, k = compute_tica(coords_by_rep, lag_steps, variance_cutoff)

    n_neighbors = min(_UMAP_MAX_NEIGHBORS, max(_UMAP_MIN_NEIGHBORS, n_frames - 1))
    reducer = umap_mod.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=_UMAP_MIN_DIST,
        metric="euclidean",
        n_jobs=1,
        random_state=_UMAP_RANDOM_STATE,
    )
    umap_2d = np.asarray(reducer.fit_transform(proj), dtype=np.float64)

    np.save(out_resolved / "projections.npy", proj)
    np.save(out_resolved / "umap_2d.npy", umap_2d)
    np.save(out_resolved / "eigenvalues.npy", var_exp)
    np.save(out_resolved / "aligned_coords.npy", all_coords_matrix)

    (out_resolved / "frame_time_map.json").write_text(
        json.dumps([entry.model_dump() for entry in frame_time_map], indent=2),
        encoding="utf-8",
    )

    meta = FeatureMetaPayload(
        align_group=align_group,
        cluster_group=cluster_group,
        dim_reduction=dim_reduction,
        n_frames=n_frames,
        n_features=n_features,
        n_align_atoms=int(len(align_indices)),
        n_cluster_atoms=int(len(cluster_indices)),
        cluster_atom_indices=tuple(int(x) for x in cluster_indices),
        cluster_atom_names=tuple(str(a.name) for a in list(getattr(ref_cluster_atoms, "atoms"))),
        cluster_resnames=unique_resnames,
        k_components=k,
        variance_explained=tuple(round(float(v), 4) for v in var_exp[:k]),
    )
    (out_resolved / "feature_meta.json").write_text(
        meta.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return meta


def main() -> None:
    """CLI entrypoint for `python -m sbdd.engines.analysis.manifold`."""
    parser = argparse.ArgumentParser(
        description="Stream trajectories, superimpose in memory, and reduce dimensionality"
    )
    parser.add_argument("--struct", required=True)
    parser.add_argument("--xtc", nargs="+", required=True)
    parser.add_argument("--rep_names", nargs="+", required=True)
    parser.add_argument("--ndx", default="")
    parser.add_argument("--align_group", required=True)
    parser.add_argument("--cluster_group", required=True)
    parser.add_argument("--ligand_resname", default="")
    parser.add_argument("--pocket_radius", type=float, required=True)
    parser.add_argument("--dim_reduction", choices=["pca", "tica"], required=True)
    parser.add_argument("--start_ns", type=float, required=True)
    parser.add_argument("--sample_interval_ps", type=float, required=True)
    parser.add_argument("--tica_lag_ns", type=float, required=True)
    parser.add_argument("--variance_cutoff", type=float, required=True)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    dim_red: Literal["pca", "tica"] = "pca" if args.dim_reduction == "pca" else "tica"
    run_manifold(
        struct_path=Path(args.struct),
        xtc_paths=_flatten_cli_paths(list(args.xtc)),
        rep_names=_flatten_cli_tokens(list(args.rep_names)),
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
        outdir=Path(args.outdir),
    )


if __name__ == "__main__":
    main()
