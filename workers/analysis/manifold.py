#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.analysis.manifold
=========================================================================================
ARCHITECTURAL ROLE:
  Atomic Stage 1 of Conformational Clustering: streams multi-replica trajectories in
  memory, performs on-the-fly Kabsch superimposition without writing intermediate XTC
  files, and executes essential dynamics dimensionality reduction (SVD-whitened TICA
  or PCA followed by 2D UMAP embedding).
=========================================================================================
"""

import argparse
import json
from pathlib import Path
import MDAnalysis as mda
from MDAnalysis.analysis.align import rotation_matrix
import numpy as np
from scipy import linalg
import umap
from workers.analysis.atom_selection import AtomSelectionParser


def parse_ndx_zero_based(ndx_path: Path) -> dict[str, list[int]]:
    """Parses GROMACS 1-based NDX file into 0-based atom index lists for MDAnalysis."""
    groups: dict[str, list[int]] = {}
    current_group: str | None = None
    with open(ndx_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line_str = raw_line.strip()
            if not line_str:
                continue
            if line_str.startswith("[") and line_str.endswith("]"):
                current_group = line_str[1:-1].strip()
                groups[current_group] = []
            elif current_group is not None:
                groups[current_group].extend([int(x) - 1 for x in line_str.split()])
    return groups


def compute_tica(
    rep_coords_list: list[np.ndarray], lag_steps: int, variance_cutoff: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Computes Time-lagged Independent Component Analysis (TICA) across multi-replicate
    ensembles. Enforces strict physical boundaries (zero cross-correlation across
    independent replicate boundaries) and eliminates rank deficiency via SVD whitening.
    """
    total_samples = sum(len(r) for r in rep_coords_list)

    all_coords = np.vstack(rep_coords_list)
    mean_vec = np.mean(all_coords, axis=0)
    all_centered = all_coords - mean_vec

    _, s_vals, vt_mat = linalg.svd(all_centered, full_matrices=False)
    var_all = (s_vals**2) / float(max(1, total_samples - 1))
    sum_var = np.sum(var_all)
    cum_var = np.cumsum(var_all) / sum_var if sum_var > 0 else np.zeros_like(var_all)

    valid_sing = s_vals > 1e-4
    m_cand = int(np.searchsorted(cum_var, variance_cutoff) + 1)
    m_components = max(2, min(m_cand, int(np.sum(valid_sing)), 50, total_samples - 1))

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
    sum_vals = np.sum(pos_vals)
    var_exp = (pos_vals / sum_vals) if sum_vals > 0 else pos_vals

    k = max(2, min(10, m_components))
    all_whitened = np.dot(all_centered, w_operator)
    proj = np.dot(all_whitened, eigvecs[:, :k])

    return proj, var_exp, k


def compute_pca(
    data: np.ndarray, variance_cutoff: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """Computes Principal Component Analysis (PCA) via SVD decomposition."""
    n_samples, n_features = data.shape
    mean_vec = np.mean(data, axis=0)
    centered = data - mean_vec

    _, s_vals, vt_mat = linalg.svd(centered, full_matrices=False)
    var_exp = (s_vals**2) / float(max(1, n_samples - 1))
    sum_var = np.sum(var_exp)
    if sum_var > 0:
        var_exp = var_exp / sum_var

    cum_var = np.cumsum(var_exp)
    k_cand = int(np.searchsorted(cum_var, variance_cutoff) + 1)
    k = max(2, min(10, k_cand, n_features, n_samples - 1))

    eigvecs = vt_mat.T
    proj = np.dot(centered, eigvecs[:, :k])
    return proj, var_exp, k


def main() -> None:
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

    struct_p = Path(args.struct).resolve()
    if not struct_p.exists() or struct_p.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Reference structure missing or empty: {struct_p}"
        )

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    ndx_groups = (
        parse_ndx_zero_based(Path(args.ndx).resolve())
        if args.ndx and Path(args.ndx).exists()
        else {}
    )

    ref_u = mda.Universe(str(struct_p))
    selection_parser = AtomSelectionParser(
        universe=ref_u,
        ligand_resname=args.ligand_resname,
        pocket_radius=args.pocket_radius,
        ndx_groups=ndx_groups,
    )

    ref_align_atoms = selection_parser.parse(args.align_group, desc="Alignment Basis")
    ref_cluster_atoms = selection_parser.parse(
        args.cluster_group, desc="Clustering Feature"
    )

    ref_align_pos = ref_align_atoms.positions.copy()
    ref_align_com = ref_align_pos.mean(axis=0)
    ref_align_centered = ref_align_pos - ref_align_com

    align_indices = ref_align_atoms.indices
    cluster_indices = ref_cluster_atoms.indices

    unique_resnames = sorted(list(set(str(r) for r in ref_cluster_atoms.resnames)))

    clean_xtcs: list[Path] = []
    for raw_arg in args.xtc:
        for chunk in str(raw_arg).split():
            c_clean = chunk.strip()
            if c_clean:
                p_xtc = Path(c_clean).resolve()
                if not p_xtc.exists() or p_xtc.stat().st_size == 0:
                    raise FileNotFoundError(
                        f"FATAL: Trajectory file missing or empty: {p_xtc}"
                    )
                clean_xtcs.append(p_xtc)

    clean_reps: list[str] = []
    for raw_rep in args.rep_names:
        for r_chunk in str(raw_rep).split():
            r_c = r_chunk.strip()
            if r_c:
                clean_reps.append(r_c)

    if len(clean_xtcs) != len(clean_reps):
        raise ValueError(
            f"FATAL: Trajectory files count ({len(clean_xtcs)}) does not match explicit replicate names count ({len(clean_reps)})!"
        )

    coords_by_rep: list[np.ndarray] = []
    frame_time_map: list[dict[str, int | str | float]] = []
    global_frame = 0
    seen_rep_names: set[str] = set()

    for xtc_p, rep_name in zip(clean_xtcs, clean_reps):
        if rep_name in seen_rep_names:
            raise ValueError(
                f"FATAL: Duplicate replicate identifier '{rep_name}' passed to manifold.py!"
            )
        seen_rep_names.add(rep_name)

        u = mda.Universe(str(struct_p), str(xtc_p))
        total_raw_frames = len(u.trajectory)

        if total_raw_frames < 2:
            raise ValueError(
                f"FATAL: Trajectory {xtc_p.name} for replicate '{rep_name}' has fewer than 2 frames!"
            )

        t0_ps = float(u.trajectory[0].time)
        rep_dt_ps = float(u.trajectory[1].time) - t0_ps
        if rep_dt_ps <= 0.0:
            raise ValueError(
                f"FATAL: Non-physical trajectory timestamp interval for '{rep_name}': dt={rep_dt_ps} ps!"
            )

        traj_end_ns = float(u.trajectory[-1].time) / 1000.0
        if traj_end_ns <= float(args.start_ns):
            raise ValueError(
                f"FATAL: Replicate '{rep_name}' ends at {traj_end_ns:.3f} ns, "
                f"which does not exceed start_ns={float(args.start_ns):.3f} ns!"
            )

        start_idx = max(
            0, int(round((float(args.start_ns) * 1000.0 - t0_ps) / rep_dt_ps))
        )
        if start_idx >= total_raw_frames:
            raise ValueError(
                f"FATAL: Computed start_idx={start_idx} out of range for '{rep_name}' "
                f"(total_raw_frames={total_raw_frames}, t0_ps={t0_ps}, dt_ps={rep_dt_ps})!"
            )
        step_frames = max(1, int(round(float(args.sample_interval_ps) / rep_dt_ps)))
        trajectory_slice = u.trajectory[start_idx::step_frames]
        if len(trajectory_slice) == 0:
            raise ValueError(
                f"FATAL: Empty trajectory slice for '{rep_name}' at start_ns={args.start_ns}!"
            )

        rep_frames_coords: list[np.ndarray] = []
        for ts in trajectory_slice:
            mob_align = u.atoms[align_indices].positions
            mob_align_com = mob_align.mean(axis=0)
            mob_align_centered = mob_align - mob_align_com

            r_mat, _ = rotation_matrix(mob_align_centered, ref_align_centered)
            mob_cluster = u.atoms[cluster_indices].positions
            aligned_cluster = (
                np.dot(mob_cluster - mob_align_com, r_mat.T) + ref_align_com
            )

            flat_coords = aligned_cluster.reshape(-1)
            rep_frames_coords.append(flat_coords)
            frame_time_map.append(
                {
                    "global_frame": global_frame,
                    "raw_frame": int(ts.frame),
                    "replicate": rep_name,
                    "time_ns": round(float(ts.time) / 1000.0, 4),
                }
            )
            global_frame += 1

        coords_by_rep.append(np.array(rep_frames_coords, dtype=np.float64))

    all_coords_matrix = np.vstack(coords_by_rep)
    n_frames, n_features = all_coords_matrix.shape
    dt_effective_ns = float(args.sample_interval_ps) / 1000.0
    lag_steps = max(1, int(round(args.tica_lag_ns / dt_effective_ns)))

    if args.dim_reduction == "pca":
        proj, var_exp, k = compute_pca(all_coords_matrix, args.variance_cutoff)
    else:
        proj, var_exp, k = compute_tica(coords_by_rep, lag_steps, args.variance_cutoff)

    n_neighbors = min(30, max(5, n_frames - 1))
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=0.1,
        metric="euclidean",
        n_jobs=1,
        random_state=42,
    )
    umap_2d = np.asarray(reducer.fit_transform(proj), dtype=np.float64)

    np.save(outdir / "projections.npy", proj)
    np.save(outdir / "umap_2d.npy", umap_2d)
    np.save(outdir / "eigenvalues.npy", var_exp)
    np.save(outdir / "aligned_coords.npy", all_coords_matrix)

    with open(outdir / "frame_time_map.json", "w", encoding="utf-8") as f:
        json.dump(frame_time_map, f, indent=2)

    meta = {
        "align_group": args.align_group,
        "cluster_group": args.cluster_group,
        "dim_reduction": args.dim_reduction,
        "n_frames": n_frames,
        "n_features": n_features,
        "n_align_atoms": len(align_indices),
        "n_cluster_atoms": len(cluster_indices),
        "cluster_atom_indices": [int(x) for x in cluster_indices],
        "cluster_atom_names": [str(a.name) for a in ref_cluster_atoms],
        "cluster_resnames": unique_resnames,
        "k_components": k,
        "variance_explained": [round(float(v), 4) for v in var_exp[:k]],
    }
    with open(outdir / "feature_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
