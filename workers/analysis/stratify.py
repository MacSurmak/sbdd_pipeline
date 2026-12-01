#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.analysis.stratify
=========================================================================================
ARCHITECTURAL ROLE:
  Conformation-conditioned MM-PBSA stratification engine.
  Performs bijective Point-to-State projection between independent thermodynamic
  evaluations `dG(t_j)` and conformational cluster states `C(t_j)` without synthetic
  interpolation, gating non-equilibrium transition spikes via Exclusion-First plateau
  detection and computing the equilibrium ensemble mean free energy and inter-replicate SEM.
=========================================================================================
"""

import argparse
import json
import math
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

type StratifyClusterStat = dict[str, int | float | str | None]
type StratifySummary = dict[
    str, str | int | float | list[StratifyClusterStat]
]


def _nearest_indices(sorted_ref: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Finds exact nearest-neighbor indices in ascending `sorted_ref` for every value in `query`."""
    n_ref = len(sorted_ref)
    if n_ref == 0:
        raise ValueError("FATAL: Reference timestamp grid is empty!")
    if n_ref == 1:
        return np.zeros(len(query), dtype=np.int64)
    right = np.clip(np.searchsorted(sorted_ref, query, side="left"), 0, n_ref - 1)
    left = np.clip(right - 1, 0, n_ref - 1)
    use_left = np.abs(query - sorted_ref[left]) <= np.abs(sorted_ref[right] - query)
    return np.where(use_left, left, right).astype(np.int64)


def zero_phase_ema(y: np.ndarray, times: np.ndarray, decay_ns: float) -> np.ndarray:
    """Forward-backward zero-phase exponential moving average filter."""
    n = len(y)
    if n < 3 or decay_ns <= 0.0:
        return y.copy()
    dt = (times[-1] - times[0]) / float(max(1, n - 1))
    alpha = 1.0 - np.exp(-dt / float(decay_ns))

    fwd = np.empty(n, dtype=np.float64)
    fwd[0] = y[0]
    for i in range(1, n):
        fwd[i] = alpha * y[i] + (1.0 - alpha) * fwd[i - 1]

    bwd = np.empty(n, dtype=np.float64)
    bwd[-1] = fwd[-1]
    for i in range(n - 2, -1, -1):
        bwd[i] = alpha * fwd[i] + (1.0 - alpha) * bwd[i + 1]

    return bwd


def compute_replicate_mad(rmsd: np.ndarray, smoothed: np.ndarray) -> float:
    """Computes median absolute deviation estimate of high-frequency thermal noise."""
    res = rmsd - smoothed
    med = float(np.median(res))
    mad = float(np.median(np.abs(res - med)))
    return max(0.04, 1.4826 * mad)


def detect_plateaus_exclusion(
    times: np.ndarray,
    rmsd: np.ndarray,
    cluster_arr: np.ndarray,
    paradigm: str,
    tau_ns: float,
    z_crit: float,
    buffer_ns: float,
    min_dwell_ns: float,
    enforce_cluster: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Exclusion-First plateau gating: identifies non-equilibrium transition jumps,
    applies morphological dilation buffer (`+/- delta`), and validates remaining
    quiescent intervals with minimum dwell time and cluster continuity.
    """
    n = len(times)
    if n < 2 or float(times[-1] - times[0]) <= 0.0:
        raise ValueError(
            f"FATAL: Plateau detection requires >= 2 strictly increasing timestamps, got n={n}!"
        )
    dt = float(times[-1] - times[0]) / float(n - 1)
    smoothed = zero_phase_ema(rmsd, times, tau_ns)
    sigma_thermal = compute_replicate_mad(rmsd, smoothed)

    trans_spikes = np.zeros(n, dtype=np.uint8)

    if paradigm in ("adaptive_zscore", "macro_step"):
        effective_step_thresh = (
            (z_crit * sigma_thermal) if paradigm == "adaptive_zscore" else z_crit
        )
        stride = max(1, int(round(0.20 / dt)))
        sub_n = n // stride
        if sub_n > 4:
            sub_means: list[float] = []
            sub_idxs: list[int] = []
            for k in range(sub_n):
                s = k * stride
                e = min(n, (k + 1) * stride)
                sub_means.append(float(np.mean(smoothed[s:e])))
                sub_idxs.append(s)

            lookahead = max(1, int(round(2.0 / 0.20)))
            for k in range(lookahead, len(sub_means) - lookahead):
                delta_mu = abs(sub_means[k + lookahead] - sub_means[k - lookahead])
                if delta_mu >= effective_step_thresh:
                    trans_spikes[sub_idxs[k]] = 1
    elif paradigm == "running_range":
        w_pts = max(5, int(round(6.0 / dt)))
        half_w = w_pts // 2
        for i in range(half_w, n - half_w, 2):
            val_range = np.max(smoothed[i - half_w : i + half_w + 1]) - np.min(
                smoothed[i - half_w : i + half_w + 1]
            )
            if val_range >= z_crit:
                trans_spikes[i] = 1
    else:
        grad = np.gradient(smoothed, times)
        vel = np.abs(grad)
        trans_spikes[vel >= z_crit] = 1

    buf_pts = int(round(buffer_ns / dt))
    excluded_mask = np.zeros(n, dtype=np.uint8)
    if buf_pts > 0:
        for s_idx in np.where(trans_spikes == 1)[0]:
            s = max(0, int(s_idx) - buf_pts)
            e = min(n, int(s_idx) + buf_pts + 1)
            excluded_mask[s:e] = 1
    else:
        excluded_mask = trans_spikes.copy()

    candidate_plateau = np.where(excluded_mask == 0, 1, 0).astype(np.uint8)
    final_plateau_mask = np.zeros(n, dtype=np.uint8)

    in_run = False
    start_idx = 0
    for i in range(n + 1):
        val = int(candidate_plateau[i]) if i < n else 0
        if not in_run and val == 1:
            in_run = True
            start_idx = i
        elif in_run and val == 0:
            in_run = False
            end_idx = i
            if (times[end_idx - 1] - times[start_idx]) >= min_dwell_ns:
                if enforce_cluster and len(cluster_arr) == n:
                    c_run_start = start_idx
                    curr_c = cluster_arr[start_idx]
                    for k in range(start_idx + 1, end_idx + 1):
                        next_c = cluster_arr[k] if k < end_idx else -999
                        if next_c != curr_c:
                            if (times[k - 1] - times[c_run_start]) >= min_dwell_ns:
                                final_plateau_mask[c_run_start:k] = 1
                            c_run_start = k
                            curr_c = next_c
                else:
                    final_plateau_mask[start_idx:end_idx] = 1

    return final_plateau_mask, smoothed, sigma_thermal


def load_replicate_mmpbsa_from_manifest(
    manifest_records: list[dict[str, str]],
) -> dict[str, pd.DataFrame]:
    """Loads per-replicate DELTA binding free energy time series from manifest."""
    rep_dfs: dict[str, pd.DataFrame] = {}
    for rec in manifest_records:
        rep_key = rec["replicate"]
        csv_f = Path(rec["mmpbsa_csv"]).resolve()
        if not csv_f.exists() or csv_f.stat().st_size == 0:
            raise FileNotFoundError(
                f"FATAL: MM-PBSA CSV deliverable missing or empty for {rep_key} at {csv_f}!"
            )

        df = pd.read_csv(csv_f)
        target_col = next((c for c in df.columns if "TOTAL" in c.upper()), None)
        if not target_col:
            raise KeyError(f"FATAL: No 'TOTAL' energy column found in {csv_f}!")

        frame_col = next((c for c in df.columns if "FRAME" in c.upper()), df.columns[0])

        raw_dg = np.asarray(
            pd.to_numeric(pd.Series(df[target_col]), errors="coerce"),
            dtype=np.float64,
        )
        if len(raw_dg) == 0 or not bool(np.all(np.isfinite(raw_dg))):
            raise ValueError(
                f"FATAL: Non-finite (NaN/Inf) or empty energy values detected in {csv_f} for '{rep_key}'!"
            )
        raw_frames = np.asarray(
            pd.to_numeric(pd.Series(df[frame_col]), errors="coerce"),
            dtype=np.float64,
        )
        if not bool(np.all(np.isfinite(raw_frames))):
            raise ValueError(
                f"FATAL: Non-finite frame indices detected in {csv_f} for '{rep_key}'!"
            )

        df_clean = pd.DataFrame(
            {
                "sample_idx": np.arange(len(raw_dg), dtype=np.int64),
                "energy_frame": raw_frames.astype(np.int64),
                "delta_g": raw_dg,
            }
        )

        rep_dfs[rep_key] = df_clean

    if not rep_dfs:
        raise ValueError(
            "FATAL: Zero valid MM-PBSA CSV deliverables parsed from manifest!"
        )
    return rep_dfs


def stratify_system_mmpbsa(
    system_name: str,
    labels_path: Path,
    time_map_path: Path,
    manifest_records: list[dict[str, str]],
    plateau_enabled: bool,
    paradigm: str,
    smoothing_tau_ns: float,
    significance_z_crit: float,
    dilation_buffer_ns: float,
    min_dwell_ns: float,
    enforce_cluster_continuity: bool,
    out_json: Path,
    out_plot: Path,
    out_timeseries: Path,
) -> StratifySummary:
    """
    Executes conformation-conditioned MM-PBSA stratification in-process, writing
    timeseries TSV, summary JSON, and multi-replica trajectory plot PNG.
    """
    labels_p = labels_path.resolve()
    time_map_p = time_map_path.resolve()

    if not labels_p.exists() or not time_map_p.exists():
        raise FileNotFoundError(
            "FATAL: Required labels array or time map JSON deliverable missing!"
        )

    labels = np.load(labels_p)
    with open(time_map_p, "r", encoding="utf-8") as f:
        time_map = json.load(f)

    if len(labels) != len(time_map):
        raise ValueError(
            f"FATAL: Inconsistent sample sizes! Labels array has {len(labels)}, time map has {len(time_map)}."
        )

    df_coords = pd.DataFrame(time_map)
    df_coords["cluster_id"] = labels

    rep_rows_map: dict[str, list[tuple[float, int]]] = {}
    for tm_item, lbl_val in zip(time_map, labels):
        r_name = str(tm_item["replicate"])
        if r_name not in rep_rows_map:
            rep_rows_map[r_name] = []
        rep_rows_map[r_name].append((float(tm_item["time_ns"]), int(lbl_val)))
    rep_coords_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for r_name, pairs in rep_rows_map.items():
        pairs.sort(key=lambda x: x[0])
        rep_coords_arrays[r_name] = (
            np.asarray([p[0] for p in pairs], dtype=np.float64),
            np.asarray([p[1] for p in pairs], dtype=np.int64),
        )

    rep_energies = load_replicate_mmpbsa_from_manifest(manifest_records)
    rmsd_by_rep = {
        rec["replicate"]: Path(rec["rmsd_csv"]).resolve() for rec in manifest_records
    }

    replicate_plateau_masks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    replicate_full_rmsd: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    replicate_smoothed: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for rep_key in rep_energies:
        rmsd_file = rmsd_by_rep[rep_key] if rep_key in rmsd_by_rep else None
        if not rmsd_file or not rmsd_file.exists() or rmsd_file.stat().st_size == 0:
            raise FileNotFoundError(
                f"FATAL: Full-resolution RMSD table missing for {rep_key} at {rmsd_file}!"
            )

        df_rmsd_raw = pd.read_csv(rmsd_file)
        lig_col = next((c for c in df_rmsd_raw.columns if c.startswith("Lig_")), None)
        if not lig_col:
            lig_col = next(
                (c for c in df_rmsd_raw.columns if "RMSD" in c and "BB" not in c),
                df_rmsd_raw.columns[-1],
            )

        df_r_clean = (
            pd.DataFrame(
                {
                    "Time_ns": pd.to_numeric(df_rmsd_raw["Time_ns"], errors="coerce"),
                    "RMSD": pd.to_numeric(df_rmsd_raw[lig_col], errors="coerce"),
                }
            )
            .dropna()
            .sort_values("Time_ns")
            .reset_index(drop=True)
        )

        r_times = np.asarray(df_r_clean["Time_ns"].to_numpy(), dtype=np.float64)
        r_vals = np.asarray(df_r_clean["RMSD"].to_numpy(), dtype=np.float64)

        c_times, c_labels = rep_coords_arrays[rep_key]
        nearest_idx = _nearest_indices(c_times, r_times)
        r_clusters = c_labels[nearest_idx]

        if plateau_enabled:
            p_mask, sm_vals, _sigma_th = detect_plateaus_exclusion(
                times=r_times,
                rmsd=r_vals,
                cluster_arr=r_clusters,
                paradigm=paradigm,
                tau_ns=float(smoothing_tau_ns),
                z_crit=float(significance_z_crit),
                buffer_ns=float(dilation_buffer_ns),
                min_dwell_ns=float(min_dwell_ns),
                enforce_cluster=bool(enforce_cluster_continuity),
            )
        else:
            p_mask = np.ones(len(r_times), dtype=np.uint8)
            sm_vals = r_vals.copy()

        replicate_plateau_masks[rep_key] = (r_times, p_mask)
        replicate_full_rmsd[rep_key] = (r_times, r_vals)
        replicate_smoothed[rep_key] = (r_times, sm_vals)

    stratified_samples: list[dict[str, str | float | int | bool]] = []
    for rep_key, df_e in rep_energies.items():
        df_c_rep = df_coords[df_coords["replicate"] == rep_key].copy()
        if df_c_rep.empty:
            raise KeyError(
                f"FATAL SSOT INTEGRITY VIOLATION: Replicate '{rep_key}' present in MM-PBSA "
                "was not found in clustering coordinate map!"
            )

        df_e_rep = df_e.copy()
        if len(df_c_rep) != len(df_e_rep):
            raise ValueError(
                f"FATAL DATA INTEGRITY VIOLATION for {rep_key}: MM-PBSA evaluated {len(df_e_rep)} samples, "
                f"but clustering evaluated {len(df_c_rep)} frames!"
            )

        c_times_rep, c_ids_rep = rep_coords_arrays[rep_key]
        e_dg_rep = np.asarray(df_e_rep["delta_g"].to_numpy(), dtype=np.float64)
        r_times_full, p_mask_full = replicate_plateau_masks[rep_key]

        nearest_positions = _nearest_indices(r_times_full, c_times_rep)
        for idx in range(len(df_e_rep)):
            t_sample = float(c_times_rep[idx])
            c_id = int(c_ids_rep[idx])
            d_g = float(e_dg_rep[idx])
            n_pos = int(nearest_positions[idx])
            is_plat = bool(p_mask_full[n_pos] == 1)

            stratified_samples.append(
                {
                    "replicate": rep_key,
                    "time_ns": t_sample,
                    "cluster_id": c_id,
                    "delta_g": d_g,
                    "is_plateau": is_plat,
                }
            )

    if not stratified_samples:
        raise ValueError(
            "FATAL: Point-to-State projection produced zero valid intersections!"
        )

    df_strat = pd.DataFrame(stratified_samples)
    total_energy_points = len(df_strat)
    df_strat.to_csv(out_timeseries, sep="\t", index=False)

    unique_clusters = sorted(list(set(int(x) for x in df_strat["cluster_id"])))
    cluster_results: list[StratifyClusterStat] = []

    all_eq_rows = [row for row in stratified_samples if bool(row["is_plateau"])]
    total_plateau_points = len(all_eq_rows)
    if total_plateau_points == 0:
        raise ValueError(
            f"FATAL: Zero equilibrium plateau samples detected across entire system '{system_name}'!"
        )

    for cid in unique_clusters:
        all_rows = [
            row for row in stratified_samples if int(row["cluster_id"]) == cid
        ]
        plat_rows = [row for row in all_rows if bool(row["is_plateau"])]

        n_all = len(all_rows)
        n_plat = len(plat_rows)
        if n_plat == 0:
            # Exclude non-equilibrium transient basins from the equilibrium partition sum
            # without substituting transition-state energies or corrupting DB rows with fake zeros.
            cluster_results.append(
                {
                    "cluster_id": int(cid),
                    "equilibrium_state": "transient_excluded",
                    "plateau_samples": 0,
                    "total_samples": n_all,
                    "population_fraction": 0.0,
                    "delta_g_mean": None,
                    "delta_g_sem": None,
                    "delta_g_std": None,
                }
            )
            continue

        pop_fraction = n_plat / float(total_plateau_points)
        dg_vals = np.asarray(
            [float(row["delta_g"]) for row in plat_rows], dtype=np.float64
        )
        mean_dg = float(np.mean(dg_vals))
        std_dg = float(np.std(dg_vals, ddof=1)) if len(dg_vals) > 1 else 0.0

        by_rep_dg: dict[str, list[float]] = {}
        for row in plat_rows:
            r_lbl = str(row["replicate"])
            if r_lbl not in by_rep_dg:
                by_rep_dg[r_lbl] = []
            by_rep_dg[r_lbl].append(float(row["delta_g"]))
        rep_means = np.asarray(
            [sum(vals) / float(len(vals)) for vals in by_rep_dg.values()],
            dtype=np.float64,
        )
        if len(rep_means) > 1:
            sem_dg = float(np.std(rep_means, ddof=1) / np.sqrt(len(rep_means)))
        else:
            sem_dg = (
                float(std_dg / np.sqrt(len(dg_vals))) if len(dg_vals) > 1 else 0.0
            )

        cluster_results.append(
            {
                "cluster_id": int(cid),
                "equilibrium_state": "equilibrium",
                "plateau_samples": n_plat,
                "total_samples": n_all,
                "population_fraction": round(pop_fraction, 4),
                "delta_g_mean": round(mean_dg, 3),
                "delta_g_sem": round(sem_dg, 3),
                "delta_g_std": round(std_dg, 3),
            }
        )

    eq_by_rep: dict[str, list[float]] = {}
    for row in all_eq_rows:
        r_lbl = str(row["replicate"])
        if r_lbl not in eq_by_rep:
            eq_by_rep[r_lbl] = []
        eq_by_rep[r_lbl].append(float(row["delta_g"]))
    eq_rep_means = np.asarray(
        [sum(vals) / float(len(vals)) for vals in eq_by_rep.values()],
        dtype=np.float64,
    )
    eq_all_vals = np.asarray(
        [float(row["delta_g"]) for row in all_eq_rows],
        dtype=np.float64,
    )
    eq_mean_dg = float(np.mean(eq_rep_means))
    if len(eq_rep_means) > 1:
        eq_sem_dg = float(np.std(eq_rep_means, ddof=1) / np.sqrt(len(eq_rep_means)))
    elif len(eq_all_vals) > 1:
        eq_sem_dg = float(np.std(eq_all_vals, ddof=1) / np.sqrt(len(eq_all_vals)))
    else:
        eq_sem_dg = 0.0
    if not (math.isfinite(eq_mean_dg) and math.isfinite(eq_sem_dg)):
        raise ValueError(
            f"FATAL: Non-finite equilibrium free energy ({eq_mean_dg} +- {eq_sem_dg}) for '{system_name}'!"
        )

    summary_manifest: StratifySummary = {
        "system": system_name,
        "total_independent_samples": total_energy_points,
        "equilibrium_samples": total_plateau_points,
        "equilibrium_mean_delta_g": round(eq_mean_dg, 3),
        "equilibrium_sem_delta_g": round(eq_sem_dg, 3),
        "clusters": cluster_results,
    }

    with open(out_json, "w", encoding="utf-8") as jf:
        json.dump(summary_manifest, jf, indent=2, allow_nan=False)

    palette = (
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
    color_map = {
        cid: palette[idx % len(palette)] for idx, cid in enumerate(unique_clusters)
    }

    unique_reps = sorted(list(set(str(x) for x in df_coords["replicate"])))
    n_reps = len(unique_reps)

    n_cols = 2 if n_reps > 1 else 1
    n_rows = int(np.ceil(n_reps / float(n_cols)))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(14, max(4, n_rows * 2.5)),
        dpi=250,
        sharex=True,
        sharey=True,
    )
    if n_reps == 1:
        axes_flat = [axes]
    else:
        axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for idx, r_key in enumerate(unique_reps):
        ax = axes_flat[idx]
        r_times_f, r_vals_f = replicate_full_rmsd[r_key]
        _, sm_vals_f = replicate_smoothed[r_key]
        _, p_mask_f = replicate_plateau_masks[r_key]

        c_times, c_labels = rep_coords_arrays[r_key]
        nearest_idx = _nearest_indices(c_times, r_times_f)
        cluster_assigned = c_labels[nearest_idx]

        in_t = False
        t_start = 0
        for i in range(len(r_times_f) + 1):
            val = int(p_mask_f[i]) if i < len(r_times_f) else 1
            if not in_t and val == 0:
                in_t = True
                t_start = i
            elif in_t and val == 1:
                in_t = False
                ax.axvspan(
                    r_times_f[t_start], r_times_f[i - 1], color="red", alpha=0.15, lw=0
                )

        ax.plot(r_times_f, r_vals_f, color="#666677", lw=0.6, alpha=0.5)

        in_p = False
        p_start = 0
        for i in range(len(r_times_f) + 1):
            val = int(p_mask_f[i]) if i < len(r_times_f) else 0
            if not in_p and val == 1:
                in_p = True
                p_start = i
            elif in_p and val == 0:
                in_p = False
                p_end = i
                c_id = int(cluster_assigned[p_start])
                col = color_map[c_id]
                ax.plot(
                    r_times_f[p_start:p_end],
                    sm_vals_f[p_start:p_end],
                    color=col,
                    lw=2.4,
                )

        ax.plot(
            r_times_f[p_mask_f == 0],
            sm_vals_f[p_mask_f == 0],
            color="#ff5252",
            lw=1.2,
            ls=":",
            alpha=0.7,
        )

        ax.set_xlim(r_times_f.min(), r_times_f.max())
        ax.set_ylim(0.0, max(6.0, float(np.max(r_vals_f)) * 1.15))
        ax.set_title(f"{r_key}", fontsize=10, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)

    for j in range(n_reps, len(axes_flat)):
        axes_flat[j].axis("off")

    custom_lines = []
    legend_labels = []
    for c_stat in cluster_results:
        cid = int(str(c_stat["cluster_id"]))
        c_col = color_map[cid]
        line = Line2D([0], [0], color=c_col, lw=2.8)
        if c_stat["delta_g_mean"] is None:
            lbl = (
                f"Basin #{cid}: transient (excluded, "
                f"0/{int(str(c_stat['total_samples']))} pts)"
            )
        else:
            lbl = (
                f"Basin #{cid}: dG = {float(str(c_stat['delta_g_mean'])):.2f} +- "
                f"{float(str(c_stat['delta_g_sem'])):.2f} kcal/mol "
                f"({float(str(c_stat['population_fraction'])) * 100:.1f}%, "
                f"{int(str(c_stat['plateau_samples']))}/{int(str(c_stat['total_samples']))} pts)"
            )
        custom_lines.append(line)
        legend_labels.append(lbl)

    line_trans = Line2D([0], [0], color="red", alpha=0.3, lw=4.0)
    custom_lines.append(line_trans)
    legend_labels.append(
        f"Excluded Non-Equilibrium Transition (|d_mu| >= {significance_z_crit} sigma or tau < {min_dwell_ns} ns)"
    )

    fig.legend(
        custom_lines,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=min(3, len(cluster_results)),
        frameon=True,
        fontsize=10,
    )

    fig.text(
        0.5, 0.01, "Simulation Time (ns)", ha="center", fontsize=11, fontweight="bold"
    )
    fig.text(
        0.02,
        0.5,
        "Ligand RMSD (A)",
        va="center",
        rotation="vertical",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout(rect=(0.03, 0.03, 0.98, 0.95))
    plt.savefig(out_plot)
    plt.close()

    return summary_manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stratify MM-PBSA binding free energy across conformational macro-basins"
    )
    parser.add_argument("--system", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--time_map", required=True)
    parser.add_argument("--replicates_manifest", required=True)
    parser.add_argument("--paradigm", required=True)
    parser.add_argument("--smoothing_tau_ns", type=float, required=True)
    parser.add_argument("--significance_z_crit", type=float, required=True)
    parser.add_argument("--dilation_buffer_ns", type=float, required=True)
    parser.add_argument("--min_dwell_ns", type=float, required=True)
    parser.add_argument(
        "--disable_plateau_detection", action="store_true", default=False
    )
    parser.add_argument(
        "--enforce_cluster_continuity", action="store_true", default=False
    )
    parser.add_argument("--out_json", default="stratification_summary.json")
    parser.add_argument("--out_plot", default="stratified_rmsd_plot.png")
    parser.add_argument("--out_timeseries", default="stratified_timeseries.tsv")
    args = parser.parse_args()

    manifest_p = Path(args.replicates_manifest).resolve()
    if not manifest_p.exists():
        raise FileNotFoundError(
            f"FATAL: Replicates manifest JSON deliverable missing: {manifest_p}"
        )
    with open(manifest_p, "r", encoding="utf-8") as f:
        manifest_records: list[dict[str, str]] = json.load(f)

    stratify_system_mmpbsa(
        system_name=str(args.system),
        labels_path=Path(args.labels),
        time_map_path=Path(args.time_map),
        manifest_records=manifest_records,
        plateau_enabled=(not bool(args.disable_plateau_detection)),
        paradigm=str(args.paradigm),
        smoothing_tau_ns=float(args.smoothing_tau_ns),
        significance_z_crit=float(args.significance_z_crit),
        dilation_buffer_ns=float(args.dilation_buffer_ns),
        min_dwell_ns=float(args.min_dwell_ns),
        enforce_cluster_continuity=bool(args.enforce_cluster_continuity),
        out_json=Path(args.out_json),
        out_plot=Path(args.out_plot),
        out_timeseries=Path(args.out_timeseries),
    )


if __name__ == "__main__":
    main()
