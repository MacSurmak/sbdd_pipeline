#!/usr/bin/env python3
"""
=========================================================================================
MODULE: sbdd.engines.analysis.stratify
=========================================================================================
ARCHITECTURAL ROLE:
  Conformation-conditioned MM-PBSA stratification engine.
  Performs bijective Point-to-State projection between independent thermodynamic
  evaluations `dG(t_j)` and conformational cluster states `C(t_j)` without synthetic
  interpolation, gating non-equilibrium transition spikes via Exclusion-First plateau
  detection and computing the equilibrium ensemble mean free energy and inter-replicate SEM.
=========================================================================================
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
import json
import math
from pathlib import Path
from typing import Final, Literal, TypeAlias

import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from sbdd.engines.analysis.manifold import FrameTimeEntry

PlateauParadigm: TypeAlias = Literal["adaptive_zscore", "macro_step", "running_range", "inverted_vel"]
_MIN_EMA_POINTS: Final[int] = 3
_MIN_SUB_WINDOWS: Final[int] = 4
_MIN_TIME_POINTS: Final[int] = 2
_MIN_RMSD_ROWS: Final[int] = 2

_PALETTE: Final[tuple[str, ...]] = (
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


class StratifyReplicateInput(BaseModel):
    """Per-replicate input CSV paths for conformation-conditioned stratification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    replicate: str = Field(min_length=1)
    mmpbsa_csv: Path
    rmsd_csv: Path


class StratifyClusterStatPayload(BaseModel):
    """Equilibrium thermodynamic summary for a single conformational macro-basin."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cluster_id: int
    equilibrium_state: Literal["equilibrium", "transient_excluded"]
    plateau_samples: int = Field(ge=0)
    total_samples: int = Field(ge=0)
    population_fraction: float = Field(ge=0.0, le=1.0)
    delta_g_mean: float | None = None
    delta_g_sem: float | None = None
    delta_g_std: float | None = None


class StratifySummaryPayload(BaseModel):
    """Top-level conformation-conditioned MM-PBSA stratification summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    system: str = Field(min_length=1)
    total_independent_samples: int = Field(ge=1)
    equilibrium_samples: int = Field(ge=1)
    equilibrium_mean_delta_g: float
    equilibrium_sem_delta_g: float
    clusters: tuple[StratifyClusterStatPayload, ...]


class _StratifiedSampleRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    replicate: str
    time_ns: float
    cluster_id: int
    delta_g: float
    is_plateau: bool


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
    if n < _MIN_EMA_POINTS or decay_ns <= 0.0:
        return y.copy()
    dt = float(times[-1] - times[0]) / float(max(1, n - 1))
    alpha = 1.0 - math.exp(-dt / float(decay_ns))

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


def _detect_transition_spikes(
    times: np.ndarray,
    smoothed: np.ndarray,
    *,
    dt: float,
    paradigm: str,
    z_crit: float,
    sigma_thermal: float,
) -> np.ndarray:
    """Marks non-equilibrium transition spike indices according to the selected paradigm."""
    n = len(times)
    trans_spikes = np.zeros(n, dtype=np.uint8)

    if paradigm in ("adaptive_zscore", "macro_step"):
        effective_step_thresh = (
            (z_crit * sigma_thermal) if paradigm == "adaptive_zscore" else z_crit
        )
        stride = max(1, int(round(0.20 / dt)))
        sub_n = n // stride
        if sub_n > _MIN_SUB_WINDOWS:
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
            window = smoothed[i - half_w : i + half_w + 1]
            if float(np.max(window) - np.min(window)) >= z_crit:
                trans_spikes[i] = 1
    else:
        grad = np.gradient(smoothed, times)
        vel = np.abs(grad)
        trans_spikes[vel >= z_crit] = 1

    return trans_spikes


def detect_plateaus_exclusion(
    times: np.ndarray,
    rmsd: np.ndarray,
    cluster_arr: np.ndarray,
    *,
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
    if n < _MIN_TIME_POINTS or float(times[-1] - times[0]) <= 0.0:
        raise ValueError(
            f"FATAL: Plateau detection requires >= 2 strictly increasing timestamps, got n={n}!"
        )
    dt = float(times[-1] - times[0]) / float(n - 1)
    smoothed = zero_phase_ema(rmsd, times, tau_ns)
    sigma_thermal = compute_replicate_mad(rmsd, smoothed)

    trans_spikes = _detect_transition_spikes(
        times,
        smoothed,
        dt=dt,
        paradigm=paradigm,
        z_crit=z_crit,
        sigma_thermal=sigma_thermal,
    )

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
            if float(times[end_idx - 1] - times[start_idx]) >= min_dwell_ns:
                if enforce_cluster and len(cluster_arr) == n:
                    c_run_start = start_idx
                    curr_c = int(cluster_arr[start_idx])
                    for k in range(start_idx + 1, end_idx + 1):
                        next_c = int(cluster_arr[k]) if k < end_idx else -999
                        if next_c != curr_c:
                            if float(times[k - 1] - times[c_run_start]) >= min_dwell_ns:
                                final_plateau_mask[c_run_start:k] = 1
                            c_run_start = k
                            curr_c = next_c
                else:
                    final_plateau_mask[start_idx:end_idx] = 1

    return final_plateau_mask, smoothed, sigma_thermal


def load_replicate_mmpbsa_series(
    manifest_records: Sequence[StratifyReplicateInput],
) -> dict[str, np.ndarray]:
    """Loads per-replicate finite DELTA binding free energy arrays from CSV deliverables."""
    rep_energies: dict[str, np.ndarray] = {}
    for rec in manifest_records:
        csv_f = rec.mmpbsa_csv.resolve()
        if not csv_f.exists() or csv_f.stat().st_size == 0:
            raise FileNotFoundError(
                f"FATAL: MM-PBSA CSV deliverable missing or empty for {rec.replicate} at {csv_f}!"
            )

        with csv_f.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError(f"FATAL: Empty CSV header in {csv_f} for '{rec.replicate}'!")
            target_col = next(
                (c for c in reader.fieldnames if c and "TOTAL" in c.upper()), None
            )
            if target_col is None:
                raise KeyError(f"FATAL: No 'TOTAL' energy column found in {csv_f}!")

            vals: list[float] = []
            for row in reader:
                raw_str = row.get(target_col, "").strip()
                try:
                    num = float(raw_str)
                except ValueError as exc:
                    raise ValueError(
                        f"FATAL: Non-numeric energy {raw_str!r} in {csv_f} for '{rec.replicate}'!"
                    ) from exc
                if not math.isfinite(num):
                    raise ValueError(
                        f"FATAL: Non-finite (NaN/Inf) energy in {csv_f} for '{rec.replicate}'!"
                    )
                vals.append(num)

        if not vals:
            raise ValueError(
                f"FATAL: Zero energy rows detected in {csv_f} for '{rec.replicate}'!"
            )
        rep_energies[rec.replicate] = np.asarray(vals, dtype=np.float64)

    if not rep_energies:
        raise ValueError("FATAL: Zero valid MM-PBSA CSV deliverables parsed from manifest!")
    return rep_energies


def _load_replicate_rmsd_series(rmsd_file: Path, rep_key: str) -> tuple[np.ndarray, np.ndarray]:
    """Loads full-resolution `(Time_ns, Ligand_RMSD)` arrays sorted ascending by time."""
    if not rmsd_file.exists() or rmsd_file.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Full-resolution RMSD table missing for {rep_key} at {rmsd_file}!"
        )

    with rmsd_file.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"FATAL: Empty RMSD CSV header for {rep_key} at {rmsd_file}!")
        cols = [c for c in reader.fieldnames if c]
        if "Time_ns" not in cols:
            raise KeyError(f"FATAL: Missing 'Time_ns' column in {rmsd_file}!")
        lig_col = next((c for c in cols if c.startswith("Lig_")), None)
        if lig_col is None:
            lig_col = next(
                (c for c in cols if "RMSD" in c and "BB" not in c),
                cols[-1],
            )

        pairs: list[tuple[float, float]] = []
        for row in reader:
            t_raw = row.get("Time_ns", "").strip()
            v_raw = row.get(lig_col, "").strip()
            if not t_raw or not v_raw:
                continue
            try:
                t_val = float(t_raw)
                r_val = float(v_raw)
            except ValueError as exc:
                raise ValueError(
                    f"FATAL: Non-numeric RMSD row ({t_raw!r}, {v_raw!r}) in {rmsd_file} for '{rep_key}'!"
                ) from exc
            if math.isfinite(t_val) and math.isfinite(r_val):
                pairs.append((t_val, r_val))

    if len(pairs) < _MIN_RMSD_ROWS:
        raise ValueError(
            f"FATAL: Insufficient finite RMSD rows ({len(pairs)}) in {rmsd_file} for '{rep_key}'!"
        )
    pairs.sort(key=lambda item: item[0])
    times = np.asarray([p[0] for p in pairs], dtype=np.float64)
    vals = np.asarray([p[1] for p in pairs], dtype=np.float64)
    return times, vals


def _compute_cluster_and_equilibrium_stats(
    system_name: str,
    samples: Sequence[_StratifiedSampleRow],
) -> tuple[list[StratifyClusterStatPayload], float, float, int]:
    """Computes per-basin equilibrium stats and overall equilibrium mean +/- inter-replicate SEM."""
    all_eq_rows = [row for row in samples if row.is_plateau]
    total_plateau_points = len(all_eq_rows)
    if total_plateau_points == 0:
        raise ValueError(
            f"FATAL: Zero equilibrium plateau samples detected across entire system '{system_name}'!"
        )

    unique_clusters = sorted({row.cluster_id for row in samples})
    cluster_results: list[StratifyClusterStatPayload] = []

    for cid in unique_clusters:
        all_rows = [row for row in samples if row.cluster_id == cid]
        plat_rows = [row for row in all_rows if row.is_plateau]
        n_all = len(all_rows)
        n_plat = len(plat_rows)
        if n_plat == 0:
            cluster_results.append(
                StratifyClusterStatPayload(
                    cluster_id=cid,
                    equilibrium_state="transient_excluded",
                    plateau_samples=0,
                    total_samples=n_all,
                    population_fraction=0.0,
                )
            )
            continue

        pop_fraction = n_plat / float(total_plateau_points)
        dg_vals = np.asarray([row.delta_g for row in plat_rows], dtype=np.float64)
        mean_dg = float(np.mean(dg_vals))
        std_dg = float(np.std(dg_vals, ddof=1)) if len(dg_vals) > 1 else 0.0

        by_rep_dg: dict[str, list[float]] = {}
        for row in plat_rows:
            by_rep_dg.setdefault(row.replicate, []).append(row.delta_g)
        rep_means = np.asarray(
            [sum(vals) / float(len(vals)) for vals in by_rep_dg.values()],
            dtype=np.float64,
        )
        if len(rep_means) > 1:
            sem_dg = float(np.std(rep_means, ddof=1) / np.sqrt(len(rep_means)))
        else:
            sem_dg = float(std_dg / np.sqrt(len(dg_vals))) if len(dg_vals) > 1 else 0.0

        cluster_results.append(
            StratifyClusterStatPayload(
                cluster_id=cid,
                equilibrium_state="equilibrium",
                plateau_samples=n_plat,
                total_samples=n_all,
                population_fraction=round(pop_fraction, 4),
                delta_g_mean=round(mean_dg, 3),
                delta_g_sem=round(sem_dg, 3),
                delta_g_std=round(std_dg, 3),
            )
        )

    eq_by_rep: dict[str, list[float]] = {}
    for row in all_eq_rows:
        eq_by_rep.setdefault(row.replicate, []).append(row.delta_g)
    eq_rep_means = np.asarray(
        [sum(vals) / float(len(vals)) for vals in eq_by_rep.values()],
        dtype=np.float64,
    )
    eq_all_vals = np.asarray([row.delta_g for row in all_eq_rows], dtype=np.float64)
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

    return cluster_results, eq_mean_dg, eq_sem_dg, total_plateau_points


def _render_stratified_rmsd_plot(
    *,
    unique_reps: Sequence[str],
    cluster_results: Sequence[StratifyClusterStatPayload],
    rep_coords_arrays: dict[str, tuple[np.ndarray, np.ndarray]],
    replicate_full_rmsd: dict[str, tuple[np.ndarray, np.ndarray]],
    replicate_smoothed: dict[str, tuple[np.ndarray, np.ndarray]],
    replicate_plateau_masks: dict[str, tuple[np.ndarray, np.ndarray]],
    significance_z_crit: float,
    min_dwell_ns: float,
    out_plot: Path,
) -> None:
    """Renders multi-replica plateau-gated RMSD plot colored by conformational basin."""
    unique_clusters = [c.cluster_id for c in cluster_results]
    color_map = {
        cid: _PALETTE[idx % len(_PALETTE)] for idx, cid in enumerate(unique_clusters)
    }

    n_reps = len(unique_reps)
    n_cols = 2 if n_reps > 1 else 1
    n_rows = int(math.ceil(n_reps / float(n_cols)))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(14, max(4, n_rows * 2.5)),
        dpi=250,
        sharex=True,
        sharey=True,
    )
    axes_flat = [axes] if n_reps == 1 else list(np.asarray(axes).ravel())

    for idx, r_key in enumerate(unique_reps):
        ax = axes_flat[idx]
        r_times_f, r_vals_f = replicate_full_rmsd[r_key]
        _, sm_vals_f = replicate_smoothed[r_key]
        _, p_mask_f = replicate_plateau_masks[r_key]

        c_times, c_labels = rep_coords_arrays[r_key]
        cluster_assigned = c_labels[_nearest_indices(c_times, r_times_f)]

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
                    float(r_times_f[t_start]),
                    float(r_times_f[i - 1]),
                    color="red",
                    alpha=0.15,
                    lw=0,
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
                c_id = int(cluster_assigned[p_start])
                ax.plot(
                    r_times_f[p_start:i],
                    sm_vals_f[p_start:i],
                    color=color_map[c_id],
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

        ax.set_xlim(float(np.min(r_times_f)), float(np.max(r_times_f)))
        ax.set_ylim(0.0, max(6.0, float(np.max(r_vals_f)) * 1.15))
        ax.set_title(r_key, fontsize=10, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)

    for j in range(n_reps, len(axes_flat)):
        axes_flat[j].axis("off")

    custom_lines: list[Line2D] = []
    legend_labels: list[str] = []
    for c_stat in cluster_results:
        line = Line2D([0], [0], color=color_map[c_stat.cluster_id], lw=2.8)
        if c_stat.delta_g_mean is None or c_stat.delta_g_sem is None:
            lbl = (
                f"Basin #{c_stat.cluster_id}: transient (excluded, "
                f"0/{c_stat.total_samples} pts)"
            )
        else:
            lbl = (
                f"Basin #{c_stat.cluster_id}: dG = {c_stat.delta_g_mean:.2f} +- "
                f"{c_stat.delta_g_sem:.2f} kcal/mol "
                f"({c_stat.population_fraction * 100:.1f}%, "
                f"{c_stat.plateau_samples}/{c_stat.total_samples} pts)"
            )
        custom_lines.append(line)
        legend_labels.append(lbl)

    custom_lines.append(Line2D([0], [0], color="red", alpha=0.3, lw=4.0))
    legend_labels.append(
        f"Excluded Non-Equilibrium Transition (|d_mu| >= {significance_z_crit} sigma or tau < {min_dwell_ns} ns)"
    )

    fig.legend(
        custom_lines,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=min(3, max(1, len(cluster_results))),
        frameon=True,
        fontsize=10,
    )
    fig.text(0.5, 0.01, "Simulation Time (ns)", ha="center", fontsize=11, fontweight="bold")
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
    plt.close(fig)


def stratify_system_mmpbsa(
    *,
    system_name: str,
    labels_path: Path,
    time_map_path: Path,
    manifest_records: Sequence[StratifyReplicateInput],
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
) -> StratifySummaryPayload:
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

    labels = np.asarray(np.load(labels_p), dtype=np.int64).ravel()
    time_map_adapter = TypeAdapter(list[FrameTimeEntry])
    time_map = time_map_adapter.validate_json(time_map_p.read_text(encoding="utf-8"))

    if len(labels) != len(time_map):
        raise ValueError(
            f"FATAL: Inconsistent sample sizes! Labels array has {len(labels)}, "
            f"time map has {len(time_map)}."
        )

    rep_rows_map: dict[str, list[tuple[float, int]]] = {}
    for tm_item, lbl_val in zip(time_map, labels, strict=True):
        rep_rows_map.setdefault(tm_item.replicate, []).append(
            (float(tm_item.time_ns), int(lbl_val))
        )
    rep_coords_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for r_name, pairs in rep_rows_map.items():
        pairs.sort(key=lambda item: item[0])
        rep_coords_arrays[r_name] = (
            np.asarray([p[0] for p in pairs], dtype=np.float64),
            np.asarray([p[1] for p in pairs], dtype=np.int64),
        )

    rep_energies = load_replicate_mmpbsa_series(manifest_records)
    rmsd_by_rep = {rec.replicate: rec.rmsd_csv.resolve() for rec in manifest_records}

    replicate_plateau_masks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    replicate_full_rmsd: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    replicate_smoothed: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for rep_key in rep_energies:
        if rep_key not in rep_coords_arrays:
            raise KeyError(
                f"FATAL SSOT INTEGRITY VIOLATION: Replicate '{rep_key}' present in MM-PBSA "
                "was not found in clustering coordinate map!"
            )
        r_times, r_vals = _load_replicate_rmsd_series(rmsd_by_rep[rep_key], rep_key)
        c_times, c_labels = rep_coords_arrays[rep_key]
        r_clusters = c_labels[_nearest_indices(c_times, r_times)]

        if plateau_enabled:
            p_mask, sm_vals, _sigma_th = detect_plateaus_exclusion(
                r_times,
                r_vals,
                r_clusters,
                paradigm=paradigm,
                tau_ns=smoothing_tau_ns,
                z_crit=significance_z_crit,
                buffer_ns=dilation_buffer_ns,
                min_dwell_ns=min_dwell_ns,
                enforce_cluster=enforce_cluster_continuity,
            )
        else:
            p_mask = np.ones(len(r_times), dtype=np.uint8)
            sm_vals = r_vals.copy()

        replicate_plateau_masks[rep_key] = (r_times, p_mask)
        replicate_full_rmsd[rep_key] = (r_times, r_vals)
        replicate_smoothed[rep_key] = (r_times, sm_vals)

    stratified_samples: list[_StratifiedSampleRow] = []
    for rep_key, e_dg_rep in rep_energies.items():
        c_times_rep, c_ids_rep = rep_coords_arrays[rep_key]
        if len(c_times_rep) != len(e_dg_rep):
            raise ValueError(
                f"FATAL DATA INTEGRITY VIOLATION for {rep_key}: MM-PBSA evaluated {len(e_dg_rep)} samples, "
                f"but clustering evaluated {len(c_times_rep)} frames!"
            )
        r_times_full, p_mask_full = replicate_plateau_masks[rep_key]
        nearest_positions = _nearest_indices(r_times_full, c_times_rep)
        for idx in range(len(e_dg_rep)):
            stratified_samples.append(
                _StratifiedSampleRow(
                    replicate=rep_key,
                    time_ns=float(c_times_rep[idx]),
                    cluster_id=int(c_ids_rep[idx]),
                    delta_g=float(e_dg_rep[idx]),
                    is_plateau=bool(p_mask_full[int(nearest_positions[idx])] == 1),
                )
            )

    if not stratified_samples:
        raise ValueError(
            "FATAL: Point-to-State projection produced zero valid intersections!"
        )

    out_timeseries.parent.mkdir(parents=True, exist_ok=True)
    with out_timeseries.open("w", encoding="utf-8", newline="") as tsv_handle:
        writer = csv.writer(tsv_handle, delimiter="\t")
        writer.writerow(["replicate", "time_ns", "cluster_id", "delta_g", "is_plateau"])
        for row in stratified_samples:
            writer.writerow(
                [row.replicate, row.time_ns, row.cluster_id, row.delta_g, row.is_plateau]
            )

    cluster_results, eq_mean_dg, eq_sem_dg, total_plateau_points = (
        _compute_cluster_and_equilibrium_stats(system_name, stratified_samples)
    )

    summary_payload = StratifySummaryPayload(
        system=system_name,
        total_independent_samples=len(stratified_samples),
        equilibrium_samples=total_plateau_points,
        equilibrium_mean_delta_g=round(eq_mean_dg, 3),
        equilibrium_sem_delta_g=round(eq_sem_dg, 3),
        clusters=tuple(cluster_results),
    )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(summary_payload.model_dump(mode="json"), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    out_plot.parent.mkdir(parents=True, exist_ok=True)
    _render_stratified_rmsd_plot(
        unique_reps=sorted(rep_energies.keys()),
        cluster_results=cluster_results,
        rep_coords_arrays=rep_coords_arrays,
        replicate_full_rmsd=replicate_full_rmsd,
        replicate_smoothed=replicate_smoothed,
        replicate_plateau_masks=replicate_plateau_masks,
        significance_z_crit=significance_z_crit,
        min_dwell_ns=min_dwell_ns,
        out_plot=out_plot,
    )

    return summary_payload


def main() -> None:
    """CLI entry point for `python -m sbdd.engines.analysis.stratify`."""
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
    manifest_adapter = TypeAdapter(list[StratifyReplicateInput])
    manifest_records = manifest_adapter.validate_json(
        manifest_p.read_text(encoding="utf-8")
    )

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
