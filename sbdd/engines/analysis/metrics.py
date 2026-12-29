#!/usr/bin/env python3
"""
=========================================================================================
MODULE: sbdd.engines.analysis.metrics
=========================================================================================
ARCHITECTURAL ROLE:
  Calculates MD trajectory structural stability metrics:
    1. Backbone and heavy-atom protein RMSD + active ligand & cofactor RMSD (`rmsd.csv`)
    2. Per-residue C-alpha root-mean-square fluctuations (`rmsf.csv`)
    3. Hydrophobic and polar protein-ligand contact occupancies (`contacts.csv`)
    4. Multi-component publication RMSD trajectory plot (`rmsd_plot.png`)
=========================================================================================
"""

from __future__ import annotations

from abc import abstractmethod
import argparse
from collections.abc import Sequence
import importlib
from pathlib import Path
from typing import Final, Protocol

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

_MIN_CONTACT_OCC_PCT: Final[float] = 1.0
_TOP_CONTACTS_LIMIT: Final[int] = 10


class _PositionedAtomGroup(Protocol):
    @property
    @abstractmethod
    def positions(self) -> np.ndarray:
        """Cartesian atom coordinates array."""


class MoleculeRmsdStats(BaseModel):
    """Per-molecule RMSD summary statistics (Angstroms)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    Mean_A: float
    Std_A: float
    Last_A: float


class ContactSummaryRow(BaseModel):
    """Top protein-ligand contact occupancy record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ResID: int
    ResName: str
    Total_Occ_Pct: float
    Hydrophobic_Occ_Pct: float
    Polar_Occ_Pct: float


class MdMetricsSummaryPayload(BaseModel):
    """Strict canonical schema for `md_metrics_summary.json`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    Prot_BB_RMSD_Mean_A: float
    Prot_BB_RMSD_Std_A: float
    Prot_BB_RMSD_Last_A: float
    Molecules: dict[str, MoleculeRmsdStats]
    Lig_Heavy_RMSD_Mean_A: float | None = None
    Lig_Heavy_RMSD_Last_A: float | None = None
    Top_Contacts: tuple[ContactSummaryRow, ...] = ()


def compute_rmsd_rmsf(
    struct_path: str,
    xtc_path: str,
    ligand_resname: str,
    cofactor_resnames: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Computes backbone, heavy-atom, ligand, and cofactor RMSD time series plus CA RMSF."""
    mda = importlib.import_module("MDAnalysis")
    align = importlib.import_module("MDAnalysis.analysis.align")
    rms = importlib.import_module("MDAnalysis.analysis.rms")

    u = mda.Universe(struct_path, xtc_path)
    ref = mda.Universe(struct_path)

    prot_bb = u.select_atoms("protein and backbone")
    ref_bb = ref.select_atoms("protein and backbone")
    prot_heavy = u.select_atoms("protein and not name H*")
    ref_prot_heavy = ref.select_atoms("protein and not name H*")

    targets: list[tuple[str, _PositionedAtomGroup, _PositionedAtomGroup]] = []
    if ligand_resname:
        lig_sel = u.select_atoms(f"resname {ligand_resname} and not name H*")
        ref_lig = ref.select_atoms(f"resname {ligand_resname} and not name H*")
        if lig_sel.n_atoms == 0:
            lig_sel = u.select_atoms(f"resname {ligand_resname}")
            ref_lig = ref.select_atoms(f"resname {ligand_resname}")

        if lig_sel.n_atoms == 0:
            available = [
                r.resname
                for r in u.residues
                if r.atoms.select_atoms("protein").n_atoms == 0
            ]
            raise ValueError(
                f"FATAL: Ligand residue '{ligand_resname}' not found in structure! "
                f"Available non-protein residues: {set(available)}"
            )

        targets.append((f"Lig_{ligand_resname}_RMSD_A", lig_sel, ref_lig))

    for cof in cofactor_resnames:
        cof_clean = cof.strip()
        if not cof_clean:
            continue
        cof_sel = u.select_atoms(f"resname {cof_clean} and not name H*")
        ref_cof = ref.select_atoms(f"resname {cof_clean} and not name H*")
        if cof_sel.n_atoms == 0:
            cof_sel = u.select_atoms(f"resname {cof_clean}")
            ref_cof = ref.select_atoms(f"resname {cof_clean}")
        if cof_sel.n_atoms > 0:
            targets.append((f"Cofactor_{cof_clean}_RMSD_A", cof_sel, ref_cof))

    rmsd_results: list[dict[str, float]] = []
    for ts in u.trajectory:
        align.alignto(u.atoms, ref.atoms, select="protein and backbone")
        time_ns = ts.time / 1000.0

        entry: dict[str, float] = {
            "Time_ns": round(float(time_ns), 3),
            "Prot_BB_RMSD_A": round(
                float(rms.rmsd(prot_bb.positions, ref_bb.positions)), 3
            ),
            "Prot_Heavy_RMSD_A": round(
                float(rms.rmsd(prot_heavy.positions, ref_prot_heavy.positions)), 3
            ),
        }

        for col_name, u_sel, ref_sel in targets:
            r_val = float(rms.rmsd(u_sel.positions, ref_sel.positions))
            entry[col_name] = round(r_val, 3)

        rmsd_results.append(entry)

    df_rmsd = pd.DataFrame(rmsd_results)

    calphas = u.select_atoms("protein and name CA")
    r_calc = rms.RMSF(calphas).run()

    df_rmsf = pd.DataFrame(
        {
            "ResID": calphas.resids,
            "ResName": calphas.resnames,
            "RMSF_A": [round(float(v), 3) for v in r_calc.results.rmsf],
        }
    )

    return df_rmsd, df_rmsf


def _record_contact_hits(
    counts: dict[int, dict[str, int]],
    *,
    category: str,
    lig_pos: np.ndarray,
    prot_pos: np.ndarray,
    prot_resids: np.ndarray,
    cutoff: float,
) -> None:
    if len(lig_pos) == 0 or len(prot_pos) == 0:
        return
    distances_mod = importlib.import_module("MDAnalysis.lib.distances")
    pairs = distances_mod.capped_distance(
        lig_pos,
        prot_pos,
        max_cutoff=cutoff,
        return_distances=False,
    )
    if len(pairs) > 0:
        for r in np.unique(prot_resids[pairs[:, 1]]):
            counts[int(r)][category] += 1


def compute_contacts(
    struct_path: str,
    xtc_path: str,
    ligand_resname: str,
    *,
    c_heavy: float,
    c_hyd: float,
    c_pol: float,
) -> pd.DataFrame:
    """Computes total, hydrophobic, and polar protein-ligand contact occupancy percentages."""
    mda = importlib.import_module("MDAnalysis")
    u = mda.Universe(struct_path, xtc_path)
    prot = u.select_atoms("protein")

    if prot.n_atoms == 0 or not ligand_resname:
        return pd.DataFrame()

    lig = u.select_atoms(f"resname {ligand_resname} and not name H*")
    if lig.n_atoms == 0:
        lig = u.select_atoms(f"resname {ligand_resname}")
    if lig.n_atoms == 0:
        return pd.DataFrame()

    l_heavy = lig.select_atoms("not name H*")
    p_heavy = prot.select_atoms("not name H*")
    l_c = lig.select_atoms("name C*")
    p_c = prot.select_atoms("name C*")
    l_pol = lig.select_atoms("name N* or name O* or name S* or name P*")
    p_pol = prot.select_atoms("name N* or name O* or name S* or name P*")

    unique_resids = np.unique(p_heavy.resids)
    counts = {int(r): {"Total": 0, "Hydrophobic": 0, "Polar": 0} for r in unique_resids}
    n_frames = len(u.trajectory)

    for _ in u.trajectory:
        _record_contact_hits(
            counts,
            category="Total",
            lig_pos=l_heavy.positions,
            prot_pos=p_heavy.positions,
            prot_resids=p_heavy.resids,
            cutoff=c_heavy,
        )
        _record_contact_hits(
            counts,
            category="Hydrophobic",
            lig_pos=l_c.positions,
            prot_pos=p_c.positions,
            prot_resids=p_c.resids,
            cutoff=c_hyd,
        )
        _record_contact_hits(
            counts,
            category="Polar",
            lig_pos=l_pol.positions,
            prot_pos=p_pol.positions,
            prot_resids=p_pol.resids,
            cutoff=c_pol,
        )

    results: list[dict[str, int | str | float]] = []
    for r, c in counts.items():
        occ_tot = (c["Total"] / n_frames) * 100.0
        if occ_tot >= _MIN_CONTACT_OCC_PCT:
            res_atoms = prot.select_atoms(f"resid {r}")
            res_name = str(res_atoms.resnames[0]) if len(res_atoms) > 0 else "UNK"
            results.append(
                {
                    "ResID": int(r),
                    "ResName": res_name,
                    "Total_Occ_Pct": round(occ_tot, 1),
                    "Hydrophobic_Occ_Pct": round(
                        (c["Hydrophobic"] / n_frames) * 100.0, 1
                    ),
                    "Polar_Occ_Pct": round((c["Polar"] / n_frames) * 100.0, 1),
                }
            )

    df_contacts = pd.DataFrame(results)
    if not df_contacts.empty:
        df_contacts = df_contacts.sort_values("Total_Occ_Pct", ascending=False)
    return df_contacts


def generate_rmsd_plot(df_rmsd: pd.DataFrame, out_png: Path) -> None:
    """Renders a multi-component RMSD trajectory plot."""
    plt.figure(figsize=(10, 5), dpi=300)
    time_col = df_rmsd["Time_ns"]

    if "Prot_BB_RMSD_A" in df_rmsd.columns:
        plt.plot(
            time_col,
            df_rmsd["Prot_BB_RMSD_A"],
            label="Protein Backbone",
            color="#1f77b4",
            linewidth=1.5,
        )
    if "Prot_Heavy_RMSD_A" in df_rmsd.columns:
        plt.plot(
            time_col,
            df_rmsd["Prot_Heavy_RMSD_A"],
            label="Protein Heavy Atoms",
            color="#aec7e8",
            linewidth=1.0,
            alpha=0.7,
        )

    for col in df_rmsd.columns:
        if col.startswith("Lig_"):
            label_name = col.replace("Lig_", "").replace("_RMSD_A", " (Ligand)")
            plt.plot(
                time_col,
                df_rmsd[col],
                label=label_name,
                color="#d62728",
                linewidth=2.0,
            )
        elif col.startswith("Cofactor_"):
            label_name = col.replace("Cofactor_", "").replace(
                "_RMSD_A", " (Cofactor)"
            )
            plt.plot(
                time_col,
                df_rmsd[col],
                label=label_name,
                color="#ff7f0e",
                linestyle="--",
                linewidth=1.6,
            )

    plt.axhline(
        y=2.0,
        color="#7f7f7f",
        linestyle=":",
        linewidth=1.0,
        alpha=0.7,
        label="2.0 A Threshold",
    )

    plt.title("Molecular Dynamics RMSD Trajectory", fontsize=12, fontweight="bold")
    plt.xlabel("Simulation Time (ns)", fontsize=10)
    plt.ylabel("RMSD (A)", fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def build_metrics_summary(
    df_rmsd: pd.DataFrame,
    df_contacts: pd.DataFrame,
) -> MdMetricsSummaryPayload:
    """Aggregates RMSD and top-contact summary statistics into a validated payload."""
    if df_rmsd.empty or "Prot_BB_RMSD_A" not in df_rmsd.columns:
        raise ValueError("FATAL: RMSD DataFrame is empty or missing 'Prot_BB_RMSD_A'.")

    mol_stats: dict[str, MoleculeRmsdStats] = {}
    first_lig: str | None = None
    for col in df_rmsd.columns:
        if col.startswith("Lig_") or col.startswith("Cofactor_"):
            if col.startswith("Lig_") and first_lig is None:
                first_lig = col
            vals = np.asarray(
                df_rmsd[col].dropna().to_numpy(dtype=np.float64), dtype=np.float64
            ).ravel()
            if vals.size > 0:
                std_val = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
                mol_stats[col] = MoleculeRmsdStats(
                    Mean_A=round(float(np.mean(vals)), 3),
                    Std_A=round(std_val, 3),
                    Last_A=round(float(vals[-1]), 3),
                )

    top_contacts: list[ContactSummaryRow] = []
    if not df_contacts.empty:
        for row in df_contacts.head(_TOP_CONTACTS_LIMIT).to_dict(orient="records"):
            top_contacts.append(ContactSummaryRow.model_validate(row))

    bb_vals = np.asarray(
        df_rmsd["Prot_BB_RMSD_A"].dropna().to_numpy(dtype=np.float64), dtype=np.float64
    ).ravel()
    if bb_vals.size == 0:
        raise ValueError("FATAL: 'Prot_BB_RMSD_A' column contains no values.")
    bb_std = float(np.std(bb_vals, ddof=1)) if bb_vals.size > 1 else 0.0
    return MdMetricsSummaryPayload(
        Prot_BB_RMSD_Mean_A=round(float(np.mean(bb_vals)), 3),
        Prot_BB_RMSD_Std_A=round(bb_std, 3),
        Prot_BB_RMSD_Last_A=round(float(bb_vals[-1]), 3),
        Molecules=mol_stats,
        Lig_Heavy_RMSD_Mean_A=(
            mol_stats[first_lig].Mean_A if first_lig is not None else None
        ),
        Lig_Heavy_RMSD_Last_A=(
            mol_stats[first_lig].Last_A if first_lig is not None else None
        ),
        Top_Contacts=tuple(top_contacts),
    )


def main() -> None:
    """CLI entrypoint invoked by NodeRunner via `python -m sbdd.engines.analysis.metrics`."""
    parser = argparse.ArgumentParser(
        description="Calculate MD metrics (RMSD, RMSF, Contacts)"
    )
    parser.add_argument("--struct", required=True)
    parser.add_argument("--xtc", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--ligand", default="")
    parser.add_argument("--cofactors", nargs="*", default=[])
    parser.add_argument("--heavy_cutoff", type=float, required=True)
    parser.add_argument("--hydrophobic_cutoff", type=float, required=True)
    parser.add_argument("--polar_cutoff", type=float, required=True)
    args = parser.parse_args()

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_rmsd, df_rmsf = compute_rmsd_rmsf(
        args.struct, args.xtc, args.ligand, args.cofactors
    )
    df_rmsd.to_csv(out_dir / "rmsd.csv", index=False)
    df_rmsf.to_csv(out_dir / "rmsf.csv", index=False)
    generate_rmsd_plot(df_rmsd, out_dir / "rmsd_plot.png")

    df_contacts = compute_contacts(
        args.struct,
        args.xtc,
        args.ligand,
        c_heavy=args.heavy_cutoff,
        c_hyd=args.hydrophobic_cutoff,
        c_pol=args.polar_cutoff,
    )
    df_contacts.to_csv(out_dir / "contacts.csv", index=False)

    summary = build_metrics_summary(df_rmsd, df_contacts)
    (out_dir / "md_metrics_summary.json").write_text(
        summary.model_dump_json(indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
