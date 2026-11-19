"""
=========================================================================================
MODULE: core.chem.ensemble
=========================================================================================
ARCHITECTURAL ROLE:
  Single Source of Truth (SSOT) for conformational ensemble clustering of docked poses.
  Supports K >= 1 distance-based hierarchical clustering, symmetry-aware vectorized RMSD
  matrices, and minimum-energy basin leader selection across single- or dual-engine
  (Glide + Uni-Dock) virtual screening campaigns.
=========================================================================================
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Final
import numpy as np
from rdkit import Chem
from core.chem.formats.sdf import extract_mol_title, parse_mol_float_property

MAX_ENSEMBLE_MODES_PER_ENGINE: Final[int] = 16


@dataclass(frozen=True)
class PoseRecord:
    """Compact in-memory representation of a single docked pose."""

    engine: str
    mode_rank: int
    energy: float
    cnn_score: float | None
    cnn_affinity: float | None
    mmgbsa_dg: float | None
    coords: np.ndarray


@dataclass(frozen=True)
class SubstanceClusterSummary:
    """Result of intra-substance pose ranking for a substance in a receptor frame."""

    title: str
    n_glide_modes: int
    n_unidock_modes: int
    glide_best_mode: int | None
    glide_score: float | None
    glide_cnn_score: float | None
    glide_cnn_affinity: float | None
    glide_mmgbsa: float | None
    unidock_best_mode: int | None
    unidock_vina: float | None
    unidock_cnn_score: float | None
    unidock_cnn_affinity: float | None
    unidock_mmgbsa: float | None
    pose_rmsd: float | None


def _build_untyped_heavy_graph(mol: Chem.Mol) -> Chem.Mol:
    """Builds a bond-order and charge-agnostic heavy-atom graph for symmetry perception."""
    m_heavy = Chem.RemoveHs(mol, sanitize=False)
    q_mol = Chem.Mol(m_heavy)
    for b in q_mol.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    for a in q_mol.GetAtoms():
        a.SetFormalCharge(0)
        a.SetIsotope(0)
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(False)
        a.SetNumRadicalElectrons(0)
    q_mol.UpdatePropertyCache(strict=False)
    return q_mol


def _extract_heavy_coords(mol: Chem.Mol) -> np.ndarray:
    """Extracts heavy-atom 3D coordinates into a compact (N_heavy, 3) float64 array."""
    m_heavy = Chem.RemoveHs(mol, sanitize=False)
    n_heavy = m_heavy.GetNumAtoms()
    conf = m_heavy.GetConformer()
    arr = np.empty((n_heavy, 3), dtype=np.float64)
    for idx in range(n_heavy):
        pos = conf.GetAtomPosition(idx)
        arr[idx, 0] = pos.x
        arr[idx, 1] = pos.y
        arr[idx, 2] = pos.z
    return arr


def _same_heavy_atom_order(q_ref: Chem.Mol, q_cand: Chem.Mol) -> bool:
    """Fast O(V+E) check whether two heavy-atom graphs share identical atom and bond indexing."""
    if q_ref.GetNumAtoms() != q_cand.GetNumAtoms():
        return False
    if q_ref.GetNumBonds() != q_cand.GetNumBonds():
        return False
    for idx in range(q_ref.GetNumAtoms()):
        if (
            q_ref.GetAtomWithIdx(idx).GetAtomicNum()
            != q_cand.GetAtomWithIdx(idx).GetAtomicNum()
        ):
            return False
    ref_edges = {
        (
            min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
            max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
        )
        for b in q_ref.GetBonds()
    }
    cand_edges = {
        (
            min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
            max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
        )
        for b in q_cand.GetBonds()
    }
    return ref_edges == cand_edges


def compute_pair_symmetry_rmsd(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    automorphisms: list[tuple[int, ...]],
) -> float:
    """
    Computes exact in-situ symmetry-aware heavy-atom RMSD between two pose coordinate
    arrays `(N_heavy, 3)` across all graph automorphisms.
    """
    n_heavy = coords_a.shape[0]
    if n_heavy == 0 or coords_b.shape[0] != n_heavy:
        return 0.0
    best_sq = float("inf")
    for perm in automorphisms:
        diff = coords_a - coords_b[list(perm), :]
        sq = float(np.sum(diff**2)) / float(n_heavy)
        if sq < best_sq:
            best_sq = sq
    return float(np.sqrt(max(0.0, best_sq)))


def select_physical_pose_order(
    energies: list[float],
    mmgbsa_dgs: list[float | None],
) -> list[int]:
    """
    Computes the 0-based sorting permutation of poses within a single substance
    strictly by physical energy:
      - If Prime MM-GBSA energies (`mmgbsa_dgs`) are present, orders by `mmgbsa_dg`
        (ascending, tie-broken by docking `energy`).
      - Otherwise, orders strictly by physical docking `energy` (`UniDock_Vina` or
        `GlideScore`, ascending).
    CNNscore and CNNaffinity are never used to reorder poses within a substance.
    """
    n_p = len(energies)
    if n_p <= 1:
        return list(range(n_p))

    if any(dg is not None for dg in mmgbsa_dgs):
        return sorted(
            range(n_p),
            key=lambda i: (
                mmgbsa_dgs[i] if mmgbsa_dgs[i] is not None else float("inf"),
                energies[i],
                i,
            ),
        )

    return sorted(range(n_p), key=lambda i: (energies[i], i))


def rank_poses_by_percentile(poses: list[PoseRecord]) -> list[PoseRecord]:
    """
    Orders PoseRecord instances of a single substance within an engine strictly
    by physical energy (`mmgbsa_dg` when evaluated, otherwise docking `energy`).
    """
    if len(poses) <= 1:
        return list(poses)
    order = select_physical_pose_order(
        energies=[p.energy for p in poses],
        mmgbsa_dgs=[p.mmgbsa_dg for p in poses],
    )
    return [poses[i] for i in order]


def rank_and_trim_sdf_mols(
    mols: list[Chem.Mol], max_poses: int
) -> list[Chem.Mol]:
    """
    Orders candidate Chem.Mol conformations of a single substance strictly by
    physical docking energy (`UniDock_Vina` / `GlideScore`), retains the top
    `max_poses` conformations, and tags each with `unidock_mode_rank = 1..M`.
    """
    n_mols = len(mols)
    if n_mols == 0:
        return []
    if n_mols == 1:
        mols[0].SetProp("unidock_mode_rank", "1")
        return mols

    energies: list[float] = []
    for m in mols:
        e_val = parse_mol_float_property(
            m,
            (
                "r_i_docking_score",
                "docking_score",
                "r_i_glide_gscore",
                "unidock_vina_score",
                "minimizedAffinity",
                "affinity",
            ),
        )
        energies.append(e_val if e_val is not None else float("inf"))

    order = sorted(range(n_mols), key=lambda i: (energies[i], i))
    limit = max_poses if max_poses > 0 else n_mols
    selected: list[Chem.Mol] = []
    for rank_i, idx in enumerate(order[:limit], start=1):
        mol_item = mols[idx]
        mol_item.SetProp("unidock_mode_rank", str(rank_i))
        selected.append(mol_item)
    return selected


def index_engine_poses_from_sdf(
    sdf_path: Path,
    engine_name: str,
    fallback_scores: dict[str, list[float]],
    ref_graphs: dict[str, tuple[Chem.Mol, list[tuple[int, ...]]]],
    compute_geometry: bool,
) -> dict[str, list[PoseRecord]]:
    """
    Streams an engine's pose SDF file, aligns heavy-atom coordinates to a canonical
    per-substance reference graph, ranks modes via `rank_poses_by_percentile` while
    strictly preserving each pose's physical 1-based SDF index `mode_rank`, and
    retains up to MAX_ENSEMBLE_MODES_PER_ENGINE poses per substance.
    """
    raw_by_title: dict[str, list[PoseRecord]] = {}
    if not sdf_path.exists() or sdf_path.stat().st_size == 0:
        return raw_by_title

    mode_counters: dict[str, int] = {}
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
    for rec_idx, mol in enumerate(suppl, start=1):
        if mol is None:
            raise ValueError(
                f"FATAL: Corrupted molecule record at index {rec_idx} in {sdf_path}!"
            )
        title = extract_mol_title(mol)
        if not title:
            continue

        prev_cnt = mode_counters[title] if title in mode_counters else 0
        m_idx = prev_cnt + 1
        mode_counters[title] = m_idx

        if engine_name == "glide":
            energy = parse_mol_float_property(
                mol,
                ("r_i_docking_score", "docking_score", "r_i_glide_gscore", "gscore"),
            )
            if energy is None and title in fallback_scores:
                sc_list = fallback_scores[title]
                if m_idx <= len(sc_list):
                    energy = sc_list[m_idx - 1]
        else:
            energy = parse_mol_float_property(
                mol, ("unidock_vina_score", "minimizedAffinity", "affinity")
            )

        if energy is None:
            continue

        cnn_sc = parse_mol_float_property(mol, ("CNNscore",))
        cnn_aff = parse_mol_float_property(mol, ("CNNaffinity",))
        mmgbsa_val = parse_mol_float_property(
            mol, ("r_psp_MMGBSA_dG_Bind", "MMGBSA_dG_Bind")
        )

        if compute_geometry:
            q_cur = _build_untyped_heavy_graph(mol)
            coords = _extract_heavy_coords(mol)

            if title not in ref_graphs:
                matches = [
                    tuple(m)
                    for m in q_cur.GetSubstructMatches(
                        q_cur, uniquify=False, maxMatches=100000
                    )
                ]
                if not matches:
                    matches = [tuple(range(q_cur.GetNumAtoms()))]
                ref_graphs[title] = (q_cur, matches)
            else:
                q_ref, _ = ref_graphs[title]
                if q_cur.GetNumAtoms() != q_ref.GetNumAtoms():
                    continue
                if not _same_heavy_atom_order(q_ref, q_cur):
                    match = q_cur.GetSubstructMatch(q_ref)
                    if not match:
                        continue
                    coords = coords[list(match), :]
        else:
            coords = np.empty((0, 3), dtype=np.float64)

        if title not in raw_by_title:
            raw_by_title[title] = []
        raw_by_title[title].append(
            PoseRecord(
                engine=engine_name,
                mode_rank=m_idx,
                energy=energy,
                cnn_score=cnn_sc,
                cnn_affinity=cnn_aff,
                mmgbsa_dg=mmgbsa_val,
                coords=coords,
            )
        )

    trimmed: dict[str, list[PoseRecord]] = {}
    for title, p_list in raw_by_title.items():
        ranked = rank_poses_by_percentile(p_list)
        trimmed[title] = ranked[:MAX_ENSEMBLE_MODES_PER_ENGINE]

    return trimmed


def evaluate_substance_pose_ensemble(
    title: str,
    glide_poses: list[PoseRecord],
    unidock_poses: list[PoseRecord],
    automorphisms: list[tuple[int, ...]],
) -> SubstanceClusterSummary:
    """
    Selects the top-ranked pose for each active engine (Glide and/or Uni-Dock) via
    `rank_poses_by_percentile` without clustering or arbitrary weights. When both
    engines are present, computes symmetry-aware heavy-atom RMSD between the best
    Glide pose and best Uni-Dock pose strictly for informational display.
    """
    n_g = len(glide_poses)
    n_u = len(unidock_poses)

    ranked_g = rank_poses_by_percentile(glide_poses) if n_g > 0 else []
    ranked_u = rank_poses_by_percentile(unidock_poses) if n_u > 0 else []

    win_g = ranked_g[0] if ranked_g else None
    win_u = ranked_u[0] if ranked_u else None

    pair_rmsd: float | None = None
    if (
        win_g is not None
        and win_u is not None
        and win_g.coords.shape[0] > 0
        and win_u.coords.shape[0] > 0
    ):
        pair_rmsd = round(
            compute_pair_symmetry_rmsd(win_g.coords, win_u.coords, automorphisms), 3
        )

    return SubstanceClusterSummary(
        title=title,
        n_glide_modes=n_g,
        n_unidock_modes=n_u,
        glide_best_mode=win_g.mode_rank if win_g is not None else None,
        glide_score=round(win_g.energy, 3) if win_g is not None else None,
        glide_cnn_score=win_g.cnn_score if win_g is not None else None,
        glide_cnn_affinity=win_g.cnn_affinity if win_g is not None else None,
        glide_mmgbsa=(
            round(win_g.mmgbsa_dg, 3)
            if (win_g is not None and win_g.mmgbsa_dg is not None)
            else None
        ),
        unidock_best_mode=win_u.mode_rank if win_u is not None else None,
        unidock_vina=round(win_u.energy, 3) if win_u is not None else None,
        unidock_cnn_score=win_u.cnn_score if win_u is not None else None,
        unidock_cnn_affinity=win_u.cnn_affinity if win_u is not None else None,
        unidock_mmgbsa=(
            round(win_u.mmgbsa_dg, 3)
            if (win_u is not None and win_u.mmgbsa_dg is not None)
            else None
        ),
        pose_rmsd=pair_rmsd,
    )
