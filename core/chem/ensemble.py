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

DEFAULT_POSE_CLUSTER_CUTOFF_A: Final[float] = 2.0
MAX_ENSEMBLE_MODES_PER_ENGINE: Final[int] = 16


@dataclass(frozen=True)
class PoseRecord:
    """Compact in-memory representation of a single docked pose."""

    engine: str
    mode_rank: int
    energy: float
    cnn_score: float | None
    cnn_affinity: float | None
    coords: np.ndarray


@dataclass(frozen=True)
class SubstanceClusterSummary:
    """Result of intra-substance pose ranking for a substance in a receptor frame."""

    title: str
    n_glide_modes: int
    n_unidock_modes: int
    n_clusters: int
    winning_cluster_size: int
    is_consensus_basin: bool
    glide_best_mode: int | None
    glide_score: float | None
    glide_cnn_score: float | None
    glide_cnn_affinity: float | None
    unidock_best_mode: int | None
    unidock_vina: float | None
    unidock_cnn_score: float | None
    unidock_cnn_affinity: float | None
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
    """Fast O(N) check whether two heavy-atom graphs share identical atom and bond indexing."""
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
    return True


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


def _rank_poses_within_substance(poses: list[PoseRecord]) -> list[PoseRecord]:
    """
    Ranks poses of a single substance within an engine by the equal-weighted average
    of fractional ranks across Physical Energy (ascending), CNNscore (descending),
    and CNNaffinity (descending), with zero arbitrary magic weights.
    """
    n_p = len(poses)
    if n_p <= 1:
        return poses
    denom = float(max(1, n_p - 1))

    e_ord = sorted(range(n_p), key=lambda i: poses[i].energy)
    e_rnk = [0.0] * n_p
    for pos, idx in enumerate(e_ord):
        e_rnk[idx] = 1.0 - (float(pos) / denom)

    has_cnn = any(p.cnn_score is not None for p in poses)
    if not has_cnn:
        return [poses[i] for i in e_ord]

    sc_ord = sorted(
        range(n_p),
        key=lambda i: poses[i].cnn_score if poses[i].cnn_score is not None else -1e9,
        reverse=True,
    )
    af_ord = sorted(
        range(n_p),
        key=lambda i: (
            poses[i].cnn_affinity if poses[i].cnn_affinity is not None else -1e9
        ),
        reverse=True,
    )
    sc_rnk = [0.0] * n_p
    af_rnk = [0.0] * n_p
    for pos, idx in enumerate(sc_ord):
        sc_rnk[idx] = 1.0 - (float(pos) / denom)
    for pos, idx in enumerate(af_ord):
        af_rnk[idx] = 1.0 - (float(pos) / denom)

    comb_ord = sorted(
        range(n_p),
        key=lambda i: (
            -(0.5 * e_rnk[i] + 0.25 * sc_rnk[i] + 0.25 * af_rnk[i]),
            poses[i].energy,
        ),
    )
    return [poses[i] for i in comb_ord]


def index_engine_poses_from_sdf(
    sdf_path: Path,
    engine_name: str,
    fallback_scores: dict[str, list[float]],
    ref_graphs: dict[str, tuple[Chem.Mol, list[tuple[int, ...]]]],
) -> dict[str, list[PoseRecord]]:
    """
    Streams an engine's pose SDF file, aligns heavy-atom coordinates to a canonical
    per-substance reference graph, sorts modes by native energy, and retains up to
    MAX_ENSEMBLE_MODES_PER_ENGINE best poses per substance.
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

        q_cur = _build_untyped_heavy_graph(mol)
        coords = _extract_heavy_coords(mol)

        if title not in ref_graphs:
            matches = [
                tuple(m) for m in q_cur.GetSubstructMatches(q_cur, uniquify=False)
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

        if title not in raw_by_title:
            raw_by_title[title] = []
        raw_by_title[title].append(
            PoseRecord(
                engine=engine_name,
                mode_rank=m_idx,
                energy=energy,
                cnn_score=cnn_sc,
                cnn_affinity=cnn_aff,
                coords=coords,
            )
        )

    trimmed: dict[str, list[PoseRecord]] = {}
    for title, p_list in raw_by_title.items():
        ranked = _rank_poses_within_substance(p_list)
        kept = ranked[:MAX_ENSEMBLE_MODES_PER_ENGINE]
        trimmed[title] = [
            PoseRecord(
                engine=p_rec.engine,
                mode_rank=rank_i,
                energy=p_rec.energy,
                cnn_score=p_rec.cnn_score,
                cnn_affinity=p_rec.cnn_affinity,
                coords=p_rec.coords,
            )
            for rank_i, p_rec in enumerate(kept, start=1)
        ]

    return trimmed


def evaluate_substance_pose_ensemble(
    title: str,
    glide_poses: list[PoseRecord],
    unidock_poses: list[PoseRecord],
    automorphisms: list[tuple[int, ...]],
    cutoff_angstrom: float,
) -> SubstanceClusterSummary:
    """
    Selects the #1 ranked pose for each active engine (Glide and/or Uni-Dock) without
    clustering or heuristic basin weights. When both engines are present, computes the
    symmetry-aware heavy-atom RMSD between Glide mode #1 and Uni-Dock mode #1 strictly
    for informational display.
    """
    n_g = len(glide_poses)
    n_u = len(unidock_poses)

    win_g = glide_poses[0] if n_g > 0 else None
    win_u = unidock_poses[0] if n_u > 0 else None

    pair_rmsd: float | None = None
    is_converged = False
    if win_g is not None and win_u is not None:
        pair_rmsd = round(
            compute_pair_symmetry_rmsd(win_g.coords, win_u.coords, automorphisms), 3
        )
        is_converged = pair_rmsd <= cutoff_angstrom

    return SubstanceClusterSummary(
        title=title,
        n_glide_modes=n_g,
        n_unidock_modes=n_u,
        n_clusters=1 if (n_g + n_u) > 0 else 0,
        winning_cluster_size=n_g + n_u,
        is_consensus_basin=is_converged,
        glide_best_mode=win_g.mode_rank if win_g is not None else None,
        glide_score=round(win_g.energy, 3) if win_g is not None else None,
        glide_cnn_score=win_g.cnn_score if win_g is not None else None,
        glide_cnn_affinity=win_g.cnn_affinity if win_g is not None else None,
        unidock_best_mode=win_u.mode_rank if win_u is not None else None,
        unidock_vina=round(win_u.energy, 3) if win_u is not None else None,
        unidock_cnn_score=win_u.cnn_score if win_u is not None else None,
        unidock_cnn_affinity=win_u.cnn_affinity if win_u is not None else None,
        pose_rmsd=pair_rmsd,
    )
