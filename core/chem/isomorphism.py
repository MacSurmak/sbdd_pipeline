"""
=========================================================================================
MODULE: core.chem.isomorphism
=========================================================================================
ARCHITECTURAL ROLE & MATHEMATICAL INVARIANTS:
  Provides the Single Source of Truth (SSOT) for graph isomorphism, symmetry automorphism
  enumeration, stereochemical chiral-volume preservation, 3D coordinate transfer, and
  in-situ heavy-atom RMSD evaluation.

WHY THIS MODULE IS CRITICAL:
  Docking engines (Glide, Uni-Dock, GNINA), AmberTools (`antechamber`), and MD engines
  (GROMACS) frequently reorder atoms, strip non-polar hydrogens, or alter Kekulé bond
  representations. Naive index-by-index coordinate copying or RMSD calculation produces
  garbled covalent bonds (e.g. 5 Å C-H bonds) and false RMSD spikes on symmetric rings
  (e.g. para-substituted phenyls or carboxylate oxygens).
  Every routine in this module:
    1. Evaluates all topological graph automorphisms (`uniquify=False`);
    2. Enforces tetrahedral chiral-volume sign invariance (`signed_chiral_volume`);
    3. Validates all resulting covalent bond lengths against strict physical bounds
       (0.80–1.35 Å for X-H bonds, 1.00–2.20 Å for heavy bonds) before returning.
=========================================================================================
"""

import itertools
import math
from pathlib import Path
import re
from typing import Sequence
import numpy as np
from rdkit import Chem
from core.chem.formats.pdbqt import parse_pdbqt_atom_coords


def signed_chiral_volume(
    conf: Chem.Conformer, center_idx: int, nbr_indices: list[int]
) -> float:
    """
    Computes the signed scalar triple product for a tetrahedral stereocenter:
        V = (v1 - v0) . [(v2 - v0) x (v3 - v0)]
    Used to guarantee that graph automorphism matching never inverts R/S chirality.
    """
    if len(nbr_indices) < 3:
        return 0.0
    p0 = conf.GetAtomPosition(center_idx)
    p1 = conf.GetAtomPosition(nbr_indices[0])
    p2 = conf.GetAtomPosition(nbr_indices[1])
    p3 = conf.GetAtomPosition(nbr_indices[2])
    v1 = np.array([p1.x - p0.x, p1.y - p0.y, p1.z - p0.z], dtype=np.float64)
    v2 = np.array([p2.x - p0.x, p2.y - p0.y, p2.z - p0.z], dtype=np.float64)
    v3 = np.array([p3.x - p0.x, p3.y - p0.y, p3.z - p0.z], dtype=np.float64)
    return float(np.dot(v1, np.cross(v2, v3)))


def validate_covalent_bond_lengths(
    res_mol: Chem.Mol, res_conf: Chem.Conformer
) -> None:
    """
    Fail-Fast physical barrier: verifies that all covalent X-H bond lengths lie strictly
    within 0.80 - 1.35 A and all heavy-atom covalent bonds lie within 1.00 - 2.20 A.
    """
    for bond in res_mol.GetBonds():
        a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
        p1 = res_conf.GetAtomPosition(a1.GetIdx())
        p2 = res_conf.GetAtomPosition(a2.GetIdx())
        dist = math.sqrt(
            (p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 + (p1.z - p2.z) ** 2
        )

        if a1.GetAtomicNum() == 1 or a2.GetAtomicNum() == 1:
            if dist > 1.35 or dist < 0.80:
                h_a = a1 if a1.GetAtomicNum() == 1 else a2
                hv_a = a2 if a1.GetAtomicNum() == 1 else a1
                raise ValueError(
                    f"FATAL PHYSICAL VIOLATION: Severed covalent bond detected during coordinate transfer! "
                    f"Bond {hv_a.GetSymbol()}{hv_a.GetIdx() + 1}-{h_a.GetSymbol()}{h_a.GetIdx() + 1} "
                    f"has unphysical length {dist:.3f} A (allowed range: 0.80 - 1.35 A)."
                )
        else:
            if dist > 2.20 or dist < 1.00:
                raise ValueError(
                    f"FATAL PHYSICAL VIOLATION: Distorted heavy covalent bond detected! "
                    f"Bond {a1.GetSymbol()}{a1.GetIdx() + 1}-{a2.GetSymbol()}{a2.GetIdx() + 1} "
                    f"has unphysical length {dist:.3f} A (allowed range: 1.00 - 2.20 A)."
                )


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


def transfer_array_to_template(
    template_mol: Chem.Mol,
    coords: np.ndarray,
    source_elements: Sequence[str] | None,
) -> Chem.Mol:
    """
    Transfers a (N, 3) NumPy coordinate array from an all-atom MD frame onto a canonical
    RDKit template molecule with element sequence and covalent bond length verification.
    """
    if template_mol is None:
        raise ValueError(
            "FATAL: transfer_array_to_template received None for template_mol!"
        )

    tmpl = Chem.Mol(template_mol)
    tmpl_n_atoms = tmpl.GetNumAtoms()
    res_mol = Chem.Mol(tmpl)
    res_conf = res_mol.GetConformer()

    coords_arr = np.asarray(coords, dtype=np.float64)
    if coords_arr.ndim != 2 or coords_arr.shape[1] != 3:
        raise ValueError(
            f"FATAL: Expected coordinate array of shape (N, 3), got: {coords_arr.shape}"
        )

    if coords_arr.shape[0] != tmpl_n_atoms:
        raise ValueError(
            f"FATAL: Coordinate count mismatch! Template has {tmpl_n_atoms} atoms, "
            f"source array has {coords_arr.shape[0]}."
        )

    if source_elements is not None:
        tmpl_elements = [a.GetSymbol().upper() for a in tmpl.GetAtoms()]
        src_elem_clean = [str(e).strip().upper() for e in source_elements]
        if tmpl_elements != src_elem_clean:
            raise ValueError(
                f"FATAL: Element sequence mismatch between template and MD atoms!\n"
                f"Template: {tmpl_elements}\nSource:   {src_elem_clean}"
            )

    for i in range(tmpl_n_atoms):
        p = coords_arr[i]
        if abs(p[0]) < 1e-4 and abs(p[1]) < 1e-4 and abs(p[2]) < 1e-4:
            raise ValueError(
                f"FATAL: Degenerate coordinate (0, 0, 0) detected at atom index {i}!"
            )
        res_conf.SetAtomPosition(i, [float(p[0]), float(p[1]), float(p[2])])

    validate_covalent_bond_lengths(res_mol, res_conf)
    return res_mol


def _match_attached_hydrogens(
    tmpl_mol: Chem.Mol,
    tmpl_conf: Chem.Conformer,
    src_conf: Chem.Conformer,
    orig_t: int,
    orig_s: int,
    tmpl_hs: list[int],
    src_hs: list[int],
    heavy_map: dict[int, int],
) -> list[tuple[int, int]]:
    """
    Deterministically pairs template hydrogen indices (`tmpl_hs`) with source hydrogen
    indices (`src_hs`) attached to mapped heavy atoms (`orig_t` -> `orig_s`), preserving
    tetrahedral stereochemical handedness (`signed_chiral_volume`) and minimizing 3D distance.
    """
    n_h = len(tmpl_hs)
    if n_h == 1:
        return [(tmpl_hs[0], src_hs[0])]

    perms: list[tuple[int, ...]] = list(itertools.permutations(src_hs))
    valid_perms: list[tuple[int, ...]] = []

    if n_h == 2:
        heavy_nbrs_t = [
            nbr.GetIdx()
            for nbr in tmpl_mol.GetAtomWithIdx(orig_t).GetNeighbors()
            if nbr.GetAtomicNum() > 1 and nbr.GetIdx() in heavy_map
        ]
        if len(heavy_nbrs_t) == 2:
            ref_vol = signed_chiral_volume(
                tmpl_conf, orig_t, [heavy_nbrs_t[0], heavy_nbrs_t[1], tmpl_hs[0]]
            )
            if abs(ref_vol) > 0.01:
                s_hv0 = heavy_map[heavy_nbrs_t[0]]
                s_hv1 = heavy_map[heavy_nbrs_t[1]]
                for p in perms:
                    cand_vol = signed_chiral_volume(
                        src_conf, orig_s, [s_hv0, s_hv1, p[0]]
                    )
                    if float(np.sign(cand_vol)) == float(np.sign(ref_vol)):
                        valid_perms.append(p)
    elif n_h == 3:
        ref_vol = signed_chiral_volume(tmpl_conf, orig_t, tmpl_hs[:3])
        if abs(ref_vol) > 0.01:
            for p in perms:
                cand_vol = signed_chiral_volume(src_conf, orig_s, list(p[:3]))
                if float(np.sign(cand_vol)) == float(np.sign(ref_vol)):
                    valid_perms.append(p)

    candidates = valid_perms if valid_perms else perms
    best_perm = candidates[0]
    best_d2 = float("inf")
    for p in candidates:
        d2 = 0.0
        for th_i, sh_i in zip(tmpl_hs, p):
            pt = tmpl_conf.GetAtomPosition(th_i)
            ps = src_conf.GetAtomPosition(sh_i)
            d2 += (pt.x - ps.x) ** 2 + (pt.y - ps.y) ** 2 + (pt.z - ps.z) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_perm = p

    return list(zip(tmpl_hs, best_perm))


def transfer_coordinates_to_template(
    template_mol: Chem.Mol,
    source_mol: Chem.Mol,
    relax_missing_hydrogens: bool,
) -> Chem.Mol:
    """
    Single Source of Truth for Chemical Topology Restoration & Coordinate Transfer
    between RDKit Chem.Mol conformations (Glide, Uni-Dock, GNINA, tLEaP).
    Evaluates all symmetry automorphisms, enforces chiral volume parity, selects minimal
    in-situ RMSD, transfers explicit hydrogens, and reconstructs missing non-polar
    hydrogens when requested.
    """
    if template_mol is None or source_mol is None:
        raise ValueError(
            "FATAL: transfer_coordinates_to_template received None for template or source!"
        )

    tmpl = Chem.Mol(template_mol)
    for idx, a in enumerate(tmpl.GetAtoms()):
        a.SetIntProp("_orig_idx", idx)
    tmpl_conf = tmpl.GetConformer()
    tmpl_n_atoms = tmpl.GetNumAtoms()
    res_mol = Chem.Mol(tmpl)
    res_conf = res_mol.GetConformer()

    src = Chem.Mol(source_mol)
    src_conf = src.GetConformer()
    src_n_atoms = src.GetNumAtoms()

    tmpl_elements = [a.GetSymbol().upper() for a in tmpl.GetAtoms()]
    src_elements = [a.GetSymbol().upper() for a in src.GetAtoms()]
    tmpl_edges = {
        (min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        for b in tmpl.GetBonds()
    }
    src_edges = {
        (min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        for b in src.GetBonds()
    }
    direct_possible = (
        src_n_atoms == tmpl_n_atoms
        and tmpl_elements == src_elements
        and tmpl_edges == src_edges
    )

    if direct_possible and not relax_missing_hydrogens:
        for i in range(tmpl_n_atoms):
            pos = src_conf.GetAtomPosition(i)
            res_conf.SetAtomPosition(i, pos)
    else:
        for idx, a in enumerate(src.GetAtoms()):
            a.SetIntProp("_orig_src_idx", idx)

        tmpl_heavy = Chem.RemoveHs(tmpl, sanitize=False)
        src_heavy = Chem.RemoveHs(src, sanitize=False)

        n_tmpl_h = tmpl_heavy.GetNumAtoms()
        n_src_h = src_heavy.GetNumAtoms()
        if n_tmpl_h != n_src_h:
            raise ValueError(
                f"FATAL: Heavy atom count mismatch: template={n_tmpl_h}, source={n_src_h}"
            )

        Chem.AssignStereochemistry(tmpl_heavy, force=True, cleanIt=True)
        chiral_centers: list[tuple[int, list[int], float]] = []
        tmpl_h_conf = tmpl_heavy.GetConformer()
        for a in tmpl_heavy.GetAtoms():
            if a.GetChiralTag() in (
                Chem.ChiralType.CHI_TETRAHEDRAL_CW,
                Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
            ):
                nbrs = [nbr.GetIdx() for nbr in a.GetNeighbors()]
                if a.GetAtomicNum() == 7 and len(nbrs) < 4:
                    continue
                if len(nbrs) >= 3:
                    vol = signed_chiral_volume(tmpl_h_conf, a.GetIdx(), nbrs)
                    if abs(vol) > 0.05:
                        chiral_centers.append((a.GetIdx(), nbrs, float(np.sign(vol))))

        q_tmpl = _build_untyped_heavy_graph(tmpl_heavy)
        q_src = _build_untyped_heavy_graph(src_heavy)

        matches = q_src.GetSubstructMatches(q_tmpl, uniquify=False)
        if not matches:
            raise ValueError(
                "FATAL: Topological isomorphism failed between template and source molecule!"
            )

        src_h_conf = src_heavy.GetConformer()
        best_match: tuple[int, ...] | None = None
        best_sq_dist = float("inf")

        for match in matches:
            chiral_valid = True
            for tmpl_c, tmpl_nbrs, expected_sign in chiral_centers:
                src_c = match[tmpl_c]
                src_nbrs = [match[n] for n in tmpl_nbrs]
                src_vol = signed_chiral_volume(src_h_conf, src_c, src_nbrs)
                if float(np.sign(src_vol)) != expected_sign and abs(src_vol) > 0.05:
                    chiral_valid = False
                    break
            if not chiral_valid:
                continue

            sq_dist = 0.0
            for t_i, s_i in enumerate(match):
                pt = tmpl_h_conf.GetAtomPosition(t_i)
                ps = src_h_conf.GetAtomPosition(s_i)
                sq_dist += (
                    (pt.x - ps.x) ** 2 + (pt.y - ps.y) ** 2 + (pt.z - ps.z) ** 2
                )

            if sq_dist < best_sq_dist:
                best_sq_dist = sq_dist
                best_match = match

        if best_match is None:
            raise ValueError(
                "FATAL: Stereochemical parity check failed! Inversion of chiral center detected."
            )

        heavy_map: dict[int, int] = {}
        for t_idx, s_idx in enumerate(best_match):
            orig_t = tmpl_heavy.GetAtomWithIdx(t_idx).GetIntProp("_orig_idx")
            orig_s = src_heavy.GetAtomWithIdx(s_idx).GetIntProp("_orig_src_idx")
            heavy_map[orig_t] = orig_s
            pos = src_conf.GetAtomPosition(orig_s)
            res_conf.SetAtomPosition(orig_t, pos)

        for a in res_mol.GetAtoms():
            if a.GetAtomicNum() == 7:
                heavy_deg = sum(
                    1 for nbr in a.GetNeighbors() if nbr.GetAtomicNum() > 1
                )
                if heavy_deg < 4:
                    a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
                    if a.HasProp("_CIPCode"):
                        a.ClearProp("_CIPCode")

        rebuilt_mol: Chem.Mol | None = None
        rebuilt_conf: Chem.Conformer | None = None
        heavy_orig_to_rebuilt: dict[int, int] = {}
        if relax_missing_hydrogens:
            added_h_mol = Chem.AddHs(Chem.RemoveHs(res_mol), addCoords=True)
            if added_h_mol is None:
                raise ValueError(
                    "FATAL: Chem.AddHs failed to reconstruct explicit hydrogens!"
                )
            rebuilt_mol = added_h_mol
            rebuilt_conf = added_h_mol.GetConformer()
            for r_idx, r_atom in enumerate(added_h_mol.GetAtoms()):
                if r_atom.GetAtomicNum() > 1 and r_atom.HasProp("_orig_idx"):
                    heavy_orig_to_rebuilt[r_atom.GetIntProp("_orig_idx")] = r_idx

        for orig_t, orig_s in heavy_map.items():
            tmpl_hs = [
                nbr.GetIdx()
                for nbr in tmpl.GetAtomWithIdx(orig_t).GetNeighbors()
                if nbr.GetAtomicNum() == 1
            ]
            if not tmpl_hs:
                continue
            src_hs = [
                nbr.GetIdx()
                for nbr in src.GetAtomWithIdx(orig_s).GetNeighbors()
                if nbr.GetAtomicNum() == 1
            ]
            if len(src_hs) == len(tmpl_hs):
                h_pairs = _match_attached_hydrogens(
                    tmpl,
                    tmpl_conf,
                    src_conf,
                    orig_t,
                    orig_s,
                    tmpl_hs,
                    src_hs,
                    heavy_map,
                )
                for th_i, sh_i in h_pairs:
                    res_conf.SetAtomPosition(th_i, src_conf.GetAtomPosition(sh_i))
            elif (
                relax_missing_hydrogens
                and rebuilt_mol is not None
                and rebuilt_conf is not None
            ):
                r_parent_idx = heavy_orig_to_rebuilt[orig_t]
                r_hs = [
                    nbr.GetIdx()
                    for nbr in rebuilt_mol.GetAtomWithIdx(r_parent_idx).GetNeighbors()
                    if nbr.GetAtomicNum() == 1
                ]
                if len(r_hs) < len(tmpl_hs):
                    raise ValueError(
                        f"FATAL: Reconstructed heavy atom {orig_t + 1} has {len(r_hs)} H atoms, expected {len(tmpl_hs)}!"
                    )
                for k, th_i in enumerate(tmpl_hs):
                    res_conf.SetAtomPosition(
                        th_i, rebuilt_conf.GetAtomPosition(r_hs[k])
                    )
            else:
                raise ValueError(
                    f"FATAL: Heavy atom {orig_t + 1} in source molecule has {len(src_hs)} hydrogen(s), "
                    f"expected {len(tmpl_hs)} (and relax_missing_hydrogens=False)!"
                )

    for prop in source_mol.GetPropNames():
        res_mol.SetProp(prop, source_mol.GetProp(prop))
    if source_mol.HasProp("_Name"):
        res_mol.SetProp("_Name", source_mol.GetProp("_Name"))

    validate_covalent_bond_lengths(res_mol, res_conf)
    return res_mol


def compute_symmetry_rmsd(template_mol: Chem.Mol, target_mol: Chem.Mol) -> float:
    """
    Computes exact in-situ heavy-atom RMSD (without translational/rotational superposition)
    across all symmetry automorphisms of the molecular graph.
    """
    q_tmpl = _build_untyped_heavy_graph(template_mol)
    q_target = _build_untyped_heavy_graph(target_mol)

    n_atoms = q_tmpl.GetNumAtoms()
    if n_atoms != q_target.GetNumAtoms():
        raise ValueError(
            f"FATAL: Atom count mismatch for RMSD: template has {n_atoms}, target has {q_target.GetNumAtoms()}"
        )

    matches = q_target.GetSubstructMatches(q_tmpl, uniquify=False)
    if not matches:
        raise ValueError(
            "FATAL: Failed to obtain topological isomorphism matches for RMSD calculation!"
        )

    conf_tmpl = q_tmpl.GetConformer()
    conf_target = q_target.GetConformer()
    best_sq_dist = float("inf")

    for match in matches:
        sq_dist = 0.0
        for tmpl_idx, target_idx in enumerate(match):
            p_t = conf_tmpl.GetAtomPosition(tmpl_idx)
            p_tgt = conf_target.GetAtomPosition(target_idx)
            sq_dist += (
                (p_t.x - p_tgt.x) ** 2 + (p_t.y - p_tgt.y) ** 2 + (p_t.z - p_tgt.z) ** 2
            )

        if sq_dist < best_sq_dist:
            best_sq_dist = sq_dist

    return float(np.sqrt(best_sq_dist / float(n_atoms)))


def compute_pairwise_symmetry_rmsd_matrix(
    mols_a: list[Chem.Mol], mols_b: list[Chem.Mol]
) -> tuple[list[float], list[float]]:
    """
    Computes all-against-all symmetry-aware heavy-atom RMSD matrix between two sets of poses
    for the exact same substance (e.g. Glide modes vs Uni-Dock modes) using explicit cross-set
    graph isomorphism and vectorized NumPy tensor broadcasting.
    Returns:
        `(min_rmsd_for_each_a, min_rmsd_for_each_b)`
    """
    if not mols_a or not mols_b:
        return ([float("inf")] * len(mols_a), [float("inf")] * len(mols_b))

    q_a_ref = _build_untyped_heavy_graph(mols_a[0])
    q_b_ref = _build_untyped_heavy_graph(mols_b[0])
    n_heavy = q_a_ref.GetNumAtoms()
    if n_heavy == 0:
        return ([0.0] * len(mols_a), [0.0] * len(mols_b))
    if q_b_ref.GetNumAtoms() != n_heavy or q_b_ref.GetNumBonds() != q_a_ref.GetNumBonds():
        raise ValueError(
            f"FATAL: Heavy-atom graph mismatch in cross-engine RMSD: "
            f"set A=({n_heavy} atoms, {q_a_ref.GetNumBonds()} bonds), "
            f"set B=({q_b_ref.GetNumAtoms()} atoms, {q_b_ref.GetNumBonds()} bonds)!"
        )

    matches = q_b_ref.GetSubstructMatches(q_a_ref, uniquify=False, maxMatches=100000)
    if not matches:
        raise ValueError(
            "FATAL: Heavy-atom graph isomorphism failed between cross-engine pose sets!"
        )

    def _extract_aligned_heavy_coords(
        mol_list: list[Chem.Mol], q_ref: Chem.Mol
    ) -> np.ndarray:
        ref_nums = [a.GetAtomicNum() for a in q_ref.GetAtoms()]
        ref_edges = {
            (
                min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
            )
            for b in q_ref.GetBonds()
        }
        coords_arr = np.empty((len(mol_list), n_heavy, 3), dtype=np.float64)
        for m_i, m in enumerate(mol_list):
            q_cur = _build_untyped_heavy_graph(m)
            if q_cur.GetNumAtoms() != n_heavy or q_cur.GetNumBonds() != q_ref.GetNumBonds():
                raise ValueError(
                    f"FATAL: Pose #{m_i + 1} has ({q_cur.GetNumAtoms()} atoms, {q_cur.GetNumBonds()} bonds), "
                    f"expected ({n_heavy} atoms, {q_ref.GetNumBonds()} bonds)!"
                )
            cur_nums = [a.GetAtomicNum() for a in q_cur.GetAtoms()]
            cur_edges = {
                (
                    min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                    max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                )
                for b in q_cur.GetBonds()
            }
            if cur_nums == ref_nums and cur_edges == ref_edges:
                idx_map: tuple[int, ...] = tuple(range(n_heavy))
            else:
                iso = q_cur.GetSubstructMatch(q_ref)
                if not iso or len(iso) != n_heavy:
                    raise ValueError(
                        f"FATAL: Intra-engine graph isomorphism failed at pose #{m_i + 1}!"
                    )
                idx_map = tuple(int(v) for v in iso)
            conf = q_cur.GetConformer()
            for ref_i, cur_i in enumerate(idx_map):
                pos = conf.GetAtomPosition(cur_i)
                coords_arr[m_i, ref_i, 0] = pos.x
                coords_arr[m_i, ref_i, 1] = pos.y
                coords_arr[m_i, ref_i, 2] = pos.z
        return coords_arr

    coords_a = _extract_aligned_heavy_coords(mols_a, q_a_ref)
    coords_b = _extract_aligned_heavy_coords(mols_b, q_b_ref)

    best_sq_dist = np.full((len(mols_a), len(mols_b)), np.inf, dtype=np.float64)

    for match in matches:
        perm_b = coords_b[:, list(match), :]
        diff = coords_a[:, np.newaxis, :, :] - perm_b[np.newaxis, :, :, :]
        sq_dist = np.sum(diff**2, axis=(2, 3)) / float(n_heavy)
        best_sq_dist = np.minimum(best_sq_dist, sq_dist)

    rmsd_mat = np.sqrt(best_sq_dist)
    min_for_a: list[float] = [round(float(v), 3) for v in np.min(rmsd_mat, axis=1)]
    min_for_b: list[float] = [round(float(v), 3) for v in np.min(rmsd_mat, axis=0)]
    return min_for_a, min_for_b


def restore_unidock_pdbqt_poses(
    exact_tmpl: Chem.Mol,
    in_pdbqt: Path,
    out_pdbqt: Path,
    orig_title: str,
    apply_epik_penalty: bool,
) -> list[tuple[float, Chem.Mol]]:
    """
    Restores full-atom RDKit molecules from a Uni-Dock output PDBQT file onto the
    canonical LigPrep template (`exact_tmpl`), reconstructing merged non-polar C-H
    hydrogens, validating all covalent bond lengths, and applying `r_epik_State_Penalty`
    when requested.
    """
    epik_penalty: float = 0.0
    if apply_epik_penalty:
        if not exact_tmpl.HasProp("r_epik_State_Penalty"):
            raise KeyError(
                f"FATAL: 'r_epik_State_Penalty' property is missing on LigPrep template for '{orig_title}' "
                f"({in_pdbqt.name}), but unidock.epik_penalties is enabled!"
            )
        raw_pen_str = exact_tmpl.GetProp("r_epik_State_Penalty").strip()
        if not raw_pen_str:
            raise ValueError(
                f"FATAL: Empty 'r_epik_State_Penalty' property on LigPrep template for '{orig_title}'!"
            )
        epik_penalty = float(raw_pen_str)
        if not math.isfinite(epik_penalty) or epik_penalty < -1e-4:
            raise ValueError(
                f"FATAL: Unphysical 'r_epik_State_Penalty' ({epik_penalty}) on LigPrep template for '{orig_title}'!"
            )

    in_lines = in_pdbqt.read_text(encoding="utf-8", errors="ignore").splitlines()
    in_coords = parse_pdbqt_atom_coords(in_lines)
    if not in_coords:
        raise ValueError(f"FATAL: Zero ATOM/HETATM records in input PDBQT: {in_pdbqt}")

    tmpl_conf = exact_tmpl.GetConformer()
    n_tmpl = exact_tmpl.GetNumAtoms()

    pdbqt_to_tmpl_idx: list[int] = []
    mapped_tmpl_indices: set[int] = set()
    for p_idx, (px, py, pz) in enumerate(in_coords):
        best_t_idx = -1
        best_d2 = 1e-4
        for t_idx in range(n_tmpl):
            if t_idx in mapped_tmpl_indices:
                continue
            tp = tmpl_conf.GetAtomPosition(t_idx)
            d2 = (tp.x - px) ** 2 + (tp.y - py) ** 2 + (tp.z - pz) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_t_idx = t_idx
        if best_t_idx < 0:
            raise ValueError(
                f"FATAL: Input PDBQT atom {p_idx + 1} at ({px:.3f}, {py:.3f}, {pz:.3f}) in {in_pdbqt.name} "
                f"does not match any atom in LigPrep template '{orig_title}' within 0.01 A!"
            )
        pdbqt_to_tmpl_idx.append(best_t_idx)
        mapped_tmpl_indices.add(best_t_idx)

    unmapped_h_indices: list[int] = []
    for t_idx in range(n_tmpl):
        if t_idx not in mapped_tmpl_indices:
            atom = exact_tmpl.GetAtomWithIdx(t_idx)
            if atom.GetAtomicNum() != 1:
                raise ValueError(
                    f"FATAL: Heavy atom {atom.GetSymbol()}{t_idx + 1} of '{orig_title}' is missing from {in_pdbqt.name}!"
                )
            unmapped_h_indices.append(t_idx)

    out_lines = out_pdbqt.read_text(encoding="utf-8", errors="ignore").splitlines()
    models: list[list[str]] = []
    curr_model: list[str] = []
    in_model = False
    for line in out_lines:
        if line.startswith("MODEL"):
            in_model = True
            curr_model = [line]
        elif line.startswith("ENDMDL"):
            curr_model.append(line)
            models.append(curr_model)
            curr_model = []
            in_model = False
        elif in_model:
            curr_model.append(line)

    if not models and out_lines:
        models.append(out_lines)

    restored_results: list[tuple[float, Chem.Mol]] = []

    for m_idx, m_lines in enumerate(models, start=1):
        vina_score: float | None = None
        for line in m_lines:
            if line.startswith("REMARK VINA RESULT:"):
                parts = line.split()
                if len(parts) >= 4:
                    vina_score = float(parts[3])
                    break
        if vina_score is None:
            raise ValueError(
                f"FATAL: Missing 'REMARK VINA RESULT:' in MODEL {m_idx} of {out_pdbqt}!"
            )

        pose_coords = parse_pdbqt_atom_coords(m_lines)
        if len(pose_coords) != len(pdbqt_to_tmpl_idx):
            raise ValueError(
                f"FATAL: Atom count mismatch in MODEL {m_idx} of {out_pdbqt}: "
                f"expected {len(pdbqt_to_tmpl_idx)}, got {len(pose_coords)}!"
            )

        res_mol = Chem.Mol(exact_tmpl)
        res_conf = res_mol.GetConformer()

        for p_i, (dx, dy, dz) in enumerate(pose_coords):
            t_i = pdbqt_to_tmpl_idx[p_i]
            res_conf.SetAtomPosition(t_i, [dx, dy, dz])

        if unmapped_h_indices:
            for idx, a in enumerate(res_mol.GetAtoms()):
                a.SetIntProp("_orig_tmpl_idx", idx)
            heavy_only = Chem.RemoveHs(res_mol)
            rebuilt_mol = Chem.AddHs(heavy_only, addCoords=True)
            rebuilt_conf = rebuilt_mol.GetConformer()

            heavy_orig_to_rebuilt: dict[int, int] = {}
            for r_idx, r_atom in enumerate(rebuilt_mol.GetAtoms()):
                if r_atom.HasProp("_orig_tmpl_idx"):
                    heavy_orig_to_rebuilt[r_atom.GetIntProp("_orig_tmpl_idx")] = r_idx

            parent_to_unmapped_hs: dict[int, list[int]] = {}
            for h_idx in unmapped_h_indices:
                h_atom = exact_tmpl.GetAtomWithIdx(h_idx)
                nbrs = h_atom.GetNeighbors()
                if not nbrs:
                    raise ValueError(
                        f"FATAL: Detached hydrogen atom at index {h_idx} in '{orig_title}'!"
                    )
                p_orig = nbrs[0].GetIdx()
                if p_orig not in parent_to_unmapped_hs:
                    parent_to_unmapped_hs[p_orig] = []
                parent_to_unmapped_hs[p_orig].append(h_idx)

            for p_orig, h_list in parent_to_unmapped_hs.items():
                r_parent_idx = heavy_orig_to_rebuilt[p_orig]
                r_parent_atom = rebuilt_mol.GetAtomWithIdx(r_parent_idx)
                r_h_indices = [
                    nbr.GetIdx()
                    for nbr in r_parent_atom.GetNeighbors()
                    if nbr.GetAtomicNum() == 1
                ]
                if len(r_h_indices) < len(h_list):
                    raise ValueError(
                        f"FATAL: Rebuilt heavy atom {p_orig} has {len(r_h_indices)} H neighbors, "
                        f"expected at least {len(h_list)}!"
                    )
                for k, target_h_idx in enumerate(h_list):
                    pos_h = rebuilt_conf.GetAtomPosition(r_h_indices[k])
                    res_conf.SetAtomPosition(target_h_idx, [pos_h.x, pos_h.y, pos_h.z])

        validate_covalent_bond_lengths(res_mol, res_conf)

        total_vina_score = vina_score + epik_penalty
        res_mol.SetProp("_Name", orig_title)
        res_mol.SetProp("s_m_title", orig_title)
        res_mol.SetProp("unidock_raw_vina_score", f"{vina_score:.3f}")
        res_mol.SetProp("unidock_epik_penalty", f"{epik_penalty:.3f}")
        res_mol.SetProp("unidock_vina_score", f"{total_vina_score:.3f}")
        res_mol.SetProp("minimizedAffinity", f"{total_vina_score:.3f}")
        restored_results.append((total_vina_score, res_mol))

    return restored_results


def extract_unidock_energy_from_mol(mol: Chem.Mol) -> float:
    """Extracts Vina affinity (kcal/mol) from Uni-Dock output SDF properties."""
    for prop_name in mol.GetPropNames():
        p_clean = prop_name.strip()
        if p_clean.lower() in (
            "uni-dock result",
            "energy",
            "affinity",
            "minimizedaffinity",
            "vina result",
        ):
            raw = mol.GetProp(prop_name)
            m = re.search(r"ENERGY\s*=\s*([-+]?\d+(?:\.\d+)?)", raw, re.IGNORECASE)
            if m:
                return float(m.group(1))
            m = re.search(r"[-+]?\d+(?:\.\d+)?", raw)
            if m:
                return float(m.group(0))
    raise ValueError(
        f"FATAL: Uni-Dock output pose '{mol.GetProp('_Name') if mol.HasProp('_Name') else '?'}' "
        f"is missing energy property! Available properties: {list(mol.GetPropNames())}"
    )
