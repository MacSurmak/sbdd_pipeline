"""Combat-grade tests for sbdd.domain.chem.ensemble (symmetry RMSD, energy ranking, SDF indexing)."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom

from sbdd.domain.chem.ensemble import (
    PoseRecord,
    compute_pair_symmetry_rmsd,
    evaluate_substance_pose_ensemble,
    index_engine_poses_from_sdf,
    rank_and_trim_sdf_mols,
    rank_poses_by_docking_energy,
    select_physical_pose_order,
)
from sbdd.domain.chem.sdf import write_v2000_sdf

_SHIFT_X: Final[float] = 3.0
_SHIFT_Y: Final[float] = 4.0
_EXPECTED_SHIFT_RMSD: Final[float] = 5.0
_ZERO_TOL: Final[float] = 1e-6
_EXPECTED_TWO_MODES: Final[int] = 2
_EXPECTED_THREE_MODES: Final[int] = 3
_EXPECTED_BENZENE_HEAVY_ATOMS: Final[int] = 6
_EXPECTED_BENZENE_AUTOMORPHISMS: Final[int] = 12


def _make_3d_mol(smiles: str, *, title: str, seed: int = 42) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = seed
    rc = rdDistGeom.EmbedMolecule(mol, params)
    assert rc == 0
    mol.SetProp("_Name", title)
    return mol


def _translate_mol(mol: Chem.Mol, *, dx: float, dy: float, dz: float) -> Chem.Mol:
    clone = Chem.Mol(mol)
    conf = clone.GetConformer()
    for idx in range(clone.GetNumAtoms()):
        pos = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(idx, (pos.x + dx, pos.y + dy, pos.z + dz))
    return clone


def _coords_from_heavy(mol: Chem.Mol) -> np.ndarray:
    heavy = Chem.RemoveHs(mol, sanitize=False)
    conf = heavy.GetConformer()
    arr = np.empty((heavy.GetNumAtoms(), 3), dtype=np.float64)
    for idx in range(heavy.GetNumAtoms()):
        pos = conf.GetAtomPosition(idx)
        arr[idx, 0] = pos.x
        arr[idx, 1] = pos.y
        arr[idx, 2] = pos.z
    return arr


@pytest.mark.parametrize(
    ("energies", "expected_order"),
    [
        ([], []),
        ([-7.5], [0]),
        ([-6.0, -9.2, -7.1], [1, 2, 0]),
        ([-8.0, -8.0, -9.0, -8.0], [2, 0, 1, 3]),
        ([1.5, -0.5, 0.0], [1, 2, 0]),
    ],
)
def test_select_physical_pose_order_invariants(
    energies: list[float], expected_order: list[int]
) -> None:
    assert select_physical_pose_order(energies) == expected_order


def test_rank_poses_ignores_auxiliary_metrics_and_preserves_physical_energy() -> None:
    empty = np.empty((0, 3), dtype=np.float64)
    poses = [
        PoseRecord(
            engine="unidock",
            mode_rank=1,
            energy=-6.5,
            cnn_score=0.99,
            cnn_affinity=9.8,
            mmgbsa_dg=-95.0,
            coords=empty,
        ),
        PoseRecord(
            engine="unidock",
            mode_rank=2,
            energy=-9.1,
            cnn_score=0.12,
            cnn_affinity=4.1,
            mmgbsa_dg=-20.0,
            coords=empty,
        ),
        PoseRecord(
            engine="unidock",
            mode_rank=3,
            energy=-9.1,
            cnn_score=0.80,
            cnn_affinity=7.5,
            mmgbsa_dg=-50.0,
            coords=empty,
        ),
    ]
    ranked = rank_poses_by_docking_energy(poses)
    assert [p.mode_rank for p in ranked] == [2, 3, 1]


def test_compute_pair_symmetry_rmsd_benzene_cyclic_permutation_and_translation() -> None:
    benzene = _make_3d_mol("c1ccccc1", title="BENZ")
    coords_a = _coords_from_heavy(benzene)
    assert coords_a.shape == (_EXPECTED_BENZENE_HEAVY_ATOMS, 3)

    # Cyclic shift of ring atoms mimics 60-degree in-plane symmetry rotation
    cyclic_perm = [1, 2, 3, 4, 5, 0]
    coords_rotated = coords_a[cyclic_perm, :]
    naive_rmsd = compute_pair_symmetry_rmsd(
        coords_a, coords_rotated, [tuple(range(_EXPECTED_BENZENE_HEAVY_ATOMS))]
    )
    assert naive_rmsd > 1.0

    heavy = Chem.RemoveHs(benzene, sanitize=False)
    automorphisms = [
        tuple(m) for m in heavy.GetSubstructMatches(heavy, uniquify=False)
    ]
    assert len(automorphisms) == _EXPECTED_BENZENE_AUTOMORPHISMS

    sym_rmsd = compute_pair_symmetry_rmsd(coords_a, coords_rotated, automorphisms)
    assert sym_rmsd < _ZERO_TOL

    # Rigid translation by (3, 4, 0) must yield exact 5.0 Angstrom RMSD
    coords_shifted = coords_a + np.array([_SHIFT_X, _SHIFT_Y, 0.0], dtype=np.float64)
    shifted_rmsd = compute_pair_symmetry_rmsd(coords_a, coords_shifted, automorphisms)
    assert abs(shifted_rmsd - _EXPECTED_SHIFT_RMSD) < _ZERO_TOL


@pytest.mark.parametrize(
    ("shape_a", "shape_b"),
    [
        ((0, 3), (0, 3)),
        ((0, 3), (3, 3)),
        ((4, 3), (3, 3)),
    ],
)
def test_compute_pair_symmetry_rmsd_empty_or_mismatched_returns_zero(
    shape_a: tuple[int, int], shape_b: tuple[int, int]
) -> None:
    arr_a = np.zeros(shape_a, dtype=np.float64)
    arr_b = np.ones(shape_b, dtype=np.float64)
    assert compute_pair_symmetry_rmsd(arr_a, arr_b, [(0,)]) == 0.0


@pytest.mark.parametrize(
    "prop_tag",
    [
        "r_i_docking_score",
        "docking_score",
        "r_i_glide_gscore",
        "unidock_vina_score",
        "minimizedAffinity",
        "affinity",
    ],
)
def test_rank_and_trim_sdf_mols_across_all_score_tags(prop_tag: str) -> None:
    m1 = _make_3d_mol("CCO", title="ETH", seed=1)
    m2 = _make_3d_mol("CCO", title="ETH", seed=2)
    m3 = _make_3d_mol("CCO", title="ETH", seed=3)
    m1.SetProp(prop_tag, "-5.2")
    m2.SetProp(prop_tag, "-8.9")
    # m3 intentionally lacks the energy tag -> ranked last (inf)

    trimmed = rank_and_trim_sdf_mols([m1, m2, m3], max_poses=_EXPECTED_TWO_MODES)
    assert len(trimmed) == _EXPECTED_TWO_MODES
    assert trimmed[0].GetProp(prop_tag) == "-8.9"
    assert trimmed[0].GetProp("unidock_mode_rank") == "1"
    assert trimmed[1].GetProp(prop_tag) == "-5.2"
    assert trimmed[1].GetProp("unidock_mode_rank") == "2"

    # max_poses=0 keeps all, empty list returns [], single mol tagged "1"
    all_kept = rank_and_trim_sdf_mols([m1, m2, m3], max_poses=0)
    assert len(all_kept) == _EXPECTED_THREE_MODES
    assert all_kept[2].GetProp("unidock_mode_rank") == "3"
    assert rank_and_trim_sdf_mols([], max_poses=5) == []
    single = rank_and_trim_sdf_mols([_make_3d_mol("CCO", title="ONE")], max_poses=5)
    assert len(single) == 1
    assert single[0].GetProp("unidock_mode_rank") == "1"


def test_index_engine_poses_from_sdf_missing_empty_and_corrupted(tmp_path: Path) -> None:
    ref_graphs: dict[str, tuple[Chem.Mol, list[tuple[int, ...]]]] = {}

    missing = tmp_path / "does_not_exist.sdf"
    assert index_engine_poses_from_sdf(missing, "unidock", {}, ref_graphs, True) == {}

    empty_sdf = tmp_path / "empty.sdf"
    empty_sdf.write_text("", encoding="utf-8")
    assert index_engine_poses_from_sdf(empty_sdf, "unidock", {}, ref_graphs, True) == {}

    corrupt_sdf = tmp_path / "corrupt.sdf"
    corrupt_sdf.write_text("BROKEN_MOL\n  not a valid header\n$$$$\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Corrupted molecule record at index 1"):
        index_engine_poses_from_sdf(corrupt_sdf, "unidock", {}, ref_graphs, True)


def test_index_engine_poses_aligns_renumbered_atoms_and_evaluates_dual_engine(
    tmp_path: Path,
) -> None:
    # Build reference phenol molecule for Uni-Dock
    phenol_base = _make_3d_mol("Oc1ccccc1", title="PHENOL", seed=7)
    phenol_u1 = Chem.Mol(phenol_base)
    phenol_u1.SetProp("unidock_vina_score", "-6.2504")
    phenol_u1.SetProp("CNNscore", "0.55")
    phenol_u1.SetProp("CNNaffinity", "6.10")
    phenol_u1.SetProp("MMGBSA_dG_Bind", "-31.4567")

    phenol_u2 = _translate_mol(phenol_base, dx=_SHIFT_X, dy=_SHIFT_Y, dz=0.0)
    phenol_u2.SetProp("unidock_vina_score", "-8.4321")
    phenol_u2.SetProp("CNNscore", "0.88")
    phenol_u2.SetProp("CNNaffinity", "7.42")
    phenol_u2.SetProp("MMGBSA_dG_Bind", "-44.1234")

    # Add a mismatched-atom-count impostor with the same title -> must be skipped
    impostor = _make_3d_mol("CCO", title="PHENOL", seed=9)
    impostor.SetProp("unidock_vina_score", "-99.0")

    # Add an untitled molecule -> must be skipped
    untitled = _make_3d_mol("CCO", title="", seed=11)
    untitled.SetProp("unidock_vina_score", "-10.0")

    unidock_sdf = tmp_path / "unidock.sdf"
    write_v2000_sdf(unidock_sdf, [phenol_u1, phenol_u2, impostor, untitled])

    # Build Glide pose with REVERSED atom ordering and energy supplied via fallback_scores
    rev_order = list(reversed(range(phenol_base.GetNumAtoms())))
    phenol_glide = Chem.RenumberAtoms(phenol_base, rev_order)
    phenol_glide.SetProp("_Name", "PHENOL")
    phenol_glide.SetProp("CNNscore", "0.91")
    phenol_glide.SetProp("CNNaffinity", "7.95")
    phenol_glide.SetProp("r_psp_MMGBSA_dG_Bind", "-50.9876")
    glide_sdf = tmp_path / "glide.sdf"
    write_v2000_sdf(glide_sdf, [phenol_glide])

    ref_graphs: dict[str, tuple[Chem.Mol, list[tuple[int, ...]]]] = {}
    u_indexed = index_engine_poses_from_sdf(
        unidock_sdf, "unidock", {}, ref_graphs, compute_geometry=True
    )
    g_indexed = index_engine_poses_from_sdf(
        glide_sdf,
        "glide",
        fallback_scores={"PHENOL": [-9.1234]},
        ref_graphs=ref_graphs,
        compute_geometry=True,
    )

    assert "PHENOL" in u_indexed
    assert len(u_indexed["PHENOL"]) == _EXPECTED_TWO_MODES
    # Mode 2 (-8.4321) must rank ahead of mode 1 (-6.2504) while keeping physical mode_rank=2
    assert u_indexed["PHENOL"][0].mode_rank == _EXPECTED_TWO_MODES
    assert g_indexed["PHENOL"][0].mode_rank == 1

    _, automorphisms = ref_graphs["PHENOL"]
    summary = evaluate_substance_pose_ensemble(
        title="PHENOL",
        glide_poses=g_indexed["PHENOL"],
        unidock_poses=u_indexed["PHENOL"],
        automorphisms=automorphisms,
    )
    assert summary.title == "PHENOL"
    assert summary.n_glide_modes == 1
    assert summary.n_unidock_modes == _EXPECTED_TWO_MODES
    assert summary.glide_best_mode == 1
    assert summary.glide_score == pytest.approx(-9.123)
    assert summary.glide_mmgbsa == pytest.approx(-50.988)
    assert summary.unidock_best_mode == _EXPECTED_TWO_MODES
    assert summary.unidock_vina == pytest.approx(-8.432)
    assert summary.unidock_mmgbsa == pytest.approx(-44.123)
    # Glide is at origin (with reversed atom indices aligned back); Uni-Dock winner is shifted by (3,4,0)
    assert summary.pose_rmsd == pytest.approx(_EXPECTED_SHIFT_RMSD, abs=1e-3)

    # Single-engine summary leaves counterpart fields and pose_rmsd as None
    u_only = evaluate_substance_pose_ensemble(
        title="PHENOL",
        glide_poses=[],
        unidock_poses=u_indexed["PHENOL"],
        automorphisms=automorphisms,
    )
    assert u_only.glide_best_mode is None
    assert u_only.glide_score is None
    assert u_only.pose_rmsd is None

    # compute_geometry=False skips coordinates while retaining energy ranking
    no_geom = index_engine_poses_from_sdf(
        unidock_sdf, "unidock", {}, {}, compute_geometry=False
    )
    assert no_geom["PHENOL"][0].coords.shape == (0, 3)
