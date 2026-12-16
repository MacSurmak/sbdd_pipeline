"""Combat-grade unit tests for PDBQT conversion, graph isomorphism, and Uni-Dock engine adapter."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import sys
from typing import Final
import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers

from sbdd.domain.chem.isomorphism import (
    compute_pairwise_symmetry_rmsd_matrix,
    compute_symmetry_rmsd,
    extract_unidock_energy_from_mol,
    restore_unidock_pdbqt_poses,
    transfer_coordinates_to_template,
    validate_covalent_bond_lengths,
)
from sbdd.domain.chem.pdbqt import (
    convert_prepared_mol_to_pdbqt,
    convert_receptor_pdb_to_pdbqt,
    parse_pdbqt_atom_coords,
)
from sbdd.domain.chem.sdf import read_all_sdf_mols, write_v2000_sdf
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.docking import (
    UniDockAdapter,
    UniDockTaskConfig,
    build_docking_pose_set,
    register_docking_adapters,
)
from sbdd.orchestration.contracts import TaskInputArtifact, TaskSpec
from sbdd.orchestration.registry import EngineRegistry
from sbdd.orchestration.worker import execute_registered_task
from sbdd.storage.nfs import NfsArtifactStore

_EXPECTED_REC_PDBQT_ATOMS: Final[int] = 6
_EXPECTED_PROPANOIC_PDBQT_ATOMS: Final[int] = 6
_EXPECTED_MOCK_MODES: Final[int] = 2


def _make_3d_mol(smiles: str, title: str, *, seed: int = 42) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = seed
    rc = rdDistGeom.EmbedMolecule(mol, params)
    assert rc == 0
    rdForceFieldHelpers.MMFFOptimizeMolecule(mol)
    mol.SetProp("_Name", title)
    return mol


def _translate_mol(mol: Chem.Mol, dx: float, dy: float, dz: float) -> Chem.Mol:
    moved = Chem.Mol(mol)
    conf = moved.GetConformer()
    for idx in range(moved.GetNumAtoms()):
        p = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(idx, [p.x + dx, p.y + dy, p.z + dz])
    return moved


def _write_minimal_receptor_pdb(path: Path) -> None:
    """Writes a minimal holo receptor PDB with polar N-H, C-H, carbonyl O, and Zn2+."""
    pdb_text = "\n".join(
        [
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N",
            "ATOM      2  H   ALA A   1      -0.980   0.000   0.000  1.00  0.00           H",
            "ATOM      3  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C",
            "ATOM      4  HA  ALA A   1       1.820   1.020   0.000  1.00  0.00           H",
            "ATOM      5  C   ALA A   1       2.009   0.000   1.420  1.00  0.00           C",
            "ATOM      6  O   ALA A   1       1.251   0.000   2.390  1.00  0.00           O",
            "HETATM    7 ZN    ZN A 201       5.000   5.000   5.000  1.00  0.00          ZN",
            "END",
        ]
    )
    path.write_text(pdb_text + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. PDBQT receptor & ligand conversion
# ---------------------------------------------------------------------------


def test_convert_receptor_pdb_to_pdbqt_strips_nonpolar_h_and_keeps_polar_h_and_metal(
    tmp_path: Path,
) -> None:
    rec_pdb = tmp_path / "rec.pdb"
    rec_pdbqt = tmp_path / "rec.pdbqt"
    _write_minimal_receptor_pdb(rec_pdb)

    convert_receptor_pdb_to_pdbqt(rec_pdb, rec_pdbqt)
    lines = rec_pdbqt.read_text(encoding="utf-8").splitlines()
    assert len(lines) == _EXPECTED_REC_PDBQT_ATOMS

    types_by_name = {ln[12:16].strip(): ln[-2:].strip() for ln in lines}
    assert "HA" not in types_by_name
    assert types_by_name["H"] == "HD"
    assert types_by_name["N"] == "N"
    assert types_by_name["CA"] == "C"
    assert types_by_name["O"] == "OA"
    assert types_by_name["ZN"] == "Zn"


def test_convert_receptor_pdb_to_pdbqt_fail_fast_on_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing or empty"):
        convert_receptor_pdb_to_pdbqt(tmp_path / "missing.pdb", tmp_path / "out.pdbqt")


def test_convert_prepared_mol_to_pdbqt_produces_meeko_torsion_tree(
    tmp_path: Path,
) -> None:
    mol = _make_3d_mol("CCC(=O)O", "propanoic_acid")
    out_pdbqt = tmp_path / "lig.pdbqt"
    n_torsions = convert_prepared_mol_to_pdbqt(mol, out_pdbqt)

    text = out_pdbqt.read_text(encoding="utf-8")
    assert "ROOT" in text
    assert "TORSDOF" in text
    assert n_torsions >= 1
    coords = parse_pdbqt_atom_coords(text.splitlines())
    assert len(coords) == _EXPECTED_PROPANOIC_PDBQT_ATOMS


# ---------------------------------------------------------------------------
# 2. Isomorphism, stereochemical parity & symmetry RMSD
# ---------------------------------------------------------------------------


def test_compute_symmetry_rmsd_invariant_to_para_phenyl_flip_and_exact_translation() -> None:
    mol = _make_3d_mol("Cc1ccc(O)cc1", "p_cresol")
    assert compute_symmetry_rmsd(mol, mol) == pytest.approx(0.0, abs=1e-6)
    shifted = _translate_mol(mol, 3.0, 0.0, 0.0)
    assert compute_symmetry_rmsd(mol, shifted) == pytest.approx(3.0, abs=1e-6)

    order = list(reversed(range(mol.GetNumAtoms())))
    reordered = Chem.RenumberAtoms(mol, order)
    assert compute_symmetry_rmsd(mol, reordered) == pytest.approx(0.0, abs=1e-6)

    min_a, min_b = compute_pairwise_symmetry_rmsd_matrix([mol], [reordered, shifted])
    assert min_a == [0.0]
    assert min_b == [0.0, 3.0]


def test_transfer_coordinates_to_template_reconstructs_missing_hs_and_rejects_chiral_inversion() -> None:
    mol_r = _make_3d_mol("C[C@H](F)Cl", "chiral_r")
    heavy_only = Chem.RemoveHs(mol_r)
    rebuilt = transfer_coordinates_to_template(
        mol_r, heavy_only, relax_missing_hydrogens=True
    )
    assert rebuilt.GetNumAtoms() == mol_r.GetNumAtoms()
    assert compute_symmetry_rmsd(mol_r, rebuilt) == pytest.approx(0.0, abs=1e-5)
    validate_covalent_bond_lengths(rebuilt, rebuilt.GetConformer())

    with pytest.raises(ValueError, match="relax_missing_hydrogens=False"):
        transfer_coordinates_to_template(
            mol_r, heavy_only, relax_missing_hydrogens=False
        )

    inverted = Chem.Mol(mol_r)
    inv_conf = inverted.GetConformer()
    for idx in range(inverted.GetNumAtoms()):
        p = inv_conf.GetAtomPosition(idx)
        inv_conf.SetAtomPosition(idx, [p.x, p.y, -p.z])
    with pytest.raises(ValueError, match="Inversion of chiral center"):
        transfer_coordinates_to_template(
            mol_r, inverted, relax_missing_hydrogens=True
        )


def test_validate_covalent_bond_lengths_rejects_severed_bond() -> None:
    mol = _make_3d_mol("CCO", "ethanol")
    broken = Chem.Mol(mol)
    conf = broken.GetConformer()
    p = conf.GetAtomPosition(0)
    conf.SetAtomPosition(0, [p.x + 5.0, p.y, p.z])
    with pytest.raises(ValueError, match="FATAL PHYSICAL VIOLATION"):
        validate_covalent_bond_lengths(broken, conf)


# ---------------------------------------------------------------------------
# 3. Uni-Dock PDBQT pose restoration + Epik state penalty invariant
# ---------------------------------------------------------------------------


def _build_mock_unidock_out_pdbqt(
    in_pdbqt: Path, out_pdbqt: Path, scores: list[float]
) -> None:
    atom_lines = [
        ln
        for ln in in_pdbqt.read_text(encoding="utf-8").splitlines()
        if ln.startswith(("ATOM  ", "HETATM"))
    ]
    blocks: list[str] = []
    for idx, score in enumerate(scores, start=1):
        blocks.append(f"MODEL {idx}")
        blocks.append(f"REMARK VINA RESULT:   {score:7.3f}      0.000      0.000")
        blocks.extend(atom_lines)
        blocks.append("ENDMDL")
    out_pdbqt.write_text("\n".join(blocks) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("apply_epik", "epik_pen", "raw_score", "expected_total"),
    [
        (False, None, -8.500, -8.500),
        (True, 0.000, -8.500, -8.500),
        (True, 1.250, -8.500, -7.250),
    ],
)
def test_restore_unidock_pdbqt_poses_applies_epik_penalty_and_restores_ch(
    tmp_path: Path,
    apply_epik: bool,
    epik_pen: float | None,
    raw_score: float,
    expected_total: float,
) -> None:
    tmpl = _make_3d_mol("CCO", "ethanol_state1")
    if epik_pen is not None:
        tmpl.SetProp("r_epik_State_Penalty", f"{epik_pen:.3f}")
    in_pdbqt = tmp_path / "lig_00000.pdbqt"
    out_pdbqt = tmp_path / "lig_00000_out.pdbqt"
    convert_prepared_mol_to_pdbqt(tmpl, in_pdbqt)
    _build_mock_unidock_out_pdbqt(in_pdbqt, out_pdbqt, [raw_score])

    restored = restore_unidock_pdbqt_poses(
        tmpl, in_pdbqt, out_pdbqt, "ethanol_state1", apply_epik
    )
    assert len(restored) == 1
    score, mol = restored[0]
    assert score == pytest.approx(expected_total, abs=1e-6)
    assert mol.GetNumAtoms() == tmpl.GetNumAtoms()
    assert float(mol.GetProp("unidock_raw_vina_score")) == pytest.approx(raw_score, abs=1e-3)
    assert float(mol.GetProp("unidock_vina_score")) == pytest.approx(expected_total, abs=1e-3)
    assert extract_unidock_energy_from_mol(mol) == pytest.approx(expected_total, abs=1e-3)


def test_restore_unidock_pdbqt_poses_fail_fast_on_missing_or_negative_epik_penalty(
    tmp_path: Path,
) -> None:
    tmpl = _make_3d_mol("CCO", "ethanol_no_epik")
    in_pdbqt = tmp_path / "in.pdbqt"
    out_pdbqt = tmp_path / "out.pdbqt"
    convert_prepared_mol_to_pdbqt(tmpl, in_pdbqt)
    _build_mock_unidock_out_pdbqt(in_pdbqt, out_pdbqt, [-7.0])

    with pytest.raises(KeyError, match="r_epik_State_Penalty"):
        restore_unidock_pdbqt_poses(tmpl, in_pdbqt, out_pdbqt, "ethanol_no_epik", True)

    tmpl.SetProp("r_epik_State_Penalty", "-0.5")
    with pytest.raises(ValueError, match="Unphysical"):
        restore_unidock_pdbqt_poses(tmpl, in_pdbqt, out_pdbqt, "ethanol_no_epik", True)


# ---------------------------------------------------------------------------
# 4. UniDockAdapter + DockingPoseSet + end-to-end Worker Bridge & NodeRunner
# ---------------------------------------------------------------------------


def test_unidock_adapter_registration_command_and_missing_input_guard(
    tmp_path: Path,
) -> None:
    registry = EngineRegistry()
    register_docking_adapters(registry, python_bin=sys.executable)
    adapter = registry.get("docking", "unidock")

    res = adapter.default_resources()
    assert res.gpus == 1
    assert res.gpu_shards == 0

    cfg = UniDockTaskConfig(
        search_mode="detail",
        scoring="vina",
        num_modes=5,
        epik_penalties=True,
        seed=7,
    )
    cmd = adapter.build_command(
        {
            "receptor": tmp_path / "rec.pdb",
            "ligand": tmp_path / "lig.sdf",
            "ref_ligand": tmp_path / "ref.sdf",
        },
        tmp_path,
        cfg,
    )
    assert "--search_mode" in cmd.argv
    assert "detail" in cmd.argv
    assert "--epik_penalties" in cmd.argv
    assert "true" in cmd.argv

    with pytest.raises(OrchestrationError, match="missing required staged input 'ref_ligand'"):
        adapter.build_command(
            {"receptor": tmp_path / "rec.pdb", "ligand": tmp_path / "lig.sdf"},
            tmp_path,
            cfg,
        )


def test_unidock_end_to_end_worker_bridge_with_mock_binary_and_pose_set_dto(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_unidock = bin_dir / "unidock"
    fake_unidock.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import argparse",
                "from pathlib import Path",
                "p = argparse.ArgumentParser()",
                "p.add_argument('--ligand_index', required=True)",
                "p.add_argument('--dir', required=True)",
                "args, _ = p.parse_known_args()",
                "out_dir = Path(args.dir)",
                "for idx_line in Path(args.ligand_index).read_text(encoding='utf-8').splitlines():",
                "    lig_p = Path(idx_line.strip())",
                "    atoms = [l for l in lig_p.read_text(encoding='utf-8').splitlines() if l.startswith(('ATOM  ', 'HETATM'))]",
                "    out_p = out_dir / f'{lig_p.stem}_out.pdbqt'",
                "    blocks = []",
                "    for m_i, sc in enumerate([-6.200, -8.400], start=1):",
                "        blocks.append(f'MODEL {m_i}')",
                "        blocks.append(f'REMARK VINA RESULT:   {sc:7.3f}      0.000      0.000')",
                "        blocks.extend(atoms)",
                "        blocks.append('ENDMDL')",
                "    out_p.write_text('\\n'.join(blocks) + '\\n', encoding='utf-8')",
                "print('Mock Uni-Dock completed successfully')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    fake_unidock.chmod(fake_unidock.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2]))

    (tmp_path / "store").mkdir(exist_ok=True)
    store = NfsArtifactStore(tmp_path / "store")
    rec_pdb = tmp_path / "rec.pdb"
    _write_minimal_receptor_pdb(rec_pdb)
    lig_mol = _make_3d_mol("CCO", "ethanol_cmpd")
    lig_mol.SetProp("r_epik_State_Penalty", "0.400")
    lig_sdf = tmp_path / "lig.sdf"
    write_v2000_sdf(lig_sdf, [lig_mol])

    rec_ref = store.put_file("inputs/rec.pdb", rec_pdb)
    lig_ref = store.put_file("inputs/lig.sdf", lig_sdf)
    ref_ref = store.put_file("inputs/ref.sdf", lig_sdf)

    registry = EngineRegistry()
    register_docking_adapters(registry, python_bin=sys.executable)
    adapter = UniDockAdapter(python_bin=sys.executable)
    cfg = UniDockTaskConfig(num_modes=2, epik_penalties=True, search_mode="fast")
    cmd = adapter.build_command(
        {
            "receptor": Path("../in/rec.pdb"),
            "ligand": Path("../in/lig.sdf"),
            "ref_ligand": Path("../in/ref.sdf"),
        },
        tmp_path,
        cfg,
    )
    param_hash = hashlib.sha256(b"unidock_v2_test").hexdigest()
    spec = TaskSpec(
        task_id="task_unidock_01",
        stage="docking",
        engine="unidock",
        param_hash=param_hash,
        inputs=(
            TaskInputArtifact(
                logical_name="receptor",
                artifact_key=rec_ref.key,
                local_filename="rec.pdb",
                expected_sha256=rec_ref.sha256,
            ),
            TaskInputArtifact(
                logical_name="ligand",
                artifact_key=lig_ref.key,
                local_filename="lig.sdf",
                expected_sha256=lig_ref.sha256,
            ),
            TaskInputArtifact(
                logical_name="ref_ligand",
                artifact_key=ref_ref.key,
                local_filename="ref.sdf",
                expected_sha256=ref_ref.sha256,
            ),
        ),
        output_prefix="docking/ethanol",
        command=cmd,
    )

    scratch_root = tmp_path / "scratch"
    scratch_root.mkdir()
    result = execute_registered_task(
        spec,
        registry=registry,
        store=store,
        scratch_root=scratch_root,
    )

    assert result.status == "succeeded"
    assert result.exit_code == 0
    assert result.metrics["pose_count"] == _EXPECTED_MOCK_MODES
    # -8.400 raw + 0.400 Epik penalty = -8.000 kcal/mol
    assert result.metrics["best_vina_affinity"] == pytest.approx(-8.0, abs=1e-3)
    assert store.exists("docking/ethanol/task_unidock_01_result.json")

    docked_key = next(
        o.artifact_key for o in result.outputs if o.logical_name == "docked_sdf"
    )
    fetched_sdf = tmp_path / "fetched_docked.sdf"
    store.get_file(docked_key, fetched_sdf)
    written_mols = read_all_sdf_mols(fetched_sdf, sanitize=False)
    assert len(written_mols) == _EXPECTED_MOCK_MODES
    assert float(written_mols[0].GetProp("unidock_vina_score")) == pytest.approx(-8.0, abs=1e-3)
    assert float(written_mols[1].GetProp("unidock_vina_score")) == pytest.approx(-5.8, abs=1e-3)
    assert written_mols[0].GetProp("unidock_mode_rank") == "1"

    pose_set = build_docking_pose_set(
        fetched_sdf,
        receptor_frame_name="frame_01",
        substance_inchikey="LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
        param_hash=param_hash,
        artifact_key=docked_key,
        reference_ligand_sdf=lig_sdf,
    )
    assert len(pose_set.poses) == _EXPECTED_MOCK_MODES
    assert pose_set.poses[0].vina_affinity == pytest.approx(-8.0, abs=1e-3)
    assert pose_set.poses[1].vina_affinity == pytest.approx(-5.8, abs=1e-3)
    assert pose_set.poses[0].insitu_rmsd == pytest.approx(0.0, abs=1e-3)
