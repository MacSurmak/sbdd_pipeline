"""Combat-grade tests for Gemmi structure parsing, desalting, 3NF import, and DockingConfig."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Final

import pytest
from pydantic import ValidationError
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from sbdd.cli.main import dispatch
from sbdd.config import DockingConfig
from sbdd.db import (
    MdSystem,
    ReceptorFrame,
    StructuralPose,
    Substance,
    Target,
    init_project_db,
    session_scope,
)
from sbdd.domain.chem.identity import get_mol_identity
from sbdd.domain.chem.structure import (
    align_and_clamp_sequence,
    detect_chain_gaps,
    enumerate_heterogen_instances,
    sanitize_and_split_models,
)
from sbdd.domain.errors import OrchestrationError
from sbdd.orchestration import (
    import_fasta,
    import_ligands,
    import_receptor,
    init_project,
)
from sbdd.orchestration.import_service import extract_heterogen_with_schrodinger
from sbdd.storage import NfsArtifactStore

_EXPECTED_TWO_MODELS: Final[int] = 2
_EXPECTED_TWO_NA_IONS: Final[int] = 2
_EXPECTED_THREE_POSES: Final[int] = 3
_EXPECTED_UNIQUE_SALTS: Final[int] = 2
_EXPECTED_FAILED_SMILES: Final[int] = 1
_EXPECTED_TOTAL_SMILES: Final[int] = 4
_EXPECTED_ENANTIOMERS: Final[int] = 2
_INCHIKEY_LEN: Final[int] = 27


def _make_3d_mol(smiles: str, title: str) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = 42
    rc = rdDistGeom.EmbedMolecule(mol, params)
    assert rc == 0
    rdForceFieldHelpers.MMFFOptimizeMolecule(mol)
    mol.SetProp("_Name", title)
    return mol


def _write_pdb(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _continuous_protein_lines() -> list[str]:
    return [
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C",
        "ATOM      2  CA  CYS A   2       3.800   0.000   0.000  1.00 20.00           C",
        "ATOM      3  CA  ASP A   3       7.600   0.000   0.000  1.00 20.00           C",
        "ATOM      4  CA  GLU A   4      11.400   0.000   0.000  1.00 20.00           C",
    ]


def _write_pipeline_yaml(tmp_path: Path) -> Path:
    store_root = tmp_path / "shared_store"
    store_root.mkdir(parents=True, exist_ok=True)
    cfg_path = tmp_path / "pipeline.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "schema_version: 2",
                "cluster_name: test-cluster",
                "storage:",
                "  backend: nfs",
                f"  nfs_root: {store_root}",
                "slurm:",
                "  partition: main",
                "  max_concurrent_jobs: 16",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return cfg_path


def test_docking_config_aligned_with_unidock_and_rejects_dead_exhaustiveness() -> None:
    cfg = DockingConfig(
        search_mode="detail",
        scoring="vinardo",
        refine_step=7,
        num_modes=12,
        energy_range=4.0,
        epik_penalties=True,
        autobox_add=5.0,
        seed=123,
    )
    assert cfg.search_mode == "detail"
    assert cfg.epik_penalties is True
    with pytest.raises(ValidationError):
        DockingConfig.model_validate({"engine": "unidock", "exhaustiveness": 128})


def test_get_mol_identity_desalts_counterions_and_preserves_monoatomic_ions() -> None:
    ik_acid, smi_acid, _, _ = get_mol_identity("CC(=O)O")
    ik_salt, smi_salt, _, _ = get_mol_identity("CC(=O)[O-].[Na+]")
    assert ik_acid == ik_salt
    assert smi_acid == smi_salt

    ik_na, _, _, q_na = get_mol_identity("[Na+]")
    assert q_na == 1
    assert len(ik_na) == _INCHIKEY_LEN


@pytest.mark.parametrize(
    ("lines", "expected_gap"),
    [
        (_continuous_protein_lines(), False),
        (
            [
                "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C",
                "ATOM      2  CA  ASP A   3       3.800   0.000   0.000  1.00 20.00           C",
            ],
            True,
        ),
        (
            [
                "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C",
                "ATOM      2  CA  CYS A   2       6.000   0.000   0.000  1.00 20.00           C",
            ],
            True,
        ),
    ],
)
def test_detect_chain_gaps_boundary_table(
    tmp_path: Path, lines: list[str], expected_gap: bool
) -> None:
    pdb = tmp_path / "rec.pdb"
    _write_pdb(pdb, [*lines, "END"])
    assert detect_chain_gaps(pdb) is expected_gap


def test_sanitize_and_split_models_strips_junk_splits_ensemble_and_fails_fast(
    tmp_path: Path,
) -> None:
    pdb = tmp_path / "ensemble.pdb"
    _write_pdb(
        pdb,
        [
            "MODEL        1",
            *_continuous_protein_lines(),
            "HETATM    5  C1  LIG A 401       1.000   1.000   1.000  1.00 20.00           C",
            "HETATM    6  NA  NA  A 501       2.000   2.000   2.000  1.00 20.00          NA",
            "HETATM    7  NA  NA  A 502       4.000   2.000   2.000  1.00 20.00          NA",
            "HETATM    8  O   HOH A 601       8.000   8.000   8.000  1.00 20.00           O",
            "HETATM    9  S1  DMS A 701       9.000   9.000   9.000  1.00 20.00           S",
            "ENDMDL",
            "MODEL        2",
            *_continuous_protein_lines(),
            "HETATM    5  C1  LIG A 401       1.100   1.000   1.000  1.00 20.00           C",
            "HETATM    6  NA  NA  A 501       2.100   2.000   2.000  1.00 20.00          NA",
            "HETATM    7  NA  NA  A 502       4.100   2.000   2.000  1.00 20.00          NA",
            "ENDMDL",
            "END",
        ],
    )

    frames = sanitize_and_split_models(
        pdb,
        tmp_path / "out",
        "gat1",
        allowed_ligand="LIG",
        allowed_ions=("NA",),
    )
    assert len(frames) == _EXPECTED_TWO_MODELS
    assert [name for name, _ in frames] == ["gat1_m1", "gat1_m2"]
    m1_text = frames[0][1].read_text(encoding="utf-8")
    assert "LIG" in m1_text
    assert "NA " in m1_text
    assert "HOH" not in m1_text
    assert "DMS" not in m1_text

    instances = enumerate_heterogen_instances(frames[0][1], "NA")
    assert len(instances) == _EXPECTED_TWO_NA_IONS
    assert instances == [("A", 501), ("A", 502)]

    with pytest.raises(ValueError, match="was not found"):
        sanitize_and_split_models(pdb, tmp_path / "bad", "gat1", allowed_cofactors=("ATP",))


def test_align_and_clamp_sequence_maps_construct_boundaries() -> None:
    clamped = align_and_clamp_sequence("ACDE", "MMMMACDEZZZZ")
    assert clamped == "ACDE"


def test_import_receptor_persists_chain_resnum_poses_and_fails_on_duplicate_ligand(
    tmp_path: Path,
) -> None:
    proj = tmp_path / "proj"
    (tmp_path / "store").mkdir(exist_ok=True)
    store = NfsArtifactStore(tmp_path / "store")
    proj.mkdir(exist_ok=True)
    init_project(proj, project_id="GAT1_Holo")

    pdb = tmp_path / "gat1_holo.pdb"
    _write_pdb(
        pdb,
        [
            *_continuous_protein_lines(),
            "HETATM    5  C1  LIG A 401       1.000   1.000   1.000  1.00 20.00           C",
            "HETATM    6  NA  NA  A 501       2.000   2.000   2.000  1.00 20.00          NA",
            "HETATM    7  NA  NA  A 502       4.000   2.000   2.000  1.00 20.00          NA",
            "END",
        ],
    )

    def _mock_extractor(_rec: Path, spec_token: str, out_sdf: Path) -> None:
        res_code = spec_token.split(":")[-1]
        smi = "CCO" if res_code == "LIG" else "[Na+]"
        mol = _make_3d_mol(smi, res_code) if res_code == "LIG" else Chem.MolFromSmiles(smi)
        assert mol is not None
        with Chem.SDWriter(str(out_sdf)) as w:
            w.write(mol)

    res = import_receptor(
        proj,
        store,
        pdb_path=pdb,
        target_name="GAT1",
        frame_name="gat1_holo",
        ligand_resname="LIG",
        ion_resnames=("NA",),
        heterogen_extractor=_mock_extractor,
    )
    assert res.has_reference_sequence is True
    assert len(res.frames) == 1
    assert res.frames[0].state == "raw"
    assert res.frames[0].pose_count == _EXPECTED_THREE_POSES
    assert res.frames[0].system_name == "gat1_holo_LIG"

    _, factory = init_project_db(proj / "sbdd_state.db", create_if_missing=False)
    with session_scope(factory) as session:
        poses = session.scalars(select(StructuralPose).order_by(StructuralPose.name)).all()
        assert len(poses) == _EXPECTED_THREE_POSES
        na_coords = sorted((p.chain_id, p.resnum) for p in poses if p.res_name == "NA")
        assert na_coords == [("A", 501), ("A", 502)]
        md_sys = session.scalar(
            select(MdSystem)
            .options(selectinload(MdSystem.cofactors))
            .where(MdSystem.name == "gat1_holo_LIG")
        )
        assert md_sys is not None
        assert md_sys.ligand_state_id is not None
        assert len(md_sys.cofactors) == _EXPECTED_TWO_NA_IONS

    # Duplicate active ligand copy must fail fast!
    dup_pdb = tmp_path / "dup_lig.pdb"
    _write_pdb(
        dup_pdb,
        [
            *_continuous_protein_lines(),
            "HETATM    5  C1  LIG A 401       1.000   1.000   1.000  1.00 20.00           C",
            "HETATM    6  C1  LIG B 402       5.000   5.000   5.000  1.00 20.00           C",
            "END",
        ],
    )
    with pytest.raises(ValueError, match="has 2 copies"):
        import_receptor(
            proj,
            store,
            pdb_path=dup_pdb,
            target_name="GAT1",
            frame_name="dup_frame",
            ligand_resname="LIG",
            heterogen_extractor=_mock_extractor,
        )


def test_import_ligands_salt_dedup_invalid_smiles_and_enantiomer_title_collision(
    tmp_path: Path,
) -> None:
    proj = tmp_path / "proj"
    (tmp_path / "store").mkdir(exist_ok=True)
    store = NfsArtifactStore(tmp_path / "store")
    proj.mkdir(exist_ok=True)
    init_project(proj, project_id="LigTest")

    smi_path = tmp_path / "salts.smi"
    smi_path.write_text(
        (
            "CC(=O)O acetic_acid\n"
            "CC(=O)[O-].[Na+] sodium_acetate\n"
            "NOT_A_VALID_SMILES broken_mol\n"
            "CCO ethanol\n"
        ),
        encoding="utf-8",
    )
    smi_res = import_ligands(proj, store, input_path=smi_path, library_name="salts")
    assert smi_res.total_records == _EXPECTED_TOTAL_SMILES
    assert smi_res.unique_substances == _EXPECTED_UNIQUE_SALTS
    assert smi_res.failed_records == _EXPECTED_FAILED_SMILES

    # Enantiomers with identical _Name must get distinct stereochemical titles!
    sdf_path = tmp_path / "enantiomers.sdf"
    m_r = _make_3d_mol("N[C@H](C)C(=O)O", "alanine")
    m_s = _make_3d_mol("N[C@@H](C)C(=O)O", "alanine")
    with Chem.SDWriter(str(sdf_path)) as w:
        w.write(m_r)
        w.write(m_s)

    sdf_res = import_ligands(proj, store, input_path=sdf_path, library_name="chiral")
    assert sdf_res.unique_substances == _EXPECTED_ENANTIOMERS
    _, factory = init_project_db(proj / "sbdd_state.db", create_if_missing=False)
    with session_scope(factory) as session:
        alanines = session.scalars(
            select(Substance).where(Substance.name.like("alanine%"))
        ).all()
        assert len(alanines) == _EXPECTED_ENANTIOMERS
        assert len({a.name for a in alanines}) == _EXPECTED_ENANTIOMERS


def test_cli_init_add_broken_receptor_fasta_tree_and_status(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline_yaml = _write_pipeline_yaml(tmp_path)
    proj = tmp_path / "cli_proj"
    broken_pdb = tmp_path / "broken.pdb"
    _write_pdb(
        broken_pdb,
        [
            "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C",
            "ATOM      2  CA  ASP A   5       3.800   0.000   0.000  1.00 20.00           C",
            "END",
        ],
    )
    fasta_file = tmp_path / "targets.fasta"
    fasta_file.write_text(">GAT1\nACDEFGHIK\n>UNKNOWN\nMMMM\n", encoding="utf-8")

    proj.mkdir(exist_ok=True)
    assert dispatch(["init", str(proj), "--name", "GAT1_V2"]) == 0
    monkeypatch.chdir(proj)
    assert (
        dispatch(
            [
                "add",
                "receptor",
                str(broken_pdb),
                "--target",
                "GAT1",
                "--frame",
                "gat1_broken",
                "--membrane",
                "none",
                "--config",
                str(pipeline_yaml),
            ]
        )
        == 0
    )

    _, factory = init_project_db(proj / "sbdd_state.db", create_if_missing=False)
    with session_scope(factory) as session:
        fr = session.scalar(select(ReceptorFrame).where(ReceptorFrame.name == "gat1_broken"))
        assert fr is not None
        assert fr.state == "broken"
        tgt = session.scalar(select(Target).where(Target.name == "GAT1"))
        assert tgt is not None
        assert tgt.reference_sequence is None

    fasta_res = import_fasta(proj, fasta_path=fasta_file)
    assert fasta_res.updated_targets == ("GAT1",)
    assert fasta_res.skipped_headers == ("UNKNOWN",)

    assert dispatch(["add", "fasta", str(fasta_file)]) == 0
    assert dispatch(["tree"]) == 0
    tree_out = capsys.readouterr().out
    assert "GAT1" in tree_out
    assert "gat1_broken" in tree_out
    assert "broken" in tree_out

    assert dispatch(["status"]) == 0
    status_out = capsys.readouterr().out
    assert "ReceptorFrames" in status_out


def test_init_project_fails_fast_on_missing_directory_or_file(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        init_project(missing_dir, project_id="fail_fast")
    assert not missing_dir.exists()

    with pytest.raises(FileNotFoundError, match="does not exist"):
        dispatch(["init", str(missing_dir)])
    assert not missing_dir.exists()

    not_a_dir = tmp_path / "plain_file.txt"
    not_a_dir.write_text("x", encoding="utf-8")
    with pytest.raises(NotADirectoryError, match="not a directory"):
        init_project(not_a_dir)


@pytest.mark.parametrize(
    "argv",
    [
        ["tree", "--project", "/tmp"],
        ["status", "--project", "/tmp"],
        ["prep", "--project", "/tmp"],
        ["dock", "--project", "/tmp"],
        ["redock", "--project", "/tmp"],
        ["tables", "--project", "/tmp"],
        ["reconcile", "--project", "/tmp"],
        ["add", "fasta", "x.fasta", "--project", "/tmp"],
    ],
)
def test_cli_rejects_removed_project_flag(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        dispatch(argv)
    assert exc_info.value.code != 0


def test_extract_heterogen_does_not_misclassify_python_rc2_as_missing_residue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = tmp_path / "rec.pdb"
    rec.write_text("END\n", encoding="utf-8")
    out_sdf = tmp_path / "lig.sdf"

    def _fake_rc2(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["schrodinger"],
            returncode=2,
            stdout="",
            stderr="python3: can't open file '/opt/sbdd_pipeline/...': [Errno 2] No such file or directory\n",
        )

    monkeypatch.setattr(subprocess, "run", _fake_rc2)
    with pytest.raises(OrchestrationError, match=r"Schrödinger bond extraction failed \(rc=2\)"):
        extract_heterogen_with_schrodinger(rec, "A:601:TGI", out_sdf)

    def _fake_missing(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["schrodinger"],
            returncode=42,
            stdout="",
            stderr="RESIDUE_NOT_FOUND: ['A:601:OTHER']\n",
        )

    monkeypatch.setattr(subprocess, "run", _fake_missing)
    with pytest.raises(ValueError, match="Heterogen 'A:601:TGI' not found"):
        extract_heterogen_with_schrodinger(rec, "A:601:TGI", out_sdf)
