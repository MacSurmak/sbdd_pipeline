"""Combat-grade unit tests for sbdd.engines.param.{validate,orca,resp} and ORCA templates."""

import argparse
import json
import os
from pathlib import Path
import stat
import sys
from typing import Final
import pytest
from rdkit import Chem
from rdkit.Chem import rdDepictor, rdDistGeom

from sbdd.domain.chem.sdf import read_first_sdf_mol, write_v2000_sdf
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.param import orca as orca_mod
from sbdd.engines.param import resp as resp_mod
from sbdd.engines.param import validate as validate_mod

_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
_ORCA_ASSETS_DIR: Final[Path] = _REPO_ROOT / "sbdd" / "assets" / "orca"
_METHANE_ATOMS: Final[int] = 5
_METHANE_HEAVY_ATOMS: Final[int] = 1
_ETHANOL_ATOMS: Final[int] = 9
_SHIFT_DELTA_A: Final[float] = 0.25
_NPROCS_DEFAULT: Final[int] = 4
_NPROCS_SLURM: Final[int] = 8
_MAXCORE_MB: Final[int] = 2000
_SINGLET_MULT: Final[int] = 1
_DOUBLET_MULT: Final[int] = 2
_CHARGE_TOL: Final[float] = 1e-12
_CRG_SUM_TOL: Final[float] = 1e-5
_COORD_TOL: Final[float] = 1e-4


def _build_3d_mol(smiles: str, *, shift_x: float = 2.0) -> Chem.Mol:
    """Builds a protonated 3D RDKit molecule shifted away from the Cartesian origin."""
    base = Chem.MolFromSmiles(smiles)
    if base is None:
        raise ValueError(f"Invalid test SMILES: {smiles}")
    mol = Chem.AddHs(base)
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = 42
    rc = rdDistGeom.EmbedMolecule(mol, params)
    if rc != 0:
        raise RuntimeError(f"ETKDGv3 embedding failed for {smiles}")
    conf = mol.GetConformer()
    for idx in range(mol.GetNumAtoms()):
        pos = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(idx, (pos.x + shift_x, pos.y + 1.5, pos.z + 1.0))
    return mol


def _make_fake_orca(script_path: Path, body: str) -> Path:
    """Creates an executable POSIX shell script mimicking the ORCA binary."""
    script_path.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    mode = script_path.stat().st_mode
    script_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script_path


@pytest.mark.parametrize(
    ("filename", "expected_header"),
    [
        ("preopt.inp", "! xTB2 ALPB(Water) Opt"),
        ("refine.inp", "! B3LYP D4 def2-SVP RIJCOSX def2/J CPCM(Water) Opt NormalSCF"),
        ("esp.inp", "! HF 6-31G* RESP TightSCF"),
    ],
)
def test_orca_templates_preserved_verbatim(filename: str, expected_header: str) -> None:
    """Verifies all 3 moved ORCA input templates retain exact methods and placeholders."""
    tmpl_path = _ORCA_ASSETS_DIR / filename
    assert tmpl_path.exists()
    content = tmpl_path.read_text(encoding="utf-8")
    assert expected_header in content
    for placeholder in ("{MAXCORE}", "{NPROCS}", "{CHARGE}", "{MULT}", "{COORDINATES}"):
        assert placeholder in content


def test_validate_geometry_accepts_valid_3d_molecule(tmp_path: Path) -> None:
    """Validates a well-formed protonated 3D molecule without raising."""
    mol = _build_3d_mol("CCO")
    validate_mod.validate_geometry(mol, "ethanol", tmp_path / "eth.sdf")


def test_validate_geometry_rejects_missing_hydrogens(tmp_path: Path) -> None:
    """Rejects heavy-atom-only structures lacking explicit hydrogens."""
    mol = Chem.MolFromSmiles("CCO")
    assert mol is not None
    rdDepictor.Compute2DCoords(mol)
    with pytest.raises(ValueError, match="no explicit hydrogens"):
        validate_mod.validate_geometry(mol, "no_h", tmp_path / "no_h.sdf")


def test_validate_geometry_rejects_origin_coordinates(tmp_path: Path) -> None:
    """Rejects any atom with degenerate (0, 0, 0) coordinates."""
    mol = _build_3d_mol("C")
    mol.GetConformer().SetAtomPosition(0, (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match=r"degenerate coordinates \(0, 0, 0\)"):
        validate_mod.validate_geometry(mol, "origin_c", tmp_path / "origin.sdf")


def test_validate_geometry_rejects_steric_clash(tmp_path: Path) -> None:
    """Rejects covalent bond distances below 0.6 Angstrom."""
    mol = _build_3d_mol("C")
    conf = mol.GetConformer()
    p0 = conf.GetAtomPosition(0)
    conf.SetAtomPosition(1, (p0.x + 0.3, p0.y, p0.z))
    with pytest.raises(ValueError, match="Unphysical steric clash"):
        validate_mod.validate_geometry(mol, "clash", tmp_path / "clash.sdf")


def test_validate_geometry_rejects_severed_xh_bond(tmp_path: Path) -> None:
    """Rejects X-H covalent bonds stretched beyond 1.8 Angstrom."""
    mol = _build_3d_mol("C")
    conf = mol.GetConformer()
    p0 = conf.GetAtomPosition(0)
    conf.SetAtomPosition(1, (p0.x + 2.5, p0.y, p0.z))
    with pytest.raises(ValueError, match="Severed hydrogen bond"):
        validate_mod.validate_geometry(mol, "severed_h", tmp_path / "severed.sdf")


@pytest.mark.parametrize(
    ("smiles", "charge", "expected_mult"),
    [
        ("C", 0, _SINGLET_MULT),
        ("[NH4+]", 1, _SINGLET_MULT),
        ("CC(=O)[O-]", -1, _SINGLET_MULT),
        ("[CH3]", 0, _DOUBLET_MULT),
        ("C", 1, _DOUBLET_MULT),
    ],
)
def test_calculate_spin_multiplicity(
    smiles: str, charge: int, expected_mult: int
) -> None:
    """Verifies closed-shell singlet and radical doublet electron parity rules."""
    mol = _build_3d_mol(smiles)
    assert validate_mod.calculate_spin_multiplicity(mol, charge) == expected_mult


def test_validate_cli_main_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies validate.main writes V2000 SDF properties and metadata JSON."""
    in_sdf = tmp_path / "in.sdf"
    out_sdf = tmp_path / "out.sdf"
    out_json = tmp_path / "meta.json"
    write_v2000_sdf(in_sdf, [_build_3d_mol("C")])

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate.py",
            "--sdf",
            str(in_sdf),
            "--mol_id",
            "LIG_CH4",
            "--charge",
            "0",
            "--out_sdf",
            str(out_sdf),
            "--out_json",
            str(out_json),
        ],
    )
    validate_mod.main()

    meta = json.loads(out_json.read_text(encoding="utf-8"))
    assert meta == {
        "mol_id": "LIG_CH4",
        "num_atoms": _METHANE_ATOMS,
        "num_heavy_atoms": _METHANE_HEAVY_ATOMS,
        "formal_charge": 0,
        "spin_multiplicity": _SINGLET_MULT,
    }
    saved = read_first_sdf_mol(out_sdf, sanitize=True)
    assert saved.GetProp("_Name") == "LIG_CH4"
    assert saved.GetProp("SpinMultiplicity") == "1"
    assert saved.GetProp("FormalCharge") == "0"


def test_setup_orca_environment_respects_slurm_cpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uses SLURM_CPUS_PER_TASK when present and falls back to nprocs otherwise."""
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", str(_NPROCS_SLURM))
    env_slurm = orca_mod.setup_orca_environment(_NPROCS_DEFAULT)
    assert env_slurm["SLURM_TASKS_PER_NODE"] == str(_NPROCS_SLURM)
    assert env_slurm["SLURM_NTASKS"] == str(_NPROCS_SLURM)
    assert env_slurm["SLURM_NPROCS"] == str(_NPROCS_SLURM)
    assert env_slurm["PRTE_MCA_rmaps_default_mapping_policy"] == ":oversubscribe"
    assert env_slurm["OMPI_MCA_rmaps_base_oversubscribe"] == "1"
    assert env_slurm["OMPI_MCA_hwloc_base_binding_policy"] == "none"
    assert env_slurm["OMPI_MCA_btl"] == "^openib"

    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    env_fallback = orca_mod.setup_orca_environment(_NPROCS_DEFAULT)
    assert env_fallback["SLURM_NPROCS"] == str(_NPROCS_DEFAULT)


def test_execute_orca_job_success_and_failures(tmp_path: Path) -> None:
    """Verifies normal termination sentinel check and fail-fast error paths."""
    inp = tmp_path / "job.inp"
    inp.write_text("! test\n", encoding="utf-8")
    out = tmp_path / "job.out"

    ok_bin = _make_fake_orca(
        tmp_path / "orca_ok.sh",
        'echo "ORCA run"\necho "****ORCA TERMINATED NORMALLY****"',
    )
    orca_mod.execute_orca_job(inp, out, _NPROCS_DEFAULT, orca_bin=str(ok_bin))
    assert "ORCA TERMINATED NORMALLY" in out.read_text(encoding="utf-8")

    bad_rc_bin = _make_fake_orca(
        tmp_path / "orca_fail.sh",
        'echo "SCF NOT CONVERGED"\nexit 1',
    )
    with pytest.raises(RuntimeError, match="terminated abnormally"):
        orca_mod.execute_orca_job(inp, out, _NPROCS_DEFAULT, orca_bin=str(bad_rc_bin))

    empty_bin = _make_fake_orca(tmp_path / "orca_empty.sh", "exit 0")
    with pytest.raises(RuntimeError, match="failed to produce output log"):
        orca_mod.execute_orca_job(inp, out, _NPROCS_DEFAULT, orca_bin=str(empty_bin))

    with pytest.raises(OrchestrationError, match="not found"):
        orca_mod.execute_orca_job(
            inp, out, _NPROCS_DEFAULT, orca_bin="definitely_missing_orca_binary_xyz"
        )


def test_orca_cmd_opt_and_esp_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs cmd_opt and cmd_esp against a fake ORCA binary and verifies coordinate updates."""
    mol = _build_3d_mol("C")
    in_sdf = tmp_path / "lig.sdf"
    write_v2000_sdf(in_sdf, [mol])

    orig_conf = mol.GetConformer()
    shifted_lines = [str(mol.GetNumAtoms()), "Optimized by fake ORCA"]
    for idx in range(mol.GetNumAtoms()):
        pos = orig_conf.GetAtomPosition(idx)
        sym = mol.GetAtomWithIdx(idx).GetSymbol()
        shifted_lines.append(
            f"{sym} {pos.x + _SHIFT_DELTA_A:.6f} {pos.y:.6f} {pos.z:.6f}"
        )
    xyz_payload = "\n".join(shifted_lines) + "\n"

    fake_orca = _make_fake_orca(
        tmp_path / "fake_orca.sh",
        f"cat <<'EOF' > orca_opt.xyz\n{xyz_payload}EOF\n"
        'echo "****ORCA TERMINATED NORMALLY****"',
    )

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)

    out_sdf = tmp_path / "opt.sdf"
    out_xyz = tmp_path / "opt.xyz"
    out_log = tmp_path / "opt.out"
    opt_args = argparse.Namespace(
        template=str(_ORCA_ASSETS_DIR / "preopt.inp"),
        input=str(in_sdf),
        charge=0,
        mult=_SINGLET_MULT,
        metadata_json=None,
        nprocs=_NPROCS_DEFAULT,
        maxcore_mb=_MAXCORE_MB,
        out_xyz=str(out_xyz),
        out_sdf=str(out_sdf),
        out_log=str(out_log),
        orca_bin=str(fake_orca),
    )
    orca_mod.cmd_opt(opt_args)

    assert out_xyz.exists()
    opt_mol = read_first_sdf_mol(out_sdf, sanitize=True)
    opt_p0 = opt_mol.GetConformer().GetAtomPosition(0)
    orig_p0 = orig_conf.GetAtomPosition(0)
    assert abs((opt_p0.x - orig_p0.x) - _SHIFT_DELTA_A) < _COORD_TOL

    meta_json = tmp_path / "meta.json"
    meta_json.write_text(
        json.dumps({"spin_multiplicity": _SINGLET_MULT}), encoding="utf-8"
    )
    esp_log = tmp_path / "esp.out"
    esp_args = argparse.Namespace(
        template=str(_ORCA_ASSETS_DIR / "esp.inp"),
        sdf=str(out_sdf),
        charge=0,
        mult=None,
        metadata_json=str(meta_json),
        nprocs=_NPROCS_DEFAULT,
        maxcore_mb=_MAXCORE_MB,
        out_log=str(esp_log),
        orca_bin=str(fake_orca),
    )
    orca_mod.cmd_esp(esp_args)
    assert "ORCA TERMINATED NORMALLY" in esp_log.read_text(encoding="utf-8")
    esp_inp = (work_dir / "orca_esp.inp").read_text(encoding="utf-8")
    assert "! HF 6-31G* RESP TightSCF" in esp_inp
    assert f"%maxcore {_MAXCORE_MB}" in esp_inp
    assert f"%pal nprocs {_NPROCS_DEFAULT} end" in esp_inp


@pytest.mark.parametrize(
    ("content", "match_re"),
    [
        ("1\nonly_two", "Truncated XYZ"),
        ("NaN\ncomment\nC 0 0 0\n", "Invalid atom count header"),
        ("2\ncomment\nC 0 0 0\n", "atom count mismatch"),
        ("1\ncomment\nC 0.0 0.0\n", "Malformed coordinate line"),
    ],
)
def test_cmd_opt_rejects_malformed_xyz_inputs(
    tmp_path: Path, content: str, match_re: str
) -> None:
    """Verifies fail-fast parsing of malformed XYZ coordinate files through cmd_opt."""
    xyz_path = tmp_path / "bad.xyz"
    xyz_path.write_text(content, encoding="utf-8")
    opt_args = argparse.Namespace(
        template=str(_ORCA_ASSETS_DIR / "preopt.inp"),
        input=str(xyz_path),
        charge=0,
        mult=_SINGLET_MULT,
        metadata_json=None,
        nprocs=_NPROCS_DEFAULT,
        maxcore_mb=_MAXCORE_MB,
        out_xyz="",
        out_sdf="",
        out_log=str(tmp_path / "opt.out"),
        orca_bin="orca",
    )
    with pytest.raises(ValueError, match=match_re):
        orca_mod.cmd_opt(opt_args)


def test_parse_orca_resp_charges_and_mismatch(tmp_path: Path) -> None:
    """Parses real ORCA 6 RESP CHARGES block and fails fast on atom count mismatch."""
    log_path = tmp_path / "orca_esp.out"
    log_path.write_text(
        "\n".join(
            [
                "------------------",
                "RESP CHARGES",
                "------------------",
                "   0 C :   -0.400000",
                "   1 H :    0.110000",
                "   2 H :    0.090000",
                "   3 H :    0.120000",
                "   4 H :    0.080000",
                "Sum of atomic charges:    0.000000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    charges = resp_mod.parse_orca_resp_charges(log_path, _METHANE_ATOMS)
    assert charges == pytest.approx([-0.40, 0.11, 0.09, 0.12, 0.08])

    with pytest.raises(ValueError, match="Expected 6 atomic charges"):
        resp_mod.parse_orca_resp_charges(log_path, _METHANE_ATOMS + 1)


def test_symmetrize_charges_enforces_automorphism_and_charge_conservation() -> None:
    """Symmetrizes equivalent hydrogens and eliminates floating-point drift."""
    ch4 = _build_3d_mol("C")
    raw_ch4 = [-0.40, 0.11, 0.09, 0.12, 0.08]
    sym_ch4 = resp_mod.symmetrize_charges(ch4, raw_ch4, 0)
    assert abs(sum(sym_ch4) - 0.0) < _CHARGE_TOL
    assert sym_ch4[1] == pytest.approx(sym_ch4[2], abs=_CHARGE_TOL)
    assert sym_ch4[2] == pytest.approx(sym_ch4[3], abs=_CHARGE_TOL)
    assert sym_ch4[3] == pytest.approx(sym_ch4[4], abs=_CHARGE_TOL)

    nh4 = _build_3d_mol("[NH4+]")
    raw_nh4 = [-0.20, 0.31, 0.29, 0.32, 0.29]
    sym_nh4 = resp_mod.symmetrize_charges(nh4, raw_nh4, 1)
    assert abs(sum(sym_nh4) - 1.0) < _CHARGE_TOL
    assert sym_nh4[1] == pytest.approx(sym_nh4[2], abs=_CHARGE_TOL)
    assert sym_nh4[2] == pytest.approx(sym_nh4[3], abs=_CHARGE_TOL)
    assert sym_nh4[3] == pytest.approx(sym_nh4[4], abs=_CHARGE_TOL)

    eth = _build_3d_mol("CCO")
    raw_eth = [-0.10, 0.20, -0.60, 0.05, 0.07, 0.09, 0.03, 0.05, 0.21]
    assert eth.GetNumAtoms() == _ETHANOL_ATOMS
    sym_eth = resp_mod.symmetrize_charges(eth, raw_eth, 0)
    assert abs(sum(sym_eth) - 0.0) < _CHARGE_TOL
    assert sym_eth[3] == pytest.approx(sym_eth[4], abs=_CHARGE_TOL)
    assert sym_eth[4] == pytest.approx(sym_eth[5], abs=_CHARGE_TOL)
    assert sym_eth[6] == pytest.approx(sym_eth[7], abs=_CHARGE_TOL)
    assert sym_eth[8] != pytest.approx(sym_eth[3], abs=1e-2)


def test_resp_cli_main_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies resp.main writes formatted .crg charge vector and output V2000 SDF."""
    in_sdf = tmp_path / "relaxed.sdf"
    write_v2000_sdf(in_sdf, [_build_3d_mol("C")])
    orca_log = tmp_path / "orca_esp.out"
    orca_log.write_text(
        "RESP CHARGES\n"
        "0 C : -0.400000\n"
        "1 H :  0.110000\n"
        "2 H :  0.090000\n"
        "3 H :  0.120000\n"
        "4 H :  0.080000\n"
        "Sum of atomic charges: 0.000000\n",
        encoding="utf-8",
    )
    out_crg = tmp_path / "lig.crg"
    out_sdf = tmp_path / "charged.sdf"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "resp.py",
            "--sdf",
            str(in_sdf),
            "--orca_log",
            str(orca_log),
            "--charge",
            "0",
            "--out_crg",
            str(out_crg),
            "--out_sdf",
            str(out_sdf),
        ],
    )
    resp_mod.main()

    crg_lines = out_crg.read_text(encoding="utf-8").strip().splitlines()
    assert len(crg_lines) == _METHANE_ATOMS
    parsed = [float(line.strip()) for line in crg_lines]
    assert abs(sum(parsed) - 0.0) < _CRG_SUM_TOL
    assert parsed[1] == pytest.approx(0.10, abs=1e-6)
    assert read_first_sdf_mol(out_sdf, sanitize=True).GetNumAtoms() == _METHANE_ATOMS
    assert os.path.getsize(out_sdf) > 0
