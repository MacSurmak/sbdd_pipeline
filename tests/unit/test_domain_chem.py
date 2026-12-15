"""Comprehensive invariant, boundary, and fail-fast unit tests for sbdd.domain.chem."""

import gzip
from pathlib import Path
from typing import Final
import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom

from sbdd.domain.chem.box import cgo_box_lines, compute_autobox_geometry, parse_box_dims
from sbdd.domain.chem.constants import (
    AMBER_RESERVED_TYPES,
    AMBER_RESERVED_TYPES_LOWER,
    deduce_atom_element,
    format_pdb_resname,
)
from sbdd.domain.chem.identity import (
    format_stereo_tag,
    get_microstate_identity,
    get_mol_identity,
    load_rdkit_mol,
)
from sbdd.domain.chem.mae import extract_mae_ct_float_property, parse_mae_atom_coords
from sbdd.domain.chem.sdf import (
    extract_mol_title,
    normalize_sdf_to_v2000,
    parse_mol_float_property,
    read_all_sdf_mols,
    read_first_sdf_mol,
    write_v2000_sdf,
)

COORD_TOL: Final[float] = 1e-4
MEMBRANE_THICKNESS_ANGSTROM: Final[float] = 31.4
EXPECTED_MAE_ATOM_COUNT: Final[int] = 3
EXPECTED_MULTI_SDF_COUNT: Final[int] = 2
EXPECTED_DIVALENT_CHARGE: Final[int] = 2
EXPECTED_PROTONATED_CHARGE: Final[int] = 1
EXPECTED_DOCKING_SCORE: Final[float] = -8.45
AUTOBOX_PAD: Final[float] = 4.0
NEGATIVE_PAD: Final[float] = -1.0
SHIFT_X: Final[float] = 10.0
SHIFT_Y: Final[float] = -5.0
SHIFT_Z: Final[float] = 3.0
MIN_CGO_VERTEX_TOKENS: Final[int] = 24

SAMPLE_MAE_CONTENT: Final[str] = """{
  s_m_m2io_version
  :::
  2.0.0
}

f_m_ct {
  s_m_title
  r_psp_Prime_Membrane_Thickness
  r_m_missing_val
  :::
  "GAT1 receptor complex"
  31.4
  <>
  m_atom[3] {
    # First column is Atom index #
    i_m_mmod_type
    r_m_x_coord
    r_m_y_coord
    r_m_z_coord
    s_m_pdb_atom_name
    s_m_pdb_residue_name
    :::
    1 3 1.5000 -2.0000 3.2500 "C1'" "LIG A"
    2 3 4.5000 2.0000 -1.7500 "CA1" "LIG A"
    3 3 0.0000 0.0000 0.0000 "N1" "LIG A"
    :::
  }
}
"""

ASYMMETRIC_COORDS: Final[tuple[tuple[float, float, float], ...]] = (
    (0.0, 0.0, 0.0),
    (2.0, 0.0, 0.0),
    (10.0, 6.0, 4.0),
)


def _make_3d_mol(smiles: str, title: str) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    rdDistGeom.EmbedMolecule(mol, rdDistGeom.ETKDGv3())
    mol.SetProp("_Name", title)
    return mol


def _make_fixed_coord_sdf(
    coords: tuple[tuple[float, float, float], ...],
    dest: Path,
    shift: tuple[float, float, float],
) -> Path:
    rw = Chem.RWMol()
    for _ in coords:
        rw.AddAtom(Chem.Atom("C"))
    mol = rw.GetMol()
    conf = Chem.Conformer(len(coords))
    dx, dy, dz = shift
    for idx, (x, y, z) in enumerate(coords):
        conf.SetAtomPosition(idx, (x + dx, y + dy, z + dz))
    mol.AddConformer(conf, assignId=True)
    mol.SetProp("_Name", "fixed_geom")
    write_v2000_sdf(dest, [mol])
    return dest


# ---------------------------------------------------------------------------
# 1. constants.py: PDB element deduction & AMBER residue validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("atom_name", "explicit_el", "is_organic", "expected"),
    [
        # Organic ligand traps: CA1/NA1/CO1 must NOT become Ca/Na/Co metals
        ("CA1", "", True, "C"),
        ("NA1", "", True, "N"),
        ("CO1", "", True, "C"),
        # Organic two-letter halogens/metalloids
        ("CL1", "", True, "Cl"),
        ("BR2", "", True, "Br"),
        ("SI1", "", True, "Si"),
        ("SE1", "", True, "Se"),
        # PDB leading-digit hydrogen atom names
        ("1HB2", "", True, "H"),
        ("2HD1", "", False, "H"),
        # Inorganic / protein metal ions
        ("CA", "", False, "Ca"),
        ("NA", "", False, "Na"),
        ("CO", "", False, "Co"),
        ("ZN", "", False, "Zn"),
        ("FE", "", False, "Fe"),
        ("MG", "", False, "Mg"),
        ("CU", "", False, "Cu"),
        # Explicit element column takes priority over atom_name
        ("CA", "Ca", True, "Ca"),
        ("C1", "Cl", True, "Cl"),
        ("X9", "ZN", False, "Zn"),
    ],
)
def test_deduce_atom_element_cases(
    atom_name: str, explicit_el: str, is_organic: bool, expected: str
) -> None:
    assert deduce_atom_element(atom_name, explicit_el, is_organic=is_organic) == expected


def test_deduce_atom_element_rejects_non_alphabetic_name() -> None:
    with pytest.raises(ValueError, match="non-alphabetic"):
        deduce_atom_element("1234", "", is_organic=True)


@pytest.mark.parametrize(
    ("raw_resname", "expected"),
    [
        (" atp ", "ATP"),
        ("lig", "LIG"),
        ("zn", "ZN"),
        ("c1", "C1"),
    ],
)
def test_format_pdb_resname_valid(raw_resname: str, expected: str) -> None:
    assert format_pdb_resname(raw_resname) == expected


@pytest.mark.parametrize("bad_resname", ["", "   ", "ABCD", "LIG_1", "LI-1", "АТР"])
def test_format_pdb_resname_rejects_invalid(bad_resname: str) -> None:
    with pytest.raises(ValueError):
        format_pdb_resname(bad_resname)


def test_amber_reserved_types_case_consistency() -> None:
    assert "NA" in AMBER_RESERVED_TYPES
    assert "CA" in AMBER_RESERVED_TYPES
    assert "ca" in AMBER_RESERVED_TYPES_LOWER
    assert {t.lower() for t in AMBER_RESERVED_TYPES} == set(AMBER_RESERVED_TYPES_LOWER)


# ---------------------------------------------------------------------------
# 2. identity.py: Substance InChIKey, Microstate Hash, Stereo & Metals
# ---------------------------------------------------------------------------


def test_identity_neutralization_vs_enantiomers_and_protomers() -> None:
    neutral = Chem.MolFromSmiles("C[C@@H](N)C(=O)O")
    zwitterion = Chem.MolFromSmiles("C[C@@H]([NH3+])C(=O)[O-]")
    protonated = Chem.MolFromSmiles("C[C@@H]([NH3+])C(=O)O")
    enantiomer = Chem.MolFromSmiles("C[C@H](N)C(=O)O")

    ik_n, _smi_n, _name_n, chg_n = get_mol_identity(neutral)
    ik_z, _smi_z, _name_z, chg_z = get_mol_identity(zwitterion)
    ik_p, _smi_p, _name_p, chg_p = get_mol_identity(protonated)
    ik_e, _smi_e, _name_e, _chg_e = get_mol_identity(enantiomer)

    assert ik_n == ik_z == ik_p
    assert ik_n != ik_e
    assert chg_n == 0
    assert chg_z == 0
    assert chg_p == EXPECTED_PROTONATED_CHARGE

    _, _, _, state_n, _, _ = get_microstate_identity(Chem.AddHs(neutral))
    _, _, _, state_z, _, _ = get_microstate_identity(Chem.AddHs(zwitterion))
    _, _, _, state_p, _, _ = get_microstate_identity(Chem.AddHs(protonated))
    assert len({state_n, state_z, state_p}) == EXPECTED_MAE_ATOM_COUNT


def test_identity_ez_double_bond_isomers_and_stereo_tags() -> None:
    e_mol, _ = load_rdkit_mol("C/C=C/C")
    z_mol, _ = load_rdkit_mol("C/C=C\\C")

    ik_e, _, _, _ = get_mol_identity(e_mol)
    ik_z, _, _, _ = get_mol_identity(z_mol)
    assert ik_e != ik_z
    assert "E" in format_stereo_tag(e_mol, ik_e)
    assert "Z" in format_stereo_tag(z_mol, ik_z)


def test_identity_invertible_tertiary_nitrogen_vs_locked_quaternary_nitrogen() -> None:
    # Protonated tertiary amine undergoes rapid pyramidal inversion -> tags cleared
    tert_a = "C[N@H+](CC)CCC"
    tert_b = "C[N@@H+](CC)CCC"
    ik_ta, _, _, state_ta, _, _ = get_microstate_identity(tert_a)
    ik_tb, _, _, state_tb, _, _ = get_microstate_identity(tert_b)
    assert ik_ta == ik_tb
    assert state_ta == state_tb

    # Quaternary ammonium (4 heavy neighbors) is configurationally locked -> distinct
    quat_a = "C[N@+](CC)(CCC)CCCC"
    quat_b = "C[N@@+](CC)(CCC)CCCC"
    ik_qa, _, _, state_qa, _, _ = get_microstate_identity(quat_a)
    ik_qb, _, _, state_qb, _, _ = get_microstate_identity(quat_b)
    assert ik_qa != ik_qb
    assert state_qa != state_qb


@pytest.mark.parametrize("ion_smiles", ["[Ca+2]", "[Zn+2]", "[Mg+2]"])
def test_identity_monoatomic_divalent_metals_preserve_charge(ion_smiles: str) -> None:
    ik, smi, _name, chg = get_mol_identity(ion_smiles)
    assert ik
    assert smi
    assert chg == EXPECTED_DIVALENT_CHARGE


def test_load_rdkit_mol_supports_files_and_rejects_bad_inputs(tmp_path: Path) -> None:
    mol = _make_3d_mol("C[C@@H](N)C(=O)O", "l_ala_3d")
    sdf_path = tmp_path / "ala.sdf"
    write_v2000_sdf(sdf_path, [mol])

    loaded_sdf, name_sdf = load_rdkit_mol(sdf_path)
    assert name_sdf == "l_ala_3d"
    assert loaded_sdf.GetNumConformers() == 1

    pdb_path = tmp_path / "ala.pdb"
    Chem.MolToPDBFile(mol, str(pdb_path))
    loaded_pdb, _ = load_rdkit_mol(pdb_path)
    assert loaded_pdb.GetNumAtoms() == mol.GetNumAtoms()

    bad_ext = tmp_path / "lig.xyz"
    bad_ext.write_text("dummy", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported molecule file format"):
        load_rdkit_mol(bad_ext)

    with pytest.raises(ValueError, match="Could not parse"):
        load_rdkit_mol("NOT_A_VALID_SMILES_$$$")


# ---------------------------------------------------------------------------
# 3. sdf.py: Titles, V3000 -> V2000 normalization, properties & fail-fast
# ---------------------------------------------------------------------------


def test_extract_mol_title_priority_and_fallback() -> None:
    mol = Chem.MolFromSmiles("CCO")
    assert extract_mol_title(mol) == ""
    mol.SetProp("s_m_title", "maestro_name")
    assert extract_mol_title(mol) == "maestro_name"
    mol.SetProp("_Name", "mdl_header_name")
    assert extract_mol_title(mol) == "mdl_header_name"


def test_sdf_v3000_normalization_preserves_3d_coords_and_properties(
    tmp_path: Path,
) -> None:
    mol1 = _make_3d_mol("CCO", "ethanol")
    mol1.SetProp("r_i_docking_score", "-8.45 kcal/mol")
    mol2 = _make_3d_mol("c1ccccc1", "benzene")
    orig_pos = mol1.GetConformer().GetAtomPosition(0)

    sdf_path = tmp_path / "v3000_input.sdf"
    with Chem.SDWriter(str(sdf_path)) as writer:
        writer.SetForceV3000(True)
        writer.write(mol1)
        writer.write(mol2)

    raw_before = sdf_path.read_text(encoding="utf-8")
    assert "V3000" in raw_before

    count = normalize_sdf_to_v2000(sdf_path)
    assert count == EXPECTED_MULTI_SDF_COUNT

    raw_after = sdf_path.read_text(encoding="utf-8")
    assert "V2000" in raw_after
    assert "V3000" not in raw_after

    first = read_first_sdf_mol(sdf_path, sanitize=True)
    new_pos = first.GetConformer().GetAtomPosition(0)
    assert new_pos.x == pytest.approx(orig_pos.x, abs=COORD_TOL)
    assert new_pos.y == pytest.approx(orig_pos.y, abs=COORD_TOL)
    assert new_pos.z == pytest.approx(orig_pos.z, abs=COORD_TOL)

    score = parse_mol_float_property(first, ["MISSING_TAG", "R_I_DOCKING_SCORE"])
    assert score == pytest.approx(EXPECTED_DOCKING_SCORE)


def test_parse_mol_float_property_handles_nan_and_missing() -> None:
    mol = Chem.MolFromSmiles("CCO")
    mol.SetProp("score_nan", "NaN")
    mol.SetProp("score_empty", "   ")
    assert parse_mol_float_property(mol, ["score_nan", "score_empty", "absent"]) is None


def test_sdf_fail_fast_on_missing_empty_and_corrupted_records(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.sdf"
    with pytest.raises(FileNotFoundError):
        read_first_sdf_mol(missing, sanitize=True)
    with pytest.raises(FileNotFoundError):
        read_all_sdf_mols(missing, sanitize=True)

    with pytest.raises(ValueError, match="empty molecule sequence"):
        write_v2000_sdf(tmp_path / "empty.sdf", [])

    # Valid record #1 followed by corrupted record #2
    good_sdf = tmp_path / "good.sdf"
    write_v2000_sdf(good_sdf, [_make_3d_mol("CCO", "good_mol")])
    corrupted = tmp_path / "corrupted.sdf"
    corrupted.write_text(
        good_sdf.read_text(encoding="utf-8") + "\nBROKEN_BLOCK\nM  END\n$$$$\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="index 2"):
        read_all_sdf_mols(corrupted, sanitize=True)


# ---------------------------------------------------------------------------
# 4. mae.py: Maestro .mae & .maegz coordinates, apostrophes & CT headers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compressed", [False, True])
def test_mae_coords_and_ct_property_plain_and_gzip(
    tmp_path: Path, compressed: bool
) -> None:
    if compressed:
        mae_path = tmp_path / "receptor.maegz"
        with gzip.open(mae_path, "wt", encoding="utf-8") as gz_f:
            gz_f.write(SAMPLE_MAE_CONTENT)
    else:
        mae_path = tmp_path / "receptor.mae"
        mae_path.write_text(SAMPLE_MAE_CONTENT, encoding="utf-8")

    coords = parse_mae_atom_coords(mae_path)
    assert len(coords) == EXPECTED_MAE_ATOM_COUNT
    assert coords[0] == pytest.approx((1.5, -2.0, 3.25))
    assert coords[1] == pytest.approx((4.5, 2.0, -1.75))
    assert coords[2] == pytest.approx((0.0, 0.0, 0.0))

    thickness = extract_mae_ct_float_property(
        mae_path, "r_psp_Prime_Membrane_Thickness"
    )
    assert thickness == pytest.approx(MEMBRANE_THICKNESS_ANGSTROM)
    assert extract_mae_ct_float_property(mae_path, "r_m_missing_val") is None
    assert extract_mae_ct_float_property(mae_path, "r_nonexistent_prop") is None


def test_mae_fail_fast_on_missing_file_and_missing_coord_columns(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "absent.mae"
    with pytest.raises(FileNotFoundError):
        parse_mae_atom_coords(missing)
    assert extract_mae_ct_float_property(missing, "r_psp_Prime_Membrane_Thickness") is None

    bad_mae = tmp_path / "no_z.mae"
    bad_mae.write_text(
        "f_m_ct {\n  m_atom[1] {\n    r_m_x_coord\n    r_m_y_coord\n    :::\n    1 1.0 2.0\n    :::\n  }\n}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Coordinate columns missing"):
        parse_mae_atom_coords(bad_mae)


# ---------------------------------------------------------------------------
# 5. box.py: Exact geometry, translation invariance, .maegz, CGO & fail-fast
# ---------------------------------------------------------------------------


def test_autobox_exact_geometry_and_translation_invariance(tmp_path: Path) -> None:
    sdf_origin = _make_fixed_coord_sdf(
        ASYMMETRIC_COORDS, tmp_path / "origin.sdf", shift=(0.0, 0.0, 0.0)
    )
    sdf_shifted = _make_fixed_coord_sdf(
        ASYMMETRIC_COORDS, tmp_path / "shifted.sdf", shift=(SHIFT_X, SHIFT_Y, SHIFT_Z)
    )

    g0 = compute_autobox_geometry(sdf_origin, autobox_add=AUTOBOX_PAD)
    g1 = compute_autobox_geometry(sdf_shifted, autobox_add=AUTOBOX_PAD)

    # Exact values for asymmetric points (0,0,0), (2,0,0), (10,6,4) + pad 4.0
    assert g0["centroid"] == pytest.approx((4.0, 2.0, 4.0 / 3.0), abs=COORD_TOL)
    assert g0["autobox_center"] == pytest.approx((5.0, 3.0, 2.0), abs=COORD_TOL)
    assert g0["autobox_size"] == pytest.approx((18.0, 14.0, 12.0), abs=COORD_TOL)
    assert g0["autobox_bounds"] == pytest.approx(
        (-4.0, 14.0, -4.0, 10.0, -4.0, 8.0), abs=COORD_TOL
    )

    # Translation invariance: centers shift by exact delta, size stays identical
    assert g1["centroid"] == pytest.approx(
        (
            g0["centroid"][0] + SHIFT_X,
            g0["centroid"][1] + SHIFT_Y,
            g0["centroid"][2] + SHIFT_Z,
        ),
        abs=COORD_TOL,
    )
    assert g1["autobox_center"] == pytest.approx(
        (
            g0["autobox_center"][0] + SHIFT_X,
            g0["autobox_center"][1] + SHIFT_Y,
            g0["autobox_center"][2] + SHIFT_Z,
        ),
        abs=COORD_TOL,
    )
    assert g1["autobox_size"] == pytest.approx(g0["autobox_size"], abs=COORD_TOL)


def test_autobox_from_maegz_and_cgo_box_lines(tmp_path: Path) -> None:
    maegz_path = tmp_path / "ref.maegz"
    with gzip.open(maegz_path, "wt", encoding="utf-8") as gz_f:
        gz_f.write(SAMPLE_MAE_CONTENT)

    geom = compute_autobox_geometry(maegz_path, autobox_add=AUTOBOX_PAD)
    # x in [0.0, 4.5], y in [-2.0, 2.0], z in [-1.75, 3.25] + 2 * 4.0
    assert geom["autobox_size"] == pytest.approx((12.5, 12.0, 13.0), abs=COORD_TOL)

    bounds = geom["autobox_bounds"]
    cgo = cgo_box_lines(
        bounds[0],
        bounds[1],
        bounds[2],
        bounds[3],
        bounds[4],
        bounds[5],
        r=0.0,
        g=1.0,
        b=0.0,
    )
    assert "BEGIN, LINES" in cgo
    assert "END" in cgo
    assert cgo.count("VERTEX,") == MIN_CGO_VERTEX_TOKENS


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("20, 22.5, 24", (20.0, 22.5, 24.0)),
        ("15 16.5 17", (15.0, 16.5, 17.0)),
    ],
)
def test_parse_box_dims_valid(raw: str, expected: tuple[float, float, float]) -> None:
    assert parse_box_dims(raw) == expected


@pytest.mark.parametrize("bad_dims", ["20, 22", "20, 22, 24, 26", "abc, 10, 10"])
def test_parse_box_dims_invalid(bad_dims: str) -> None:
    with pytest.raises(ValueError):
        parse_box_dims(bad_dims)


def test_autobox_fail_fast_contracts(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        compute_autobox_geometry(tmp_path / "missing.sdf", autobox_add=AUTOBOX_PAD)

    sdf_ok = _make_fixed_coord_sdf(
        ASYMMETRIC_COORDS, tmp_path / "ok.sdf", shift=(0.0, 0.0, 0.0)
    )
    with pytest.raises(ValueError, match="non-negative"):
        compute_autobox_geometry(sdf_ok, autobox_add=NEGATIVE_PAD)

    bad_ext = tmp_path / "lig.xyz"
    bad_ext.write_text("dummy", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported reference ligand format"):
        compute_autobox_geometry(bad_ext, autobox_add=AUTOBOX_PAD)
