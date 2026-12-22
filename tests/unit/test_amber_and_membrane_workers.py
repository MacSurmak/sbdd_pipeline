"""Combat-grade zero-skip unit tests for sbdd.engines.amber and sbdd.engines.membrane."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
import math
from pathlib import Path
import types
from typing import TYPE_CHECKING, Final, cast
import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom

from sbdd.domain.chem.constants import SIGMA_TO_RMIN_FACTOR, WATER_MOLARITY
from sbdd.engines.amber import (
    complex_assembler,
    parmed_gmx,
    pdb_standardizer,
    tleap,
)
from sbdd.engines.amber.parmed_gmx import (
    _assign_atomic_numbers,
    _build_spectral_config,
    _populate_explicit_14_adjusts,
    _verify_and_neutralize_charges,
    _verify_no_detached_caps,
    _verify_update_groups_contiguity,
)
from sbdd.engines.membrane import packmol
from sbdd.orchestration.contracts import CommandSpec
from sbdd.orchestration.runner import ProcessResult, ProcessRunner, resolve_binary

if TYPE_CHECKING:
    import parmed as pmd

_EXPECTED_CAP_BONDS: Final[int] = 2
_EXPECTED_TER_COUNT: Final[int] = 3
_CARBON_Z: Final[int] = 6
_HYDROGEN_Z: Final[int] = 1


class _FakeAtomType:
    def __init__(self, atomic_number: int = 0) -> None:
        self.atomic_number = atomic_number


class _FakeAtom:
    def __init__(
        self,
        name: str,
        atomic_number: int,
        *,
        xx: float = 0.0,
        xy: float = 0.0,
        xz: float = 0.0,
        mass: float = 12.011,
        charge: float = 0.0,
        sigma_14: float = 3.4,
        epsilon_14: float = 0.1,
        atom_type: _FakeAtomType | None = None,
    ) -> None:
        self.name = name
        self.atomic_number = atomic_number
        self.idx = 0
        self.xx = xx
        self.xy = xy
        self.xz = xz
        self.mass = mass
        self.charge = charge
        self.hetatm = True
        self.sigma_14 = sigma_14
        self.epsilon_14 = epsilon_14
        self.residue: _FakeResidue | None = None
        self.atom_type = atom_type
        self.bond_partners: list[_FakeAtom] = []
        self.angle_partners: list[_FakeAtom] = []


class _FakeResidue:
    def __init__(
        self,
        name: str,
        atoms: list[_FakeAtom],
        *,
        number: int = 1,
        chain: str = "A",
        insertion_code: str = "A",
        ter: bool = True,
    ) -> None:
        self.name = name
        self.atoms = list(atoms)
        self.number = number
        self.chain = chain
        self.insertion_code = insertion_code
        self.ter = ter
        for atom in self.atoms:
            atom.residue = self


@dataclass(frozen=True)
class _FakeBond:
    atom1: _FakeAtom
    atom2: _FakeAtom


@dataclass(frozen=True)
class _FakeDihedralType:
    scnb: float
    scee: float


@dataclass(frozen=True)
class _FakeDihedral:
    atom1: _FakeAtom
    atom4: _FakeAtom
    type: _FakeDihedralType | list[_FakeDihedralType] | None
    ignore_end: bool = False
    improper: bool = False


class _FakeExceptionType:
    def __init__(
        self,
        rmin: float,
        epsilon: float,
        chgscale: float,
        *,
        list: list[_FakeExceptionType] | None = None,
    ) -> None:
        self.rmin = rmin
        self.epsilon = epsilon
        self.chgscale = chgscale
        self.owner_list = list


@dataclass(frozen=True)
class _FakeException:
    atom1: _FakeAtom
    atom2: _FakeAtom
    type: _FakeExceptionType


class _FakeStructure:
    def __init__(self, residues: list[_FakeResidue]) -> None:
        self.residues = list(residues)
        self.bonds: list[_FakeBond] = []
        self.dihedrals: list[_FakeDihedral] = []
        self.adjusts: list[_FakeException] = []
        self.adjust_types: list[_FakeExceptionType] = []
        self.box: list[float] | None = [40.0, 40.0, 40.0, 90.0, 90.0, 90.0]
        self.stripped_masks: list[str] = []
        self.saved_paths: list[str] = []
        self._reindex()

    def _reindex(self) -> None:
        self.atoms: list[_FakeAtom] = []
        idx = 0
        for res in self.residues:
            for atom in res.atoms:
                atom.idx = idx
                atom.residue = res
                self.atoms.append(atom)
                idx += 1

    def strip(self, mask: str) -> None:
        self.stripped_masks.append(mask)
        removed_1based = {int(tok) for tok in mask.lstrip("@").split(",") if tok}
        new_residues: list[_FakeResidue] = []
        for res in self.residues:
            kept = [a for a in res.atoms if (a.idx + 1) not in removed_1based]
            if kept:
                res.atoms = kept
                new_residues.append(res)
        self.residues = new_residues
        self._reindex()

    def save(
        self,
        path: str,
        *,
        overwrite: bool = False,
        format: str | None = None,
    ) -> None:
        _ = (overwrite, format)
        self.saved_paths.append(path)
        Path(path).write_text("END\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("res_name", "atoms_spec", "expected"),
    [
        ("WAT", [("O", 8), ("H1", 1), ("H2", 1)], True),
        ("OPC", [("O", 8), ("H1", 1), ("H2", 1), ("EPW", 0)], True),
        ("HOH", [("O", 8), ("H1", 1)], True),
        ("UNK", [("O", 0), ("H1", 0), ("H2", 0)], True),
        ("MET", [("C", 6), ("H1", 1), ("H2", 1), ("H3", 1)], False),
        ("NA", [("NA", 11)], False),
        ("EOH", [("C1", 6), ("O1", 8), ("H1", 1)], False),
        ("H3O", [("O", 8), ("H1", 1), ("H2", 1), ("H3", 1)], False),
    ],
)
def test_is_water_residue_topological(
    res_name: str,
    atoms_spec: list[tuple[str, int]],
    expected: bool,
) -> None:
    res = _FakeResidue(
        name=res_name,
        atoms=[_FakeAtom(name=n, atomic_number=z) for n, z in atoms_spec],
    )
    assert pdb_standardizer.is_water_residue(cast("pmd.Residue", res)) is expected


def test_standardize_pdb_for_amber_full_chemistry_and_segid_strip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_pdb = tmp_path / "raw.pdb"
    input_pdb.write_text(
        "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00      SEG1\n"
        "END\n",
        encoding="utf-8",
    )

    ace = _FakeResidue(
        name="ACE",
        chain="X",
        atoms=[
            _FakeAtom("CA", 6),
            _FakeAtom("C", 6),
            _FakeAtom("1HA", 1),
            _FakeAtom("2HA", 1),
            _FakeAtom("3HA", 1),
        ],
    )
    cys1 = _FakeResidue(
        name="CYS",
        chain="A",
        atoms=[
            _FakeAtom("N", 7),
            _FakeAtom("SG", 16, xx=0.0, xy=0.0, xz=0.0),
            _FakeAtom("HG", 1),
            _FakeAtom("HN", 1),
        ],
    )
    cys2 = _FakeResidue(
        name="CYS",
        chain="A",
        atoms=[
            _FakeAtom("SG", 16, xx=2.02, xy=0.0, xz=0.0),
            _FakeAtom("2HG", 1),
        ],
    )
    asp_p = _FakeResidue("ASP", [_FakeAtom("CG", 6), _FakeAtom("HD2", 1)], chain="A")
    glu_p = _FakeResidue("GLU", [_FakeAtom("CD", 6), _FakeAtom("HE2", 1)], chain="A")
    lys_d = _FakeResidue(
        "LYS", [_FakeAtom("NZ", 7), _FakeAtom("HZ1", 1), _FakeAtom("HZ", 1)], chain="A"
    )
    his_p = _FakeResidue(
        "HIS",
        [_FakeAtom("ND1", 7), _FakeAtom("HD1", 1), _FakeAtom("HE2", 1)],
        chain="A",
    )
    ala_c = _FakeResidue(
        "ALA",
        [_FakeAtom("C", 6), _FakeAtom("OXT", 8), _FakeAtom("HN", 1)],
        chain="A",
    )
    nma = _FakeResidue(
        "NMA",
        [_FakeAtom("N", 7), _FakeAtom("CA", 6), _FakeAtom("HN", 1), _FakeAtom("1HA", 1)],
        chain="Y",
    )
    water = _FakeResidue(
        "HOH", [_FakeAtom("O", 8), _FakeAtom("H1", 1), _FakeAtom("H2", 1)], chain="W"
    )
    fake_struct = _FakeStructure(
        [ace, cys1, cys2, asp_p, glu_p, lys_d, his_p, ala_c, nma, water]
    )

    loaded_texts: list[str] = []

    def _fake_load_file(path_str: str) -> _FakeStructure:
        loaded_texts.append(Path(path_str).read_text(encoding="utf-8"))
        return fake_struct

    fake_pmd = types.SimpleNamespace(load_file=_fake_load_file, Bond=_FakeBond)
    monkeypatch.setattr(
        pdb_standardizer.importlib, "import_module", lambda _name: fake_pmd
    )

    out_pdb = tmp_path / "clean.pdb"
    bonds_out = tmp_path / "apply_bonds.in"
    pdb_standardizer.standardize_pdb_for_amber(
        input_pdb=input_pdb,
        output_pdb=out_pdb,
        bonds_out=bonds_out,
        ss_cutoff=2.5,
        strip_water=True,
    )

    assert loaded_texts and "SEG1" not in loaded_texts[0]
    assert [r.number for r in fake_struct.residues] == list(range(1, 10))
    assert all(r.name != "HOH" for r in fake_struct.residues)
    assert (
        bonds_out.read_text(encoding="utf-8").strip()
        == "bond complex.2.SG complex.3.SG"
    )
    assert cys1.name == "CYX"
    assert cys2.name == "CYX"
    assert all(a.name not in ("HG", "2HG") for a in (*cys1.atoms, *cys2.atoms))
    assert asp_p.name == "ASH"
    assert glu_p.name == "GLH"
    assert lys_d.name == "LYN"
    assert any(a.name == "HZ2" for a in lys_d.atoms)
    assert his_p.name == "HIP"
    assert ace.chain == "A"
    assert ace.ter is False
    assert any(a.name == "CH3" for a in ace.atoms)
    assert nma.name == "NME"
    assert nma.chain == "A"
    assert ala_c.ter is False
    assert all(a.name != "OXT" for a in ala_c.atoms)
    assert len(fake_struct.bonds) == _EXPECTED_CAP_BONDS
    assert out_pdb.exists()


def _write_3d_sdf(smiles: str, path: Path) -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    rdDistGeom.EmbedMolecule(mol, randomSeed=42)
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()


def test_assemble_complex_assigns_chains_resseqs_and_ter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec_pdb = tmp_path / "rec.pdb"
    rec_pdb.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "HETATM    2  C1  LIG A   2       5.000   5.000   5.000  1.00  0.00           C\n"
        "CONECT    1    2\n"
        "END\n",
        encoding="utf-8",
    )
    lig_sdf = tmp_path / "lig.sdf"
    _write_3d_sdf("CCO", lig_sdf)

    zn_sdf = tmp_path / "zn.sdf"
    zn_mol = Chem.MolFromSmiles("[Zn+2]")
    rdDistGeom.EmbedMolecule(zn_mol, randomSeed=7)
    w = Chem.SDWriter(str(zn_sdf))
    w.write(zn_mol)
    w.close()

    def _passthrough_standardize(
        input_pdb: Path,
        output_pdb: Path,
        bonds_out: Path | None,
        ss_cutoff: float,
        strip_water: bool,
    ) -> None:
        _ = (bonds_out, ss_cutoff, strip_water)
        output_pdb.write_text(input_pdb.read_text(encoding="utf-8"), encoding="utf-8")

    monkeypatch.setattr(
        complex_assembler, "standardize_pdb_for_amber", _passthrough_standardize
    )

    out_pdb = tmp_path / "complex.pdb"
    complex_assembler.assemble_complex(
        rec_pdb=rec_pdb,
        out_pdb=out_pdb,
        ss_cutoff=2.5,
        lig_sdf=str(lig_sdf),
        lig_resname="LIG",
        ion_sdfs=[str(zn_sdf)],
        ion_resnames=["ZN"],
    )

    lines = out_pdb.read_text(encoding="utf-8").splitlines()
    hetatms = [ln for ln in lines if ln.startswith("HETATM")]
    assert any(
        ln[17:20].strip() == "LIG" and ln[21] == "Z" and ln[22:26].strip() == "2"
        for ln in hetatms
    )
    assert any(
        ln[17:20].strip() == "ZN" and ln[21] == "Y" and ln[22:26].strip() == "3"
        for ln in hetatms
    )
    assert lines[-2] == "CONECT    1    2"
    assert lines[-1] == "END"
    assert lines.count("TER") == _EXPECTED_TER_COUNT


def test_assemble_complex_fail_fast_validation(tmp_path: Path) -> None:
    rec_pdb = tmp_path / "rec.pdb"
    rec_pdb.write_text("END\n", encoding="utf-8")
    with pytest.raises(ValueError, match="--lig_sdf and --lig_resname"):
        complex_assembler.assemble_complex(
            rec_pdb=rec_pdb,
            out_pdb=tmp_path / "out.pdb",
            ss_cutoff=2.5,
            lig_sdf="only_sdf.sdf",
            lig_resname=None,
        )
    with pytest.raises(ValueError, match="Mismatch between SDF paths"):
        complex_assembler.assemble_complex(
            rec_pdb=rec_pdb,
            out_pdb=tmp_path / "out.pdb",
            ss_cutoff=2.5,
            ion_sdfs=["a.sdf"],
            ion_resnames=[],
        )


def test_tleap_mol2_parsers_dry_solvent_and_membrane_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mol2 = tmp_path / "lig.mol2"
    mol2.write_text(
        "@<TRIPOS>MOLECULE\nLIG\n"
        "@<TRIPOS>ATOM\n"
        "  1 C1 0.0 0.0 0.0 c1 1 LIG 0.1\n"
        "  2 Cl1 1.7 0.0 0.0 cl 1 LIG -0.1\n"
        "@<TRIPOS>BOND\n"
        "  1 1 2 ar\n"
        "@<TRIPOS>SUBSTRUCTURE\n"
        "  1 lig 1\n",
        encoding="utf-8",
    )
    assert tleap.parse_mol2_resname(mol2) == "LIG"
    atom_types_block = tleap.build_tleap_atom_types_block([str(mol2)])
    assert '{ "c1" "C" "sp2" }' in atom_types_block
    assert '{ "cl" "Cl" "sp2" }' in atom_types_block

    monkeypatch.chdir(tmp_path)
    complex_pdb = tmp_path / "complex.pdb"
    complex_pdb.write_text("END\n", encoding="utf-8")

    monkeypatch.setattr(tleap, "standardize_pdb_for_amber", lambda **_kw: None)
    executed: list[tuple[str, ...]] = []

    def _fake_run(
        self: ProcessRunner,
        command: CommandSpec,
        *,
        cwd: Path,
        stdin_text: str | None = None,
        base_env: dict[str, str] | None = None,
    ) -> ProcessResult:
        _ = (self, stdin_text, base_env)
        executed.append(command.argv)
        if command.argv[-1] == "tleap_solv.in":
            (cwd / "complex_solv.pdb").write_text("END\n", encoding="utf-8")
        return ProcessResult(command.argv, 0, "", "", 0.01)

    monkeypatch.setattr(ProcessRunner, "run", _fake_run)
    wat_count = 5551
    monkeypatch.setattr(tleap, "_count_water_residues_in_pdb", lambda _p: wat_count)

    ns = argparse.Namespace(
        complex_pdb=str(complex_pdb),
        water_leaprc="leaprc.water.opc",
        water_box="OPCBOX",
        box_type="oct",
        box_padding="12.0",
        ss_cutoff="2.5",
        salt_conc="0.15",
        protein_ff="leaprc.protein.ff19SB",
        gaff_ff="leaprc.gaff2",
        lipid_ff="leaprc.lipid21",
        mol2s=[str(mol2)],
        frcmods=[],
        membrane=False,
    )
    tleap.cmd_tleap(ns)
    expected_pairs = int(round(wat_count * (0.15 / WATER_MOLARITY)))
    tleap_in = (tmp_path / "tleap.in").read_text(encoding="utf-8")
    assert f"addIonsRand complex K+ {expected_pairs} Cl- {expected_pairs}" in tleap_in
    assert "solvateOct complex OPCBOX 12.0" in tleap_in
    assert executed == [("tleap", "-f", "tleap_solv.in"), ("tleap", "-f", "tleap.in")]

    ns.membrane = True
    tleap.cmd_tleap(ns)
    mem_tleap_in = (tmp_path / "tleap.in").read_text(encoding="utf-8")
    assert "setBox complex vdw" in mem_tleap_in
    assert f"K+ {expected_pairs}" not in mem_tleap_in

    tleap.cmd_tleap_dry(ns)
    dry_in = (tmp_path / "tleap_dry.in").read_text(encoding="utf-8")
    assert "saveAmberParm complex complex_dry.prmtop complex_dry.inpcrd" in dry_in


def test_parmed_gmx_physical_invariants_and_fail_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    c_atom = _FakeAtom(
        "C1",
        0,
        mass=12.011,
        charge=0.500003,
        sigma_14=3.4,
        epsilon_14=0.1,
        atom_type=_FakeAtomType(),
    )
    h_atom = _FakeAtom(
        "H1",
        0,
        mass=1.008,
        charge=-0.500000,
        sigma_14=2.6,
        epsilon_14=0.04,
        atom_type=_FakeAtomType(),
    )
    c_atom.bond_partners = [h_atom]
    h_atom.bond_partners = [c_atom]
    res = _FakeResidue("LIG", [c_atom, h_atom])
    struct = _FakeStructure([res])

    _assign_atomic_numbers(cast("pmd.Structure", struct))
    assert c_atom.atomic_number == _CARBON_Z
    assert h_atom.atomic_number == _HYDROGEN_Z
    assert c_atom.atom_type is not None and c_atom.atom_type.atomic_number == _CARBON_Z

    _verify_update_groups_contiguity(cast("pmd.Structure", struct))
    _verify_and_neutralize_charges(cast("pmd.Structure", struct))
    assert sum(a.charge for a in struct.atoms) == pytest.approx(0.0, abs=1e-9)

    bad_c = _FakeAtom("C1", 6)
    bad_o = _FakeAtom("O1", 8)
    bad_h = _FakeAtom("H1", 1)
    bad_c.bond_partners = [bad_h]
    bad_h.bond_partners = [bad_c]
    bad_struct = _FakeStructure([_FakeResidue("LIG", [bad_c, bad_o, bad_h])])
    with pytest.raises(ValueError, match="Update Group contiguity violation"):
        _verify_update_groups_contiguity(cast("pmd.Structure", bad_struct))

    bad_c.charge = 0.5
    with pytest.raises(ValueError, match="non-zero net charge"):
        _verify_and_neutralize_charges(cast("pmd.Structure", bad_struct))

    a1 = _FakeAtom("C1", 6, sigma_14=3.4, epsilon_14=0.16)
    a4 = _FakeAtom("O4", 8, sigma_14=3.0, epsilon_14=0.25)
    struct_14 = _FakeStructure([_FakeResidue("LIG", [a1, a4])])
    struct_14.dihedrals.append(
        _FakeDihedral(a1, a4, [_FakeDihedralType(scnb=2.0, scee=1.2)])
    )
    fake_topo_mod = types.SimpleNamespace(
        NonbondedException=_FakeException,
        NonbondedExceptionType=_FakeExceptionType,
    )
    real_import = importlib.import_module
    monkeypatch.setattr(
        parmed_gmx.importlib,
        "import_module",
        lambda name: (
            fake_topo_mod if name == "parmed.topologyobjects" else real_import(name)
        ),
    )
    _populate_explicit_14_adjusts(cast("pmd.Structure", struct_14))
    assert len(struct_14.adjusts) == 1
    adj_type = struct_14.adjusts[0].type
    assert adj_type.rmin == pytest.approx(3.2 * SIGMA_TO_RMIN_FACTOR, rel=1e-9)
    assert adj_type.epsilon == pytest.approx(math.sqrt(0.16 * 0.25) / 2.0, rel=1e-9)
    assert adj_type.chgscale == pytest.approx(1.0 / 1.2, rel=1e-9)

    with pytest.raises(ValueError, match="TopologyIntegrityError"):
        _verify_no_detached_caps("[ moleculetype ]\nNME 3\n")

    with pytest.raises(ValueError, match="requires explicit CLI parameters"):
        _build_spectral_config(
            argparse.Namespace(
                dt_ps=None,
                temperature=310.15,
                hmr_mass=3.0,
                hmr_min_h_mass=1.008,
                hmr_heavy_mass_floor=6.0,
                hmr_rayleigh_c_tail=4.0,
                hmr_lincs_theta_crit_deg=15.0,
                hmr_resonance_margin=0.05,
                hmr_alpha_max=1.3,
                hmr_alpha_ceiling=1.6,
            )
        )


def test_packmol_command_cache_isolation_and_mempack_rename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_bin = tmp_path / "containers" / "packmol-memgen"
    fake_bin.parent.mkdir(parents=True)
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    assert (
        resolve_binary(
            "packmol-memgen",
            containers_bin_dir=fake_bin.parent,
            prefer_containers=True,
        )
        == fake_bin.resolve()
    )

    captured_cmd: list[CommandSpec] = []

    def _fake_run(
        self: ProcessRunner,
        command: CommandSpec,
        *,
        cwd: Path,
        stdin_text: str | None = None,
        base_env: dict[str, str] | None = None,
    ) -> ProcessResult:
        _ = (self, stdin_text, base_env)
        captured_cmd.append(command)
        (cwd / "sys1_mem_complex_mempack.pdb").write_text("END\n", encoding="utf-8")
        return ProcessResult(command.argv, 0, "", "", 0.01)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(packmol, "resolve_binary", lambda _name, **_kw: fake_bin)
    monkeypatch.setattr(ProcessRunner, "run", _fake_run)
    monkeypatch.setattr(
        "sys.argv",
        [
            "packmol",
            "--pdb", "oriented.pdb",
            "--upper_lipids", "POPC:POPE",
            "--upper_ratio", "70:30",
            "--lower_lipids", "POPC:POPS",
            "--lower_ratio", "60:40",
            "--lipid_pad", "15",
            "--wat_pad", "17.5",
            "--nloop", "20",
            "--nloop_all", "100",
            "--salt_conc", "0.15",
            "--out_id", "sys1",
        ],
    )
    packmol.main()
    out_pdb = tmp_path / "sys1_mem_complex.pdb"
    assert out_pdb.exists()
    assert not (tmp_path / "sys1_mem_complex_mempack.pdb").exists()
    assert "--lipids" in captured_cmd[0].argv
    assert "POPC:POPE//POPC:POPS" in captured_cmd[0].argv
    assert captured_cmd[0].env_overrides["NUMBA_CACHE_DIR"].endswith(".packmol_cache")

    def _fake_run_empty(
        self: ProcessRunner,
        command: CommandSpec,
        *,
        cwd: Path,
        stdin_text: str | None = None,
        base_env: dict[str, str] | None = None,
    ) -> ProcessResult:
        _ = (self, cwd, stdin_text, base_env)
        return ProcessResult(command.argv, 0, "", "", 0.01)

    monkeypatch.setattr(ProcessRunner, "run", _fake_run_empty)
    monkeypatch.setattr(
        "sys.argv",
        [
            "packmol",
            "--pdb", "oriented.pdb",
            "--upper_lipids", "POPC",
            "--upper_ratio", "1",
            "--lower_lipids", "POPC",
            "--lower_ratio", "1",
            "--lipid_pad", "15",
            "--wat_pad", "17.5",
            "--nloop", "20",
            "--nloop_all", "100",
            "--salt_conc", "0.15",
            "--out_id", "missing_sys",
        ],
    )
    with pytest.raises(FileNotFoundError, match="failed to generate output PDB"):
        packmol.main()
