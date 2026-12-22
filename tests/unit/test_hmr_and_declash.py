"""Combat-grade physical unit tests for SCHM-HMR (`spectral_hmr`) and PBC rigid-body de-clashing (`pbc_declash`)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Final, cast

import numpy as np

if TYPE_CHECKING:
    import parmed as pmd
import pytest

from sbdd.domain.declash import (
    MolRange,
    build_molecule_ranges,
    declash_sequential,
    find_clashes,
    is_heavy,
    min_image,
    parse_molecules,
    parse_moleculetype_atomcounts,
    read_gro,
    read_text_with_includes,
    wrap,
    wrap_molecules,
    write_gro,
)
from sbdd.domain.declash import pbc_declash
from sbdd.domain.hmr import (
    SpectralHmrConfig,
    apply_spectral_hmr,
    write_hmr_report,
)
from sbdd.domain.hmr.spectral_hmr import FragmentTemplate, _FragmentMechanics

_CARBON_MASS: Final[float] = 12.011
_HYDROGEN_MASS: Final[float] = 1.008
_OXYGEN_MASS: Final[float] = 15.999
_CH_BOND_REQ_A: Final[float] = 1.09
_CH_BOND_K_KCAL: Final[float] = 340.0
_HCH_ANGLE_DEG: Final[float] = 109.47
_HCH_ANGLE_K_KCAL: Final[float] = 35.0
_CC_BOND_REQ_A: Final[float] = 1.54
_CC_BOND_K_KCAL: Final[float] = 310.0
_GRAD_FD_STEP: Final[float] = 1.0e-6
_GRAD_TOL: Final[float] = 1.0e-5
_STRICT_CONSERVATION_TOL: Final[float] = 1.0e-6


@dataclass(frozen=True)
class _MockResidue:
    idx: int
    name: str


class _MockAtom:
    def __init__(
        self,
        *,
        idx: int,
        name: str,
        type: str,
        atomic_number: int,
        mass: float,
        residue: _MockResidue,
    ) -> None:
        self.idx = idx
        self.name = name
        self.type = type
        self.atomic_number = atomic_number
        self.mass = mass
        self.residue = residue


@dataclass(frozen=True)
class _MockBondType:
    k: float
    req: float


@dataclass(frozen=True)
class _MockBond:
    atom1: _MockAtom
    atom2: _MockAtom
    type: _MockBondType


@dataclass(frozen=True)
class _MockAngleType:
    k: float
    theteq: float


@dataclass(frozen=True)
class _MockAngle:
    atom1: _MockAtom
    atom2: _MockAtom
    atom3: _MockAtom
    type: _MockAngleType


@dataclass(frozen=True)
class _MockDihedralType:
    phi_k: float
    per: int
    phase: float


@dataclass(frozen=True)
class _MockDihedral:
    atom1: _MockAtom
    atom2: _MockAtom
    atom3: _MockAtom
    atom4: _MockAtom
    type: _MockDihedralType | list[_MockDihedralType]


class _MockStructure:
    def __init__(self) -> None:
        self.atoms: list[_MockAtom] = []
        self.bonds: list[_MockBond] = []
        self.angles: list[_MockAngle] = []
        self.dihedrals: list[_MockDihedral] = []
        self.coordinates: np.ndarray | None = None


def _default_hmr_config(*, dt_ps: float = 0.004) -> SpectralHmrConfig:
    return SpectralHmrConfig(
        dt_ps=dt_ps,
        temperature_k=310.15,
        max_h_mass=3.024,
        min_h_mass=1.008,
        heavy_mass_floor=4.5,
        rayleigh_c_tail=5.5,
        lincs_theta_crit_deg=25.0,
        resonance_margin=0.04,
        alpha_max=1.35,
        alpha_ceiling=1.60,
    )


def _build_methane_plus_water_structure(
    *, angle_k_kcal: float = _HCH_ANGLE_K_KCAL
) -> _MockStructure:
    """Builds two identical CH4 residues + one WAT residue with realistic 3D tetrahedral coords (A)."""
    struct = _MockStructure()
    coords: list[list[float]] = []

    tet_dirs = [
        (1.0, 1.0, 1.0),
        (1.0, -1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
    ]
    scale = _CH_BOND_REQ_A / math.sqrt(3.0)

    for res_idx, offset_x in ((0, 0.0), (1, 6.0)):
        res = _MockResidue(idx=res_idx, name="MET")
        c_atom = _MockAtom(
            idx=len(struct.atoms),
            name="C1",
            type="c3",
            atomic_number=6,
            mass=_CARBON_MASS,
            residue=res,
        )
        struct.atoms.append(c_atom)
        coords.append([offset_x, 0.0, 0.0])

        h_atoms: list[_MockAtom] = []
        for h_i, (dx, dy, dz) in enumerate(tet_dirs, start=1):
            h_atom = _MockAtom(
                idx=len(struct.atoms),
                name=f"H{h_i}",
                type="hc",
                atomic_number=1,
                mass=_HYDROGEN_MASS,
                residue=res,
            )
            struct.atoms.append(h_atom)
            h_atoms.append(h_atom)
            coords.append([offset_x + dx * scale, dy * scale, dz * scale])
            struct.bonds.append(
                _MockBond(
                    atom1=c_atom,
                    atom2=h_atom,
                    type=_MockBondType(k=_CH_BOND_K_KCAL, req=_CH_BOND_REQ_A),
                )
            )
        for i in range(len(h_atoms)):
            for j in range(i + 1, len(h_atoms)):
                struct.angles.append(
                    _MockAngle(
                        atom1=h_atoms[i],
                        atom2=c_atom,
                        atom3=h_atoms[j],
                        type=_MockAngleType(k=angle_k_kcal, theteq=_HCH_ANGLE_DEG),
                    )
                )

    wat_res = _MockResidue(idx=2, name="WAT")
    o_atom = _MockAtom(
        idx=len(struct.atoms),
        name="O",
        type="OW",
        atomic_number=8,
        mass=_OXYGEN_MASS,
        residue=wat_res,
    )
    hw1 = _MockAtom(
        idx=len(struct.atoms) + 1,
        name="H1",
        type="HW",
        atomic_number=1,
        mass=_HYDROGEN_MASS,
        residue=wat_res,
    )
    hw2 = _MockAtom(
        idx=len(struct.atoms) + 2,
        name="H2",
        type="HW",
        atomic_number=1,
        mass=_HYDROGEN_MASS,
        residue=wat_res,
    )
    struct.atoms.extend([o_atom, hw1, hw2])
    coords.extend([[12.0, 0.0, 0.0], [12.96, 0.0, 0.0], [11.76, 0.93, 0.0]])
    struct.bonds.append(
        _MockBond(atom1=o_atom, atom2=hw1, type=_MockBondType(k=553.0, req=0.9572))
    )
    struct.bonds.append(
        _MockBond(atom1=o_atom, atom2=hw2, type=_MockBondType(k=553.0, req=0.9572))
    )

    struct.coordinates = np.array(coords, dtype=np.float64)
    return struct


def test_spectral_hmr_config_fail_fast_invariants() -> None:
    """Validates all physical domain-boundary checks on SpectralHmrConfig."""
    cfg = _default_hmr_config()
    assert cfg.dt_ps == pytest.approx(0.004)

    with pytest.raises(ValueError, match="must be finite"):
        SpectralHmrConfig(
            dt_ps=math.inf,
            temperature_k=310.15,
            max_h_mass=3.024,
            min_h_mass=1.008,
            heavy_mass_floor=4.5,
            rayleigh_c_tail=5.5,
            lincs_theta_crit_deg=25.0,
            resonance_margin=0.04,
            alpha_max=1.35,
            alpha_ceiling=1.60,
        )
    with pytest.raises(ValueError, match="min_h_mass"):
        SpectralHmrConfig(
            dt_ps=0.004,
            temperature_k=310.15,
            max_h_mass=3.024,
            min_h_mass=0.9,
            heavy_mass_floor=4.5,
            rayleigh_c_tail=5.5,
            lincs_theta_crit_deg=25.0,
            resonance_margin=0.04,
            alpha_max=1.35,
            alpha_ceiling=1.60,
        )
    with pytest.raises(ValueError, match="lincs_theta_crit_deg"):
        SpectralHmrConfig(
            dt_ps=0.004,
            temperature_k=310.15,
            max_h_mass=3.024,
            min_h_mass=1.008,
            heavy_mass_floor=4.5,
            rayleigh_c_tail=5.5,
            lincs_theta_crit_deg=30.0,
            resonance_margin=0.04,
            alpha_max=1.35,
            alpha_ceiling=1.60,
        )
    with pytest.raises(ValueError, match="alpha_max"):
        SpectralHmrConfig(
            dt_ps=0.004,
            temperature_k=310.15,
            max_h_mass=3.024,
            min_h_mass=1.008,
            heavy_mass_floor=4.5,
            rayleigh_c_tail=5.5,
            lincs_theta_crit_deg=25.0,
            resonance_margin=0.04,
            alpha_max=1.45,
            alpha_ceiling=1.60,
        )


def test_fragment_mechanics_analytical_gradient_matches_finite_difference() -> None:
    """Verifies exact analytical bond+angle+dihedral Cartesian gradient against central differences."""
    tpl = FragmentTemplate(
        template_id="ETH_test",
        res_name="ETH",
        count_in_system=1,
        core_local_indices=(0, 1, 2, 3),
        atom_names=("H1", "C1", "C2", "H2"),
        base_masses=(_HYDROGEN_MASS, _CARBON_MASS, _CARBON_MASS, _HYDROGEN_MASS),
        bonds=(
            (0, 1, 2.0 * _CH_BOND_K_KCAL * 4.184 * 100.0, _CH_BOND_REQ_A * 0.1),
            (1, 2, 2.0 * _CC_BOND_K_KCAL * 4.184 * 100.0, _CC_BOND_REQ_A * 0.1),
            (2, 3, 2.0 * _CH_BOND_K_KCAL * 4.184 * 100.0, _CH_BOND_REQ_A * 0.1),
        ),
        angles=(
            (0, 1, 2, 2.0 * _HCH_ANGLE_K_KCAL * 4.184, math.radians(_HCH_ANGLE_DEG)),
            (1, 2, 3, 2.0 * _HCH_ANGLE_K_KCAL * 4.184, math.radians(_HCH_ANGLE_DEG)),
        ),
        dihedrals=(
            (0, 1, 2, 3, 1.5 * 4.184, 3, 0.0),
            (0, 1, 2, 3, 0.8 * 4.184, 2, math.pi),
        ),
        xh_bonds=((1, 0, _CH_BOND_REQ_A * 0.1), (2, 3, _CH_BOND_REQ_A * 0.1)),
        heavy_groups=(),
        coords_nm=(
            (-0.04, 0.10, 0.02),
            (0.0, 0.0, 0.0),
            (0.15, 0.01, 0.01),
            (0.19, -0.07, 0.08),
        ),
        instances=(),
    )
    mech = _FragmentMechanics(tpl)
    x0 = np.array(tpl.coords_nm, dtype=np.float64).ravel()
    _energy, grad_ana = mech.energy_and_grad(x0)

    grad_fd = np.zeros_like(x0)
    for idx in range(x0.size):
        xp = x0.copy()
        xm = x0.copy()
        xp[idx] += _GRAD_FD_STEP
        xm[idx] -= _GRAD_FD_STEP
        ep, _ = mech.energy_and_grad(xp)
        em, _ = mech.energy_and_grad(xm)
        grad_fd[idx] = (ep - em) / (2.0 * _GRAD_FD_STEP)

    assert np.max(np.abs(grad_ana - grad_fd)) < _GRAD_TOL


def test_spectral_hmr_end_to_end_certification_conservation_and_fail_fast(
    tmp_path: Path,
) -> None:
    """Tests full SCHM-HMR certification, exact mass conservation, water immunity, and fail-fast."""
    struct = _build_methane_plus_water_structure()
    cfg = _default_hmr_config(dt_ps=0.004)
    mass_before = sum(a.mass for a in struct.atoms)

    report = apply_spectral_hmr(cast("pmd.Structure", struct), cfg)
    assert report["overall_status"] == "CERTIFIED"
    assert report["templates_total"] == 1
    assert report["mass_drift_da"] == pytest.approx(0.0, abs=_STRICT_CONSERVATION_TOL)
    assert sum(a.mass for a in struct.atoms) == pytest.approx(
        mass_before, abs=_STRICT_CONSERVATION_TOL
    )

    # Water residue (last 3 atoms) must remain untouched
    assert struct.atoms[-3].mass == pytest.approx(_OXYGEN_MASS)
    assert struct.atoms[-2].mass == pytest.approx(_HYDROGEN_MASS)
    assert struct.atoms[-1].mass == pytest.approx(_HYDROGEN_MASS)

    # Methane hydrogens must be repartitioned above 1.008 Da and within bounds
    for atom in struct.atoms[:-3]:
        if atom.atomic_number == 1:
            assert cfg.min_h_mass <= atom.mass <= cfg.max_h_mass
            assert atom.mass > _HYDROGEN_MASS
        else:
            assert atom.mass >= cfg.heavy_mass_floor

    report_path = tmp_path / "hmr_report.json"
    write_hmr_report(report_path, report)
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded["overall_status"] == "CERTIFIED"

    # Fail-fast on hydrogen-mass atom with wrong atomic_number (topology corruption)
    corrupt = _build_methane_plus_water_structure()
    corrupt.atoms[1].atomic_number = 6
    with pytest.raises(ValueError, match="FATAL TOPOLOGY CORRUPTION"):
        apply_spectral_hmr(cast("pmd.Structure", corrupt), cfg)

    # Fail-fast on infeasible Rayleigh lower bound at overly large dt
    with pytest.raises(ValueError, match="Infeasible mass bounds"):
        apply_spectral_hmr(
            cast("pmd.Structure", _build_methane_plus_water_structure()),
            _default_hmr_config(dt_ps=0.010),
        )

    # Fail-fast on unresolved 4:1 resonance (feasible Rayleigh bound, stiff angle)
    stiff = _build_methane_plus_water_structure(angle_k_kcal=5000.0)
    with pytest.raises(RuntimeError, match="Fail-Fast certification rejected"):
        apply_spectral_hmr(cast("pmd.Structure", stiff), cfg)


def test_pbc_declash_gro_top_parsing_and_periodic_clashes(tmp_path: Path) -> None:
    """Verifies GRO roundtrip, recursive #include topology parsing, and PBC minimum-image clash search."""
    inc_itp = tmp_path / "lip.itp"
    inc_itp.write_text(
        "[ moleculetype ]\n"
        "LIP 3\n"
        "[ atoms ]\n"
        "; comment\n"
        "1 C1 1 LIP C1 1 0.0 12.0\n"
        "2 C2 1 LIP C2 2 0.0 12.0\n",
        encoding="utf-8",
    )
    top_file = tmp_path / "topol.top"
    top_file.write_text(
        '#include "lip.itp"\n'
        "[ moleculetype ]\n"
        "PRO 3\n"
        "[ atoms ]\n"
        "1 CA 1 ALA CA 1 0.0 12.0\n"
        "[ molecules ]\n"
        "PRO 1\n"
        "LIP 2\n",
        encoding="utf-8",
    )
    expanded = read_text_with_includes(top_file, 10)
    counts = parse_moleculetype_atomcounts(expanded)
    assert counts == {"LIP": 2, "PRO": 1}
    mols = parse_molecules(expanded)
    assert mols == [("PRO", 1), ("LIP", 2)]
    ranges = build_molecule_ranges(5, counts, mols)
    assert ranges == [
        MolRange("PRO", 0, 1),
        MolRange("LIP", 1, 3),
        MolRange("LIP", 3, 5),
    ]

    # PBC minimum-image clash across 5.0 nm box boundary (x=0.05 vs x=4.95 => 0.10 nm)
    coords = np.array(
        [
            [0.05, 1.0, 1.0],
            [4.95, 1.0, 1.0],
            [4.80, 1.0, 1.0],
            [2.50, 2.5, 2.5],
            [2.65, 2.5, 2.5],
        ],
        dtype=np.float64,
    )
    box = np.array([5.0, 5.0, 5.0], dtype=np.float64)
    atom_molid = np.array([0, 1, 1, 2, 2], dtype=np.int32)
    atomname = np.array(["CA", "C1", "H1", "C1", "EPW"], dtype="U8")
    assert is_heavy("CA")
    assert not is_heavy("H1")
    assert not is_heavy("EPW")

    clashes = find_clashes(
        coords, box, atom_molid, atomname, cutoff=0.20, max_pairs=100, heavy_only=True
    )
    assert len(clashes) == 1
    ai, aj, _uvec, dist = clashes[0]
    assert {ai, aj} == {0, 1}
    assert dist == pytest.approx(0.10, abs=1e-6)

    gro_path = tmp_path / "sys.gro"
    resid = np.array([1, 2, 2, 3, 3], dtype=np.int32)
    resname = np.array(["ALA", "LIP", "LIP", "LIP", "LIP"], dtype="U8")
    write_gro(gro_path, "test system", coords, resid, resname, atomname, box)
    t_out, c_out, r_out, rn_out, an_out, b_out = read_gro(gro_path)
    assert t_out == "test system"
    assert np.allclose(c_out, coords, atol=1e-3)
    assert np.array_equal(r_out, resid)
    assert list(rn_out) == list(resname)
    assert list(an_out) == list(atomname)
    assert np.allclose(b_out, box)
    assert np.allclose(min_image(np.array([4.9, 0.0, 0.0]), box), np.array([-0.1, 0.0, 0.0]))
    assert np.allclose(wrap(np.array([-0.2, 5.3, 0.0]), box), np.array([4.8, 0.3, 0.0]))


def test_pbc_declash_sequential_preserves_rigid_bonds_fixed_protein_and_xy_constraint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Proves whole-molecule rigid-body de-clashing preserves internal lipid bonds, fixed protein, and XY-only lipids."""
    box = np.array([5.0, 5.0, 5.0], dtype=np.float64)
    # Mol 0 (fixed protein, 1 atom) at (2.5, 2.5, 2.5)
    # Mol 1 (mobile XY-restricted 2-atom lipid) clashing at (2.54, 2.5, 2.5) & (2.54, 2.65, 2.5)
    # Mol 2 (mobile 3D solvent, 1 atom) clashing with Mol 1 at (2.55, 2.51, 2.52)
    coords = np.array(
        [
            [2.50, 2.50, 2.50],
            [2.54, 2.50, 2.50],
            [2.54, 2.65, 2.50],
            [2.55, 2.51, 2.52],
        ],
        dtype=np.float64,
    )
    mol_ranges = [
        MolRange("PRO", 0, 1),
        MolRange("LIP", 1, 3),
        MolRange("SOL", 3, 4),
    ]
    atom_molid = np.array([0, 1, 1, 2], dtype=np.int32)
    atomname = np.array(["CA", "C1", "C2", "OW"], dtype="U8")
    mobile = np.array([False, True, True], dtype=bool)
    restrict_xy = np.array([False, True, False], dtype=bool)

    lipid_bond_before = float(np.linalg.norm(coords[2] - coords[1]))
    wrapped = wrap_molecules(coords, box, [slice(m.start, m.end) for m in mol_ranges])
    assert wrapped.shape == coords.shape

    progress_events: list[tuple[int, int, str]] = []

    def _record_progress(step: int, total: int, event: str) -> None:
        progress_events.append((step, total, event))

    new_coords, stats = declash_sequential(
        coords=coords,
        box=box,
        mol_ranges=mol_ranges,
        atom_molid=atom_molid,
        atomname=atomname,
        mobile_mol=mobile,
        restrict_xy_mol=restrict_xy,
        cutoff=0.22,
        niter=100,
        damping=1.05,
        max_move=0.15,
        jitter_val=0.01,
        tolerance=1e-4,
        max_pairs=1000,
        heavy_only=True,
        seed=7,
        verbose=False,
        progress_callback=_record_progress,
    )
    assert stats["final_clashes"] == pytest.approx(0.0)
    assert progress_events
    assert progress_events[-1][2] == "exit"
    # Fixed protein untouched
    assert np.allclose(new_coords[0], coords[0], atol=1e-12)
    # Rigid lipid internal C1-C2 bond strictly conserved
    lipid_bond_after = float(np.linalg.norm(new_coords[2] - new_coords[1]))
    assert lipid_bond_after == pytest.approx(lipid_bond_before, abs=1e-12)
    # XY-restricted lipid Z coordinate strictly preserved
    assert new_coords[1, 2] == pytest.approx(coords[1, 2], abs=1e-12)
    assert new_coords[2, 2] == pytest.approx(coords[2, 2], abs=1e-12)

    # CLI end-to-end test
    gro_in = tmp_path / "in.gro"
    gro_out = tmp_path / "out.gro"
    top_in = tmp_path / "topol.top"
    rep_out = tmp_path / "report.txt"
    write_gro(
        gro_in,
        "mini",
        coords,
        np.array([1, 2, 2, 3], dtype=np.int32),
        np.array(["ALA", "LIP", "LIP", "SOL"], dtype="U8"),
        atomname,
        box,
    )
    top_in.write_text(
        "[ moleculetype ]\nPRO 3\n[ atoms ]\n1 CA 1 ALA CA 1 0 12\n"
        "[ moleculetype ]\nLIP 3\n[ atoms ]\n1 C1 1 LIP C1 1 0 12\n2 C2 1 LIP C2 2 0 12\n"
        "[ moleculetype ]\nSOL 3\n[ atoms ]\n1 OW 1 SOL OW 1 0 16\n"
        "[ molecules ]\nPRO 1\nLIP 1\nSOL 1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pbc_declash",
            "-f",
            str(gro_in),
            "-p",
            str(top_in),
            "-o",
            str(gro_out),
            "--cutoff",
            "0.22",
            "--niter",
            "100",
            "--damping",
            "1.05",
            "--max-move",
            "0.15",
            "--jitter",
            "0.01",
            "--tolerance",
            "0.0001",
            "--fix-first-n",
            "1",
            "--restrict-xy-moltype",
            "LIP",
            "--report",
            str(rep_out),
        ],
    )
    pbc_declash.main()
    assert gro_out.is_file()
    assert rep_out.is_file()
    assert "'final_clashes': 0.0" in rep_out.read_text(encoding="utf-8")
