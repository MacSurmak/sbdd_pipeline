"""
=========================================================================================
MODULE: sbdd.domain.hmr.spectral_hmr
=========================================================================================
ARCHITECTURAL ROLE:
  Implements Spectral Constrained-Hessian Minimax Hydrogen Mass Repartitioning
  (SCHM-HMR) with Two-Tier Strictly-XH Band-Gap Detuning directly on a ParmEd
  AMBER Structure prior to GROMACS topology export.

PHYSICAL INVARIANTS:
  1. Strictly X-H mass conservation: mass is transferred exclusively between a
     heavy atom and its covalently bonded hydrogens (`m_X + sum(m_H) = const`).
  2. Mandatory 3D coordinates: local equilibrium Hessians are evaluated from real
     coordinates (`inpcrd`) relaxed to a local bonded stationary point.
  3. 2D Rayleigh tail bound on hydrogen mass to prevent LINCS >30 deg warnings.
  4. Two-tier certification against the Leap-Frog 4:1 subharmonic resonance
     (`omega * dt = sqrt(2)`):
       - Tier 1 (CERTIFIED): all modes <= alpha_max and outside 4:1 band.
       - Tier 2 (CERTIFIED_BG): all modes outside 4:1 band and <= alpha_ceiling.
       - Fail-Fast RuntimeError if any template cannot be certified.
=========================================================================================
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from sbdd.domain.chem.constants import WATER_RESIDUES

if TYPE_CHECKING:
    import parmed as pmd

# GROMACS internal units: nm, ps, kJ/mol, Da (1 kJ/mol == 1 Da * nm^2 / ps^2).
KB_KJ_MOL_K: Final[float] = 0.00831446261815324
KCAL_TO_KJ: Final[float] = 4.184
ANG_TO_NM: Final[float] = 0.1
SQRT2: Final[float] = math.sqrt(2.0)
SQRT3: Final[float] = math.sqrt(3.0)
HESSIAN_STEP_NM: Final[float] = 1.0e-5
ANHARMONIC_STEP_Q: Final[float] = 1.0e-3
QUANT_EPS: Final[float] = 1.0e-9
LSE_BETA_ALPHA: Final[float] = 400.0
MASS_CONSERVATION_TOL_DA: Final[float] = 1.0e-4
MASS_BOUND_TOL_DA: Final[float] = 1.0e-6
_MIN_PHYSICAL_H_MASS_DA: Final[float] = 1.008
_MIN_HEAVY_MASS_FLOOR_DA: Final[float] = 4.5
_MAX_LINCS_THETA_DEG: Final[float] = 30.0
_MIN_DIHEDRAL_K_KJ: Final[float] = 1.0e-12
_MIN_RESIDUE_ATOMS: Final[int] = 2
_MAX_LABEL_PREVIEW_ATOMS: Final[int] = 3
_MIN_XH_BOND_NORM_NM: Final[float] = 1.0e-6
_MIN_EIGENVALUE_TOL: Final[float] = 1.0e-6
_MIN_ALPHA_TOL: Final[float] = 1.0e-12
_LEAPFROG_STABILITY_LIMIT: Final[float] = 2.0
_MIN_ANHARMONIC_ALPHA: Final[float] = 1.0e-6
_BOTTLENECK_AMP_THRESHOLD: Final[float] = 0.05
_MIN_OMEGA_CERT_TOL: Final[float] = 1.0e-9
_HYDROGEN_MASS_CEILING_DA: Final[float] = 1.5
_COORDS_NDIM: Final[int] = 2

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int32]
JsonVal: TypeAlias = str | int | float | bool | None | list["JsonVal"] | dict[str, "JsonVal"]


@dataclass(frozen=True)
class SpectralHmrConfig:
    """Validated physical and spectral certification parameters from md.yaml."""

    dt_ps: float
    temperature_k: float
    max_h_mass: float
    min_h_mass: float
    heavy_mass_floor: float
    rayleigh_c_tail: float
    lincs_theta_crit_deg: float
    resonance_margin: float
    alpha_max: float
    alpha_ceiling: float

    def __post_init__(self) -> None:
        """Fail-Fast validation of all physical and spectral invariants at domain boundary."""
        numeric_fields: tuple[tuple[str, float], ...] = (
            ("dt_ps", self.dt_ps),
            ("temperature_k", self.temperature_k),
            ("max_h_mass", self.max_h_mass),
            ("min_h_mass", self.min_h_mass),
            ("heavy_mass_floor", self.heavy_mass_floor),
            ("rayleigh_c_tail", self.rayleigh_c_tail),
            ("lincs_theta_crit_deg", self.lincs_theta_crit_deg),
            ("resonance_margin", self.resonance_margin),
            ("alpha_max", self.alpha_max),
            ("alpha_ceiling", self.alpha_ceiling),
        )
        for field_name, field_val in numeric_fields:
            if not math.isfinite(field_val):
                raise ValueError(
                    f"FATAL: SpectralHmrConfig.{field_name} must be finite, got {field_val}!"
                )
        if self.dt_ps <= 0.0:
            raise ValueError(
                f"FATAL: SpectralHmrConfig.dt_ps must be > 0, got {self.dt_ps}!"
            )
        if self.temperature_k <= 0.0:
            raise ValueError(
                f"FATAL: SpectralHmrConfig.temperature_k must be > 0, got {self.temperature_k}!"
            )
        if self.min_h_mass < _MIN_PHYSICAL_H_MASS_DA or self.min_h_mass >= self.max_h_mass:
            raise ValueError(
                f"FATAL: SpectralHmrConfig.min_h_mass ({self.min_h_mass}) must satisfy "
                f"1.008 <= min_h_mass < max_h_mass ({self.max_h_mass})!"
            )
        if self.heavy_mass_floor < _MIN_HEAVY_MASS_FLOOR_DA:
            raise ValueError(
                f"FATAL: SpectralHmrConfig.heavy_mass_floor ({self.heavy_mass_floor}) must be >= 4.5 Da!"
            )
        if self.rayleigh_c_tail <= 0.0:
            raise ValueError(
                f"FATAL: SpectralHmrConfig.rayleigh_c_tail ({self.rayleigh_c_tail}) must be > 0!"
            )
        if self.lincs_theta_crit_deg <= 0.0 or self.lincs_theta_crit_deg >= _MAX_LINCS_THETA_DEG:
            raise ValueError(
                f"FATAL: SpectralHmrConfig.lincs_theta_crit_deg ({self.lincs_theta_crit_deg}) "
                "must lie strictly within (0, 30) degrees!"
            )
        if self.resonance_margin <= 0.0:
            raise ValueError(
                f"FATAL: SpectralHmrConfig.resonance_margin ({self.resonance_margin}) must be > 0!"
            )
        if self.alpha_max <= 0.0 or self.alpha_max >= SQRT2:
            raise ValueError(
                f"FATAL: SpectralHmrConfig.alpha_max ({self.alpha_max}) must lie strictly within (0, sqrt(2))!"
            )
        if self.alpha_ceiling <= SQRT2 or self.alpha_ceiling >= SQRT3:
            raise ValueError(
                f"FATAL: SpectralHmrConfig.alpha_ceiling ({self.alpha_ceiling}) "
                "must lie strictly within (sqrt(2), sqrt(3))!"
            )
        if self.resonance_margin >= self.alpha_ceiling - SQRT2:
            raise ValueError(
                f"FATAL: SpectralHmrConfig.resonance_margin ({self.resonance_margin}) must be strictly smaller than "
                f"alpha_ceiling - sqrt(2) ({self.alpha_ceiling - SQRT2:.4f})!"
            )


@dataclass(frozen=True)
class HeavyGroupSpec:
    """Symmetry-equivalent cluster of core heavy atoms sharing identical H-bearing topology."""

    label: str
    heavy_type: str
    heavy_z: int
    n_h: int
    r0_min_nm: float
    heavy_locals: tuple[int, ...]
    h_locals_per_heavy: tuple[tuple[int, ...], ...]
    base_heavy_mass: float
    base_h_mass: float


@dataclass(frozen=True)
class FragmentTemplate:
    """Unique non-water chemical fragment (core residue + 1-hop boundary cap)."""

    template_id: str
    res_name: str
    count_in_system: int
    core_local_indices: tuple[int, ...]
    atom_names: tuple[str, ...]
    base_masses: tuple[float, ...]
    bonds: tuple[tuple[int, int, float, float], ...]
    angles: tuple[tuple[int, int, int, float, float], ...]
    dihedrals: tuple[tuple[int, int, int, int, float, int, float], ...]
    xh_bonds: tuple[tuple[int, int, float], ...]
    heavy_groups: tuple[HeavyGroupSpec, ...]
    coords_nm: tuple[tuple[float, float, float], ...]
    instances: tuple[tuple[tuple[int, int], ...], ...]


@dataclass(frozen=True)
class GroupOptResult:
    """Optimized hydrogen and parent heavy-atom masses for one symmetry group."""

    label: str
    n_h: int
    r0_min_nm: float
    m_h_min_bound: float
    m_h_max_bound: float
    m_h_opt: float
    m_heavy_opt: float


@dataclass(frozen=True)
class TemplateOptResult:
    """Spectral certification and optimal core-atom masses for one unique template."""

    template_id: str
    res_name: str
    count: int
    status: str
    uniform_max_h_alpha: float
    uniform_max_h_t_lf_fs: float
    opt_alpha: float
    opt_t_lf_fs: float
    min_gap_4to1: float
    anharmonic_shift_alpha: float
    effective_margin: float
    dt_cert_fs: float
    top6_alphas: tuple[float, ...]
    bottleneck_atoms: tuple[str, ...]
    groups: tuple[GroupOptResult, ...]
    core_mass_map: tuple[tuple[int, float], ...]


def _quantize_lo(val: float) -> float:
    """Rounds lower bound strictly upward to 0.0001 Da with IEEE-754 guard epsilon."""
    return math.ceil(val * 10000.0 - QUANT_EPS) / 10000.0


def _quantize_hi(val: float) -> float:
    """Rounds upper bound strictly downward to 0.0001 Da with IEEE-754 guard epsilon."""
    return math.floor(val * 10000.0 + QUANT_EPS) / 10000.0


def _quantize_in_bounds(val: float, lo: float, hi: float) -> float:
    """Quantizes a candidate hydrogen mass strictly inside [lo, hi] at 0.0001 Da resolution."""
    q_val = math.floor(val * 10000.0 + QUANT_EPS) / 10000.0
    return min(max(q_val, lo), hi)


def _extract_dihedral_terms(
    dtype: pmd.DihedralType | pmd.DihedralTypeList,
) -> list[tuple[float, int, float]]:
    """Extracts (k_kj, periodicity, phase_rad) tuples from a ParmEd dihedral type."""
    terms: list[pmd.DihedralType] = (
        list(dtype) if isinstance(dtype, Sequence) else [dtype]
    )
    out: list[tuple[float, int, float]] = []
    for dt in terms:
        k_kj = float(dt.phi_k) * KCAL_TO_KJ
        if abs(k_kj) > _MIN_DIHEDRAL_K_KJ:
            out.append((k_kj, round(float(dt.per)), math.radians(float(dt.phase))))
    return out


@dataclass(frozen=True)
class _TopologyIndex:
    adj: list[list[int]]
    bonds_by_atom: dict[int, list[tuple[int, int, float, float]]]
    angles_by_atom: dict[int, list[tuple[int, int, int, float, float]]]
    dih_by_atom: dict[int, list[tuple[int, int, int, int, float, int, float]]]
    res_atoms: dict[int, list[int]]


def _index_structure_topology(struct: pmd.Structure) -> _TopologyIndex:
    n_atoms = len(struct.atoms)
    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    bonds_by_atom: dict[int, list[tuple[int, int, float, float]]] = defaultdict(list)

    for b in struct.bonds:
        if b.type is None:
            raise ValueError(
                f"FATAL: Missing bond type between atoms {b.atom1.idx + 1} and {b.atom2.idx + 1}!"
            )
        i = int(b.atom1.idx)
        j = int(b.atom2.idx)
        k_kj = 2.0 * float(b.type.k) * KCAL_TO_KJ * 100.0
        r0_nm = float(b.type.req) * ANG_TO_NM
        adj[i].append(j)
        adj[j].append(i)
        rec = (i, j, k_kj, r0_nm)
        bonds_by_atom[i].append(rec)
        bonds_by_atom[j].append(rec)

    angles_by_atom: dict[int, list[tuple[int, int, int, float, float]]] = defaultdict(list)
    for ang in struct.angles:
        if ang.type is None:
            raise ValueError(
                f"FATAL: Missing angle type on atoms {ang.atom1.idx + 1}-{ang.atom2.idx + 1}-{ang.atom3.idx + 1}!"
            )
        i = int(ang.atom1.idx)
        j = int(ang.atom2.idx)
        k = int(ang.atom3.idx)
        k_kj = 2.0 * float(ang.type.k) * KCAL_TO_KJ
        th_rad = math.radians(float(ang.type.theteq))
        angles_by_atom[j].append((i, j, k, k_kj, th_rad))

    dih_by_atom: dict[int, list[tuple[int, int, int, int, float, int, float]]] = defaultdict(list)
    for d in struct.dihedrals:
        if d.type is None:
            continue
        i = int(d.atom1.idx)
        j = int(d.atom2.idx)
        k = int(d.atom3.idx)
        l_idx = int(d.atom4.idx)
        for k_kj, per, ph_rad in _extract_dihedral_terms(d.type):
            drec = (i, j, k, l_idx, k_kj, per, ph_rad)
            dih_by_atom[j].append(drec)
            dih_by_atom[k].append(drec)

    res_atoms: dict[int, list[int]] = defaultdict(list)
    for a in struct.atoms:
        if a.residue is None:
            raise ValueError(f"FATAL: Atom {a.idx + 1} ({a.name}) has no parent residue!")
        res_atoms[int(a.residue.idx)].append(int(a.idx))

    return _TopologyIndex(
        adj=adj,
        bonds_by_atom=bonds_by_atom,
        angles_by_atom=angles_by_atom,
        dih_by_atom=dih_by_atom,
        res_atoms=res_atoms,
    )


def _collect_fragment_bonds(
    struct: pmd.Structure,
    topo: _TopologyIndex,
    frag_globals: list[int],
    frag_set: set[int],
    g2l: dict[int, int],
) -> tuple[list[tuple[int, int, float, float]], list[tuple[int, int, float]]]:
    frag_bonds_seen: set[tuple[int, int]] = set()
    frag_bonds: list[tuple[int, int, float, float]] = []
    xh_bonds: list[tuple[int, int, float]] = []
    for g in frag_globals:
        for bi, bj, bk, br0 in topo.bonds_by_atom[g]:
            if bi in frag_set and bj in frag_set:
                bkey = (bi, bj) if bi < bj else (bj, bi)
                if bkey not in frag_bonds_seen:
                    frag_bonds_seen.add(bkey)
                    li = g2l[bi]
                    lj = g2l[bj]
                    frag_bonds.append((li, lj, bk, br0))
                    zi = int(struct.atoms[bi].atomic_number)
                    zj = int(struct.atoms[bj].atomic_number)
                    if zi == 1 and zj > 1:
                        xh_bonds.append((lj, li, br0))
                    elif zj == 1 and zi > 1:
                        xh_bonds.append((li, lj, br0))
    return frag_bonds, xh_bonds


def _collect_fragment_terms(
    struct: pmd.Structure,
    topo: _TopologyIndex,
    frag_globals: list[int],
    g2l: dict[int, int],
) -> tuple[
    list[tuple[int, int, float, float]],
    list[tuple[int, int, float]],
    list[tuple[int, int, int, float, float]],
    list[tuple[int, int, int, int, float, int, float]],
]:
    frag_set = set(frag_globals)
    frag_bonds, xh_bonds = _collect_fragment_bonds(
        struct, topo, frag_globals, frag_set, g2l
    )

    frag_angles_seen: set[tuple[int, int, int]] = set()
    frag_angles: list[tuple[int, int, int, float, float]] = []
    for g in frag_globals:
        for ai, aj, ak, akf, ath0 in topo.angles_by_atom[g]:
            if ai in frag_set and aj in frag_set and ak in frag_set:
                akey = (min(ai, ak), aj, max(ai, ak))
                if akey not in frag_angles_seen:
                    frag_angles_seen.add(akey)
                    frag_angles.append((g2l[ai], g2l[aj], g2l[ak], akf, ath0))

    frag_dih_seen: set[tuple[int, int, int, int, int, float, float]] = set()
    frag_dihedrals: list[tuple[int, int, int, int, float, int, float]] = []
    for g in frag_globals:
        for di, dj, dk, dl, dkf, dper, dph in topo.dih_by_atom[g]:
            if di in frag_set and dj in frag_set and dk in frag_set and dl in frag_set:
                dkey = (di, dj, dk, dl, dper, round(dph, 4), round(dkf, 4))
                if dkey not in frag_dih_seen:
                    frag_dih_seen.add(dkey)
                    frag_dihedrals.append((g2l[di], g2l[dj], g2l[dk], g2l[dl], dkf, dper, dph))

    return frag_bonds, xh_bonds, frag_angles, frag_dihedrals


def _build_heavy_groups(
    struct: pmd.Structure,
    frag_globals: list[int],
    core_locals: tuple[int, ...],
    frag_bonds: list[tuple[int, int, float, float]],
    xh_bonds: list[tuple[int, int, float]],
) -> tuple[HeavyGroupSpec, ...]:
    local_adj: dict[int, list[int]] = defaultdict(list)
    for li, lj, _bk, _br0 in frag_bonds:
        local_adj[li].append(lj)
        local_adj[lj].append(li)

    h_by_heavy: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for hv, hi, r0 in xh_bonds:
        h_by_heavy[hv].append((hi, r0))

    core_local_set = set(core_locals)
    groups_map: dict[
        tuple[str, int, int, tuple[str, ...], tuple[str, ...]], list[int]
    ] = defaultdict(list)
    for hv, h_list in sorted(h_by_heavy.items()):
        if hv not in core_local_set:
            continue
        hv_atom = struct.atoms[frag_globals[hv]]
        hv_type = str(hv_atom.type)
        hv_z = int(hv_atom.atomic_number)
        nb_heavy_types = tuple(
            sorted(
                str(struct.atoms[frag_globals[nb]].type)
                for nb in local_adj[hv]
                if int(struct.atoms[frag_globals[nb]].atomic_number) > 1
            )
        )
        h_types = tuple(
            sorted(str(struct.atoms[frag_globals[hi]].type) for hi, _r0 in h_list)
        )
        g_sig = (hv_type, hv_z, len(h_list), h_types, nb_heavy_types)
        groups_map[g_sig].append(hv)

    heavy_groups: list[HeavyGroupSpec] = []
    for g_sig, hv_list in groups_map.items():
        hv_type, hv_z, n_h, _h_types, _nb_types = g_sig
        r0_min = min(r0 for hv in hv_list for _hi, r0 in h_by_heavy[hv])
        names_preview = ",".join(
            str(struct.atoms[frag_globals[hv]].name)
            for hv in hv_list[:_MAX_LABEL_PREVIEW_ATOMS]
        )
        suffix = "..." if len(hv_list) > _MAX_LABEL_PREVIEW_ATOMS else ""
        label = f"{hv_type}({names_preview}{suffix};{n_h}H)"
        h_per_heavy = tuple(
            tuple(hi for hi, _r0 in h_by_heavy[hv]) for hv in hv_list
        )
        heavy_groups.append(
            HeavyGroupSpec(
                label=label,
                heavy_type=hv_type,
                heavy_z=hv_z,
                n_h=n_h,
                r0_min_nm=r0_min,
                heavy_locals=tuple(hv_list),
                h_locals_per_heavy=h_per_heavy,
                base_heavy_mass=float(struct.atoms[frag_globals[hv_list[0]]].mass),
                base_h_mass=float(
                    struct.atoms[frag_globals[h_by_heavy[hv_list[0]][0][0]]].mass
                ),
            )
        )
    return tuple(heavy_groups)


def _extract_unique_templates(
    struct: pmd.Structure,
    coords_nm_all: FloatArray,
) -> list[FragmentTemplate]:
    """Partitions a ParmEd Structure into unique non-water, H-bearing residue templates."""
    topo = _index_structure_topology(struct)
    sig_order: list[str] = []
    tpl_instances: dict[str, list[tuple[tuple[int, int], ...]]] = {}
    tpl_proto: dict[str, FragmentTemplate] = {}

    for _res_idx, core_globals in sorted(topo.res_atoms.items()):
        first_atom = struct.atoms[core_globals[0]]
        res_name = str(first_atom.residue.name).strip().upper()
        if res_name in WATER_RESIDUES or len(core_globals) < _MIN_RESIDUE_ATOMS:
            continue

        core_set = set(core_globals)
        if not any(int(struct.atoms[g].atomic_number) == 1 for g in core_globals):
            continue

        cap_set: set[int] = set()
        for g in core_globals:
            for nb in topo.adj[g]:
                if nb not in core_set and int(struct.atoms[nb].atomic_number) > 0:
                    cap_set.add(nb)
                    for nb2 in topo.adj[nb]:
                        z2 = int(struct.atoms[nb2].atomic_number)
                        if nb2 not in core_set and z2 in (1, 8):
                            cap_set.add(nb2)

        frag_globals = sorted(
            g for g in core_globals if int(struct.atoms[g].atomic_number) > 0
        ) + sorted(cap_set)
        g2l: dict[int, int] = {g: li for li, g in enumerate(frag_globals)}
        core_locals = tuple(g2l[g] for g in frag_globals if g in core_set)

        frag_bonds, xh_bonds, frag_angles, frag_dihedrals = _collect_fragment_terms(
            struct, topo, frag_globals, g2l
        )
        if not xh_bonds:
            continue

        sig_payload = (
            res_name,
            tuple(str(struct.atoms[g].type) for g in frag_globals if g in core_set),
            tuple(str(struct.atoms[g].name) for g in frag_globals if g in core_set),
            len(frag_bonds),
            len(frag_angles),
        )
        sig_hash = hashlib.md5(repr(sig_payload).encode("utf-8")).hexdigest()[:8]
        sig_key = f"{res_name}_{sig_hash}"
        core_pairs = tuple((g2l[g], g) for g in frag_globals if g in core_set)

        if sig_key in tpl_instances:
            tpl_instances[sig_key].append(core_pairs)
            continue

        heavy_groups = _build_heavy_groups(
            struct, frag_globals, core_locals, frag_bonds, xh_bonds
        )
        coords_tuple = tuple(
            (
                float(coords_nm_all[g, 0]),
                float(coords_nm_all[g, 1]),
                float(coords_nm_all[g, 2]),
            )
            for g in frag_globals
        )

        sig_order.append(sig_key)
        tpl_instances[sig_key] = [core_pairs]
        tpl_proto[sig_key] = FragmentTemplate(
            template_id=sig_key,
            res_name=res_name,
            count_in_system=1,
            core_local_indices=core_locals,
            atom_names=tuple(str(struct.atoms[g].name) for g in frag_globals),
            base_masses=tuple(float(struct.atoms[g].mass) for g in frag_globals),
            bonds=tuple(frag_bonds),
            angles=tuple(frag_angles),
            dihedrals=tuple(frag_dihedrals),
            xh_bonds=tuple(xh_bonds),
            heavy_groups=heavy_groups,
            coords_nm=coords_tuple,
            instances=(),
        )

    templates: list[FragmentTemplate] = []
    for sk in sig_order:
        base_tpl = tpl_proto[sk]
        insts = tuple(tpl_instances[sk])
        templates.append(
            FragmentTemplate(
                template_id=base_tpl.template_id,
                res_name=base_tpl.res_name,
                count_in_system=len(insts),
                core_local_indices=base_tpl.core_local_indices,
                atom_names=base_tpl.atom_names,
                base_masses=base_tpl.base_masses,
                bonds=base_tpl.bonds,
                angles=base_tpl.angles,
                dihedrals=base_tpl.dihedrals,
                xh_bonds=base_tpl.xh_bonds,
                heavy_groups=base_tpl.heavy_groups,
                coords_nm=base_tpl.coords_nm,
                instances=insts,
            )
        )
    return templates

class _FragmentMechanics:
    """Vectorized local bonded potential energy, analytical gradient, and Hessian."""

    def __init__(self, tpl: FragmentTemplate) -> None:
        self.tpl: FragmentTemplate = tpl
        self.n: int = len(tpl.atom_names)
        self.b_i: IntArray = np.array([b[0] for b in tpl.bonds], dtype=np.int32)
        self.b_j: IntArray = np.array([b[1] for b in tpl.bonds], dtype=np.int32)
        self.b_k: FloatArray = np.array([b[2] for b in tpl.bonds], dtype=np.float64)
        self.b_r0: FloatArray = np.array([b[3] for b in tpl.bonds], dtype=np.float64)

        self.a_i: IntArray = np.array([a[0] for a in tpl.angles], dtype=np.int32)
        self.a_j: IntArray = np.array([a[1] for a in tpl.angles], dtype=np.int32)
        self.a_k: IntArray = np.array([a[2] for a in tpl.angles], dtype=np.int32)
        self.a_kf: FloatArray = np.array([a[3] for a in tpl.angles], dtype=np.float64)
        self.a_th0: FloatArray = np.array([a[4] for a in tpl.angles], dtype=np.float64)

        self.d_i: IntArray = np.array([d[0] for d in tpl.dihedrals], dtype=np.int32)
        self.d_j: IntArray = np.array([d[1] for d in tpl.dihedrals], dtype=np.int32)
        self.d_k: IntArray = np.array([d[2] for d in tpl.dihedrals], dtype=np.int32)
        self.d_l: IntArray = np.array([d[3] for d in tpl.dihedrals], dtype=np.int32)
        self.d_kf: FloatArray = np.array([d[4] for d in tpl.dihedrals], dtype=np.float64)
        self.d_n: FloatArray = np.array([d[5] for d in tpl.dihedrals], dtype=np.float64)
        self.d_ph: FloatArray = np.array([d[6] for d in tpl.dihedrals], dtype=np.float64)

    def energy_and_grad(self, x_flat: FloatArray) -> tuple[float, FloatArray]:
        """Evaluates bonded potential energy (kJ/mol) and exact Cartesian gradient."""
        x = x_flat.reshape(self.n, 3)
        grad: FloatArray = np.zeros_like(x)
        energy = 0.0

        if self.b_i.size > 0:
            rij = x[self.b_i] - x[self.b_j]
            r = np.linalg.norm(rij, axis=1)
            r_safe = np.maximum(r, 1.0e-12)
            dr = r - self.b_r0
            energy += 0.5 * float(np.sum(self.b_k * dr * dr))
            f_mag = (self.b_k * dr / r_safe)[:, None] * rij
            np.add.at(grad, self.b_i, f_mag)
            np.add.at(grad, self.b_j, -f_mag)

        if self.a_i.size > 0:
            v1 = x[self.a_i] - x[self.a_j]
            v2 = x[self.a_k] - x[self.a_j]
            r1 = np.maximum(np.linalg.norm(v1, axis=1), 1.0e-12)
            r2 = np.maximum(np.linalg.norm(v2, axis=1), 1.0e-12)
            u1 = v1 / r1[:, None]
            u2 = v2 / r2[:, None]
            cos_th = np.clip(np.sum(u1 * u2, axis=1), -0.9999999, 0.9999999)
            th = np.arccos(cos_th)
            sin_th = np.maximum(np.sqrt(1.0 - cos_th * cos_th), 1.0e-8)
            dth = th - self.a_th0
            energy += 0.5 * float(np.sum(self.a_kf * dth * dth))
            de_dcos = -(self.a_kf * dth / sin_th)[:, None]
            g_i = de_dcos * (u2 - cos_th[:, None] * u1) / r1[:, None]
            g_k = de_dcos * (u1 - cos_th[:, None] * u2) / r2[:, None]
            np.add.at(grad, self.a_i, g_i)
            np.add.at(grad, self.a_k, g_k)
            np.add.at(grad, self.a_j, -(g_i + g_k))

        if self.d_i.size > 0:
            vec_f = x[self.d_i] - x[self.d_j]
            vec_g = x[self.d_j] - x[self.d_k]
            vec_h = x[self.d_l] - x[self.d_k]
            vec_a = np.cross(vec_f, vec_g)
            vec_b = np.cross(vec_h, vec_g)
            g_norm = np.maximum(np.linalg.norm(vec_g, axis=1), 1.0e-12)
            a_sq = np.maximum(np.sum(vec_a * vec_a, axis=1), 1.0e-14)
            b_sq = np.maximum(np.sum(vec_b * vec_b, axis=1), 1.0e-14)

            cos_num = np.sum(vec_a * vec_b, axis=1)
            sin_num = np.sum(np.cross(vec_b, vec_a) * (vec_g / g_norm[:, None]), axis=1)
            phi = np.arctan2(sin_num, cos_num)

            arg = self.d_n * phi - self.d_ph
            energy += float(np.sum(self.d_kf * (1.0 + np.cos(arg))))
            de_dphi = (-self.d_kf * self.d_n * np.sin(arg))[:, None]

            g_i = de_dphi * (-g_norm[:, None] / a_sq[:, None]) * vec_a
            g_l = de_dphi * (g_norm[:, None] / b_sq[:, None]) * vec_b
            fg_g2 = (np.sum(vec_f * vec_g, axis=1) / (g_norm * g_norm))[:, None]
            hg_g2 = (np.sum(vec_h * vec_g, axis=1) / (g_norm * g_norm))[:, None]
            g_j = -(fg_g2 + 1.0) * g_i - hg_g2 * g_l
            g_k = -(g_i + g_j + g_l)

            np.add.at(grad, self.d_i, g_i)
            np.add.at(grad, self.d_j, g_j)
            np.add.at(grad, self.d_k, g_k)
            np.add.at(grad, self.d_l, g_l)

        return energy, grad.ravel()

    def relax_and_compute_hessian(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Relaxes fragment from input 3D coordinates and returns (x_eq_flat, Hessian, X-H Jacobian)."""
        x0 = np.array(self.tpl.coords_nm, dtype=np.float64)
        res = minimize(
            self.energy_and_grad,
            x0.ravel(),
            method="L-BFGS-B",
            jac=True,
            options={"gtol": 1.0e-7, "ftol": 1.0e-13, "maxiter": 800},
        )
        x_eq = res.x.reshape(self.n, 3)

        dof = 3 * self.n
        hess: FloatArray = np.zeros((dof, dof), dtype=np.float64)
        x_base = x_eq.ravel()
        for col in range(dof):
            xp = x_base.copy()
            xm = x_base.copy()
            xp[col] += HESSIAN_STEP_NM
            xm[col] -= HESSIAN_STEP_NM
            _ep, gp = self.energy_and_grad(xp)
            _em, gm = self.energy_and_grad(xm)
            hess[:, col] = (gp - gm) / (2.0 * HESSIAN_STEP_NM)
        hess = 0.5 * (hess + hess.T)

        n_xh = len(self.tpl.xh_bonds)
        jac_g: FloatArray = np.zeros((n_xh, dof), dtype=np.float64)
        for row, (hv, hi, _r0) in enumerate(self.tpl.xh_bonds):
            diff = x_eq[hi] - x_eq[hv]
            d_norm = float(np.linalg.norm(diff))
            if d_norm < _MIN_XH_BOND_NORM_NM:
                raise ValueError(
                    f"FATAL: Collapsed X-H bond in template '{self.tpl.res_name}' "
                    f"between atoms {self.tpl.atom_names[hv]} and {self.tpl.atom_names[hi]}!"
                )
            unit = diff / d_norm
            jac_g[row, 3 * hi : 3 * hi + 3] = unit
            jac_g[row, 3 * hv : 3 * hv + 3] = -unit

        return x_base, hess, jac_g


def _constrained_dynamical_matrix(
    hess: FloatArray,
    jac_g: FloatArray,
    masses: FloatArray,
) -> FloatArray:
    """Forms P M^(-1/2) H M^(-1/2) P for holonomic X-H bond constraints."""
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)
    mwh = hess * np.outer(inv_sqrt_m, inv_sqrt_m)
    if jac_g.shape[0] > 0:
        jac_m = jac_g * inv_sqrt_m[None, :]
        jjt = jac_m @ jac_m.T
        proj_step = np.linalg.solve(jjt, jac_m)
        tmp = mwh - jac_m.T @ (proj_step @ mwh)
        dyn = tmp - (tmp @ jac_m.T) @ proj_step
        return 0.5 * (dyn + dyn.T)
    return 0.5 * (mwh + mwh.T)


def _constrained_all_alphas(
    hess: FloatArray,
    jac_g: FloatArray,
    masses: FloatArray,
    dt_ps: float,
) -> FloatArray:
    """Returns all positive constrained alpha_k = omega_k * dt in descending order."""
    dyn = _constrained_dynamical_matrix(hess, jac_g, masses)
    evals = np.linalg.eigvalsh(dyn)
    pos = evals[evals > _MIN_EIGENVALUE_TOL]
    if pos.size == 0:
        return np.empty(0, dtype=np.float64)
    return np.sort(np.sqrt(pos) * dt_ps)[::-1]


def _constrained_spectrum(
    hess: FloatArray,
    jac_g: FloatArray,
    masses: FloatArray,
    dt_ps: float,
) -> tuple[FloatArray, FloatArray]:
    """Returns descending positive alpha_k = omega_k * dt and matching eigenvectors (3N, K)."""
    dyn = _constrained_dynamical_matrix(hess, jac_g, masses)
    evals, evecs = np.linalg.eigh(dyn)
    mask = evals > _MIN_EIGENVALUE_TOL
    if not bool(np.any(mask)):
        return np.empty(0, dtype=np.float64), np.empty(
            (dyn.shape[0], 0), dtype=np.float64
        )
    pos_evals = evals[mask]
    pos_evecs = evecs[:, mask]
    order = np.argsort(pos_evals)[::-1]
    alphas = np.sqrt(pos_evals[order]) * dt_ps
    return alphas, pos_evecs[:, order]


def _rayleigh_min_h_mass(
    cfg: SpectralHmrConfig,
    r0_nm: float,
) -> float:
    """Computes exact 2D Rayleigh tail lower bound on hydrogen mass (Da) for LINCS safety."""
    kbt = KB_KJ_MOL_K * cfg.temperature_k
    th_rad = math.radians(cfg.lincs_theta_crit_deg)
    m_req = (
        cfg.rayleigh_c_tail * cfg.rayleigh_c_tail * kbt * cfg.dt_ps * cfg.dt_ps
    ) / (r0_nm * r0_nm * th_rad * th_rad)
    return max(cfg.min_h_mass, m_req)


def _apply_group_h_masses(
    tpl: FragmentTemplate,
    h_masses_per_group: list[float],
    cap_h_mass: float,
    heavy_floor: float,
) -> FloatArray:
    """Builds strictly mass-conserving fragment mass vector from per-group H masses."""
    masses = np.array(tpl.base_masses, dtype=np.float64)
    assigned_h: set[int] = set()

    for grp, m_h in zip(tpl.heavy_groups, h_masses_per_group, strict=True):
        for hv, h_tuple in zip(grp.heavy_locals, grp.h_locals_per_heavy, strict=True):
            for hi in h_tuple:
                delta = m_h - float(masses[hi])
                masses[hi] = m_h
                masses[hv] -= delta
                assigned_h.add(hi)

    cap_h_by_heavy: dict[int, list[int]] = defaultdict(list)
    for hv, hi, _r0 in tpl.xh_bonds:
        if hi not in assigned_h:
            cap_h_by_heavy[hv].append(hi)

    for hv, h_list in cap_h_by_heavy.items():
        base_hv = float(masses[hv])
        base_h = float(masses[h_list[0]])
        cap_hi_phys = base_h + max(0.0, (base_hv - heavy_floor)) / float(len(h_list))
        m_cap = max(base_h, _quantize_hi(min(cap_h_mass, cap_hi_phys)))
        for hi in h_list:
            delta = m_cap - float(masses[hi])
            masses[hi] = m_cap
            masses[hv] -= delta
    return masses


def _leapfrog_period_fs(omega_rad_ps: float, dt_ps: float) -> float:
    """Returns exact symplectic Leap-Frog modified period (fs), or 0.0 if unstable."""
    alpha = omega_rad_ps * dt_ps
    if alpha <= _MIN_ALPHA_TOL or alpha >= _LEAPFROG_STABILITY_LIMIT:
        return 0.0
    omega_lf = (2.0 / dt_ps) * math.asin(0.5 * alpha)
    return (2.0 * math.pi / omega_lf) * 1000.0


def _anharmonic_alpha_shift(
    mech: _FragmentMechanics,
    x_eq_flat: FloatArray,
    masses: FloatArray,
    alpha_k: float,
    evec_k: FloatArray,
    cfg: SpectralHmrConfig,
) -> float:
    """
    Computes exact thermal anharmonic frequency shift Delta_alpha(k, T) along
    mass-weighted normal mode k via Landau-Lifshitz perturbation theory:
        |d_omega / omega| = |3*g4/(8*w^2) - 5*g3^2/(12*w^4)| * (2*k_B*T / w^2)
    where g3, g4 are the 3rd and 4th directional potential derivatives along q.
    """
    if alpha_k <= _MIN_ANHARMONIC_ALPHA:
        return 0.0
    omega_k = alpha_k / cfg.dt_ps
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)
    u_vec = evec_k * inv_sqrt_m

    def _dir_grad(q_disp: float) -> float:
        _e, grad = mech.energy_and_grad(x_eq_flat + q_disp * u_vec)
        return float(np.dot(u_vec, grad))

    h = ANHARMONIC_STEP_Q
    f0 = _dir_grad(0.0)
    fp1 = _dir_grad(h)
    fm1 = _dir_grad(-h)
    fp2 = _dir_grad(2.0 * h)
    fm2 = _dir_grad(-2.0 * h)

    g3 = (fp1 + fm1 - 2.0 * f0) / (2.0 * h * h)
    g4 = (fp2 - 2.0 * fp1 + 2.0 * fm1 - fm2) / (12.0 * h * h * h)

    w2 = omega_k * omega_k
    w4 = w2 * w2
    kbt = KB_KJ_MOL_K * cfg.temperature_k
    amp_sq = (2.0 * kbt) / w2
    rel_shift = abs((3.0 * g4) / (8.0 * w2) - (5.0 * g3 * g3) / (12.0 * w4)) * amp_sq
    return alpha_k * rel_shift


def _constrained_lse_alpha(
    hess: FloatArray,
    jac_g: FloatArray,
    masses: FloatArray,
    dt_ps: float,
    beta_alpha: float,
) -> float:
    """Smooth upper bound on alpha_max via LogSumExp in dimensionless alpha units."""
    al = _constrained_all_alphas(hess, jac_g, masses, dt_ps)
    if al.size == 0:
        return 0.0
    a_max = float(al[0])
    top = al[al >= 0.70 * a_max]
    return a_max + (1.0 / beta_alpha) * float(
        np.log(np.sum(np.exp(beta_alpha * (top - a_max))))
    )


def _compute_template_bounds(
    tpl: FragmentTemplate,
    cfg: SpectralHmrConfig,
) -> list[tuple[float, float]]:
    bounds: list[tuple[float, float]] = []
    for grp in tpl.heavy_groups:
        m_lo_raw = _rayleigh_min_h_mass(cfg, grp.r0_min_nm)
        m_hi_phys = grp.base_h_mass + max(
            0.0, (grp.base_heavy_mass - cfg.heavy_mass_floor)
        ) / float(grp.n_h)
        m_lo = _quantize_lo(m_lo_raw)
        m_hi = _quantize_hi(min(cfg.max_h_mass, m_hi_phys))
        if m_lo > m_hi:
            raise ValueError(
                f"FATAL: Infeasible mass bounds on template '{tpl.res_name}' group '{grp.label}': "
                f"Rayleigh lower bound {m_lo:.4f} Da exceeds heavy-floor upper bound {m_hi:.4f} Da!"
            )
        bounds.append((m_lo, m_hi))
    return bounds


def _solve_tier1_projection(
    tpl: FragmentTemplate,
    cfg: SpectralHmrConfig,
    hess: FloatArray,
    jac_g: FloatArray,
    bounds: list[tuple[float, float]],
    m_hi_arr: FloatArray,
    m_lo_arr: FloatArray,
    weights: FloatArray,
    target_alpha: float,
    eff_margin: float,
) -> list[float] | None:
    def _inertia_obj(vec: FloatArray) -> float:
        diff = m_hi_arr - vec
        return float(np.sum(weights * diff * diff))

    def _inertia_jac(vec: FloatArray) -> FloatArray:
        return -2.0 * weights * (m_hi_arr - vec)

    def _tier1_ineq(vec: FloatArray) -> float:
        clamped = [
            min(max(float(v), lo), hi) for v, (lo, hi) in zip(vec, bounds, strict=True)
        ]
        m_vec = _apply_group_h_masses(tpl, clamped, cfg.max_h_mass, cfg.heavy_mass_floor)
        return target_alpha - _constrained_lse_alpha(
            hess, jac_g, m_vec, cfg.dt_ps, LSE_BETA_ALPHA
        )

    best_t1_h: list[float] | None = None
    best_t1_loss = float("inf")
    for start_vec in (m_hi_arr, m_lo_arr):
        res_t1 = minimize(
            _inertia_obj,
            start_vec,
            jac=_inertia_jac,
            method="SLSQP",
            bounds=bounds,
            constraints=[{"type": "ineq", "fun": _tier1_ineq}],
            options={"ftol": 1.0e-9, "eps": 1.0e-4, "maxiter": 120},
        )
        cand_h = [
            _quantize_in_bounds(float(v), lo, hi)
            for v, (lo, hi) in zip(res_t1.x, bounds, strict=True)
        ]
        m_cand = _apply_group_h_masses(
            tpl, cand_h, cfg.max_h_mass, cfg.heavy_mass_floor
        )
        al_cand = _constrained_all_alphas(hess, jac_g, m_cand, cfg.dt_ps)
        a_cand = float(al_cand[0]) if al_cand.size > 0 else 0.0
        gap_cand = float(np.min(np.abs(al_cand - SQRT2))) if al_cand.size > 0 else 1.0
        if a_cand <= target_alpha and gap_cand >= eff_margin:
            loss_cand = _inertia_obj(np.array(cand_h, dtype=np.float64))
            if loss_cand < best_t1_loss:
                best_t1_loss = loss_cand
                best_t1_h = cand_h
    return best_t1_h


def _solve_tier2_bandgap(
    tpl: FragmentTemplate,
    cfg: SpectralHmrConfig,
    hess: FloatArray,
    jac_g: FloatArray,
    bounds: list[tuple[float, float]],
    m_hi_arr: FloatArray,
    m_lo_arr: FloatArray,
    weights: FloatArray,
    eff_margin: float,
) -> list[float] | None:
    def _inertia_obj(vec: FloatArray) -> float:
        diff = m_hi_arr - vec
        return float(np.sum(weights * diff * diff))

    def _inertia_jac(vec: FloatArray) -> FloatArray:
        return -2.0 * weights * (m_hi_arr - vec)

    def _tier2_gap_ineq(vec: FloatArray) -> float:
        clamped = [
            min(max(float(v), lo), hi) for v, (lo, hi) in zip(vec, bounds, strict=True)
        ]
        m_vec = _apply_group_h_masses(tpl, clamped, cfg.max_h_mass, cfg.heavy_mass_floor)
        al = _constrained_all_alphas(hess, jac_g, m_vec, cfg.dt_ps)
        if al.size == 0:
            return 1.0
        return float(np.min(np.abs(al - SQRT2))) - eff_margin

    def _tier2_ceil_ineq(vec: FloatArray) -> float:
        clamped = [
            min(max(float(v), lo), hi) for v, (lo, hi) in zip(vec, bounds, strict=True)
        ]
        m_vec = _apply_group_h_masses(tpl, clamped, cfg.max_h_mass, cfg.heavy_mass_floor)
        return cfg.alpha_ceiling - _constrained_lse_alpha(
            hess, jac_g, m_vec, cfg.dt_ps, LSE_BETA_ALPHA
        )

    def _bg_barrier_obj(vec: FloatArray) -> float:
        clamped = [
            min(max(float(v), lo), hi) for v, (lo, hi) in zip(vec, bounds, strict=True)
        ]
        m_vec = _apply_group_h_masses(tpl, clamped, cfg.max_h_mass, cfg.heavy_mass_floor)
        al = _constrained_all_alphas(hess, jac_g, m_vec, cfg.dt_ps)
        if al.size == 0:
            return 0.0
        barrier = float(np.sum(np.exp(-45.0 * np.abs(al - SQRT2))))
        excess = np.maximum(0.0, al - cfg.alpha_ceiling)
        return barrier + 500.0 * float(np.sum(excess * excess)) + 0.05 * float(al[0])

    bg_starts = (
        m_lo_arr,
        np.array([min(max(1.7, lo), hi) for lo, hi in bounds], dtype=np.float64),
        m_hi_arr,
    )
    best_seed_h: list[float] | None = None
    best_seed_gap = -1.0
    for s_vec in bg_starts:
        res_bg = minimize(
            _bg_barrier_obj,
            s_vec,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1.0e-7, "eps": 1.0e-3, "maxiter": 80},
        )
        cand_h = [
            _quantize_in_bounds(float(v), lo, hi)
            for v, (lo, hi) in zip(res_bg.x, bounds, strict=True)
        ]
        m_cand = _apply_group_h_masses(
            tpl, cand_h, cfg.max_h_mass, cfg.heavy_mass_floor
        )
        al_cand = _constrained_all_alphas(hess, jac_g, m_cand, cfg.dt_ps)
        if al_cand.size == 0:
            continue
        a_cand = float(al_cand[0])
        gap_cand = float(np.min(np.abs(al_cand - SQRT2)))
        if a_cand <= cfg.alpha_ceiling and gap_cand > best_seed_gap:
            best_seed_gap = gap_cand
            best_seed_h = cand_h

    if best_seed_h is None or best_seed_gap < eff_margin:
        return None

    res_t2 = minimize(
        _inertia_obj,
        np.array(best_seed_h, dtype=np.float64),
        jac=_inertia_jac,
        method="SLSQP",
        bounds=bounds,
        constraints=[
            {"type": "ineq", "fun": _tier2_gap_ineq},
            {"type": "ineq", "fun": _tier2_ceil_ineq},
        ],
        options={"ftol": 1.0e-9, "eps": 1.0e-4, "maxiter": 120},
    )
    proj_h = [
        _quantize_in_bounds(float(v), lo, hi)
        for v, (lo, hi) in zip(res_t2.x, bounds, strict=True)
    ]
    m_proj = _apply_group_h_masses(tpl, proj_h, cfg.max_h_mass, cfg.heavy_mass_floor)
    al_proj = _constrained_all_alphas(hess, jac_g, m_proj, cfg.dt_ps)
    a_proj = float(al_proj[0]) if al_proj.size > 0 else 0.0
    gap_proj = float(np.min(np.abs(al_proj - SQRT2))) if al_proj.size > 0 else 1.0
    return (
        proj_h if (a_proj <= cfg.alpha_ceiling and gap_proj >= eff_margin) else best_seed_h
    )


def _optimize_template(
    tpl: FragmentTemplate,
    cfg: SpectralHmrConfig,
) -> TemplateOptResult:
    """
    Runs exact SLSQP KKT Euclidean projection from m_hi onto the certified
    resonance-free set using the Landau-Lifshitz temperature-dependent margin.
    """
    bounds = _compute_template_bounds(tpl, cfg)
    mech = _FragmentMechanics(tpl)
    x_eq_flat, hess, jac_g = mech.relax_and_compute_hessian()

    m_hi_list: list[float] = [hi for _lo, hi in bounds]
    m_hi_arr = np.array(m_hi_list, dtype=np.float64)
    m_lo_arr = np.array([lo for lo, _hi in bounds], dtype=np.float64)
    weights = np.array(
        [float(len(grp.heavy_locals) * grp.n_h) for grp in tpl.heavy_groups],
        dtype=np.float64,
    )

    m_u_max = _apply_group_h_masses(tpl, m_hi_list, cfg.max_h_mass, cfg.heavy_mass_floor)
    u_alphas, u_evecs = _constrained_spectrum(hess, jac_g, m_u_max, cfg.dt_ps)
    u_alpha = float(u_alphas[0]) if u_alphas.size > 0 else 0.0
    u_w = u_alpha / cfg.dt_ps
    u_t_lf = _leapfrog_period_fs(u_w, cfg.dt_ps)
    u_min_gap = float(np.min(np.abs(u_alphas - SQRT2))) if u_alphas.size > 0 else 1.0

    delta_anharm = (
        _anharmonic_alpha_shift(
            mech, x_eq_flat, m_u_max, u_alpha, u_evecs[:, 0], cfg
        )
        if u_alphas.size > 0
        else 0.0
    )
    eff_margin = cfg.resonance_margin + delta_anharm
    if eff_margin >= cfg.alpha_ceiling - SQRT2:
        raise ValueError(
            f"FATAL: Effective resonance margin ({eff_margin:.4f} = {cfg.resonance_margin:.4f} + "
            f"{delta_anharm:.4f} anharmonic) on template '{tpl.res_name}' leaves no Tier-2 window "
            f"below alpha_ceiling ({cfg.alpha_ceiling:.4f}) at T={cfg.temperature_k:.2f} K!"
        )
    target_alpha = min(cfg.alpha_max, SQRT2 - eff_margin)

    best_h: list[float] = list(m_hi_list)
    m_opt = m_u_max
    alphas = u_alphas
    evecs = u_evecs
    alpha_opt = u_alpha
    min_gap = u_min_gap
    used_bandgap = False

    if len(tpl.heavy_groups) > 0 and not (alpha_opt <= target_alpha and min_gap >= eff_margin):
        best_t1_h = _solve_tier1_projection(
            tpl, cfg, hess, jac_g, bounds, m_hi_arr, m_lo_arr, weights, target_alpha, eff_margin
        )
        if best_t1_h is not None:
            best_h = best_t1_h
        else:
            best_t2_h = _solve_tier2_bandgap(
                tpl, cfg, hess, jac_g, bounds, m_hi_arr, m_lo_arr, weights, eff_margin
            )
            if best_t2_h is not None:
                best_h = best_t2_h
                used_bandgap = True
        m_opt = _apply_group_h_masses(tpl, best_h, cfg.max_h_mass, cfg.heavy_mass_floor)
        alphas, evecs = _constrained_spectrum(hess, jac_g, m_opt, cfg.dt_ps)
        alpha_opt = float(alphas[0]) if alphas.size > 0 else 0.0
        min_gap = float(np.min(np.abs(alphas - SQRT2))) if alphas.size > 0 else 1.0

    if not used_bandgap and alpha_opt <= cfg.alpha_max and min_gap >= eff_margin:
        status = "CERTIFIED"
    elif used_bandgap and alpha_opt <= cfg.alpha_ceiling and min_gap >= eff_margin:
        status = "CERTIFIED_BG"
    else:
        status = "FAIL_RESONANCE"

    w_opt = alpha_opt / cfg.dt_ps
    if evecs.shape[1] > 0:
        amps = np.sum(evecs[:, 0].reshape(len(tpl.atom_names), 3) ** 2, axis=1)
        order = np.argsort(amps)[::-1][:4]
        bottleneck = tuple(
            f"{tpl.atom_names[int(idx)]}({float(amps[int(idx)]) * 100.0:.0f}%)"
            for idx in order
            if float(amps[int(idx)]) > _BOTTLENECK_AMP_THRESHOLD
        )
    else:
        bottleneck = ()

    dt_cert_fs = (target_alpha / w_opt) * 1000.0 if w_opt > _MIN_OMEGA_CERT_TOL else 0.0

    group_results: list[GroupOptResult] = []
    for grp, (lo, hi), m_h in zip(tpl.heavy_groups, bounds, best_h, strict=True):
        m_hv_new = grp.base_heavy_mass - float(grp.n_h) * (m_h - grp.base_h_mass)
        group_results.append(
            GroupOptResult(
                label=grp.label,
                n_h=grp.n_h,
                r0_min_nm=round(grp.r0_min_nm, 4),
                m_h_min_bound=lo,
                m_h_max_bound=hi,
                m_h_opt=m_h,
                m_heavy_opt=round(m_hv_new, 4),
            )
        )

    core_map = tuple((li, float(m_opt[li])) for li in tpl.core_local_indices)
    return TemplateOptResult(
        template_id=tpl.template_id,
        res_name=tpl.res_name,
        count=tpl.count_in_system,
        status=status,
        uniform_max_h_alpha=round(u_alpha, 4),
        uniform_max_h_t_lf_fs=round(u_t_lf, 2),
        opt_alpha=round(alpha_opt, 4),
        opt_t_lf_fs=round(_leapfrog_period_fs(w_opt, cfg.dt_ps), 2),
        min_gap_4to1=round(min_gap, 4),
        anharmonic_shift_alpha=round(delta_anharm, 5),
        effective_margin=round(eff_margin, 5),
        dt_cert_fs=round(dt_cert_fs, 3),
        top6_alphas=tuple(round(float(a), 4) for a in alphas[:6]),
        bottleneck_atoms=bottleneck,
        groups=tuple(group_results),
        core_mass_map=core_map,
    )

def _verify_hydrogen_atomic_numbers(struct: pmd.Structure) -> None:
    """Fails fast if any atom with hydrogen mass (< 1.5 Da) has atomic_number != 1."""
    for atom in struct.atoms:
        r_name = (
            str(atom.residue.name).strip().upper() if atom.residue is not None else ""
        )
        if r_name in WATER_RESIDUES or int(atom.atomic_number) == 0:
            continue
        if float(atom.mass) < _HYDROGEN_MASS_CEILING_DA and int(atom.atomic_number) != 1:
            raise ValueError(
                f"FATAL TOPOLOGY CORRUPTION: Atom {r_name}:{atom.name} (type='{atom.type}') "
                f"has hydrogen mass ({float(atom.mass):.3f} Da) but atomic_number={int(atom.atomic_number)}! "
                "Likely AMBER/tLEaP atom-type collision."
            )


def _validate_hmr_atom_bounds(struct: pmd.Structure, cfg: SpectralHmrConfig) -> None:
    for a in struct.atoms:
        res_name = str(a.residue.name).strip().upper() if a.residue is not None else ""
        if res_name in WATER_RESIDUES or int(a.atomic_number) == 0:
            continue
        m_val = float(a.mass)
        if int(a.atomic_number) == 1:
            if (
                m_val < cfg.min_h_mass - MASS_BOUND_TOL_DA
                or m_val > cfg.max_h_mass + MASS_BOUND_TOL_DA
            ):
                raise ValueError(
                    f"FATAL: Spectral HMR H-mass bound violation on {a.name} ({res_name}): "
                    f"{m_val:.4f} Da outside [{cfg.min_h_mass:.3f}, {cfg.max_h_mass:.3f}]!"
                )
        elif (
            int(a.atomic_number) > 1
            and m_val < cfg.heavy_mass_floor - MASS_BOUND_TOL_DA
        ):
            raise ValueError(
                f"FATAL: Spectral HMR heavy-mass floor violation on {a.name} ({res_name}): "
                f"{m_val:.4f} Da < {cfg.heavy_mass_floor:.3f} Da!"
            )


def _format_hmr_report(
    results: list[TemplateOptResult],
    cfg: SpectralHmrConfig,
    mass_before: float,
    mass_after: float,
    mass_drift: float,
) -> dict[str, JsonVal]:
    n_bg = sum(1 for r in results if r.status == "CERTIFIED_BG")
    overall = "CERTIFIED_WITH_BANDGAP" if n_bg > 0 else "CERTIFIED"
    closest = min(results, key=lambda r: r.min_gap_4to1)

    tpl_dicts: list[JsonVal] = []
    for r in sorted(results, key=lambda r: r.opt_alpha, reverse=True):
        grp_list: list[JsonVal] = [
            {
                "label": g.label,
                "n_h": g.n_h,
                "r0_min_nm": g.r0_min_nm,
                "m_h_bounds": [g.m_h_min_bound, g.m_h_max_bound],
                "m_h_opt": g.m_h_opt,
                "m_heavy_opt": g.m_heavy_opt,
            }
            for g in r.groups
        ]
        tpl_dicts.append(
            {
                "template_id": r.template_id,
                "res_name": r.res_name,
                "count": r.count,
                "status": r.status,
                "uniform_max_h_alpha": r.uniform_max_h_alpha,
                "uniform_max_h_t_lf_fs": r.uniform_max_h_t_lf_fs,
                "opt_alpha": r.opt_alpha,
                "opt_t_lf_fs": r.opt_t_lf_fs,
                "min_gap_4to1": r.min_gap_4to1,
                "anharmonic_shift_alpha": r.anharmonic_shift_alpha,
                "effective_margin": r.effective_margin,
                "dt_cert_fs": r.dt_cert_fs,
                "top6_alphas": list(r.top6_alphas),
                "bottleneck_atoms": list(r.bottleneck_atoms),
                "groups": grp_list,
            }
        )

    return {
        "mode": "spectral",
        "overall_status": overall,
        "dt_ps": cfg.dt_ps,
        "temperature_k": cfg.temperature_k,
        "templates_total": len(results),
        "templates_below_4to1": len(results) - n_bg,
        "templates_bandgap": n_bg,
        "closest_template_to_4to1": closest.res_name,
        "closest_min_gap_4to1": closest.min_gap_4to1,
        "mass_before_da": round(mass_before, 6),
        "mass_after_da": round(mass_after, 6),
        "mass_drift_da": round(mass_drift, 6),
        "templates": tpl_dicts,
    }


def apply_spectral_hmr(
    struct: pmd.Structure,
    cfg: SpectralHmrConfig,
) -> dict[str, JsonVal]:
    """
    Applies Two-Tier Strictly-XH Spectral Minimax HMR directly to `struct`,
    validates mass conservation and physical bounds, and fails fast if any
    template cannot be certified outside the 4:1 Leap-Frog resonance band.
    """
    if struct.coordinates is None:
        raise ValueError(
            "FATAL: Spectral HMR requires 3D coordinates from inpcrd; struct.coordinates is None!"
        )
    coords_ang = np.asarray(struct.coordinates, dtype=np.float64)
    if coords_ang.ndim != _COORDS_NDIM or coords_ang.shape != (len(struct.atoms), 3):
        raise ValueError(
            f"FATAL: Invalid coordinate shape {coords_ang.shape} for {len(struct.atoms)} atoms!"
        )
    if not bool(np.all(np.isfinite(coords_ang))):
        raise ValueError("FATAL: Non-finite coordinates detected before Spectral HMR!")

    _verify_hydrogen_atomic_numbers(struct)

    mass_before = sum(float(a.mass) for a in struct.atoms)
    templates = _extract_unique_templates(struct, coords_ang * ANG_TO_NM)
    if not templates:
        raise ValueError("FATAL: No non-water hydrogen-bearing templates found for Spectral HMR!")

    results: list[TemplateOptResult] = []
    failed: list[TemplateOptResult] = []
    for tpl in templates:
        res = _optimize_template(tpl, cfg)
        results.append(res)
        if res.status == "FAIL_RESONANCE":
            failed.append(res)

    if failed:
        details = "; ".join(
            f"{r.res_name}(alpha={r.opt_alpha:.4f}, min_gap={r.min_gap_4to1:.4f}, "
            f"top6={list(r.top6_alphas)}, bottleneck={list(r.bottleneck_atoms)}, dt_cert={r.dt_cert_fs:.2f}fs)"
            for r in failed
        )
        raise RuntimeError(
            f"FATAL: Spectral HMR Fail-Fast certification rejected dt={cfg.dt_ps * 1000.0:.3f} fs! "
            f"Unresolved 4:1 resonance template(s): {details}"
        )

    for tpl, res in zip(templates, results, strict=True):
        cmap = dict(res.core_mass_map)
        for inst_pairs in tpl.instances:
            for local_i, global_i in inst_pairs:
                struct.atoms[global_i].mass = cmap[local_i]

    mass_after = sum(float(a.mass) for a in struct.atoms)
    mass_drift = abs(mass_after - mass_before)
    if mass_drift > MASS_CONSERVATION_TOL_DA:
        raise ValueError(
            f"FATAL: Spectral HMR violated total mass conservation: drift={mass_drift:.6f} Da!"
        )

    _validate_hmr_atom_bounds(struct, cfg)
    return _format_hmr_report(results, cfg, mass_before, mass_after, mass_drift)

def write_hmr_report(report_path: Path, payload: dict[str, JsonVal]) -> None:
    """Writes the deterministic JSON HMR audit report to disk."""
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
