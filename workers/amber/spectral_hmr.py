"""
=========================================================================================
MODULE: workers.amber.spectral_hmr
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

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Final, TypeAlias
import numpy as np
from numpy.typing import NDArray
import parmed as pmd
from scipy.optimize import minimize
from core.chem.constants import WATER_RESIDUES

# GROMACS internal units: nm, ps, kJ/mol, Da (1 kJ/mol == 1 Da * nm^2 / ps^2).
KB_KJ_MOL_K: Final[float] = 0.00831446261815324
KCAL_TO_KJ: Final[float] = 4.184
ANG_TO_NM: Final[float] = 0.1
SQRT2: Final[float] = math.sqrt(2.0)
HESSIAN_STEP_NM: Final[float] = 1.0e-5
CAP_H_MASS_DA: Final[float] = 2.0
MASS_CONSERVATION_TOL_DA: Final[float] = 1.0e-4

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
    uniform3_alpha: float
    uniform3_t_lf_fs: float
    opt_alpha: float
    opt_t_lf_fs: float
    min_gap_4to1: float
    dt_cert_fs: float
    top6_alphas: tuple[float, ...]
    bottleneck_atoms: tuple[str, ...]
    groups: tuple[GroupOptResult, ...]
    core_mass_map: tuple[tuple[int, float], ...]


def _extract_dihedral_terms(
    dtype: pmd.DihedralType | pmd.DihedralTypeList,
) -> list[tuple[float, int, float]]:
    """Extracts (k_kj, periodicity, phase_rad) tuples from a ParmEd dihedral type."""
    terms: list[pmd.DihedralType] = (
        list(dtype) if isinstance(dtype, pmd.DihedralTypeList) else [dtype]
    )
    out: list[tuple[float, int, float]] = []
    for dt in terms:
        k_kj = float(dt.phi_k) * KCAL_TO_KJ
        if abs(k_kj) > 1.0e-12:
            out.append((k_kj, int(round(float(dt.per))), math.radians(float(dt.phase))))
    return out


def _extract_unique_templates(
    struct: pmd.Structure,
    coords_nm_all: FloatArray,
) -> list[FragmentTemplate]:
    """Partitions a ParmEd Structure into unique non-water, H-bearing residue templates."""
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

    sig_order: list[str] = []
    tpl_instances: dict[str, list[tuple[tuple[int, int], ...]]] = {}
    tpl_proto: dict[str, FragmentTemplate] = {}

    for _res_idx, core_globals in sorted(res_atoms.items()):
        first_atom = struct.atoms[core_globals[0]]
        res_name = str(first_atom.residue.name).strip().upper()
        if res_name in WATER_RESIDUES or len(core_globals) < 2:
            continue

        core_set = set(core_globals)
        has_h = any(int(struct.atoms[g].atomic_number) == 1 for g in core_globals)
        if not has_h:
            continue

        cap_set: set[int] = set()
        for g in core_globals:
            for nb in adj[g]:
                if nb not in core_set and int(struct.atoms[nb].atomic_number) > 0:
                    cap_set.add(nb)
                    for nb2 in adj[nb]:
                        z2 = int(struct.atoms[nb2].atomic_number)
                        if nb2 not in core_set and z2 in (1, 8):
                            cap_set.add(nb2)

        frag_globals = sorted(
            g for g in core_globals if int(struct.atoms[g].atomic_number) > 0
        ) + sorted(cap_set)
        frag_set = set(frag_globals)
        g2l: dict[int, int] = {g: li for li, g in enumerate(frag_globals)}
        core_locals = tuple(g2l[g] for g in frag_globals if g in core_set)

        frag_bonds_seen: set[tuple[int, int]] = set()
        frag_bonds: list[tuple[int, int, float, float]] = []
        xh_bonds: list[tuple[int, int, float]] = []
        for g in frag_globals:
            for bi, bj, bk, br0 in bonds_by_atom[g]:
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

        if not xh_bonds:
            continue

        frag_angles_seen: set[tuple[int, int, int]] = set()
        frag_angles: list[tuple[int, int, int, float, float]] = []
        for g in frag_globals:
            for ai, aj, ak, akf, ath0 in angles_by_atom[g]:
                if ai in frag_set and aj in frag_set and ak in frag_set:
                    akey = (min(ai, ak), aj, max(ai, ak))
                    if akey not in frag_angles_seen:
                        frag_angles_seen.add(akey)
                        frag_angles.append((g2l[ai], g2l[aj], g2l[ak], akf, ath0))

        frag_dih_seen: set[tuple[int, int, int, int, int, float, float]] = set()
        frag_dihedrals: list[tuple[int, int, int, int, float, int, float]] = []
        for g in frag_globals:
            for di, dj, dk, dl, dkf, dper, dph in dih_by_atom[g]:
                if di in frag_set and dj in frag_set and dk in frag_set and dl in frag_set:
                    dkey = (di, dj, dk, dl, dper, round(dph, 4), round(dkf, 4))
                    if dkey not in frag_dih_seen:
                        frag_dih_seen.add(dkey)
                        frag_dihedrals.append((g2l[di], g2l[dj], g2l[dk], g2l[dl], dkf, dper, dph))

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
                str(struct.atoms[frag_globals[hv]].name) for hv in hv_list[:3]
            )
            suffix = "..." if len(hv_list) > 3 else ""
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
            heavy_groups=tuple(heavy_groups),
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

    def relax_and_compute_hessian(self) -> tuple[FloatArray, FloatArray]:
        """Relaxes fragment from input 3D coordinates and returns (Hessian, X-H Jacobian)."""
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
            if d_norm < 1.0e-6:
                raise ValueError(
                    f"FATAL: Collapsed X-H bond in template '{self.tpl.res_name}' "
                    f"between atoms {self.tpl.atom_names[hv]} and {self.tpl.atom_names[hi]}!"
                )
            unit = diff / d_norm
            jac_g[row, 3 * hi : 3 * hi + 3] = unit
            jac_g[row, 3 * hv : 3 * hv + 3] = -unit

        return hess, jac_g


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
    pos = evals[evals > 1.0e-6]
    if pos.size == 0:
        return np.empty(0, dtype=np.float64)
    return np.sort(np.sqrt(pos) * dt_ps)[::-1]


def _constrained_max_mode(
    hess: FloatArray,
    jac_g: FloatArray,
    masses: FloatArray,
) -> tuple[float, FloatArray]:
    """Returns (omega_max [rad/ps], top eigenvector) of the constrained dynamical matrix."""
    dyn = _constrained_dynamical_matrix(hess, jac_g, masses)
    evals, evecs = np.linalg.eigh(dyn)
    lam_max = max(float(evals[-1]), 0.0)
    return math.sqrt(lam_max), evecs[:, -1]


def _constrained_lse_omega(
    hess: FloatArray,
    jac_g: FloatArray,
    masses: FloatArray,
    beta: float,
) -> float:
    """Smooth LogSumExp spectral upper bound over modes with omega_k >= 0.7 * omega_max."""
    dyn = _constrained_dynamical_matrix(hess, jac_g, masses)
    evals = np.linalg.eigvalsh(dyn)
    pos = evals[evals > 1.0e-6]
    if pos.size == 0:
        return 0.0
    omegas = np.sqrt(pos)
    w_max = float(omegas[-1])
    top = omegas[omegas >= 0.70 * w_max]
    return w_max + (1.0 / beta) * float(np.log(np.sum(np.exp(beta * (top - w_max)))))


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

    for hv, hi, _r0 in tpl.xh_bonds:
        if hi not in assigned_h:
            delta = cap_h_mass - float(masses[hi])
            if float(masses[hv]) - delta >= heavy_floor:
                masses[hi] = cap_h_mass
                masses[hv] -= delta
    return masses


def _leapfrog_period_fs(omega_rad_ps: float, dt_ps: float) -> float:
    """Returns exact symplectic Leap-Frog modified period (fs), or 0.0 if unstable."""
    alpha = omega_rad_ps * dt_ps
    if alpha <= 1.0e-12 or alpha >= 2.0:
        return 0.0
    omega_lf = (2.0 / dt_ps) * math.asin(0.5 * alpha)
    return (2.0 * math.pi / omega_lf) * 1000.0


def _optimize_template(
    tpl: FragmentTemplate,
    cfg: SpectralHmrConfig,
) -> TemplateOptResult:
    """Runs Two-Tier Strictly-XH Spectral Minimax + Band-Gap HMR on one template."""
    bounds: list[tuple[float, float]] = []
    for grp in tpl.heavy_groups:
        m_lo = _rayleigh_min_h_mass(cfg, grp.r0_min_nm)
        m_hi_phys = grp.base_h_mass + max(
            0.0, (grp.base_heavy_mass - cfg.heavy_mass_floor)
        ) / float(grp.n_h)
        m_hi = min(cfg.max_h_mass, m_hi_phys)
        if m_lo > m_hi:
            raise ValueError(
                f"FATAL: Infeasible mass bounds on template '{tpl.res_name}' group '{grp.label}': "
                f"Rayleigh lower bound {m_lo:.3f} Da exceeds heavy-floor upper bound {m_hi:.3f} Da!"
            )
        bounds.append((m_lo, m_hi))

    mech = _FragmentMechanics(tpl)
    hess, jac_g = mech.relax_and_compute_hessian()

    # Evaluate max-inertia uniform HMR baseline (m_H = upper bound, typically 3.0 Da).
    u_max_h: list[float] = [round(hi, 4) for _lo, hi in bounds]
    m_u3 = _apply_group_h_masses(tpl, u_max_h, cfg.max_h_mass, cfg.heavy_mass_floor)
    u3_alphas = _constrained_all_alphas(hess, jac_g, m_u3, cfg.dt_ps)
    w_u3, mode_u3 = _constrained_max_mode(hess, jac_g, m_u3)
    u3_alpha = w_u3 * cfg.dt_ps
    u3_t_lf = _leapfrog_period_fs(w_u3, cfg.dt_ps)
    u3_min_gap = float(np.min(np.abs(u3_alphas - SQRT2))) if u3_alphas.size > 0 else 1.0

    n_grp = len(tpl.heavy_groups)
    used_bandgap = False

    # Fast-path: preserve maximum H rotational inertia when uniform HMR already certifies.
    if u3_alpha <= cfg.alpha_max and u3_min_gap >= cfg.resonance_margin:
        best_h: list[float] = u_max_h
        m_opt = m_u3
        alphas = u3_alphas
        w_opt = w_u3
        mode_opt = mode_u3
        alpha_opt = u3_alpha
        min_gap = u3_min_gap
    else:
        best_h = []
        if n_grp > 0:
            def _lse_obj(vec: FloatArray, beta_val: float) -> float:
                clamped = [
                    min(max(float(v), lo), hi)
                    for v, (lo, hi) in zip(vec, bounds, strict=True)
                ]
                m_vec = _apply_group_h_masses(
                    tpl, clamped, CAP_H_MASS_DA, cfg.heavy_mass_floor
                )
                lse_w = _constrained_lse_omega(hess, jac_g, m_vec, beta_val)
                return lse_w - 2.0e-3 * (sum(clamped) / float(n_grp))

            def _obj_s1(v: FloatArray) -> float:
                return _lse_obj(v, 0.25)

            def _obj_s2(v: FloatArray) -> float:
                return _lse_obj(v, 1.5)

            start_lo = np.array([lo for lo, _hi in bounds], dtype=np.float64)
            start_mid = np.array(
                [0.5 * (lo + hi) for lo, hi in bounds], dtype=np.float64
            )

            best_x = start_lo
            best_w = float("inf")
            for s_vec in (start_lo, start_mid):
                res1 = minimize(
                    _obj_s1,
                    s_vec,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"ftol": 1.0e-6, "eps": 1.0e-3, "maxiter": 60},
                )
                cand = [
                    min(max(float(v), lo), hi)
                    for v, (lo, hi) in zip(res1.x, bounds, strict=True)
                ]
                w_cand, _mv = _constrained_max_mode(
                    hess,
                    jac_g,
                    _apply_group_h_masses(tpl, cand, CAP_H_MASS_DA, cfg.heavy_mass_floor),
                )
                if w_cand < best_w:
                    best_w = w_cand
                    best_x = np.array(cand, dtype=np.float64)

            res2 = minimize(
                _obj_s2,
                best_x,
                method="L-BFGS-B",
                bounds=bounds,
                options={"ftol": 1.0e-7, "eps": 5.0e-4, "maxiter": 60},
            )
            cand2 = [
                min(max(float(v), lo), hi)
                for v, (lo, hi) in zip(res2.x, bounds, strict=True)
            ]
            w_s2, _mv2 = _constrained_max_mode(
                hess,
                jac_g,
                _apply_group_h_masses(tpl, cand2, CAP_H_MASS_DA, cfg.heavy_mass_floor),
            )
            final_x = cand2 if w_s2 <= best_w else [float(v) for v in best_x]
            best_h = [round(v, 4) for v in final_x]

        m_opt = _apply_group_h_masses(tpl, best_h, CAP_H_MASS_DA, cfg.heavy_mass_floor)
        alphas = _constrained_all_alphas(hess, jac_g, m_opt, cfg.dt_ps)
        w_opt, mode_opt = _constrained_max_mode(hess, jac_g, m_opt)
        alpha_opt = w_opt * cfg.dt_ps
        min_gap = float(np.min(np.abs(alphas - SQRT2))) if alphas.size > 0 else 1.0

        if n_grp > 0 and not (
            alpha_opt <= cfg.alpha_max and min_gap >= cfg.resonance_margin
        ):
            def _bg_obj(vec: FloatArray) -> float:
                clamped = [
                    min(max(float(v), lo), hi)
                    for v, (lo, hi) in zip(vec, bounds, strict=True)
                ]
                m_vec = _apply_group_h_masses(
                    tpl, clamped, CAP_H_MASS_DA, cfg.heavy_mass_floor
                )
                al = _constrained_all_alphas(hess, jac_g, m_vec, cfg.dt_ps)
                if al.size == 0:
                    return 0.0
                barrier = float(np.sum(np.exp(-45.0 * np.abs(al - SQRT2))))
                excess = np.maximum(0.0, al - cfg.alpha_ceiling)
                wall = 500.0 * float(np.sum(excess * excess))
                return barrier + wall + 0.05 * float(al[0])

            bg_starts = (
                np.array([lo for lo, _hi in bounds], dtype=np.float64),
                np.array([min(max(1.7, lo), hi) for lo, hi in bounds], dtype=np.float64),
                np.array([hi for _lo, hi in bounds], dtype=np.float64),
                np.array(best_h, dtype=np.float64),
            )
            best_bg_h = best_h
            best_bg_gap = min_gap if alpha_opt <= cfg.alpha_ceiling else -1.0

            for s_vec in bg_starts:
                res_bg = minimize(
                    _bg_obj,
                    s_vec,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"ftol": 1.0e-7, "eps": 1.0e-3, "maxiter": 80},
                )
                cand_h = [
                    min(max(float(v), lo), hi)
                    for v, (lo, hi) in zip(res_bg.x, bounds, strict=True)
                ]
                al_cand = _constrained_all_alphas(
                    hess,
                    jac_g,
                    _apply_group_h_masses(
                        tpl, cand_h, CAP_H_MASS_DA, cfg.heavy_mass_floor
                    ),
                    cfg.dt_ps,
                )
                if al_cand.size == 0:
                    continue
                cand_max = float(al_cand[0])
                cand_gap = float(np.min(np.abs(al_cand - SQRT2)))
                if cand_max <= cfg.alpha_ceiling and cand_gap > best_bg_gap:
                    best_bg_gap = cand_gap
                    best_bg_h = [round(v, 4) for v in cand_h]

            if best_bg_gap >= cfg.resonance_margin:
                best_h = best_bg_h
                m_opt = _apply_group_h_masses(
                    tpl, best_h, CAP_H_MASS_DA, cfg.heavy_mass_floor
                )
                alphas = _constrained_all_alphas(hess, jac_g, m_opt, cfg.dt_ps)
                w_opt, mode_opt = _constrained_max_mode(hess, jac_g, m_opt)
                alpha_opt = w_opt * cfg.dt_ps
                min_gap = float(np.min(np.abs(alphas - SQRT2)))
                used_bandgap = True

    if not used_bandgap and alpha_opt <= cfg.alpha_max and min_gap >= cfg.resonance_margin:
        status = "CERTIFIED"
    elif used_bandgap and alpha_opt <= cfg.alpha_ceiling and min_gap >= cfg.resonance_margin:
        status = "CERTIFIED_BG"
    else:
        status = "FAIL_RESONANCE"

    amps = np.sum(mode_opt.reshape(len(tpl.atom_names), 3) ** 2, axis=1)
    order = np.argsort(amps)[::-1][:4]
    bottleneck = tuple(
        f"{tpl.atom_names[int(idx)]}({float(amps[int(idx)]) * 100.0:.0f}%)"
        for idx in order
        if float(amps[int(idx)]) > 0.05
    )

    dt_cert_fs = (
        (min(cfg.alpha_max, SQRT2 - cfg.resonance_margin) / w_opt) * 1000.0
        if w_opt > 1.0e-9
        else 0.0
    )

    group_results: list[GroupOptResult] = []
    for grp, (lo, hi), m_h in zip(tpl.heavy_groups, bounds, best_h, strict=True):
        m_hv_new = grp.base_heavy_mass - float(grp.n_h) * (m_h - grp.base_h_mass)
        group_results.append(
            GroupOptResult(
                label=grp.label,
                n_h=grp.n_h,
                r0_min_nm=round(grp.r0_min_nm, 4),
                m_h_min_bound=round(lo, 4),
                m_h_max_bound=round(hi, 4),
                m_h_opt=round(m_h, 4),
                m_heavy_opt=round(m_hv_new, 4),
            )
        )

    core_map = tuple((li, float(m_opt[li])) for li in tpl.core_local_indices)
    return TemplateOptResult(
        template_id=tpl.template_id,
        res_name=tpl.res_name,
        count=tpl.count_in_system,
        status=status,
        uniform3_alpha=round(u3_alpha, 4),
        uniform3_t_lf_fs=round(u3_t_lf, 2),
        opt_alpha=round(alpha_opt, 4),
        opt_t_lf_fs=round(_leapfrog_period_fs(w_opt, cfg.dt_ps), 2),
        min_gap_4to1=round(min_gap, 4),
        dt_cert_fs=round(dt_cert_fs, 3),
        top6_alphas=tuple(round(float(a), 4) for a in alphas[:6]),
        bottleneck_atoms=bottleneck,
        groups=tuple(group_results),
        core_mass_map=core_map,
    )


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
    if coords_ang.ndim != 2 or coords_ang.shape != (len(struct.atoms), 3):
        raise ValueError(
            f"FATAL: Invalid coordinate shape {coords_ang.shape} for {len(struct.atoms)} atoms!"
        )
    if not bool(np.all(np.isfinite(coords_ang))):
        raise ValueError("FATAL: Non-finite coordinates detected before Spectral HMR!")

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
            f"top6={list(r.top6_alphas)}, dt_cert={r.dt_cert_fs:.2f}fs)"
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

    for a in struct.atoms:
        res_name = str(a.residue.name).strip().upper() if a.residue is not None else ""
        if res_name in WATER_RESIDUES or int(a.atomic_number) == 0:
            continue
        m_val = float(a.mass)
        if int(a.atomic_number) == 1:
            if m_val < cfg.min_h_mass - 1.0e-3 or m_val > cfg.max_h_mass + 1.0e-3:
                raise ValueError(
                    f"FATAL: Spectral HMR H-mass bound violation on {a.name} ({res_name}): "
                    f"{m_val:.4f} Da outside [{cfg.min_h_mass:.3f}, {cfg.max_h_mass:.3f}]!"
                )
        elif int(a.atomic_number) > 1 and m_val < cfg.heavy_mass_floor - 1.0e-3:
            raise ValueError(
                f"FATAL: Spectral HMR heavy-mass floor violation on {a.name} ({res_name}): "
                f"{m_val:.4f} Da < {cfg.heavy_mass_floor:.3f} Da!"
            )

    n_bg = sum(1 for r in results if r.status == "CERTIFIED_BG")
    overall = "CERTIFIED_WITH_BANDGAP" if n_bg > 0 else "CERTIFIED"

    def _gap_key(r: TemplateOptResult) -> float:
        return r.min_gap_4to1

    def _alpha_key(r: TemplateOptResult) -> float:
        return r.opt_alpha

    closest = min(results, key=_gap_key)

    tpl_dicts: list[JsonVal] = []
    for r in sorted(results, key=_alpha_key, reverse=True):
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
                "uniform_hmr3_alpha": r.uniform3_alpha,
                "uniform_hmr3_t_lf_fs": r.uniform3_t_lf_fs,
                "opt_alpha": r.opt_alpha,
                "opt_t_lf_fs": r.opt_t_lf_fs,
                "min_gap_4to1": r.min_gap_4to1,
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


def write_hmr_report(report_path: Path, payload: dict[str, JsonVal]) -> None:
    """Writes the deterministic JSON HMR audit report to disk."""
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
