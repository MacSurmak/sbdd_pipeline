#!/usr/bin/env python3
"""
=========================================================================================
MODULE: sbdd.engines.amber.parmed_gmx
=========================================================================================
ARCHITECTURAL ROLE:
  Converts AMBER `prmtop` and `inpcrd` files into GROMACS `topol.top` and `.gro` files
  using ParmEd, applying Hydrogen Mass Repartitioning (HMR), verifying net box charge
  neutrality for PME electrostatics, and ensuring terminal caps (ACE/NME) did not detach.
=========================================================================================
"""

import argparse
from collections.abc import Sequence
import importlib
import math
from pathlib import Path
from typing import TYPE_CHECKING, Final

from sbdd.domain.chem.constants import (
    MASS_TO_ATOMIC_NUMBER,
    SIGMA_TO_RMIN_FACTOR,
    WATER_RESIDUES,
)
from sbdd.domain.hmr.spectral_hmr import (
    JsonVal,
    SpectralHmrConfig,
    apply_spectral_hmr,
    write_hmr_report,
)

if TYPE_CHECKING:
    import parmed as pmd
    from parmed.topologyobjects import (
        DihedralType,
        DihedralTypeList,
        NonbondedExceptionType,
    )

_MIN_UNIFORM_HMR_MASS: Final[float] = 1.008
_HMR_MASS_TOL: Final[float] = 0.05
_MIN_HEAVY_ATOM_MASS_AFTER_HMR: Final[float] = 4.5
_MAX_NET_CHARGE_TOL: Final[float] = 0.05
_SCALING_MATCH_TOL: Final[float] = 1e-4


def _assign_atomic_numbers(struct: "pmd.Structure") -> None:
    """
    Preserves canonical atomic numbers from AMBER prmtop (%FLAG ATOMIC_NUMBER)
    and resolves any unpopulated (Z <= 0) atoms strictly via IUPAC mass bounds.
    """
    for a in struct.atoms:
        existing_z = int(a.atomic_number) if a.atomic_number is not None else 0
        if existing_z > 0:
            if a.atom_type is not None:
                a.atom_type.atomic_number = existing_z
            continue
        m = float(a.mass)
        at_num: int | None = None
        for upper_mass, candidate_z in MASS_TO_ATOMIC_NUMBER:
            if m < upper_mass:
                at_num = candidate_z
                break
        if at_num is None:
            res_lbl = a.residue.name if a.residue else "UNK"
            raise ValueError(
                f"FATAL: Unable to resolve atomic number for atom '{a.name}' (residue '{res_lbl}') "
                f"with mass {m:.4f} Da!"
            )
        a.atomic_number = at_num
        if a.atom_type is not None:
            a.atom_type.atomic_number = at_num


def _verify_update_groups_contiguity(struct: "pmd.Structure") -> None:
    """
    Fail-Fast topological barrier: inspects the covalent bond graph (`struct.atoms`
    and `bond_partners`) using exact `atomic_number == 1` to guarantee that every
    heavy atom and its attached hydrogens form a contiguous index block
    (`max(grp) - min(grp) + 1 == len(grp)`), ensuring GROMACS Update Groups are active.
    """
    for a in struct.atoms:
        if a.atomic_number <= 1:
            continue
        h_partners = [
            int(nbr.idx) for nbr in a.bond_partners if nbr.atomic_number == 1
        ]
        if not h_partners:
            continue
        grp = [int(a.idx), *h_partners]
        if max(grp) - min(grp) + 1 != len(grp):
            res_name = a.residue.name.strip() if a.residue else "UNK"
            h_desc = ", ".join(
                f"{nbr.idx + 1}({nbr.name})"
                for nbr in a.bond_partners
                if nbr.atomic_number == 1
            )
            raise ValueError(
                f"FATAL: GROMACS Update Group contiguity violation in residue '{res_name}'! "
                f"Heavy atom {a.idx + 1}({a.name}) is bonded to non-contiguous hydrogen(s) [{h_desc}]. "
                "Re-prepare the substance via 'sbdd prep' so hydrogens immediately follow their parent heavy atom."
            )


def _apply_and_verify_hmr(struct: "pmd.Structure", hmr_mass: float | None) -> None:
    """Applies Hydrogen Mass Repartitioning and validates resulting atomic masses."""
    if hmr_mass is None or hmr_mass <= _MIN_UNIFORM_HMR_MASS:
        raise ValueError(
            f"FATAL: --hmr requires a valid --hmr_mass > {_MIN_UNIFORM_HMR_MASS} Da, got: {hmr_mass}"
        )

    parmed_tools = importlib.import_module("parmed.tools")
    parmed_tools.HMassRepartition(struct, hmr_mass).execute()

    for a in struct.atoms:
        res_name = a.residue.name.strip().upper() if a.residue else ""
        if res_name in WATER_RESIDUES or a.atomic_number == 0:
            continue
        if a.atomic_number == 1 and abs(float(a.mass) - hmr_mass) > _HMR_MASS_TOL:
            raise ValueError(
                f"FATAL: HMR verification failed on hydrogen atom {a.name} (res {res_name}): "
                f"expected mass {hmr_mass:.3f} Da, got {a.mass:.3f} Da!"
            )
        if a.atomic_number > 1 and float(a.mass) < _MIN_HEAVY_ATOM_MASS_AFTER_HMR:
            raise ValueError(
                f"FATAL: HMR verification failed on heavy atom {a.name} (res {res_name}): "
                f"unphysical mass {a.mass:.3f} Da < {_MIN_HEAVY_ATOM_MASS_AFTER_HMR} Da!"
            )


def _verify_and_neutralize_charges(struct: "pmd.Structure") -> None:
    """Verifies net charge neutrality for PME and removes floating-point rounding drift."""
    total_q = sum(float(a.charge) for a in struct.atoms)
    if abs(total_q) > _MAX_NET_CHARGE_TOL:
        raise ValueError(
            f"FATAL: Solvated system has non-zero net charge ({total_q:+.6f} e)! "
            "Ewald/PME electrostatics strictly require a neutral box."
        )
    for a in struct.atoms:
        a.charge = round(float(a.charge), 6)
    rem_q = round(sum(a.charge for a in struct.atoms), 6)
    if abs(rem_q) > 0.0 and len(struct.atoms) > 0:
        struct.atoms[0].charge = round(struct.atoms[0].charge - rem_q, 6)


def _verify_no_detached_caps(topol_text: str) -> None:
    """Ensures terminal caps (ACE/NME/NMA) were not exported as detached moleculetypes."""
    isolated_caps: list[str] = []
    in_moleculetype = False

    for raw_line in topol_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("["):
            in_moleculetype = "moleculetype" in line.lower()
            continue
        if in_moleculetype and not line.startswith((";", "#")):
            mname = line.split()[0].strip()
            if mname in ("NME", "NMA", "ACE"):
                isolated_caps.append(mname)
            in_moleculetype = False

    if isolated_caps:
        raise ValueError(
            f"FATAL: TopologyIntegrityError: Terminal cap(s) {isolated_caps} were exported as detached, "
            "independent moleculetype(s) in topol.top!"
        )


def _extract_dihedral_14_scaling(
    dtype: "DihedralType | DihedralTypeList",
) -> tuple[float, float]:
    """Extracts and validates positive (scnb, scee) 1-4 scaling factors from a dihedral type."""
    terms: list[DihedralType] = (
        list(dtype) if isinstance(dtype, Sequence) else [dtype]
    )
    scnb_vals: set[float] = set()
    scee_vals: set[float] = set()
    for dt in terms:
        scnb_f = float(dt.scnb)
        scee_f = float(dt.scee)
        if scnb_f <= 0.0 or scee_f <= 0.0:
            raise ValueError(
                f"FATAL: Non-positive 1-4 scaling factor (SCNB={scnb_f}, SCEE={scee_f}) in dihedral type {dt}!"
            )
        scnb_vals.add(round(scnb_f, 6))
        scee_vals.add(round(scee_f, 6))

    if len(scnb_vals) != 1 or len(scee_vals) != 1:
        raise ValueError(
            f"FATAL: Inconsistent 1-4 scaling factors within multi-term dihedral: SCNB={scnb_vals}, SCEE={scee_vals}!"
        )
    return next(iter(scnb_vals)), next(iter(scee_vals))


def _populate_explicit_14_adjusts(struct: "pmd.Structure") -> None:
    """
    Populates `struct.adjusts` and `struct.adjust_types` directly from active 1-4
    dihedrals (`not d.ignore_end and not d.improper`) using exact per-dihedral SCNB
    and SCEE scaling factors so ParmEd natively exports explicit 1-4 pairs (`gen-pairs = no`).
    """
    if struct.adjusts:
        return

    topo_mod = importlib.import_module("parmed.topologyobjects")
    nonbonded_exc_cls = topo_mod.NonbondedException
    nonbonded_exc_type_cls = topo_mod.NonbondedExceptionType

    seen_pairs: dict[tuple[int, int], tuple[float, float]] = {}
    exc_type_cache: dict[tuple[float, float, float], NonbondedExceptionType] = {}

    for d in struct.dihedrals:
        if d.ignore_end or d.improper or d.type is None:
            continue
        a1 = d.atom1
        a4 = d.atom4
        if a1 in a4.bond_partners or a1 in a4.angle_partners:
            continue

        scnb, scee = _extract_dihedral_14_scaling(d.type)
        i1 = int(a1.idx)
        i4 = int(a4.idx)
        pair_key = (i1, i4) if i1 < i4 else (i4, i1)

        if pair_key in seen_pairs:
            prev_scnb, prev_scee = seen_pairs[pair_key]
            if (
                abs(prev_scnb - scnb) > _SCALING_MATCH_TOL
                or abs(prev_scee - scee) > _SCALING_MATCH_TOL
            ):
                raise ValueError(
                    f"FATAL: Conflicting 1-4 scaling factors on atom pair {pair_key}: "
                    f"({prev_scnb}, {prev_scee}) vs ({scnb}, {scee})!"
                )
            continue

        seen_pairs[pair_key] = (scnb, scee)
        sig_comb = 0.5 * (float(a1.sigma_14) + float(a4.sigma_14))
        rmin_comb = sig_comb * SIGMA_TO_RMIN_FACTOR
        eps_comb = math.sqrt(float(a1.epsilon_14) * float(a4.epsilon_14)) / scnb
        chgscale = 1.0 / scee

        cache_key = (round(rmin_comb, 8), round(eps_comb, 8), round(chgscale, 8))
        if cache_key not in exc_type_cache:
            nbet = nonbonded_exc_type_cls(
                rmin_comb, eps_comb, chgscale, list=struct.adjust_types
            )
            struct.adjust_types.append(nbet)
            exc_type_cache[cache_key] = nbet

        struct.adjusts.append(nonbonded_exc_cls(a1, a4, exc_type_cache[cache_key]))


def _build_spectral_config(args: argparse.Namespace) -> SpectralHmrConfig:
    """Validates and constructs SpectralHmrConfig from explicit CLI arguments."""
    required_spectral = (
        ("dt_ps", args.dt_ps),
        ("temperature", args.temperature),
        ("hmr_mass", args.hmr_mass),
        ("hmr_min_h_mass", args.hmr_min_h_mass),
        ("hmr_heavy_mass_floor", args.hmr_heavy_mass_floor),
        ("hmr_rayleigh_c_tail", args.hmr_rayleigh_c_tail),
        ("hmr_lincs_theta_crit_deg", args.hmr_lincs_theta_crit_deg),
        ("hmr_resonance_margin", args.hmr_resonance_margin),
        ("hmr_alpha_max", args.hmr_alpha_max),
        ("hmr_alpha_ceiling", args.hmr_alpha_ceiling),
    )
    missing_flags = [name for name, val in required_spectral if val is None]
    if missing_flags:
        raise ValueError(
            f"FATAL: --hmr_mode spectral requires explicit CLI parameters: {missing_flags}!"
        )
    return SpectralHmrConfig(
        dt_ps=float(args.dt_ps),
        temperature_k=float(args.temperature),
        max_h_mass=float(args.hmr_mass),
        min_h_mass=float(args.hmr_min_h_mass),
        heavy_mass_floor=float(args.hmr_heavy_mass_floor),
        rayleigh_c_tail=float(args.hmr_rayleigh_c_tail),
        lincs_theta_crit_deg=float(args.hmr_lincs_theta_crit_deg),
        resonance_margin=float(args.hmr_resonance_margin),
        alpha_max=float(args.hmr_alpha_max),
        alpha_ceiling=float(args.hmr_alpha_ceiling),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Amber Topology to GROMACS via ParmEd"
    )
    parser.add_argument("--prmtop", required=True, help="Input Amber prmtop file")
    parser.add_argument("--inpcrd", default=None, help="Input Amber inpcrd file")
    parser.add_argument(
        "--out_top", default="topol.top", help="Output GROMACS top file"
    )
    parser.add_argument(
        "--out_gro", default="step3_input.gro", help="Output GROMACS gro file"
    )
    parser.add_argument(
        "--hmr", action="store_true", help="Enable Hydrogen Mass Repartitioning"
    )
    parser.add_argument(
        "--hmr_mode",
        choices=("spectral", "uniform"),
        default=None,
        help="HMR strategy: spectral (Two-Tier X-H SCHM-HMR) or uniform (classic ParmEd)",
    )
    parser.add_argument(
        "--hmr_mass",
        type=float,
        default=None,
        help="Target hydrogen mass (uniform) or upper cap m_H_max (spectral) in Da",
    )
    parser.add_argument(
        "--dt_ps", type=float, default=None, help="Target production timestep in ps"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Target simulation temperature in K",
    )
    parser.add_argument(
        "--hmr_min_h_mass",
        type=float,
        default=None,
        help="Minimum H mass lower bound in Da",
    )
    parser.add_argument(
        "--hmr_heavy_mass_floor",
        type=float,
        default=None,
        help="Minimum heavy-atom mass floor in Da",
    )
    parser.add_argument(
        "--hmr_rayleigh_c_tail",
        type=float,
        default=None,
        help="2D Rayleigh tail sigma for LINCS",
    )
    parser.add_argument(
        "--hmr_lincs_theta_crit_deg",
        type=float,
        default=None,
        help="Critical 1-step H rotation in deg",
    )
    parser.add_argument(
        "--hmr_resonance_margin",
        type=float,
        default=None,
        help="Minimum clearance |alpha - sqrt(2)|",
    )
    parser.add_argument(
        "--hmr_alpha_max",
        type=float,
        default=None,
        help="Tier-1 upper ceiling on omega_max * dt",
    )
    parser.add_argument(
        "--hmr_alpha_ceiling",
        type=float,
        default=None,
        help="Tier-2 band-gap ceiling on omega_max * dt",
    )
    parser.add_argument(
        "--hmr_report", default=None, help="Optional JSON path for HMR audit report"
    )
    args = parser.parse_args()

    pmd_mod = importlib.import_module("parmed")
    struct = (
        pmd_mod.load_file(args.prmtop, args.inpcrd)
        if args.inpcrd
        else pmd_mod.load_file(args.prmtop)
    )
    _assign_atomic_numbers(struct)
    _verify_update_groups_contiguity(struct)

    report_payload: dict[str, JsonVal] = {
        "mode": "disabled",
        "overall_status": "HMR_DISABLED",
    }
    if args.inpcrd:
        if args.hmr:
            if args.hmr_mode is None:
                raise ValueError(
                    "FATAL: --hmr requires explicit --hmr_mode ('spectral' or 'uniform')!"
                )
            if args.hmr_mode == "spectral":
                spec_cfg = _build_spectral_config(args)
                report_payload = apply_spectral_hmr(struct, spec_cfg)
            else:
                _apply_and_verify_hmr(struct, args.hmr_mass)
                report_payload = {
                    "mode": "uniform",
                    "overall_status": "UNIFORM_APPLIED",
                    "hmr_mass": float(args.hmr_mass),
                }
        if args.hmr_report is not None:
            write_hmr_report(Path(args.hmr_report), report_payload)
        _verify_and_neutralize_charges(struct)

    _populate_explicit_14_adjusts(struct)
    struct.save(args.out_top, format="gromacs", overwrite=True)
    topol_text = Path(args.out_top).read_text(encoding="utf-8", errors="ignore")
    _verify_no_detached_caps(topol_text)

    if args.inpcrd:
        if struct.box is None or any(float(x) <= 0.0 for x in struct.box[:3]):
            raise ValueError(
                f"FATAL: Periodic box vectors are missing or non-positive in {args.prmtop}: {struct.box}!"
            )
        struct.save(args.out_gro, overwrite=True)


if __name__ == "__main__":
    main()
