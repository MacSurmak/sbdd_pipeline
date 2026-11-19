#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.gromacs.mdp
=========================================================================================
ARCHITECTURAL ROLE:
  Generates system-specific GROMACS `.mdp` parameter files (`em.mdp`, `nvt.mdp`,
  `npt_relax.mdp`, `npt_equil.mdp`, `prod.mdp`) and the equilibration playlist
  (`protocol.txt`) from canonical archetype templates in `assets/mdp/`.
=========================================================================================
"""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re


@dataclass(frozen=True)
class MdpCommonParams:
    temp_str: str
    nstlist: str
    verlet_tol: str
    tau_t: str
    tau_p: str
    pcoupl_type: str
    ref_p: str
    compressibility: str
    disp_corr: str
    lincs_order: str
    lincs_iter: str


def _render_em_stage(
    em_tpl: str,
    define_macro: str,
    emstep: str,
    nsteps: str,
    constraints: str,
    common: MdpCommonParams,
) -> str:
    return (
        em_tpl.replace("{DEFINE}", define_macro)
        .replace("{EMSTEP}", emstep)
        .replace("{NSTEPS}", nsteps)
        .replace("{DISPCORR}", common.disp_corr)
        .replace("{CONSTRAINTS}", constraints)
        .replace("{LINCS_ORDER}", common.lincs_order)
        .replace("{LINCS_ITER}", common.lincs_iter)
    )


def _render_nvt_stage(
    nvt_tpl: str,
    define_macro: str,
    dt_str: str,
    nsteps: str,
    tau_t: str,
    continuation: str,
    gen_vel: str,
    gen_temp_block: str,
    common: MdpCommonParams,
) -> str:
    return (
        nvt_tpl.replace("{DEFINE}", define_macro)
        .replace("{DT}", dt_str)
        .replace("{NSTEPS}", nsteps)
        .replace("{NSTLIST}", common.nstlist)
        .replace("{VERLET_BUFFER_TOL}", common.verlet_tol)
        .replace("{TC_GRPS}", "PROT_LIG SOL_ION")
        .replace("{TAU_T}", tau_t)
        .replace("{TEMP}", common.temp_str)
        .replace("{DISPCORR}", common.disp_corr)
        .replace("{LINCS_ORDER}", common.lincs_order)
        .replace("{LINCS_ITER}", common.lincs_iter)
        .replace("{CONTINUATION}", continuation)
        .replace("{GEN_VEL}", gen_vel)
        .replace("{GEN_TEMP_BLOCK}", gen_temp_block)
    )


def _render_npt_stage(
    npt_tpl: str,
    define_macro: str,
    dt_str: str,
    nsteps: str,
    tau_t: str,
    tau_p: str,
    refcoord: str,
    common: MdpCommonParams,
) -> str:
    return (
        npt_tpl.replace("{DEFINE}", define_macro)
        .replace("{DT}", dt_str)
        .replace("{NSTEPS}", nsteps)
        .replace("{NSTLIST}", common.nstlist)
        .replace("{VERLET_BUFFER_TOL}", common.verlet_tol)
        .replace("{TC_GRPS}", "PROT_LIG SOL_ION")
        .replace("{TAU_T}", tau_t)
        .replace("{TEMP}", common.temp_str)
        .replace("{PCOUPL}", "C-rescale")
        .replace("{PCOUPL_TYPE}", common.pcoupl_type)
        .replace("{TAU_P}", tau_p)
        .replace("{REF_P}", common.ref_p)
        .replace("{COMPRESSIBILITY}", common.compressibility)
        .replace("{REFCOORD_SCALING}", refcoord)
        .replace("{DISPCORR}", common.disp_corr)
        .replace("{LINCS_ORDER}", common.lincs_order)
        .replace("{LINCS_ITER}", common.lincs_iter)
    )


def generate_mdp_protocol(
    templates_dir: Path,
    outdir: Path,
    is_membrane: bool,
    temperature: float,
    chunk_ns: float,
    dt_ps: str,
    nstlist: int,
    verlet_buffer_tol: str,
    tau_t: str,
    compressibility_val: str,
    tau_p: str,
    disp_corr_val: str,
    lincs_order: int,
    lincs_iter: int,
    restraint_forces: list[int],
    prod_restraints_fc: str,
) -> None:
    """
    Generates the multi-stage GROMACS MDP protocol suite (`em_steep -> em_lincs ->
    nvt_heat -> nvt_therm -> npt_posres_<fc>... -> npt_free_2fs -> npt_equil -> prod`)
    and `protocol.txt` playlist.
    """
    tpl_dir = templates_dir.resolve()
    out_dir = outdir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for fname in os.listdir(out_dir):
        if fname.endswith(".mdp"):
            (out_dir / fname).unlink()
    for stale_list in ("protocol.txt", "stages_list.txt"):
        (out_dir / stale_list).unlink(missing_ok=True)

    sorted_forces = sorted(list({int(x) for x in restraint_forces}), reverse=True)
    if not sorted_forces:
        raise ValueError("FATAL: restraint_forces cannot be empty!")
    if nstlist <= 0:
        raise ValueError(f"FATAL: nstlist must be a positive integer, got: {nstlist}")
    max_fc = sorted_forces[0]
    mid_fc = 500 if 500 in sorted_forces else max_fc

    dt_prod = float(dt_ps)
    common = MdpCommonParams(
        temp_str=str(temperature),
        nstlist=str(nstlist),
        verlet_tol=str(verlet_buffer_tol).strip(),
        tau_t=str(tau_t).strip(),
        tau_p=str(tau_p).strip(),
        pcoupl_type="semiisotropic" if is_membrane else "isotropic",
        ref_p="1.0 1.0" if is_membrane else "1.0",
        compressibility=(
            f"{compressibility_val} {compressibility_val}"
            if is_membrane
            else compressibility_val
        ),
        disp_corr=str(disp_corr_val).strip(),
        lincs_order=str(lincs_order),
        lincs_iter=str(lincs_iter),
    )

    em_tpl = (tpl_dir / "em.mdp").read_text(encoding="utf-8")
    nvt_tpl = (tpl_dir / "nvt.mdp").read_text(encoding="utf-8")
    npt_tpl = (tpl_dir / "npt.mdp").read_text(encoding="utf-8")
    prod_tpl = (tpl_dir / "prod.mdp").read_text(encoding="utf-8")

    playlist: list[str] = ["minim,em_steep.mdp", "minim,em_lincs.mdp", "eq,nvt_heat.mdp"]

    (out_dir / "em_steep.mdp").write_text(
        _render_em_stage(
            em_tpl, f"-DPOSRES_{max_fc} -DPOSRES_LIG_{max_fc}", "0.005", "50000", "none", common
        ),
        encoding="utf-8",
    )
    (out_dir / "em_lincs.mdp").write_text(
        _render_em_stage(
            em_tpl, f"-DPOSRES_BB_{mid_fc} -DPOSRES_LIG_{mid_fc}", "0.001", "20000", "h-bonds", common
        ),
        encoding="utf-8",
    )

    (out_dir / "nvt_heat.mdp").write_text(
        _render_nvt_stage(
            nvt_tpl,
            f"-DPOSRES_{max_fc} -DPOSRES_LIG_{max_fc}",
            "0.001",
            "50000",
            "0.2",
            "no",
            "yes",
            f"gen_temp                 = {temperature}\ngen_seed                 = -1",
            common,
        ),
        encoding="utf-8",
    )
    (out_dir / "nvt_therm.mdp").write_text(
        _render_nvt_stage(
            nvt_tpl,
            f"-DPOSRES_{max_fc} -DPOSRES_LIG_{max_fc}",
            "0.002",
            "100000" if is_membrane else "50000",
            "0.5",
            "yes",
            "no",
            "",
            common,
        ),
        encoding="utf-8",
    )
    playlist.append("eq,nvt_therm.mdp")

    for idx, fc in enumerate(sorted_forces):
        stage_ps = (500.0 if is_membrane else 200.0) if idx == 0 else (200.0 if is_membrane else 100.0)
        stage_tau_p = "2.0" if idx == 0 else common.tau_p
        stage_tau_t = "0.5" if idx == 0 else common.tau_t
        define_macro = (
            f"-DPOSRES_{fc} -DPOSRES_LIG_{fc}"
            if fc >= 250
            else f"-DPOSRES_BB_{fc} -DPOSRES_LIG_{fc}"
        )
        stage_fname = f"npt_posres_{fc}.mdp"
        (out_dir / stage_fname).write_text(
            _render_npt_stage(
                npt_tpl,
                define_macro,
                "0.002",
                str(int(round(stage_ps / 0.002))),
                stage_tau_t,
                stage_tau_p,
                "com",
                common,
            ),
            encoding="utf-8",
        )
        playlist.append(f"eq,{stage_fname}")

    (out_dir / "npt_free_2fs.mdp").write_text(
        _render_npt_stage(
            npt_tpl,
            "",
            "0.002",
            "125000" if is_membrane else "100000",
            common.tau_t,
            common.tau_p,
            "no",
            common,
        ),
        encoding="utf-8",
    )
    playlist.append("eq,npt_free_2fs.mdp")

    equil_ps = 500.0 if is_membrane else 200.0
    (out_dir / "npt_equil.mdp").write_text(
        _render_npt_stage(
            npt_tpl,
            "",
            str(dt_ps),
            str(int(round(equil_ps / dt_prod))),
            common.tau_t,
            common.tau_p,
            "no",
            common,
        ),
        encoding="utf-8",
    )
    playlist.append("eq,npt_equil.mdp")

    calc_match = re.search(r"(?m)^\s*nstcalcenergy\s*=\s*(\d+)", prod_tpl)
    if not calc_match:
        raise ValueError(
            f"FATAL: Missing 'nstcalcenergy' directive in production template: {tpl_dir / 'prod.mdp'}"
        )
    nstcalc = int(calc_match.group(1))
    if nstcalc <= 0:
        raise ValueError(f"FATAL: Invalid non-positive nstcalcenergy={nstcalc}!")

    prod_steps = int(round((chunk_ns * 1000.0) / dt_prod))
    nstxout = max(1, min(int(round(10.0 / dt_prod)), max(1, prod_steps // 10)))
    raw_nstenergy = max(
        nstcalc, min(int(round(2.0 / dt_prod)), max(nstcalc, prod_steps // 10))
    )
    nstenergy = max(nstcalc, int(round(raw_nstenergy / nstcalc)) * nstcalc)

    prod_define = ""
    prod_refcoord = "no"
    if prod_restraints_fc and float(prod_restraints_fc) > 0:
        prod_define = f"define                   = -DPOSRES_PROD_{int(float(prod_restraints_fc))}"
        prod_refcoord = "com"

    prod_content = (
        prod_tpl.replace("{DEFINE}", prod_define)
        .replace("{DT}", str(dt_ps))
        .replace("{NSTEPS}", str(prod_steps))
        .replace("{NSTXOUT}", str(nstxout))
        .replace("{NSTENERGY}", str(nstenergy))
        .replace("{NSTLIST}", common.nstlist)
        .replace("{VERLET_BUFFER_TOL}", common.verlet_tol)
        .replace("{TC_GRPS}", "PROT_LIG SOL_ION")
        .replace("{TAU_T}", common.tau_t)
        .replace("{TEMP}", common.temp_str)
        .replace("{PCOUPL_TYPE}", common.pcoupl_type)
        .replace("{TAU_P}", common.tau_p)
        .replace("{REF_P}", common.ref_p)
        .replace("{COMPRESSIBILITY}", common.compressibility)
        .replace("{REFCOORD_SCALING}", prod_refcoord)
        .replace("{DISPCORR}", common.disp_corr)
        .replace("{LINCS_ORDER}", common.lincs_order)
        .replace("{LINCS_ITER}", common.lincs_iter)
    )
    (out_dir / "prod.mdp").write_text(prod_content, encoding="utf-8")
    (out_dir / "protocol.txt").write_text("\n".join(playlist) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate pure, system-specific GROMACS MDP protocol suite"
    )
    parser.add_argument("--templates_dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--is_membrane", required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--chunk_ns", type=float, required=True)
    parser.add_argument("--dt_ps", required=True)
    parser.add_argument("--nstlist", type=int, required=True)
    parser.add_argument("--verlet_buffer_tol", required=True)
    parser.add_argument("--tau_t", required=True)
    parser.add_argument("--compressibility", required=True)
    parser.add_argument("--tau_p", required=True)
    parser.add_argument("--disp_corr", required=True)
    parser.add_argument("--lincs_order", type=int, required=True)
    parser.add_argument("--lincs_iter", type=int, required=True)
    parser.add_argument("--restraint_forces", required=True)
    parser.add_argument("--prod_restraints_fc", default="")
    args = parser.parse_args()

    is_mem = str(args.is_membrane).lower() in ("true", "1", "yes")
    forces_list = [
        int(float(x.strip()))
        for x in str(args.restraint_forces).split(",")
        if x.strip()
    ]
    generate_mdp_protocol(
        templates_dir=Path(args.templates_dir),
        outdir=Path(args.outdir),
        is_membrane=is_mem,
        temperature=float(args.temperature),
        chunk_ns=float(args.chunk_ns),
        dt_ps=str(args.dt_ps),
        nstlist=int(args.nstlist),
        verlet_buffer_tol=str(args.verlet_buffer_tol),
        tau_t=str(args.tau_t),
        compressibility_val=str(args.compressibility),
        tau_p=str(args.tau_p),
        disp_corr_val=str(args.disp_corr),
        lincs_order=int(args.lincs_order),
        lincs_iter=int(args.lincs_iter),
        restraint_forces=forces_list,
        prod_restraints_fc=str(args.prod_restraints_fc),
    )


if __name__ == "__main__":
    main()
