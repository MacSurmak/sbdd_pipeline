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
import os
from pathlib import Path


def generate_mdp_protocol(
    templates_dir: Path,
    outdir: Path,
    is_membrane: bool,
    temperature: float,
    chunk_ns: float,
    dt_ps: str,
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
    max_fc = sorted_forces[0]
    mid_fc = 500 if 500 in sorted_forces else max_fc

    is_mem = is_membrane
    temp = temperature
    dt_prod = float(dt_ps)
    nstlist_prod = "25" if dt_prod > 0.0025 else "40"
    lincs_order_str = str(lincs_order)
    lincs_iter_str = str(lincs_iter)

    pcoupl_type = "semiisotropic" if is_mem else "isotropic"
    ref_p = "1.0 1.0" if is_mem else "1.0"
    compressibility = (
        f"{compressibility_val} {compressibility_val}"
        if is_mem
        else compressibility_val
    )
    disp_corr = str(disp_corr_val).strip()

    em_tpl = (tpl_dir / "em.mdp").read_text(encoding="utf-8")
    nvt_tpl = (tpl_dir / "nvt.mdp").read_text(encoding="utf-8")
    npt_tpl = (tpl_dir / "npt.mdp").read_text(encoding="utf-8")
    prod_tpl = (tpl_dir / "prod.mdp").read_text(encoding="utf-8")

    playlist: list[str] = []

    # 1. Stage 1: Unconstrained Steepest Descent Minimization (relieves lipid/solvent contacts)
    em_steep = (
        em_tpl.replace("{DEFINE}", f"-DPOSRES_{max_fc} -DPOSRES_LIG_{max_fc}")
        .replace("{EMSTEP}", "0.005")
        .replace("{NSTEPS}", "50000")
        .replace("{DISPCORR}", disp_corr)
        .replace("{CONSTRAINTS}", "none")
        .replace("{LINCS_ORDER}", lincs_order_str)
        .replace("{LINCS_ITER}", lincs_iter_str)
    )
    (out_dir / "em_steep.mdp").write_text(em_steep, encoding="utf-8")
    playlist.append("minim,em_steep.mdp")

    # 2. Stage 2: Constrained Minimization with Free Sidechains (aligns X-H bonds to LINCS)
    em_lincs = (
        em_tpl.replace("{DEFINE}", f"-DPOSRES_BB_{mid_fc} -DPOSRES_LIG_{mid_fc}")
        .replace("{EMSTEP}", "0.001")
        .replace("{NSTEPS}", "20000")
        .replace("{DISPCORR}", disp_corr)
        .replace("{CONSTRAINTS}", "h-bonds")
        .replace("{LINCS_ORDER}", lincs_order_str)
        .replace("{LINCS_ITER}", lincs_iter_str)
    )
    (out_dir / "em_lincs.mdp").write_text(em_lincs, encoding="utf-8")
    playlist.append("minim,em_lincs.mdp")

    # 3. Stage 3: NVT Soft Heating at dt = 1 fs (50 ps)
    nvt_heat = (
        nvt_tpl.replace("{DEFINE}", f"-DPOSRES_{max_fc} -DPOSRES_LIG_{max_fc}")
        .replace("{DT}", "0.001")
        .replace("{NSTEPS}", "50000")
        .replace("{NSTLIST}", "40")
        .replace("{TC_GRPS}", "PROT_LIG SOL_ION")
        .replace("{TAU_T}", "0.2")
        .replace("{TEMP}", str(temp))
        .replace("{DISPCORR}", disp_corr)
        .replace("{LINCS_ORDER}", lincs_order_str)
        .replace("{LINCS_ITER}", lincs_iter_str)
        .replace("{CONTINUATION}", "no")
        .replace("{GEN_VEL}", "yes")
        .replace("{GEN_TEMP_BLOCK}", f"gen_temp                 = {temp}\ngen_seed                 = -1")
    )
    (out_dir / "nvt_heat.mdp").write_text(nvt_heat, encoding="utf-8")
    playlist.append("eq,nvt_heat.mdp")

    # 4. Stage 4: NVT Thermalization at dt = 2 fs (200 ps membrane / 100 ps water)
    nvt_therm_steps = "100000" if is_mem else "50000"
    nvt_therm = (
        nvt_tpl.replace("{DEFINE}", f"-DPOSRES_{max_fc} -DPOSRES_LIG_{max_fc}")
        .replace("{DT}", "0.002")
        .replace("{NSTEPS}", nvt_therm_steps)
        .replace("{NSTLIST}", "40")
        .replace("{TC_GRPS}", "PROT_LIG SOL_ION")
        .replace("{TAU_T}", "0.5")
        .replace("{TEMP}", str(temp))
        .replace("{DISPCORR}", disp_corr)
        .replace("{LINCS_ORDER}", lincs_order_str)
        .replace("{LINCS_ITER}", lincs_iter_str)
        .replace("{CONTINUATION}", "yes")
        .replace("{GEN_VEL}", "no")
        .replace("{GEN_TEMP_BLOCK}", "")
    )
    (out_dir / "nvt_therm.mdp").write_text(nvt_therm, encoding="utf-8")
    playlist.append("eq,nvt_therm.mdp")

    # 5. Multi-stage NPT Restraint Decay at dt = 2 fs across all configured restraint_forces
    for idx, fc in enumerate(sorted_forces):
        if idx == 0:
            stage_ps = 500.0 if is_mem else 200.0
            stage_tau_p = "2.0"
            stage_tau_t = "0.5"
        else:
            stage_ps = 200.0 if is_mem else 100.0
            stage_tau_p = str(tau_p)
            stage_tau_t = "1.0"

        stage_steps = str(int(round(stage_ps / 0.002)))
        # For fc >= 250 hold all protein heavy atoms; for fc < 250 release sidechains and hold only Backbone + Ligand
        define_macro = (
            f"-DPOSRES_{fc} -DPOSRES_LIG_{fc}"
            if fc >= 250
            else f"-DPOSRES_BB_{fc} -DPOSRES_LIG_{fc}"
        )
        stage_fname = f"npt_posres_{fc}.mdp"
        npt_stage = (
            npt_tpl.replace("{DEFINE}", define_macro)
            .replace("{DT}", "0.002")
            .replace("{NSTEPS}", stage_steps)
            .replace("{NSTLIST}", "40")
            .replace("{TC_GRPS}", "PROT_LIG SOL_ION")
            .replace("{TAU_T}", stage_tau_t)
            .replace("{TEMP}", str(temp))
            .replace("{PCOUPL}", "C-rescale")
            .replace("{PCOUPL_TYPE}", pcoupl_type)
            .replace("{TAU_P}", stage_tau_p)
            .replace("{REF_P}", ref_p)
            .replace("{COMPRESSIBILITY}", compressibility)
            .replace("{DISPCORR}", disp_corr)
            .replace("{LINCS_ORDER}", lincs_order_str)
            .replace("{LINCS_ITER}", lincs_iter_str)
        )
        (out_dir / stage_fname).write_text(npt_stage, encoding="utf-8")
        playlist.append(f"eq,{stage_fname}")

    # 6. Unrestrained NPT Relaxation at dt = 2 fs (250 ps membrane / 200 ps water)
    free_2fs_steps = "125000" if is_mem else "100000"
    npt_free_2fs = (
        npt_tpl.replace("{DEFINE}", "")
        .replace("{DT}", "0.002")
        .replace("{NSTEPS}", free_2fs_steps)
        .replace("{NSTLIST}", "40")
        .replace("{TC_GRPS}", "PROT_LIG SOL_ION")
        .replace("{TAU_T}", "1.0")
        .replace("{TEMP}", str(temp))
        .replace("{PCOUPL}", "C-rescale")
        .replace("{PCOUPL_TYPE}", pcoupl_type)
        .replace("{TAU_P}", str(tau_p))
        .replace("{REF_P}", ref_p)
        .replace("{COMPRESSIBILITY}", compressibility)
        .replace("{DISPCORR}", disp_corr)
        .replace("{LINCS_ORDER}", lincs_order_str)
        .replace("{LINCS_ITER}", lincs_iter_str)
    )
    (out_dir / "npt_free_2fs.mdp").write_text(npt_free_2fs, encoding="utf-8")
    playlist.append("eq,npt_free_2fs.mdp")

    # 7. Final Unrestrained NPT Equilibration at target dt_ps (500 ps membrane / 200 ps water)
    equil_ps = 500.0 if is_mem else 200.0
    npt_equil_steps = int(round(equil_ps / dt_prod))
    npt_equil = (
        npt_tpl.replace("{DEFINE}", "")
        .replace("{DT}", str(dt_ps))
        .replace("{NSTEPS}", str(npt_equil_steps))
        .replace("{NSTLIST}", nstlist_prod)
        .replace("{TC_GRPS}", "PROT_LIG SOL_ION")
        .replace("{TAU_T}", "1.0")
        .replace("{TEMP}", str(temp))
        .replace("{PCOUPL}", "C-rescale")
        .replace("{PCOUPL_TYPE}", pcoupl_type)
        .replace("{TAU_P}", str(tau_p))
        .replace("{REF_P}", ref_p)
        .replace("{COMPRESSIBILITY}", compressibility)
        .replace("{DISPCORR}", disp_corr)
        .replace("{LINCS_ORDER}", lincs_order_str)
        .replace("{LINCS_ITER}", lincs_iter_str)
    )
    (out_dir / "npt_equil.mdp").write_text(npt_equil, encoding="utf-8")
    playlist.append("eq,npt_equil.mdp")

    # 8. Production MD Template
    prod_steps = int(round((chunk_ns * 1000.0) / dt_prod))
    nstxout = max(1, min(int(round(10.0 / dt_prod)), prod_steps // 10))
    nstenergy = max(1, min(int(round(2.0 / dt_prod)), prod_steps // 10))

    prod_define = ""
    if prod_restraints_fc and float(prod_restraints_fc) > 0:
        prod_define = f"define                   = -DPOSRES_PROD_{int(float(prod_restraints_fc))}"

    prod_content = (
        prod_tpl.replace("{DEFINE}", prod_define)
        .replace("{DT}", str(dt_ps))
        .replace("{NSTEPS}", str(prod_steps))
        .replace("{NSTXOUT}", str(nstxout))
        .replace("{NSTENERGY}", str(nstenergy))
        .replace("{NSTLIST}", nstlist_prod)
        .replace("{TC_GRPS}", "PROT_LIG SOL_ION")
        .replace("{TEMP}", str(temp))
        .replace("{PCOUPL_TYPE}", pcoupl_type)
        .replace("{TAU_P}", str(tau_p))
        .replace("{REF_P}", ref_p)
        .replace("{COMPRESSIBILITY}", compressibility)
        .replace("{DISPCORR}", disp_corr)
        .replace("{LINCS_ORDER}", lincs_order_str)
        .replace("{LINCS_ITER}", lincs_iter_str)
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
