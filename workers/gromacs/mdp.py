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
    prod_restraints_fc: str,
) -> None:
    """Generates system-specific GROMACS MDP files and `protocol.txt` playlist."""
    tpl_dir = templates_dir.resolve()
    out_dir = outdir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for fname in os.listdir(out_dir):
        if fname.endswith(".mdp"):
            (out_dir / fname).unlink()
    for stale_list in ("protocol.txt", "stages_list.txt"):
        (out_dir / stale_list).unlink(missing_ok=True)

    is_mem = is_membrane
    temp = temperature
    dt_prod = float(dt_ps)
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

    em_content = em_tpl.replace("{DEFINE}", "-DPOSRES -DPOSRES_LIG").replace(
        "{DISPCORR}", disp_corr
    )
    (out_dir / "em.mdp").write_text(em_content, encoding="utf-8")

    nvt_content = (
        nvt_tpl.replace("{DEFINE}", "-DPOSRES -DPOSRES_LIG")
        .replace("{TC_GRPS}", "PROT_LIG SOL_ION")
        .replace("{TEMP}", str(temp))
        .replace("{DISPCORR}", disp_corr)
        .replace("{LINCS_ORDER}", lincs_order_str)
        .replace("{LINCS_ITER}", lincs_iter_str)
    )
    (out_dir / "nvt.mdp").write_text(nvt_content, encoding="utf-8")

    relax_steps = "500000" if is_mem else "100000"
    equil_ps = 1000.0 if is_mem else 800.0

    npt_relax = (
        npt_tpl.replace("{DEFINE}", "-DPOSRES_250 -DPOSRES_LIG_250")
        .replace("{DT}", "0.002")
        .replace("{NSTEPS}", relax_steps)
        .replace("{TC_GRPS}", "PROT_LIG SOL_ION")
        .replace("{TEMP}", str(temp))
        .replace("{PCOUPL}", "C-rescale")
        .replace("{PCOUPL_TYPE}", pcoupl_type)
        .replace("{TAU_P}", "2.0")
        .replace("{REF_P}", ref_p)
        .replace("{COMPRESSIBILITY}", compressibility)
        .replace("{DISPCORR}", disp_corr)
        .replace("{LINCS_ORDER}", lincs_order_str)
        .replace("{LINCS_ITER}", lincs_iter_str)
    )
    (out_dir / "npt_relax.mdp").write_text(npt_relax, encoding="utf-8")

    npt_equil_steps = int(round(equil_ps / dt_prod))
    npt_equil = (
        npt_tpl.replace("{DEFINE}", "-DPOSRES_50 -DPOSRES_LIG_50")
        .replace("{DT}", str(dt_ps))
        .replace("{NSTEPS}", str(npt_equil_steps))
        .replace("{TC_GRPS}", "PROT_LIG SOL_ION")
        .replace("{TEMP}", str(temp))
        .replace("{PCOUPL}", "Parrinello-Rahman")
        .replace("{PCOUPL_TYPE}", pcoupl_type)
        .replace("{TAU_P}", str(tau_p))
        .replace("{REF_P}", ref_p)
        .replace("{COMPRESSIBILITY}", compressibility)
        .replace("{DISPCORR}", disp_corr)
        .replace("{LINCS_ORDER}", lincs_order_str)
        .replace("{LINCS_ITER}", lincs_iter_str)
    )
    (out_dir / "npt_equil.mdp").write_text(npt_equil, encoding="utf-8")

    playlist = [
        "minim,em.mdp",
        "eq,nvt.mdp",
        "eq,npt_relax.mdp",
        "eq,npt_equil.mdp",
    ]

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
    parser.add_argument("--prod_restraints_fc", default="")
    args = parser.parse_args()

    is_mem = str(args.is_membrane).lower() in ("true", "1", "yes")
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
        prod_restraints_fc=str(args.prod_restraints_fc),
    )


if __name__ == "__main__":
    main()
