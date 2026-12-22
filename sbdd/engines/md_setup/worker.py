"""Node-local MD system assembly worker mirroring the legacy setup_md_system + publish DAG."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import sys
from typing import Final

from sbdd.domain.errors import OrchestrationError
from sbdd.orchestration.contracts import CommandSpec
from sbdd.orchestration.runner import ProcessRunner

_STEP_TIMEOUT_S: Final[int] = 14400
_DECLASH_TIMEOUT_S: Final[int] = 7200
_PARMED_TIMEOUT_S: Final[int] = 3600


@dataclass(frozen=True, slots=True)
class MdSetupWorkerRequest:
    """Validated inputs and physics parameters for building one solvated/membrane MD system."""

    system_id: str
    rec_pdb: Path
    lig_sdf: Path | None
    lig_template_sdf: Path | None
    lig_resname: str | None
    ion_sdfs: tuple[Path, ...]
    ion_resnames: tuple[str, ...]
    cofactor_sdfs: tuple[Path, ...]
    cofactor_template_sdfs: tuple[Path, ...]
    cofactor_resnames: tuple[str, ...]
    mol2_paths: tuple[Path, ...]
    frcmod_paths: tuple[Path, ...]
    water_leaprc: str
    water_box: str
    box_type: str
    box_padding: float
    ss_cutoff: float
    salt_conc: float
    protein_ff: str
    gaff_ff: str
    lipid_ff: str
    membrane: bool
    upper_lipids: str | None
    upper_ratio: str | None
    lower_lipids: str | None
    lower_ratio: str | None
    lipid_padding: float
    mem_box_padding: float
    packmol_nloop: int
    packmol_nloop_all: int
    hmr: bool
    hmr_mode: str
    hmr_mass: float
    hmr_min_h_mass: float
    hmr_heavy_mass_floor: float
    hmr_rayleigh_c_tail: float
    hmr_lincs_theta_crit_deg: float
    hmr_resonance_margin: float
    hmr_alpha_max: float
    hmr_alpha_ceiling: float
    dt_ps: float
    temperature_k: float
    declash_cutoff: float
    declash_niter: int
    declash_damping: float
    declash_max_move: float
    declash_jitter: float
    declash_tol: float
    restraints_fc: str
    prod_restraints_fc: float
    prod_restraints_group: str
    gromacs_bin: str
    out_meta: str


def _run_module_step(
    runner: ProcessRunner,
    *,
    python_bin: str,
    module_name: str,
    args: list[str],
    work_dir: Path,
    timeout_seconds: int,
    step_label: str,
) -> None:
    spec = CommandSpec(
        argv=(python_bin, "-m", module_name, *args),
        timeout_seconds=timeout_seconds,
    )
    res = runner.run(spec, cwd=work_dir)
    if res.returncode != 0:
        raise OrchestrationError(
            f"MD setup step '{step_label}' failed (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )


def _require_nonempty(path: Path, label: str) -> Path:
    if not path.is_file() or path.stat().st_size == 0:
        raise OrchestrationError(f"Expected non-empty {label} at {path}")
    return path


def _build_complex_assembler_args(req: MdSetupWorkerRequest) -> list[str]:
    args: list[str] = [
        "--rec_pdb",
        str(req.rec_pdb),
        "--ss_cutoff",
        str(req.ss_cutoff),
        "--out_pdb",
        "complex_dry.pdb",
    ]
    if req.lig_sdf is not None:
        args.extend(["--lig_sdf", str(req.lig_sdf)])
        if req.lig_resname:
            args.extend(["--lig_resname", req.lig_resname])
    if req.lig_template_sdf is not None:
        args.extend(["--lig_template_sdf", str(req.lig_template_sdf)])
    if req.ion_sdfs:
        args.append("--ion_sdfs")
        args.extend(str(p) for p in req.ion_sdfs)
    if req.ion_resnames:
        args.append("--ion_resnames")
        args.extend(req.ion_resnames)
    if req.cofactor_sdfs:
        args.append("--cofactor_sdfs")
        args.extend(str(p) for p in req.cofactor_sdfs)
    if req.cofactor_template_sdfs:
        args.append("--cofactor_template_sdfs")
        args.extend(str(p) for p in req.cofactor_template_sdfs)
    if req.cofactor_resnames:
        args.append("--cofactor_resnames")
        args.extend(req.cofactor_resnames)
    return args


def _build_tleap_common_args(req: MdSetupWorkerRequest, pdb_path: Path) -> list[str]:
    args: list[str] = [
        "--complex_pdb",
        str(pdb_path),
        "--water_leaprc",
        req.water_leaprc,
        "--ss_cutoff",
        str(req.ss_cutoff),
        "--protein_ff",
        req.protein_ff,
        "--gaff_ff",
        req.gaff_ff,
        "--lipid_ff",
        req.lipid_ff,
    ]
    if req.mol2_paths:
        args.append("--mol2s")
        args.extend(str(p) for p in req.mol2_paths)
    if req.frcmod_paths:
        args.append("--frcmods")
        args.extend(str(p) for p in req.frcmod_paths)
    return args


def _build_parmed_args(req: MdSetupWorkerRequest) -> list[str]:
    args: list[str] = [
        "--prmtop",
        "complex.prmtop",
        "--inpcrd",
        "complex.inpcrd",
        "--hmr_report",
        "spectral_hmr_report.json",
    ]
    if req.hmr:
        args.extend(
            [
                "--hmr",
                "--hmr_mode",
                req.hmr_mode,
                "--hmr_mass",
                str(req.hmr_mass),
                "--hmr_min_h_mass",
                str(req.hmr_min_h_mass),
                "--hmr_heavy_mass_floor",
                str(req.hmr_heavy_mass_floor),
                "--hmr_rayleigh_c_tail",
                str(req.hmr_rayleigh_c_tail),
                "--hmr_lincs_theta_crit_deg",
                str(req.hmr_lincs_theta_crit_deg),
                "--hmr_resonance_margin",
                str(req.hmr_resonance_margin),
                "--hmr_alpha_max",
                str(req.hmr_alpha_max),
                "--hmr_alpha_ceiling",
                str(req.hmr_alpha_ceiling),
                "--dt_ps",
                str(req.dt_ps),
                "--temperature",
                str(req.temperature_k),
            ]
        )
    return args


def _run_packmol_stage(
    runner: ProcessRunner,
    req: MdSetupWorkerRequest,
    *,
    python_bin: str,
    work_dir: Path,
) -> Path:
    if (
        not req.upper_lipids
        or not req.upper_ratio
        or not req.lower_lipids
        or not req.lower_ratio
    ):
        raise OrchestrationError(
            f"Membrane system '{req.system_id}' requires upper/lower lipid compositions and ratios."
        )
    _run_module_step(
        runner,
        python_bin=python_bin,
        module_name="sbdd.engines.membrane.packmol",
        args=[
            "--pdb",
            "complex_dry.pdb",
            "--upper_lipids",
            req.upper_lipids,
            "--upper_ratio",
            req.upper_ratio,
            "--lower_lipids",
            req.lower_lipids,
            "--lower_ratio",
            req.lower_ratio,
            "--lipid_pad",
            str(req.lipid_padding),
            "--wat_pad",
            str(req.mem_box_padding),
            "--nloop",
            str(req.packmol_nloop),
            "--nloop_all",
            str(req.packmol_nloop_all),
            "--salt_conc",
            str(req.salt_conc),
            "--out_id",
            req.system_id,
        ],
        work_dir=work_dir,
        timeout_seconds=_STEP_TIMEOUT_S,
        step_label="packmol_memgen",
    )
    return _require_nonempty(
        work_dir / f"{req.system_id}_mem_complex.pdb", "membrane complex PDB"
    )


def _run_declash_stage(
    runner: ProcessRunner,
    req: MdSetupWorkerRequest,
    *,
    python_bin: str,
    work_dir: Path,
) -> Path:
    declashed_name = f"{req.system_id}_declashed.gro"
    args: list[str] = [
        "-f",
        "step3_input.gro",
        "-p",
        "topol.top",
        "--dry-top",
        "complex_dry.prmtop",
        "-o",
        declashed_name,
        "--fix-moltype",
        "system1",
    ]
    if req.lig_resname:
        args.extend(["--fix-moltype", req.lig_resname])
    args.extend(
        [
            "--no-heavy-only",
            "--cutoff",
            str(req.declash_cutoff),
            "--niter",
            str(req.declash_niter),
            "--damping",
            str(req.declash_damping),
            "--max-move",
            str(req.declash_max_move),
            "--jitter",
            str(req.declash_jitter),
            "--tolerance",
            str(req.declash_tol),
            "--report",
            "declash_report.txt",
        ]
    )
    _run_module_step(
        runner,
        python_bin=python_bin,
        module_name="sbdd.domain.declash.pbc_declash",
        args=args,
        work_dir=work_dir,
        timeout_seconds=_DECLASH_TIMEOUT_S,
        step_label="pbc_declash",
    )
    return _require_nonempty(work_dir / declashed_name, "declashed GRO")


def _publish_final_deliverables(
    runner: ProcessRunner,
    req: MdSetupWorkerRequest,
    *,
    final_gro: Path,
    python_bin: str,
    work_dir: Path,
) -> Path:
    pub_gro = work_dir / f"{req.system_id}_step3.gro"
    pub_top = work_dir / f"{req.system_id}_topol.top"
    pub_ndx = work_dir / f"{req.system_id}_index.ndx"
    pub_dry_prmtop = work_dir / f"{req.system_id}_complex_dry.prmtop"
    pub_dry_top = work_dir / f"{req.system_id}_complex_dry.top"
    pub_hmr = work_dir / f"{req.system_id}_spectral_hmr_report.json"

    shutil.copy2(final_gro, pub_gro)
    shutil.copy2(_require_nonempty(work_dir / "topol.top", "topol.top"), pub_top)
    shutil.copy2(_require_nonempty(work_dir / "index.ndx", "index.ndx"), pub_ndx)
    shutil.copy2(
        _require_nonempty(work_dir / "complex_dry.prmtop", "complex_dry.prmtop"),
        pub_dry_prmtop,
    )
    shutil.copy2(
        _require_nonempty(work_dir / "spectral_hmr_report.json", "spectral_hmr_report.json"),
        pub_hmr,
    )

    _run_module_step(
        runner,
        python_bin=python_bin,
        module_name="sbdd.engines.amber.parmed_gmx",
        args=[
            "--prmtop",
            str(pub_dry_prmtop.name),
            "--out_top",
            str(pub_dry_top.name),
        ],
        work_dir=work_dir,
        timeout_seconds=_PARMED_TIMEOUT_S,
        step_label="parmed_dry_top",
    )
    _require_nonempty(pub_dry_top, "dry GROMACS topology")

    posre_files = sorted(
        p.name
        for p in work_dir.iterdir()
        if p.is_file() and p.name.startswith("posre_") and p.suffix == ".itp"
    )
    meta_path = work_dir / req.out_meta
    meta_payload = {
        "system_id": req.system_id,
        "membrane": req.membrane,
        "hmr_enabled": req.hmr,
        "hmr_mode": req.hmr_mode,
        "declashed": req.membrane,
        "gro_filename": pub_gro.name,
        "top_filename": pub_top.name,
        "ndx_filename": pub_ndx.name,
        "dry_prmtop_filename": pub_dry_prmtop.name,
        "dry_top_filename": pub_dry_top.name,
        "hmr_report_filename": pub_hmr.name,
        "posre_filenames": posre_files,
        "restraints_fc": req.restraints_fc,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return meta_path


def run_md_setup_pipeline(
    req: MdSetupWorkerRequest,
    *,
    work_dir: Path,
    python_bin: str | None = None,
    runner: ProcessRunner | None = None,
) -> Path:
    """Runs the complete 8-stage MD system assembly DAG inside `work_dir`."""
    resolved_python = python_bin if python_bin else sys.executable
    proc_runner = runner if runner is not None else ProcessRunner()
    work_dir.mkdir(parents=True, exist_ok=True)

    _run_module_step(
        proc_runner,
        python_bin=resolved_python,
        module_name="sbdd.engines.amber.complex_assembler",
        args=_build_complex_assembler_args(req),
        work_dir=work_dir,
        timeout_seconds=_PARMED_TIMEOUT_S,
        step_label="complex_assembler",
    )
    complex_dry_pdb = _require_nonempty(work_dir / "complex_dry.pdb", "complex_dry.pdb")

    _run_module_step(
        proc_runner,
        python_bin=resolved_python,
        module_name="sbdd.engines.amber.tleap",
        args=["tleap_dry", *_build_tleap_common_args(req, complex_dry_pdb)],
        work_dir=work_dir,
        timeout_seconds=_PARMED_TIMEOUT_S,
        step_label="tleap_dry",
    )
    _require_nonempty(work_dir / "complex_dry.prmtop", "complex_dry.prmtop")

    tleap_input_pdb = (
        _run_packmol_stage(proc_runner, req, python_bin=resolved_python, work_dir=work_dir)
        if req.membrane
        else complex_dry_pdb
    )

    tleap_args = [
        "tleap",
        *_build_tleap_common_args(req, tleap_input_pdb),
        "--water_box",
        req.water_box,
        "--box_type",
        req.box_type,
        "--box_padding",
        str(req.box_padding),
        "--salt_conc",
        str(req.salt_conc),
    ]
    if req.membrane:
        tleap_args.append("--membrane")
    _run_module_step(
        proc_runner,
        python_bin=resolved_python,
        module_name="sbdd.engines.amber.tleap",
        args=tleap_args,
        work_dir=work_dir,
        timeout_seconds=_STEP_TIMEOUT_S,
        step_label="tleap_solvate",
    )
    _require_nonempty(work_dir / "complex.prmtop", "complex.prmtop")
    _require_nonempty(work_dir / "complex.inpcrd", "complex.inpcrd")

    _run_module_step(
        proc_runner,
        python_bin=resolved_python,
        module_name="sbdd.engines.amber.parmed_gmx",
        args=_build_parmed_args(req),
        work_dir=work_dir,
        timeout_seconds=_PARMED_TIMEOUT_S,
        step_label="parmed_gmx",
    )
    step3_gro = _require_nonempty(work_dir / "step3_input.gro", "step3_input.gro")
    _require_nonempty(work_dir / "topol.top", "topol.top")

    final_gro = (
        _run_declash_stage(proc_runner, req, python_bin=resolved_python, work_dir=work_dir)
        if req.membrane
        else step3_gro
    )

    ndx_args: list[str] = [
        "--input_gro",
        final_gro.name,
        "--topol",
        "topol.top",
        "--dry_prmtop",
        "complex_dry.prmtop",
        "--forces",
        req.restraints_fc,
        "--gmx_bin",
        req.gromacs_bin,
    ]
    if req.prod_restraints_fc > 0.0:
        ndx_args.extend(
            [
                "--prod_fc",
                str(req.prod_restraints_fc),
                "--prod_group",
                req.prod_restraints_group,
            ]
        )
    _run_module_step(
        proc_runner,
        python_bin=resolved_python,
        module_name="sbdd.engines.gromacs.ndx_posre",
        args=ndx_args,
        work_dir=work_dir,
        timeout_seconds=_PARMED_TIMEOUT_S,
        step_label="ndx_posre",
    )

    return _publish_final_deliverables(
        proc_runner,
        req,
        final_gro=final_gro,
        python_bin=resolved_python,
        work_dir=work_dir,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SBDD v2 node-local MD setup worker")
    parser.add_argument("--system_id", required=True)
    parser.add_argument("--rec_pdb", type=Path, required=True)
    parser.add_argument("--lig_sdf", type=Path, default=None)
    parser.add_argument("--lig_template_sdf", type=Path, default=None)
    parser.add_argument("--lig_resname", default=None)
    parser.add_argument("--ion_sdfs", nargs="*", type=Path, default=[])
    parser.add_argument("--ion_resnames", nargs="*", default=[])
    parser.add_argument("--cofactor_sdfs", nargs="*", type=Path, default=[])
    parser.add_argument("--cofactor_template_sdfs", nargs="*", type=Path, default=[])
    parser.add_argument("--cofactor_resnames", nargs="*", default=[])
    parser.add_argument("--mol2s", nargs="*", type=Path, default=[])
    parser.add_argument("--frcmods", nargs="*", type=Path, default=[])
    parser.add_argument("--water_leaprc", required=True)
    parser.add_argument("--water_box", required=True)
    parser.add_argument("--box_type", required=True)
    parser.add_argument("--box_padding", type=float, required=True)
    parser.add_argument("--ss_cutoff", type=float, required=True)
    parser.add_argument("--salt_conc", type=float, required=True)
    parser.add_argument("--protein_ff", required=True)
    parser.add_argument("--gaff_ff", required=True)
    parser.add_argument("--lipid_ff", required=True)
    parser.add_argument("--membrane", action="store_true")
    parser.add_argument("--upper_lipids", default=None)
    parser.add_argument("--upper_ratio", default=None)
    parser.add_argument("--lower_lipids", default=None)
    parser.add_argument("--lower_ratio", default=None)
    parser.add_argument("--lipid_padding", type=float, default=10.0)
    parser.add_argument("--mem_box_padding", type=float, default=15.0)
    parser.add_argument("--packmol_nloop", type=int, default=30)
    parser.add_argument("--packmol_nloop_all", type=int, default=100)
    parser.add_argument("--hmr", action="store_true")
    parser.add_argument("--hmr_mode", default="spectral")
    parser.add_argument("--hmr_mass", type=float, default=3.0)
    parser.add_argument("--hmr_min_h_mass", type=float, default=1.40)
    parser.add_argument("--hmr_heavy_mass_floor", type=float, default=6.00)
    parser.add_argument("--hmr_rayleigh_c_tail", type=float, default=7.0)
    parser.add_argument("--hmr_lincs_theta_crit_deg", type=float, default=20.0)
    parser.add_argument("--hmr_resonance_margin", type=float, default=0.015)
    parser.add_argument("--hmr_alpha_max", type=float, default=1.40)
    parser.add_argument("--hmr_alpha_ceiling", type=float, default=1.60)
    parser.add_argument("--dt_ps", type=float, default=0.004)
    parser.add_argument("--temperature_k", type=float, default=310.15)
    parser.add_argument("--declash_cutoff", type=float, default=0.10)
    parser.add_argument("--declash_niter", type=int, default=300)
    parser.add_argument("--declash_damping", type=float, default=0.8)
    parser.add_argument("--declash_max_move", type=float, default=0.05)
    parser.add_argument("--declash_jitter", type=float, default=0.02)
    parser.add_argument("--declash_tol", type=float, default=1e-6)
    parser.add_argument("--restraints_fc", required=True)
    parser.add_argument("--prod_restraints_fc", type=float, default=0.0)
    parser.add_argument("--prod_restraints_group", default="C-alpha")
    parser.add_argument("--gromacs_bin", default="gmx")
    parser.add_argument("--out_meta", default="md_setup_meta.json")
    return parser


def main() -> None:
    """CLI entrypoint invoked by NodeRunner via `python -m sbdd.engines.md_setup.worker`."""
    args = _build_arg_parser().parse_args()
    req = MdSetupWorkerRequest(
        system_id=args.system_id,
        rec_pdb=args.rec_pdb,
        lig_sdf=args.lig_sdf,
        lig_template_sdf=args.lig_template_sdf,
        lig_resname=args.lig_resname,
        ion_sdfs=tuple(args.ion_sdfs),
        ion_resnames=tuple(args.ion_resnames),
        cofactor_sdfs=tuple(args.cofactor_sdfs),
        cofactor_template_sdfs=tuple(args.cofactor_template_sdfs),
        cofactor_resnames=tuple(args.cofactor_resnames),
        mol2_paths=tuple(args.mol2s),
        frcmod_paths=tuple(args.frcmods),
        water_leaprc=args.water_leaprc,
        water_box=args.water_box,
        box_type=args.box_type,
        box_padding=args.box_padding,
        ss_cutoff=args.ss_cutoff,
        salt_conc=args.salt_conc,
        protein_ff=args.protein_ff,
        gaff_ff=args.gaff_ff,
        lipid_ff=args.lipid_ff,
        membrane=bool(args.membrane),
        upper_lipids=args.upper_lipids,
        upper_ratio=args.upper_ratio,
        lower_lipids=args.lower_lipids,
        lower_ratio=args.lower_ratio,
        lipid_padding=args.lipid_padding,
        mem_box_padding=args.mem_box_padding,
        packmol_nloop=args.packmol_nloop,
        packmol_nloop_all=args.packmol_nloop_all,
        hmr=bool(args.hmr),
        hmr_mode=args.hmr_mode,
        hmr_mass=args.hmr_mass,
        hmr_min_h_mass=args.hmr_min_h_mass,
        hmr_heavy_mass_floor=args.hmr_heavy_mass_floor,
        hmr_rayleigh_c_tail=args.hmr_rayleigh_c_tail,
        hmr_lincs_theta_crit_deg=args.hmr_lincs_theta_crit_deg,
        hmr_resonance_margin=args.hmr_resonance_margin,
        hmr_alpha_max=args.hmr_alpha_max,
        hmr_alpha_ceiling=args.hmr_alpha_ceiling,
        dt_ps=args.dt_ps,
        temperature_k=args.temperature_k,
        declash_cutoff=args.declash_cutoff,
        declash_niter=args.declash_niter,
        declash_damping=args.declash_damping,
        declash_max_move=args.declash_max_move,
        declash_jitter=args.declash_jitter,
        declash_tol=args.declash_tol,
        restraints_fc=args.restraints_fc,
        prod_restraints_fc=args.prod_restraints_fc,
        prod_restraints_group=args.prod_restraints_group,
        gromacs_bin=args.gromacs_bin,
        out_meta=args.out_meta,
    )
    run_md_setup_pipeline(req, work_dir=Path.cwd())


if __name__ == "__main__":
    main()
