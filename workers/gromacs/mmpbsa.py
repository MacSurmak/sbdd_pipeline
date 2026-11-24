#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.gromacs.mmpbsa
=========================================================================================
ARCHITECTURAL ROLE:
  Executes continuum binding free-energy evaluation (`gmx_MMPBSA`) on cleaned MD
  trajectories using explicit Poisson-Boltzmann (PB) slab models for membrane proteins
  or Generalized Born (GB) models for soluble systems, sanitizing the output table to
  retain strictly the `DELTA` binding free energy time series.
=========================================================================================
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Final
import MDAnalysis as mda

DIAG_TAIL_LINES: Final[int] = 60
MAX_MDOUT_FILES_SHOWN: Final[int] = 4


def sanitize_mmpbsa_delta_csv(csv_path: Path) -> None:
    """
    Extracts strictly the DELTA binding free energy table from `gmx_MMPBSA` multi-section
    CSV output, stopping before summary rows (Average, Std. Dev., Std. Err.) regardless
    of sample count and raising Fail-Fast if no valid DELTA data rows are present.
    """
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: gmx_MMPBSA output CSV is missing or empty: {csv_path}"
        )

    lines = csv_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    delta_start_idx: int | None = None
    for idx, line in enumerate(lines):
        line_upper = line.upper()
        if "DELTA" in line_upper and "ENERGY" in line_upper:
            delta_start_idx = idx
            break

    if delta_start_idx is None:
        for idx in range(len(lines) - 1, -1, -1):
            if "Frame" in lines[idx] and (
                "TOTAL" in lines[idx] or "DELTA" in lines[idx]
            ):
                delta_start_idx = idx
                break

    if delta_start_idx is None:
        raise ValueError(
            f"FATAL: DELTA binding energy section not found in gmx_MMPBSA output: {csv_path}"
        )

    header_idx: int | None = None
    for i in range(delta_start_idx, min(delta_start_idx + 6, len(lines))):
        if "Frame" in lines[i] and "," in lines[i]:
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(
            f"FATAL: Frame header row missing in DELTA section of {csv_path}!"
        )

    summary_prefixes = ("average", "std. dev", "std. err", "sd,", "sem,", "total,")
    clean_lines: list[str] = [lines[header_idx].strip()]
    for line in lines[header_idx + 1 :]:
        l_clean = line.strip()
        if not l_clean or l_clean.startswith("#"):
            break
        low = l_clean.lower()
        if low.startswith(summary_prefixes):
            break
        first_cell = l_clean.split(",", 1)[0].strip()
        if not first_cell.isdigit():
            break
        clean_lines.append(l_clean)

    if len(clean_lines) < 2:
        raise ValueError(
            f"FATAL: Zero numeric frame rows extracted from DELTA section of {csv_path}!"
        )

    raw_copy = csv_path.with_name("raw_" + csv_path.name)
    shutil.copy2(csv_path, raw_copy)
    csv_path.write_text("\n".join(clean_lines) + "\n", encoding="utf-8")



def _tail_file_lines(path: Path, max_lines: int) -> str:
    """Returns the last `max_lines` lines of a text file for crash diagnostics."""
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(raw_lines[-max_lines:])


def _dump_mmpbsa_scratch_diagnostics(input_file: Path) -> None:
    """
    Dumps `mmpbsa*.in`, `gmx_MMPBSA.log`, and `sander` `*.mdout*` tails to stderr before
    node-local `$SLURM_TMPDIR` is purged on failure.
    """
    cwd = Path.cwd()
    if input_file.exists():
        print(
            f"--- {input_file.name} ---\n"
            f"{input_file.read_text(encoding='utf-8', errors='replace')}",
            file=sys.stderr,
            flush=True,
        )
    log_path = cwd / "gmx_MMPBSA.log"
    if log_path.exists() and log_path.stat().st_size > 0:
        print(
            f"--- {log_path.name} (tail {DIAG_TAIL_LINES}) ---\n"
            f"{_tail_file_lines(log_path, DIAG_TAIL_LINES)}",
            file=sys.stderr,
            flush=True,
        )
    mdout_files = [
        entry
        for entry in sorted(cwd.iterdir())
        if entry.is_file() and ".mdout" in entry.name and entry.stat().st_size > 0
    ]
    for mdout in mdout_files[:MAX_MDOUT_FILES_SHOWN]:
        print(
            f"--- {mdout.name} (tail {DIAG_TAIL_LINES}) ---\n"
            f"{_tail_file_lines(mdout, DIAG_TAIL_LINES)}",
            file=sys.stderr,
            flush=True,
        )


def _run_gmx_mmpbsa_with_diagnostics(
    cmd: list[str], desc: str, input_file: Path
) -> None:
    """Runs gmx_MMPBSA fail-fast and dumps scratch sander mdout diagnostics on non-zero exit."""
    print(f"[{desc}] Exec: {' '.join(cmd)}", flush=True)
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        timeout=86400,
        check=False,
    )
    if res.returncode != 0:
        print(
            f"FATAL: {desc} failed with exit code {res.returncode}!\n"
            f"Command: {' '.join(cmd)}\n"
            f"--- STDOUT ---\n{res.stdout}\n"
            f"--- STDERR ---\n{res.stderr}",
            file=sys.stderr,
            flush=True,
        )
        _dump_mmpbsa_scratch_diagnostics(input_file)
        raise RuntimeError(
            f"FATAL: {desc} failed with exit code {res.returncode}!"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute gmx_MMPBSA free-energy worker")
    parser.add_argument("--clean_xtc", required=True)
    parser.add_argument("--ref_pdb", required=True)
    parser.add_argument("--topol", required=True)
    parser.add_argument("--ndx", required=True)
    parser.add_argument("--ligand", required=True)
    parser.add_argument("--templates_dir", required=True)
    parser.add_argument("--start_ns", required=True)
    parser.add_argument("--sample_interval_ps", required=True)
    parser.add_argument("--temp", required=True)
    parser.add_argument("--salt_conc", required=True)
    parser.add_argument("--cpus", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--gb_model", required=True)
    parser.add_argument("--emem", required=True)
    parser.add_argument("--indi", required=True)
    parser.add_argument("--fillratio", required=True)
    parser.add_argument("--membrane", action="store_true")
    parser.add_argument("--membrane_thickness", default="")
    parser.add_argument("--decomp", action="store_true")
    args = parser.parse_args()

    if args.membrane:
        thick_raw = str(args.membrane_thickness).strip()
        if not thick_raw:
            raise ValueError(
                "FATAL: --membrane requires an explicit positive --membrane_thickness value!"
            )
        if float(thick_raw) <= 0.0:
            raise ValueError(
                f"FATAL: --membrane_thickness must be strictly positive, got: {thick_raw}"
            )

    u = mda.Universe(args.ref_pdb, args.clean_xtc)
    n_frames = len(u.trajectory)
    if n_frames < 2:
        raise ValueError(
            f"FATAL: Trajectory {args.clean_xtc} has fewer than 2 frames ({n_frames})!"
        )

    dt_ps = float(u.trajectory[1].time - u.trajectory[0].time)
    if dt_ps <= 0:
        raise ValueError(
            f"FATAL: Non-physical trajectory timestamp interval: dt = {dt_ps} ps in {args.clean_xtc}"
        )

    dt_ns = dt_ps / 1000.0
    sample_interval_ps = float(args.sample_interval_ps)
    if sample_interval_ps < dt_ps:
        raise ValueError(
            f"FATAL: Requested sample_interval_ps ({sample_interval_ps:.2f} ps) is smaller than trajectory "
            f"frame recording interval ({dt_ps:.2f} ps)!"
        )

    step_frames = max(1, int(round(sample_interval_ps / dt_ps)))
    start_frame = min(n_frames, max(1, int(round(float(args.start_ns) / dt_ns)) + 1))

    tmpl_dir = Path(args.templates_dir).resolve()
    if not tmpl_dir.exists():
        raise FileNotFoundError(
            f"FATAL: MM-PBSA templates directory not found: {tmpl_dir}"
        )

    method_req = str(args.method).strip().lower()
    if method_req == "auto":
        target_template_name = "pb_mem.in" if args.membrane else "gb.in"
    elif method_req == "pb":
        target_template_name = "pb_mem.in" if args.membrane else "pb_solv.in"
    elif method_req == "gb":
        target_template_name = "gb.in"
    else:
        raise ValueError(f"FATAL: Unsupported MM-PBSA method '{method_req}'!")

    primary_tmpl_path = tmpl_dir / target_template_name
    if not primary_tmpl_path.exists():
        raise FileNotFoundError(
            f"FATAL: Archetype template {target_template_name} not found in {tmpl_dir}!"
        )

    tmpl_text = primary_tmpl_path.read_text(encoding="utf-8")
    formatted_in = (
        tmpl_text.replace("{SYS_NAME}", "Protein_Ligand")
        .replace("{START_FRAME}", str(start_frame))
        .replace("{STEP_FRAMES}", str(step_frames))
        .replace("{TEMP}", str(args.temp))
        .replace("{SALT_CONC}", str(args.salt_conc))
        .replace("{IGB}", str(args.gb_model))
        .replace("{MEM_THICKNESS}", str(args.membrane_thickness))
        .replace("{EMEM}", str(args.emem))
        .replace("{INDI}", str(args.indi))
        .replace("{FILL_RATIO}", str(args.fillratio))
        .replace("{IPB}", "1")
        .replace("{INP}", "2")
    )
    Path("mmpbsa_run.in").write_text(formatted_in, encoding="utf-8")

    mpirun = (
        ["mpirun", "--oversubscribe", "-np", str(args.cpus), "gmx_MMPBSA", "MPI"]
        if int(args.cpus) > 1
        else ["gmx_MMPBSA"]
    )

    _run_gmx_mmpbsa_with_diagnostics(
        mpirun
        + [
            "-O",
            "-i",
            "mmpbsa_run.in",
            "-cs",
            str(args.ref_pdb),
            "-ci",
            str(args.ndx),
            "-cg",
            "MMPBSA_REC",
            "MMPBSA_LIG",
            "-ct",
            str(args.clean_xtc),
            "-cp",
            str(args.topol),
            "-nogui",
            "-o",
            "thermodynamics_mmpbsa_pb.dat",
            "-eo",
            "thermodynamics_mmpbsa_pb.csv",
        ],
        desc="gmx_MMPBSA Primary Calculation",
        input_file=Path("mmpbsa_run.in"),
    )

    sanitize_mmpbsa_delta_csv(Path("thermodynamics_mmpbsa_pb.csv"))

    if args.decomp:
        decomp_tmpl_path = tmpl_dir / "decomp_gb.in"
        if not decomp_tmpl_path.exists():
            raise FileNotFoundError(
                f"FATAL: Decomposition template decomp_gb.in not found in {tmpl_dir}!"
            )

        decomp_text = decomp_tmpl_path.read_text(encoding="utf-8")
        formatted_decomp = (
            decomp_text.replace("{SYS_NAME}", "Protein_Ligand")
            .replace("{START_FRAME}", str(start_frame))
            .replace("{STEP_FRAMES}", str(step_frames))
            .replace("{TEMP}", str(args.temp))
            .replace("{SALT_CONC}", str(args.salt_conc))
            .replace("{IGB}", str(args.gb_model))
            .replace("{IDECOMP}", "2")
        )
        Path("mmpbsa_decomp.in").write_text(formatted_decomp, encoding="utf-8")

        _run_gmx_mmpbsa_with_diagnostics(
            mpirun
            + [
                "-O",
                "-prefix",
                "_GMXMMPBSA_GB_",
                "-i",
                "mmpbsa_decomp.in",
                "-cs",
                str(args.ref_pdb),
                "-ci",
                str(args.ndx),
                "-cg",
                "MMPBSA_REC",
                "MMPBSA_LIG",
                "-ct",
                str(args.clean_xtc),
                "-cp",
                str(args.topol),
                "-nogui",
                "-o",
                "thermodynamics_mmpbsa_gb.dat",
                "-deo",
                "decomposition_mmpbsa_gb.csv",
            ],
            desc="gmx_MMPBSA Per-Residue Decomposition",
            input_file=Path("mmpbsa_decomp.in"),
        )


if __name__ == "__main__":
    main()
