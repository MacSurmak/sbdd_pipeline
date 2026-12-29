#!/usr/bin/env python3
"""
=========================================================================================
MODULE: sbdd.engines.gromacs.mmpbsa
=========================================================================================
ARCHITECTURAL ROLE:
  Executes continuum binding free-energy evaluation (`gmx_MMPBSA`) on cleaned MD
  trajectories using explicit Poisson-Boltzmann (PB) slab models for membrane proteins
  or Generalized Born (GB) models for soluble systems, sanitizing the output table to
  retain strictly the `DELTA` binding free energy time series and emitting a validated
  `mmpbsa_summary.json` receipt payload.
=========================================================================================
"""

from __future__ import annotations

import argparse
import csv
import importlib
import math
from pathlib import Path
import shutil
import sys
from typing import Final, Literal, TypeAlias

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from sbdd.domain.errors import SubprocessExecutionError
from sbdd.orchestration.contracts import CommandSpec
from sbdd.orchestration.runner import ProcessRunner

DIAG_TAIL_LINES: Final[int] = 60
MAX_MDOUT_FILES_SHOWN: Final[int] = 4
DEFAULT_MMPBSA_TIMEOUT_S: Final[int] = 86400
DEFAULT_MMPBSA_TEMPLATES_DIR: Final[Path] = (
    Path(__file__).resolve().parents[2] / "assets" / "mmpbsa"
)

MmpbsaMethod: TypeAlias = Literal["auto", "gb", "pb"]
_MIN_CLEAN_LINES: Final[int] = 2
_MIN_TRAJ_FRAMES: Final[int] = 2


class MmpbsaRunRequest(BaseModel):
    """Validated parameters for a single replicate `gmx_MMPBSA` calculation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clean_xtc: Path
    ref_pdb: Path
    topol: Path
    ndx: Path
    ligand_resname: str = Field(min_length=1)
    templates_dir: Path = DEFAULT_MMPBSA_TEMPLATES_DIR
    start_ns: float = Field(ge=0.0)
    sample_interval_ps: float = Field(gt=0.0)
    temp_k: float = Field(gt=0.0)
    salt_conc: float = Field(ge=0.0)
    cpus: int = Field(ge=1)
    method: MmpbsaMethod = "auto"
    gb_model: int = Field(ge=1)
    emem: float = Field(gt=0.0)
    indi: float = Field(gt=0.0)
    fillratio: float = Field(gt=0.0)
    membrane: bool = False
    membrane_thickness: float | None = None
    decomp: bool = False
    gmx_mmpbsa_bin: str = Field(default="gmx_MMPBSA", min_length=1)
    mpirun_bin: str = Field(default="mpirun", min_length=1)
    work_dir: Path = Field(default_factory=Path.cwd)


class MmpbsaSummaryPayload(BaseModel):
    """Strict thermodynamic summary emitted by the `gmx_MMPBSA` worker."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: Literal["gb", "pb"]
    n_frames: int = Field(ge=1)
    delta_g_mean: float
    delta_g_sem: float
    delta_g_std: float
    start_frame: int = Field(ge=1)
    step_frames: int = Field(ge=1)
    has_decomp: bool = False


def _find_delta_header_index(lines: list[str], csv_path: Path) -> int:
    """Locates the `Frame,...` header line inside the DELTA binding energy section."""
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

    for i in range(delta_start_idx, min(delta_start_idx + 6, len(lines))):
        if "Frame" in lines[i] and "," in lines[i]:
            return i
    raise ValueError(
        f"FATAL: Frame header row missing in DELTA section of {csv_path}!"
    )


def sanitize_mmpbsa_delta_csv(csv_path: Path) -> list[float]:
    """
    Extracts strictly the DELTA binding free energy table from `gmx_MMPBSA` multi-section
    CSV output, stopping before summary rows (Average, Std. Dev., Std. Err.) regardless
    of sample count and raising Fail-Fast if no valid DELTA data rows are present.
    Returns the finite TOTAL binding free energy series in kcal/mol.
    """
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: gmx_MMPBSA output CSV is missing or empty: {csv_path}"
        )

    lines = csv_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    header_idx = _find_delta_header_index(lines, csv_path)

    summary_prefixes = ("average", "std. dev", "std. err", "sd,", "sem,", "total,")
    clean_lines: list[str] = [lines[header_idx].strip()]
    for line in lines[header_idx + 1 :]:
        l_clean = line.strip()
        if not l_clean or l_clean.startswith("#"):
            break
        if l_clean.lower().startswith(summary_prefixes):
            break
        if not l_clean.split(",", 1)[0].strip().isdigit():
            break
        clean_lines.append(l_clean)

    if len(clean_lines) < _MIN_CLEAN_LINES:
        raise ValueError(
            f"FATAL: Zero numeric frame rows extracted from DELTA section of {csv_path}!"
        )

    raw_copy = csv_path.with_name("raw_" + csv_path.name)
    shutil.copy2(csv_path, raw_copy)
    csv_path.write_text("\n".join(clean_lines) + "\n", encoding="utf-8")

    return parse_delta_total_series(csv_path)


def parse_delta_total_series(csv_path: Path) -> list[float]:
    """Parses the finite TOTAL binding free energy column from a sanitized MM-PBSA CSV."""
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"FATAL: Empty header in MM-PBSA CSV: {csv_path}")
        target_col = next(
            (col for col in reader.fieldnames if col and "TOTAL" in col.upper()),
            None,
        )
        if target_col is None:
            raise KeyError(f"FATAL: No 'TOTAL' energy column found in {csv_path}!")

        values: list[float] = []
        for row in reader:
            raw_val = row.get(target_col, "").strip()
            try:
                num = float(raw_val)
            except ValueError as exc:
                raise ValueError(
                    f"FATAL: Non-numeric TOTAL energy value {raw_val!r} in {csv_path}!"
                ) from exc
            if not math.isfinite(num):
                raise ValueError(
                    f"FATAL: Non-finite TOTAL energy value {num} in {csv_path}!"
                )
            values.append(num)

    if not values:
        raise ValueError(f"FATAL: Zero numeric energy rows in {csv_path}!")
    return values


def resolve_mmpbsa_template_name(
    method: MmpbsaMethod, *, is_membrane: bool
) -> tuple[str, Literal["gb", "pb"]]:
    """Resolves the canonical MM-PBSA template filename and effective solvation method."""
    if method == "auto":
        return ("pb_mem.in", "pb") if is_membrane else ("gb.in", "gb")
    if method == "pb":
        return ("pb_mem.in", "pb") if is_membrane else ("pb_solv.in", "pb")
    return ("gb.in", "gb")


def render_primary_mmpbsa_input(
    template_text: str,
    *,
    start_frame: int,
    step_frames: int,
    temp_k: float,
    salt_conc: float,
    gb_model: int,
    membrane_thickness: float | None,
    emem: float,
    indi: float,
    fillratio: float,
) -> str:
    """Renders a primary `gmx_MMPBSA` input file from a bundled template."""
    mem_thick_str = str(membrane_thickness) if membrane_thickness is not None else ""
    return (
        template_text.replace("{SYS_NAME}", "Protein_Ligand")
        .replace("{START_FRAME}", str(start_frame))
        .replace("{STEP_FRAMES}", str(step_frames))
        .replace("{TEMP}", str(temp_k))
        .replace("{SALT_CONC}", str(salt_conc))
        .replace("{IGB}", str(gb_model))
        .replace("{MEM_THICKNESS}", mem_thick_str)
        .replace("{EMEM}", str(emem))
        .replace("{INDI}", str(indi))
        .replace("{FILL_RATIO}", str(fillratio))
        .replace("{IPB}", "1")
        .replace("{INP}", "2")
    )


def render_decomp_mmpbsa_input(
    template_text: str,
    *,
    start_frame: int,
    step_frames: int,
    temp_k: float,
    salt_conc: float,
    gb_model: int,
) -> str:
    """Renders the per-residue GB decomposition `gmx_MMPBSA` input file."""
    return (
        template_text.replace("{SYS_NAME}", "Protein_Ligand")
        .replace("{START_FRAME}", str(start_frame))
        .replace("{STEP_FRAMES}", str(step_frames))
        .replace("{TEMP}", str(temp_k))
        .replace("{SALT_CONC}", str(salt_conc))
        .replace("{IGB}", str(gb_model))
        .replace("{IDECOMP}", "2")
    )


def _tail_file_lines(path: Path, max_lines: int) -> str:
    """Returns the last `max_lines` lines of a text file for crash diagnostics."""
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(raw_lines[-max_lines:])


def _dump_mmpbsa_scratch_diagnostics(work_dir: Path, input_file: Path) -> None:
    """
    Dumps `mmpbsa*.in`, `gmx_MMPBSA.log`, and `sander` `*.mdout*` tails to stderr before
    node-local `$SLURM_TMPDIR` is purged on failure.
    """
    if input_file.exists():
        print(
            f"--- {input_file.name} ---\n"
            f"{input_file.read_text(encoding='utf-8', errors='replace')}",
            file=sys.stderr,
            flush=True,
        )
    log_path = work_dir / "gmx_MMPBSA.log"
    if log_path.exists() and log_path.stat().st_size > 0:
        print(
            f"--- {log_path.name} (tail {DIAG_TAIL_LINES}) ---\n"
            f"{_tail_file_lines(log_path, DIAG_TAIL_LINES)}",
            file=sys.stderr,
            flush=True,
        )
    mdout_files = [
        entry
        for entry in sorted(work_dir.iterdir())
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
    runner: ProcessRunner,
    argv: tuple[str, ...],
    *,
    work_dir: Path,
    desc: str,
    input_file: Path,
) -> None:
    """Runs `gmx_MMPBSA` fail-fast via `ProcessRunner` and dumps scratch diagnostics on error."""
    print(f"[{desc}] Exec: {' '.join(argv)}", flush=True)
    cmd = CommandSpec(argv=argv, timeout_seconds=DEFAULT_MMPBSA_TIMEOUT_S)
    try:
        runner.run(cmd, cwd=work_dir)
    except SubprocessExecutionError as exc:
        print(
            f"FATAL: {desc} failed with exit code {exc.returncode}!\n"
            f"Command: {' '.join(argv)}\n"
            f"--- STDOUT ---\n{exc.stdout_text}\n"
            f"--- STDERR ---\n{exc.stderr_text}",
            file=sys.stderr,
            flush=True,
        )
        _dump_mmpbsa_scratch_diagnostics(work_dir, input_file)
        raise


def _compute_trajectory_sampling(
    ref_pdb: Path,
    clean_xtc: Path,
    *,
    start_ns: float,
    sample_interval_ps: float,
) -> tuple[int, int]:
    """Determines 1-based `(start_frame, step_frames)` from trajectory timestamps via MDAnalysis."""
    mda = importlib.import_module("MDAnalysis")
    universe = mda.Universe(str(ref_pdb), str(clean_xtc))
    n_frames = len(universe.trajectory)
    if n_frames < _MIN_TRAJ_FRAMES:
        raise ValueError(
            f"FATAL: Trajectory {clean_xtc} has fewer than 2 frames ({n_frames})!"
        )

    dt_ps = float(universe.trajectory[1].time - universe.trajectory[0].time)
    if dt_ps <= 0.0:
        raise ValueError(
            f"FATAL: Non-physical trajectory timestamp interval: dt = {dt_ps} ps in {clean_xtc}"
        )

    if sample_interval_ps < dt_ps:
        raise ValueError(
            f"FATAL: Requested sample_interval_ps ({sample_interval_ps:.2f} ps) is smaller "
            f"than trajectory frame recording interval ({dt_ps:.2f} ps)!"
        )

    dt_ns = dt_ps / 1000.0
    step_frames = max(1, int(round(sample_interval_ps / dt_ps)))
    start_frame = min(n_frames, max(1, int(round(start_ns / dt_ns)) + 1))
    return start_frame, step_frames


def run_mmpbsa_worker(
    req: MmpbsaRunRequest,
    *,
    runner: ProcessRunner | None = None,
) -> MmpbsaSummaryPayload:
    """Executes primary MM-PBSA/GBSA and optional per-residue decomposition in `req.work_dir`."""
    if req.membrane:
        if req.membrane_thickness is None or req.membrane_thickness <= 0.0:
            raise ValueError(
                "FATAL: membrane=True requires an explicit positive membrane_thickness value!"
            )

    work_dir = req.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    proc_runner = runner if runner is not None else ProcessRunner()

    start_frame, step_frames = _compute_trajectory_sampling(
        req.ref_pdb,
        req.clean_xtc,
        start_ns=req.start_ns,
        sample_interval_ps=req.sample_interval_ps,
    )

    tmpl_dir = req.templates_dir.resolve()
    if not tmpl_dir.exists():
        raise FileNotFoundError(
            f"FATAL: MM-PBSA templates directory not found: {tmpl_dir}"
        )

    target_template_name, eff_method = resolve_mmpbsa_template_name(
        req.method, is_membrane=req.membrane
    )
    primary_tmpl_path = tmpl_dir / target_template_name
    if not primary_tmpl_path.exists():
        raise FileNotFoundError(
            f"FATAL: Archetype template {target_template_name} not found in {tmpl_dir}!"
        )

    formatted_in = render_primary_mmpbsa_input(
        primary_tmpl_path.read_text(encoding="utf-8"),
        start_frame=start_frame,
        step_frames=step_frames,
        temp_k=req.temp_k,
        salt_conc=req.salt_conc,
        gb_model=req.gb_model,
        membrane_thickness=req.membrane_thickness,
        emem=req.emem,
        indi=req.indi,
        fillratio=req.fillratio,
    )
    primary_in_path = work_dir / "mmpbsa_run.in"
    primary_in_path.write_text(formatted_in, encoding="utf-8")

    mpirun_prefix: tuple[str, ...] = (
        (req.mpirun_bin, "--oversubscribe", "-np", str(req.cpus), req.gmx_mmpbsa_bin, "MPI")
        if req.cpus > 1
        else (req.gmx_mmpbsa_bin,)
    )

    primary_argv = mpirun_prefix + (
        "-O",
        "-i",
        primary_in_path.name,
        "-cs",
        str(req.ref_pdb),
        "-ci",
        str(req.ndx),
        "-cg",
        "MMPBSA_REC",
        "MMPBSA_LIG",
        "-ct",
        str(req.clean_xtc),
        "-cp",
        str(req.topol),
        "-nogui",
        "-o",
        "thermodynamics_mmpbsa_pb.dat",
        "-eo",
        "thermodynamics_mmpbsa_pb.csv",
    )
    _run_gmx_mmpbsa_with_diagnostics(
        proc_runner,
        primary_argv,
        work_dir=work_dir,
        desc="gmx_MMPBSA Primary Calculation",
        input_file=primary_in_path,
    )

    dg_values = sanitize_mmpbsa_delta_csv(work_dir / "thermodynamics_mmpbsa_pb.csv")
    dg_arr = np.asarray(dg_values, dtype=np.float64)
    mean_dg = float(np.mean(dg_arr))
    std_dg = float(np.std(dg_arr, ddof=1)) if len(dg_arr) > 1 else 0.0
    sem_dg = float(std_dg / np.sqrt(len(dg_arr))) if len(dg_arr) > 1 else 0.0

    has_decomp = False
    if req.decomp:
        decomp_tmpl_path = tmpl_dir / "decomp_gb.in"
        if not decomp_tmpl_path.exists():
            raise FileNotFoundError(
                f"FATAL: Decomposition template decomp_gb.in not found in {tmpl_dir}!"
            )
        formatted_decomp = render_decomp_mmpbsa_input(
            decomp_tmpl_path.read_text(encoding="utf-8"),
            start_frame=start_frame,
            step_frames=step_frames,
            temp_k=req.temp_k,
            salt_conc=req.salt_conc,
            gb_model=req.gb_model,
        )
        decomp_in_path = work_dir / "mmpbsa_decomp.in"
        decomp_in_path.write_text(formatted_decomp, encoding="utf-8")

        decomp_argv = mpirun_prefix + (
            "-O",
            "-prefix",
            "_GMXMMPBSA_GB_",
            "-i",
            decomp_in_path.name,
            "-cs",
            str(req.ref_pdb),
            "-ci",
            str(req.ndx),
            "-cg",
            "MMPBSA_REC",
            "MMPBSA_LIG",
            "-ct",
            str(req.clean_xtc),
            "-cp",
            str(req.topol),
            "-nogui",
            "-o",
            "thermodynamics_mmpbsa_gb.dat",
            "-deo",
            "decomposition_mmpbsa_gb.csv",
        )
        _run_gmx_mmpbsa_with_diagnostics(
            proc_runner,
            decomp_argv,
            work_dir=work_dir,
            desc="gmx_MMPBSA Per-Residue Decomposition",
            input_file=decomp_in_path,
        )
        has_decomp = True

    summary = MmpbsaSummaryPayload(
        method=eff_method,
        n_frames=len(dg_values),
        delta_g_mean=round(mean_dg, 4),
        delta_g_sem=round(sem_dg, 4),
        delta_g_std=round(std_dg, 4),
        start_frame=start_frame,
        step_frames=step_frames,
        has_decomp=has_decomp,
    )
    (work_dir / "mmpbsa_summary.json").write_text(
        summary.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _parse_cli_args() -> MmpbsaRunRequest:
    parser = argparse.ArgumentParser(description="Execute gmx_MMPBSA free-energy worker")
    parser.add_argument("--clean_xtc", required=True)
    parser.add_argument("--ref_pdb", required=True)
    parser.add_argument("--topol", required=True)
    parser.add_argument("--ndx", required=True)
    parser.add_argument("--ligand", required=True)
    parser.add_argument("--templates_dir", default=str(DEFAULT_MMPBSA_TEMPLATES_DIR))
    parser.add_argument("--start_ns", type=float, required=True)
    parser.add_argument("--sample_interval_ps", type=float, required=True)
    parser.add_argument("--temp", type=float, required=True)
    parser.add_argument("--salt_conc", type=float, required=True)
    parser.add_argument("--cpus", type=int, required=True)
    parser.add_argument("--method", choices=("auto", "gb", "pb"), required=True)
    parser.add_argument("--gb_model", type=int, required=True)
    parser.add_argument("--emem", type=float, required=True)
    parser.add_argument("--indi", type=float, required=True)
    parser.add_argument("--fillratio", type=float, required=True)
    parser.add_argument("--membrane", action="store_true")
    parser.add_argument("--membrane_thickness", default="")
    parser.add_argument("--decomp", action="store_true")
    parser.add_argument("--gmx_mmpbsa_bin", default="gmx_MMPBSA")
    parser.add_argument("--mpirun_bin", default="mpirun")
    args = parser.parse_args()

    thick_raw = str(args.membrane_thickness).strip()
    mem_thick: float | None = float(thick_raw) if thick_raw else None
    return MmpbsaRunRequest(
        clean_xtc=Path(args.clean_xtc),
        ref_pdb=Path(args.ref_pdb),
        topol=Path(args.topol),
        ndx=Path(args.ndx),
        ligand_resname=str(args.ligand),
        templates_dir=Path(args.templates_dir),
        start_ns=float(args.start_ns),
        sample_interval_ps=float(args.sample_interval_ps),
        temp_k=float(args.temp),
        salt_conc=float(args.salt_conc),
        cpus=int(args.cpus),
        method=args.method,
        gb_model=int(args.gb_model),
        emem=float(args.emem),
        indi=float(args.indi),
        fillratio=float(args.fillratio),
        membrane=bool(args.membrane),
        membrane_thickness=mem_thick,
        decomp=bool(args.decomp),
        gmx_mmpbsa_bin=str(args.gmx_mmpbsa_bin),
        mpirun_bin=str(args.mpirun_bin),
        work_dir=Path.cwd(),
    )


def main() -> None:
    """CLI entry point for `python -m sbdd.engines.gromacs.mmpbsa`."""
    req = _parse_cli_args()
    run_mmpbsa_worker(req)


if __name__ == "__main__":
    main()
