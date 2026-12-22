#!/usr/bin/env python3
"""
Node-local ligand parametrization driver (`sbdd.engines.param.worker`).

Executes the exact legacy `parametrize.nf` DAG inside `$SLURM_TMPDIR/work/`:
  - `resp` + `openff-*`: validate -> ORCA preopt -> ORCA refine -> ORCA ESP -> RESP -> openff_param
  - `resp` + `gaff`/`gaff2`: validate -> ORCA preopt -> ORCA refine -> ORCA ESP -> RESP -> gaff2 (`rc`)
  - `ashgc`/`bcc` + `openff-*`: openff_param directly on input SDF
  - `bcc` + `gaff`/`gaff2`: gaff2 (`bcc`) directly on input SDF
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import sys
import time
from typing import Final

from sbdd.orchestration.contracts import CommandSpec
from sbdd.orchestration.runner import ProcessRunner
from sbdd.orchestration.telemetry import (
    TELEMETRY_TASK_ID_ENV,
    NullTelemetrySink,
    TelemetryDict,
    TelemetrySink,
    default_telemetry_sink,
    sample_hardware,
)

_ORCA_ASSETS_DIR: Final[Path] = (
    Path(__file__).resolve().parents[2] / "assets" / "orca"
)
_VALIDATE_TIMEOUT_S: Final[int] = 600
_ORCA_TIMEOUT_S: Final[int] = 86400
_RESP_TIMEOUT_S: Final[int] = 600
_BUILD_TIMEOUT_S: Final[int] = 7200
_SUPPORTED_FF: Final[frozenset[str]] = frozenset(
    {"openff-2.3.0", "openff-2.2.1", "gaff2", "gaff"}
)
_SUPPORTED_METHODS: Final[frozenset[str]] = frozenset({"resp", "ashgc", "bcc"})


def validate_param_combination(forcefield: str, charge_method: str) -> tuple[str, str]:
    """Validates `(forcefield, charge_method)` against legacy `parametrize.nf` rules."""
    ff = forcefield.strip().lower()
    method = charge_method.strip().lower()
    if ff not in _SUPPORTED_FF:
        raise ValueError(
            f"FATAL: Unsupported force field '{forcefield}'! "
            "Must be 'openff-2.3.0', 'openff-2.2.1', 'gaff2', or 'gaff'."
        )
    if method not in _SUPPORTED_METHODS:
        raise ValueError(
            f"FATAL: Unsupported parametrization method '{charge_method}'! "
            "Must be 'resp', 'ashgc', or 'bcc'."
        )
    if ff in {"gaff", "gaff2"} and method == "ashgc":
        raise ValueError(
            f"FATAL: Unsupported parametrization method '{method}' for {ff.upper()}! "
            "Must be 'resp' or 'bcc'."
        )
    return ff, method


def _emit_step(
    sink: TelemetrySink,
    task_id: str,
    node_name: str,
    step_label: str,
    step_idx: int,
    total_steps: int,
    allocated_cores: int,
    t0: float,
) -> None:
    if not task_id:
        return
    hw = sample_hardware(allocated_cores=allocated_cores, uses_gpu=False)
    payload: TelemetryDict = {
        "task_id": task_id,
        "stage": "param",
        "node": node_name,
        "status": "running",
        "progress_current": step_idx,
        "progress_total": total_steps,
        "message": step_label,
        "elapsed_s": round(max(0.0, time.monotonic() - t0), 2),
    }
    payload.update(hw)
    sink.emit(payload)


def _run_resp_chain(
    *,
    runner: ProcessRunner,
    python_bin: str,
    work_dir: Path,
    input_sdf: Path,
    mol_id: str,
    formal_charge: int,
    orca_nprocs: int,
    orca_maxcore_mb: int,
    orca_bin: str,
    sink: TelemetrySink,
    task_id: str,
    node_name: str,
    t0: float,
) -> tuple[Path, Path]:
    """Runs validate -> preopt -> refine -> esp -> resp and returns `(refined_sdf, charges_crg)`."""
    total_steps = 6
    val_dir = work_dir / "01_validate"
    preopt_dir = work_dir / "02_preopt"
    refine_dir = work_dir / "03_refine"
    esp_dir = work_dir / "04_esp"
    resp_dir = work_dir / "05_resp"
    for d in (val_dir, preopt_dir, refine_dir, esp_dir, resp_dir):
        d.mkdir(parents=True, exist_ok=True)

    val_sdf = val_dir / "validated.sdf"
    meta_json = val_dir / "metadata.json"
    _emit_step(sink, task_id, node_name, "validate", 1, total_steps, orca_nprocs, t0)
    runner.run(
        CommandSpec(
            argv=(
                python_bin,
                "-m",
                "sbdd.engines.param.validate",
                "--sdf",
                str(input_sdf),
                "--mol_id",
                mol_id,
                "--charge",
                str(formal_charge),
                "--out_sdf",
                str(val_sdf),
                "--out_json",
                str(meta_json),
            ),
            timeout_seconds=_VALIDATE_TIMEOUT_S,
        ),
        cwd=val_dir,
    )

    preopt_sdf = preopt_dir / "preopt.sdf"
    _emit_step(sink, task_id, node_name, "orca_preopt", 2, total_steps, orca_nprocs, t0)
    runner.run(
        CommandSpec(
            argv=(
                python_bin,
                "-m",
                "sbdd.engines.param.orca",
                "opt",
                "--template",
                str(_ORCA_ASSETS_DIR / "preopt.inp"),
                "--input",
                str(val_sdf),
                "--charge",
                str(formal_charge),
                "--metadata_json",
                str(meta_json),
                "--nprocs",
                str(orca_nprocs),
                "--maxcore_mb",
                str(orca_maxcore_mb),
                "--out_sdf",
                str(preopt_sdf),
                "--out_log",
                str(preopt_dir / "orca_preopt.out"),
                "--orca_bin",
                orca_bin,
            ),
            timeout_seconds=_ORCA_TIMEOUT_S,
        ),
        cwd=preopt_dir,
    )

    refined_sdf = refine_dir / "refined.sdf"
    _emit_step(sink, task_id, node_name, "orca_refine", 3, total_steps, orca_nprocs, t0)
    runner.run(
        CommandSpec(
            argv=(
                python_bin,
                "-m",
                "sbdd.engines.param.orca",
                "opt",
                "--template",
                str(_ORCA_ASSETS_DIR / "refine.inp"),
                "--input",
                str(preopt_sdf),
                "--charge",
                str(formal_charge),
                "--metadata_json",
                str(meta_json),
                "--nprocs",
                str(orca_nprocs),
                "--maxcore_mb",
                str(orca_maxcore_mb),
                "--out_sdf",
                str(refined_sdf),
                "--out_log",
                str(refine_dir / "orca_refine.out"),
                "--orca_bin",
                orca_bin,
            ),
            timeout_seconds=_ORCA_TIMEOUT_S,
        ),
        cwd=refine_dir,
    )

    esp_log = esp_dir / "orca_esp.out"
    _emit_step(sink, task_id, node_name, "orca_esp", 4, total_steps, orca_nprocs, t0)
    runner.run(
        CommandSpec(
            argv=(
                python_bin,
                "-m",
                "sbdd.engines.param.orca",
                "esp",
                "--template",
                str(_ORCA_ASSETS_DIR / "esp.inp"),
                "--sdf",
                str(refined_sdf),
                "--charge",
                str(formal_charge),
                "--metadata_json",
                str(meta_json),
                "--nprocs",
                str(orca_nprocs),
                "--maxcore_mb",
                str(orca_maxcore_mb),
                "--out_log",
                str(esp_log),
                "--orca_bin",
                orca_bin,
            ),
            timeout_seconds=_ORCA_TIMEOUT_S,
        ),
        cwd=esp_dir,
    )

    charges_crg = resp_dir / "charges.crg"
    charged_sdf = resp_dir / "charged.sdf"
    _emit_step(sink, task_id, node_name, "resp_fit", 5, total_steps, orca_nprocs, t0)
    runner.run(
        CommandSpec(
            argv=(
                python_bin,
                "-m",
                "sbdd.engines.param.resp",
                "--sdf",
                str(refined_sdf),
                "--orca_log",
                str(esp_log),
                "--charge",
                str(formal_charge),
                "--out_crg",
                str(charges_crg),
                "--out_sdf",
                str(charged_sdf),
            ),
            timeout_seconds=_RESP_TIMEOUT_S,
        ),
        cwd=resp_dir,
    )
    return refined_sdf, charges_crg


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified node-local ligand parametrization worker"
    )
    parser.add_argument("--sdf", required=True)
    parser.add_argument("--state_hash", required=True)
    parser.add_argument("--mol_id", required=True)
    parser.add_argument("--res_name", required=True)
    parser.add_argument("--charge", type=int, required=True)
    parser.add_argument("--forcefield", required=True)
    parser.add_argument("--charge_method", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--orca_nprocs", type=int, required=True)
    parser.add_argument("--orca_maxcore_mb", type=int, required=True)
    parser.add_argument("--orca_bin", required=True)
    parser.add_argument("--bcc_scfconv", required=True)
    parser.add_argument("--bcc_grms_tol", required=True)
    parser.add_argument("--out_mol2", required=True)
    parser.add_argument("--out_frcmod", required=True)
    parser.add_argument("--out_meta", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Runs end-to-end ligand parametrization inside the current node-local work directory."""
    args = _build_parser().parse_args(argv)
    ff, method = validate_param_combination(args.forcefield, args.charge_method)

    work_dir = Path.cwd().resolve()
    input_sdf = Path(args.sdf).resolve()
    out_mol2 = Path(args.out_mol2).resolve()
    out_frcmod = Path(args.out_frcmod).resolve()
    out_meta = Path(args.out_meta).resolve()
    out_mol2.parent.mkdir(parents=True, exist_ok=True)
    out_frcmod.parent.mkdir(parents=True, exist_ok=True)

    task_id = (
        os.environ[TELEMETRY_TASK_ID_ENV].strip()
        if TELEMETRY_TASK_ID_ENV in os.environ
        else ""
    )
    sink: TelemetrySink = default_telemetry_sink() if task_id else NullTelemetrySink()
    node_name = socket.gethostname()
    t0 = time.monotonic()

    runner = ProcessRunner()
    python_bin = sys.executable

    target_sdf = input_sdf
    charges_crg: Path | None = None
    total_steps = 6 if method == "resp" else 1
    alloc_cores = int(args.orca_nprocs) if method == "resp" else 4

    if method == "resp":
        target_sdf, charges_crg = _run_resp_chain(
            runner=runner,
            python_bin=python_bin,
            work_dir=work_dir,
            input_sdf=input_sdf,
            mol_id=args.mol_id,
            formal_charge=int(args.charge),
            orca_nprocs=int(args.orca_nprocs),
            orca_maxcore_mb=int(args.orca_maxcore_mb),
            orca_bin=args.orca_bin,
            sink=sink,
            task_id=task_id,
            node_name=node_name,
            t0=t0,
        )

    build_dir = work_dir / "06_build"
    build_dir.mkdir(parents=True, exist_ok=True)
    _emit_step(
        sink, task_id, node_name, f"build_{ff}", total_steps, total_steps, alloc_cores, t0
    )

    build_env_overrides: dict[str, str] = {}
    if ff.startswith("openff"):
        cache_dir = work_dir / ".cache"
        (cache_dir / "OPENFF_NAGL_MODELS").mkdir(parents=True, exist_ok=True)
        build_env_overrides = {
            "HOME": str(work_dir),
            "XDG_CACHE_HOME": str(cache_dir),
        }
        build_argv: list[str] = [
            python_bin,
            "-m",
            "sbdd.engines.param.openff_param",
            "--sdf",
            str(target_sdf),
            "--charge",
            str(args.charge),
            "--res_name",
            args.res_name,
            "--forcefield",
            ff,
            "--charge_method",
            method,
            "--prefix",
            args.prefix,
            "--out_mol2",
            str(out_mol2),
            "--out_frcmod",
            str(out_frcmod),
        ]
        if charges_crg is not None:
            build_argv.extend(["--charges", str(charges_crg)])
    else:
        gaff_method = "rc" if method == "resp" else "bcc"
        build_argv = [
            python_bin,
            "-m",
            "sbdd.engines.param.gaff2",
            "--sdf",
            str(target_sdf),
            "--charge_method",
            gaff_method,
            "--charge",
            str(args.charge),
            "--res_name",
            args.res_name,
            "--forcefield",
            ff,
            "--scfconv",
            args.bcc_scfconv,
            "--grms_tol",
            args.bcc_grms_tol,
            "--out_mol2",
            str(out_mol2),
            "--out_frcmod",
            str(out_frcmod),
        ]
        if charges_crg is not None:
            build_argv.extend(["--charges", str(charges_crg)])

    runner.run(
        CommandSpec(
            argv=tuple(build_argv),
            env_overrides=build_env_overrides,
            timeout_seconds=_BUILD_TIMEOUT_S,
        ),
        cwd=build_dir,
    )

    meta_payload = {
        "state_hash": args.state_hash,
        "mol_id": args.mol_id,
        "res_name": args.res_name,
        "formal_charge": int(args.charge),
        "forcefield": ff,
        "charge_method": method,
        "atom_type_prefix": args.prefix,
        "elapsed_s": round(max(0.0, time.monotonic() - t0), 2),
    }
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    out_meta.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
