#!/usr/bin/env python3
"""
=========================================================================================
MODULE: sbdd.engines.gromacs.equilibrate
=========================================================================================
ARCHITECTURAL ROLE:
  Executes the monolithic multi-stage energy minimization and equilibration playlist
  (`protocol.txt`: EM -> NVT -> NPT relax -> NPT equil) inside node-local scratch
  (`$SLURM_TMPDIR`) on a single allocated GPU node, with strict grompp auditing and
  non-blocking UDP telemetry for `sbdd watch`.
=========================================================================================
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Final

from sbdd.domain.errors import OrchestrationError
from sbdd.engines.gromacs.grompp import run_grompp_audited
from sbdd.engines.gromacs.mdp import generate_mdp_protocol
from sbdd.orchestration.runner import DEFAULT_CONTAINERS_BIN_DIR, resolve_binary
from sbdd.orchestration.telemetry import (
    TELEMETRY_TASK_ID_ENV,
    TelemetrySink,
    default_telemetry_sink,
    sample_hardware,
)

_DEFAULT_MDP_TEMPLATES_DIR: Final[Path] = (
    Path(__file__).resolve().parent.parent.parent / "assets" / "mdp"
)
_MDRUN_TIMEOUT_S: Final[int] = 864000
_GROMPP_TIMEOUT_S: Final[int] = 1800
_PROTOCOL_FIELDS: Final[int] = 2


@dataclass(frozen=True, slots=True)
class EquilibrationRequest:
    """Validated inputs for monolithic multi-stage GROMACS equilibration."""

    input_gro: Path
    topol: Path
    ndx: Path
    cpus: int
    posre_files: tuple[Path, ...]
    sys_name: str
    minim_flags: str
    eq_flags: str
    maxwarn: int
    gmx_bin: str = "gmx"
    mdp_params_json: str | None = None
    templates_dir: Path = _DEFAULT_MDP_TEMPLATES_DIR


def _dereference_posre_symlinks(posre_files: Sequence[Path]) -> None:
    for pp in posre_files:
        if pp.is_symlink():
            real = pp.resolve()
            pp.unlink()
            shutil.copy2(real, pp)


def _materialize_protocol_if_requested(
    work_dir: Path,
    mdp_params_json: str | None,
    templates_dir: Path,
) -> None:
    if not mdp_params_json:
        return
    raw = json.loads(mdp_params_json)
    if not isinstance(raw, dict):
        raise ValueError("FATAL: mdp_params_json must deserialize to a JSON object.")
    raw_forces = raw.get("restraint_forces", [])
    forces = [int(x) for x in raw_forces] if isinstance(raw_forces, list) else []
    generate_mdp_protocol(
        templates_dir=templates_dir,
        outdir=work_dir,
        is_membrane=bool(raw["is_membrane"]),
        temperature=float(raw["temperature"]),
        chunk_ns=float(raw["chunk_ns"]),
        dt_ps=str(raw["dt_ps"]),
        nstlist=int(raw["nstlist"]),
        verlet_buffer_tol=str(raw["verlet_buffer_tol"]),
        tau_t=str(raw["tau_t"]),
        compressibility_val=str(raw["compressibility_val"]),
        tau_p=str(raw["tau_p"]),
        disp_corr_val=str(raw["disp_corr_val"]),
        lincs_order=int(raw["lincs_order"]),
        lincs_iter=int(raw["lincs_iter"]),
        restraint_forces=forces,
        prod_restraints_fc=str(raw.get("prod_restraints_fc", "0")),
    )


def _parse_protocol_stages(protocol_p: Path) -> list[tuple[str, str]]:
    if not protocol_p.exists():
        raise FileNotFoundError("FATAL: protocol.txt playlist not found!")
    stages: list[tuple[str, str]] = []
    for raw_line in protocol_p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) != _PROTOCOL_FIELDS:
            raise ValueError(
                f"FATAL: Invalid protocol.txt line format (expected type,mdp_path): {line}"
            )
        stages.append((parts[0].strip(), parts[1].strip()))
    if not stages:
        raise ValueError("FATAL: protocol.txt is empty!")
    return stages


def _run_mdrun_live(cmd: list[str], *, cwd: Path) -> None:
    full_cmd = list(cmd)
    if "-v" not in full_cmd:
        full_cmd.append("-v")
    print(f"Exec: {' '.join(full_cmd)}", flush=True)
    res = subprocess.run(
        full_cmd,
        cwd=cwd,
        env=os.environ.copy(),
        timeout=_MDRUN_TIMEOUT_S,
        check=False,
    )
    if res.returncode != 0:
        raise OrchestrationError(
            f"FATAL: gmx mdrun failed with exit code {res.returncode}: {' '.join(full_cmd)}"
        )


def _emit_equil_telemetry(
    sink: TelemetrySink,
    *,
    task_id: str,
    stage_name: str,
    step: int,
    total: int,
    cpus: int,
    event: str,
) -> None:
    sink.emit(
        {
            "event": event,
            "task_id": task_id,
            "stage": "equilibrate",
            "stage_name": stage_name,
            "step": step,
            "total": total,
            "hardware": sample_hardware(allocated_cores=cpus, uses_gpu=True),
        }
    )


def run_equilibration(
    req: EquilibrationRequest,
    *,
    work_dir: Path | None = None,
    telemetry_sink: TelemetrySink | None = None,
) -> tuple[Path, Path, Path]:
    """Runs the multi-stage GROMACS equilibration playlist and returns (gro, cpt, tpr)."""
    cwd = (work_dir if work_dir is not None else Path.cwd()).resolve()
    sink = telemetry_sink if telemetry_sink is not None else default_telemetry_sink()
    raw_task_id = (
        os.environ[TELEMETRY_TASK_ID_ENV].strip()
        if TELEMETRY_TASK_ID_ENV in os.environ
        else ""
    )
    task_id = raw_task_id if raw_task_id else f"equil_{req.sys_name}"

    _dereference_posre_symlinks(req.posre_files)
    _materialize_protocol_if_requested(cwd, req.mdp_params_json, req.templates_dir)

    stages = _parse_protocol_stages(cwd / "protocol.txt")
    audit_jsonl = cwd / "grompp_audit.jsonl"
    audit_jsonl.write_text("", encoding="utf-8")

    gmx_bin = str(
        resolve_binary(
            req.gmx_bin,
            containers_bin_dir=DEFAULT_CONTAINERS_BIN_DIR,
            prefer_containers=True,
        )
    )
    prev_gro = str(req.input_gro)
    ref_anchor_gro = str(req.input_gro)
    prev_cpt: str | None = None
    last_stage = ""

    for idx, (p_type, mdp) in enumerate(stages, start=1):
        stage = Path(mdp).stem
        last_stage = stage
        _emit_equil_telemetry(
            sink,
            task_id=task_id,
            stage_name=stage,
            step=idx,
            total=len(stages),
            cpus=req.cpus,
            event="update",
        )

        ref_gro_for_stage = prev_gro if p_type == "minim" else ref_anchor_gro
        grompp_cmd = [
            gmx_bin,
            "grompp",
            "-f",
            mdp,
            "-o",
            f"{stage}.tpr",
            "-c",
            prev_gro,
            "-r",
            ref_gro_for_stage,
            "-p",
            str(req.topol),
            "-n",
            str(req.ndx),
        ]
        if prev_cpt and Path(prev_cpt).exists() and p_type != "minim":
            grompp_cmd.extend(["-t", prev_cpt])

        run_grompp_audited(
            cmd_without_maxwarn=grompp_cmd,
            sys_name=req.sys_name,
            stage=stage,
            maxwarn=req.maxwarn,
            audit_jsonl_path=audit_jsonl,
            timeout_s=_GROMPP_TIMEOUT_S,
        )

        exec_flags = req.minim_flags if p_type == "minim" else req.eq_flags
        mdrun_cmd = [
            gmx_bin,
            "mdrun",
            "-deffnm",
            stage,
            *exec_flags.split(),
            "-ntomp",
            str(req.cpus),
        ]
        _run_mdrun_live(mdrun_cmd, cwd=cwd)

        out_gro = cwd / f"{stage}.gro"
        if not out_gro.exists():
            raise FileNotFoundError(
                f"FATAL: Stage '{stage}' failed to produce coordinate file {out_gro}!"
            )
        prev_gro = str(out_gro)
        if p_type == "minim":
            ref_anchor_gro = str(out_gro)

        out_cpt = cwd / f"{stage}.cpt"
        prev_cpt = str(out_cpt) if out_cpt.exists() else None

    eq_gro = cwd / "eq_final.gro"
    eq_cpt = cwd / "eq_final.cpt"
    eq_tpr = cwd / "eq_final.tpr"
    shutil.copy2(prev_gro, eq_gro)
    if prev_cpt and Path(prev_cpt).exists():
        shutil.copy2(prev_cpt, eq_cpt)
    else:
        raise FileNotFoundError(
            "FATAL: Multi-stage equilibration finished without generating a velocity checkpoint (.cpt) file!"
        )
    shutil.copy2(cwd / f"{last_stage}.tpr", eq_tpr)

    _emit_equil_telemetry(
        sink,
        task_id=task_id,
        stage_name=last_stage,
        step=len(stages),
        total=len(stages),
        cpus=req.cpus,
        event="exit",
    )
    return eq_gro, eq_cpt, eq_tpr


def main() -> None:
    """CLI entrypoint for GROMACS multi-stage equilibration."""
    parser = argparse.ArgumentParser(
        description="Execute monolithic GROMACS equilibration playlist"
    )
    parser.add_argument("--input_gro", required=True)
    parser.add_argument("--topol", required=True)
    parser.add_argument("--ndx", required=True)
    parser.add_argument("--cpus", type=int, required=True)
    parser.add_argument("--posre_files", nargs="+", required=True)
    parser.add_argument("--sys_name", required=True)
    parser.add_argument("--minim_flags", required=True)
    parser.add_argument("--eq_flags", required=True)
    parser.add_argument("--maxwarn", type=int, required=True)
    parser.add_argument("--gmx_bin", default="gmx")
    parser.add_argument("--mdp_params_json", default=None)
    args = parser.parse_args()

    req = EquilibrationRequest(
        input_gro=Path(args.input_gro),
        topol=Path(args.topol),
        ndx=Path(args.ndx),
        cpus=int(args.cpus),
        posre_files=tuple(Path(p) for p in args.posre_files),
        sys_name=str(args.sys_name),
        minim_flags=str(args.minim_flags),
        eq_flags=str(args.eq_flags),
        maxwarn=int(args.maxwarn),
        gmx_bin=str(args.gmx_bin),
        mdp_params_json=args.mdp_params_json,
    )
    run_equilibration(req)


if __name__ == "__main__":
    main()
