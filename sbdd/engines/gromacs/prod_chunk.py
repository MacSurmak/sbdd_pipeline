#!/usr/bin/env python3
"""
=========================================================================================
MODULE: sbdd.engines.gromacs.prod_chunk
=========================================================================================
ARCHITECTURAL ROLE:
  Executes an atomic production MD chunk (`1..N`) using GROMACS `grompp` (for chunk 1)
  or `convert-tpr -extend` + `mdrun -cpi -noappend` (for chunks >= 2), with strict
  grompp auditing, ns/day performance extraction, and UDP telemetry for `sbdd watch`.
=========================================================================================
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Final

from sbdd.domain.errors import OrchestrationError
from sbdd.engines.gromacs.grompp import run_grompp_audited
from sbdd.engines.gromacs.mdp import generate_mdp_protocol
from sbdd.orchestration.contracts import CommandSpec
from sbdd.orchestration.runner import (
    DEFAULT_CONTAINERS_BIN_DIR,
    ProcessRunner,
    resolve_binary,
)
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
_CONVERT_TPR_TIMEOUT_S: Final[int] = 600
_PS_PER_NS: Final[float] = 1000.0
_PERF_RE: Final[re.Pattern[str]] = re.compile(
    r"(?m)^\s*Performance:\s+([\d.]+)\s+([\d.]+)"
)


@dataclass(frozen=True, slots=True)
class ProdChunkRequest:
    """Validated inputs for running one atomic GROMACS production MD chunk."""

    prev_gro: Path
    prev_cpt: Path
    prev_tpr: Path
    topol: Path
    ndx: Path
    chunk_ns: float
    chunk_idx: int
    cpus: int
    posre_files: tuple[Path, ...]
    sys_name: str
    prod_flags: str
    maxwarn: int
    gmx_bin: str = "gmx"
    mdp_params_json: str | None = None
    out_meta: str = "prod_chunk_meta.json"
    templates_dir: Path = _DEFAULT_MDP_TEMPLATES_DIR


def _dereference_posre_symlinks(posre_files: Sequence[Path]) -> None:
    for pp in posre_files:
        if pp.is_symlink():
            real = pp.resolve()
            pp.unlink()
            shutil.copy2(real, pp)


def _materialize_prod_mdp_if_requested(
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


def parse_ns_per_day_from_log(log_path: Path) -> float | None:
    """Extracts GROMACS `Performance: <ns/day> <hour/ns>` speed from an mdrun `.log` file."""
    if not log_path.is_file():
        return None
    matches = _PERF_RE.findall(log_path.read_text(encoding="utf-8", errors="ignore"))
    if not matches:
        return None
    return float(matches[-1][0])


def _normalize_part_outputs(work_dir: Path, chunk_idx: int) -> None:
    prefix_part = f"md_{chunk_idx}.part"
    for fname in sorted(os.listdir(work_dir)):
        for ext in ("gro", "cpt", "xtc", "log"):
            if fname.startswith(prefix_part) and fname.endswith(f".{ext}"):
                (work_dir / fname).rename(work_dir / f"md_{chunk_idx}.{ext}")


def _emit_chunk_telemetry(
    sink: TelemetrySink,
    *,
    task_id: str,
    chunk_idx: int,
    cpus: int,
    event: str,
    ns_per_day: float | None = None,
) -> None:
    sink.emit(
        {
            "event": event,
            "task_id": task_id,
            "stage": "prod_chunk",
            "chunk_idx": chunk_idx,
            "ns_per_day": ns_per_day,
            "hardware": sample_hardware(allocated_cores=cpus, uses_gpu=True),
        }
    )


def run_prod_chunk(
    req: ProdChunkRequest,
    *,
    work_dir: Path | None = None,
    runner: ProcessRunner | None = None,
    telemetry_sink: TelemetrySink | None = None,
) -> Path:
    """Runs one atomic GROMACS production MD chunk and writes `prod_chunk_meta.json`."""
    cwd = (work_dir if work_dir is not None else Path.cwd()).resolve()
    proc_runner = runner if runner is not None else ProcessRunner()
    sink = telemetry_sink if telemetry_sink is not None else default_telemetry_sink()
    raw_task_id = (
        os.environ[TELEMETRY_TASK_ID_ENV].strip()
        if TELEMETRY_TASK_ID_ENV in os.environ
        else ""
    )
    task_id = raw_task_id if raw_task_id else f"prod_{req.sys_name}"

    _dereference_posre_symlinks(req.posre_files)
    _materialize_prod_mdp_if_requested(cwd, req.mdp_params_json, req.templates_dir)

    mdp_template = (
        cwd / "prod.mdp" if (cwd / "prod.mdp").exists() else cwd / "md.mdp"
    )
    if not mdp_template.exists():
        raise FileNotFoundError(
            "FATAL: Production template (prod.mdp) was not found in staged protocol directory!"
        )

    mdp_content = mdp_template.read_text(encoding="utf-8")
    dt_match = re.search(r"(?m)^\s*dt\s*=\s*([\d.]+)", mdp_content)
    if not dt_match:
        raise ValueError(
            "FATAL: Time step 'dt' was not found in production MDP template!"
        )

    dt_ps = float(dt_match.group(1))
    steps = int(round((req.chunk_ns * _PS_PER_NS) / dt_ps))
    ext_ps = int(round(req.chunk_ns * _PS_PER_NS))

    audit_jsonl = cwd / "grompp_audit.jsonl"
    audit_jsonl.write_text("", encoding="utf-8")
    gmx_bin = str(
        resolve_binary(
            req.gmx_bin,
            containers_bin_dir=DEFAULT_CONTAINERS_BIN_DIR,
            prefer_containers=True,
        )
    )

    _emit_chunk_telemetry(
        sink,
        task_id=task_id,
        chunk_idx=req.chunk_idx,
        cpus=req.cpus,
        event="update",
    )

    if req.chunk_idx == 1:
        mdp = re.sub(r"nsteps\s*=.*", f"nsteps = {steps}", mdp_content)
        (cwd / "md_run.mdp").write_text(mdp, encoding="utf-8")

        run_grompp_audited(
            cmd_without_maxwarn=[
                gmx_bin,
                "grompp",
                "-f",
                "md_run.mdp",
                "-o",
                "out.tpr",
                "-c",
                str(req.prev_gro),
                "-r",
                str(req.prev_gro),
                "-t",
                str(req.prev_cpt),
                "-p",
                str(req.topol),
                "-n",
                str(req.ndx),
            ],
            sys_name=req.sys_name,
            stage="prod_chunk_1",
            maxwarn=req.maxwarn,
            audit_jsonl_path=audit_jsonl,
            timeout_s=_GROMPP_TIMEOUT_S,
        )
        run_cmd = [
            gmx_bin,
            "mdrun",
            "-deffnm",
            f"md_{req.chunk_idx}",
            "-s",
            "out.tpr",
            *req.prod_flags.split(),
            "-ntomp",
            str(req.cpus),
        ]
        _run_mdrun_live(run_cmd, cwd=cwd)
        shutil.copy2(cwd / "out.tpr", cwd / "sys_ref.tpr")
    else:
        convert_spec = CommandSpec(
            argv=(
                gmx_bin,
                "convert-tpr",
                "-s",
                str(req.prev_tpr),
                "-extend",
                str(ext_ps),
                "-o",
                "out.tpr",
            ),
            timeout_seconds=_CONVERT_TPR_TIMEOUT_S,
        )
        conv_res = proc_runner.run(convert_spec, cwd=cwd)
        if conv_res.returncode != 0:
            raise OrchestrationError(
                f"gmx convert-tpr [chunk {req.chunk_idx}] failed (rc={conv_res.returncode}):\n"
                f"{conv_res.stderr}"
            )
        run_cmd = [
            gmx_bin,
            "mdrun",
            "-deffnm",
            f"md_{req.chunk_idx}",
            "-s",
            "out.tpr",
            "-cpi",
            str(req.prev_cpt),
            "-noappend",
            *req.prod_flags.split(),
            "-ntomp",
            str(req.cpus),
        ]
        _run_mdrun_live(run_cmd, cwd=cwd)
        shutil.copy2(cwd / "out.tpr", cwd / "sys_ref.tpr")

    _normalize_part_outputs(cwd, req.chunk_idx)

    shutil.copy2(cwd / f"md_{req.chunk_idx}.gro", cwd / "out.gro")
    shutil.copy2(cwd / f"md_{req.chunk_idx}.cpt", cwd / "out.cpt")

    ns_per_day = parse_ns_per_day_from_log(cwd / f"md_{req.chunk_idx}.log")
    _emit_chunk_telemetry(
        sink,
        task_id=task_id,
        chunk_idx=req.chunk_idx,
        cpus=req.cpus,
        event="exit",
        ns_per_day=ns_per_day,
    )

    meta_path = cwd / req.out_meta
    meta_payload = {
        "sys_name": req.sys_name,
        "chunk_idx": req.chunk_idx,
        "chunk_ns": req.chunk_ns,
        "xtc_filename": f"md_{req.chunk_idx}.xtc",
        "ns_per_day": ns_per_day,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return meta_path


def main() -> None:
    """CLI entrypoint for executing one GROMACS production MD chunk."""
    parser = argparse.ArgumentParser(description="Execute GROMACS production MD chunk")
    parser.add_argument("--prev_gro", required=True)
    parser.add_argument("--prev_cpt", required=True)
    parser.add_argument("--prev_tpr", required=True)
    parser.add_argument("--topol", required=True)
    parser.add_argument("--ndx", required=True)
    parser.add_argument("--chunk_ns", type=float, required=True)
    parser.add_argument("--chunk_idx", type=int, required=True)
    parser.add_argument("--cpus", type=int, required=True)
    parser.add_argument("--posre_files", nargs="+", required=True)
    parser.add_argument("--sys_name", required=True)
    parser.add_argument("--prod_flags", required=True)
    parser.add_argument("--maxwarn", type=int, required=True)
    parser.add_argument("--gmx_bin", default="gmx")
    parser.add_argument("--mdp_params_json", default=None)
    parser.add_argument("--out_meta", default="prod_chunk_meta.json")
    args = parser.parse_args()

    req = ProdChunkRequest(
        prev_gro=Path(args.prev_gro),
        prev_cpt=Path(args.prev_cpt),
        prev_tpr=Path(args.prev_tpr),
        topol=Path(args.topol),
        ndx=Path(args.ndx),
        chunk_ns=float(args.chunk_ns),
        chunk_idx=int(args.chunk_idx),
        cpus=int(args.cpus),
        posre_files=tuple(Path(p) for p in args.posre_files),
        sys_name=str(args.sys_name),
        prod_flags=str(args.prod_flags),
        maxwarn=int(args.maxwarn),
        gmx_bin=str(args.gmx_bin),
        mdp_params_json=args.mdp_params_json,
        out_meta=str(args.out_meta),
    )
    run_prod_chunk(req)


if __name__ == "__main__":
    main()
