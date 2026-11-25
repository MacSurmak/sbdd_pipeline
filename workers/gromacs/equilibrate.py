#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.gromacs.equilibrate
=========================================================================================
ARCHITECTURAL ROLE:
  Executes the monolithic multi-stage energy minimization and equilibration playlist
  (`protocol.txt`: EM -> NVT -> NPT relax -> NPT equil) inside node-local scratch
  (`$SLURM_TMPDIR`) on a single allocated GPU node.
=========================================================================================
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from core.runtime.executor import resolve_container_binary
from core.runtime.grompp import run_grompp_audited


def _run_mdrun_live(cmd: list[str]) -> None:
    if "-v" not in cmd:
        cmd.append("-v")
    print(f"Exec: {' '.join(cmd)}", flush=True)
    res = subprocess.run(
        cmd,
        env=os.environ.copy(),
        timeout=864000,
        check=False,
    )
    if res.returncode != 0:
        print(
            f"FATAL: gmx mdrun failed with exit code {res.returncode}", file=sys.stderr
        )
        sys.exit(res.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute monolithic GROMACS equilibration playlist"
    )
    parser.add_argument("--input_gro", required=True)
    parser.add_argument("--topol", required=True)
    parser.add_argument("--ndx", required=True)
    parser.add_argument("--cpus", required=True)
    parser.add_argument("--posre_files", nargs="+", required=True)
    parser.add_argument("--sys_name", required=True)
    parser.add_argument("--minim_flags", required=True)
    parser.add_argument("--eq_flags", required=True)
    parser.add_argument("--maxwarn", type=int, required=True)
    args = parser.parse_args()

    for p in args.posre_files:
        pp = Path(p)
        if pp.is_symlink():
            real = pp.resolve()
            pp.unlink()
            shutil.copy2(real, pp)

    protocol_p = Path("protocol.txt")
    if not protocol_p.exists():
        raise FileNotFoundError("FATAL: protocol.txt playlist not found!")

    audit_jsonl = Path("grompp_audit.jsonl")
    audit_jsonl.write_text("", encoding="utf-8")

    gmx_bin = resolve_container_binary("gmx", "/opt/containers/bin/gmx")
    prev_gro = str(args.input_gro)
    ref_anchor_gro = str(args.input_gro)
    prev_cpt: str | None = None
    last_stage: str | None = None

    with open(protocol_p, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != 2:
                raise ValueError(
                    f"FATAL: Invalid protocol.txt line format (expected type,mdp_path): {line}"
                )

            p_type, mdp = parts[0].strip(), parts[1].strip()
            stage = Path(mdp).stem
            last_stage = stage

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
                str(args.topol),
                "-n",
                str(args.ndx),
            ]
            if prev_cpt and Path(prev_cpt).exists() and p_type != "minim":
                grompp_cmd.extend(["-t", prev_cpt])

            run_grompp_audited(
                cmd_without_maxwarn=grompp_cmd,
                sys_name=str(args.sys_name),
                stage=stage,
                maxwarn=int(args.maxwarn),
                audit_jsonl_path=audit_jsonl,
                timeout_s=1800,
            )

            exec_flags = args.minim_flags if p_type == "minim" else args.eq_flags
            mdrun_cmd = [
                gmx_bin,
                "mdrun",
                "-deffnm",
                stage,
            ] + str(exec_flags).split()
            mdrun_cmd.extend(["-ntomp", str(args.cpus)])
            _run_mdrun_live(mdrun_cmd)

            out_gro = Path(f"{stage}.gro")
            if not out_gro.exists():
                raise FileNotFoundError(
                    f"FATAL: Stage '{stage}' failed to produce coordinate file {out_gro}!"
                )
            prev_gro = str(out_gro)
            if p_type == "minim":
                ref_anchor_gro = str(out_gro)

            out_cpt = Path(f"{stage}.cpt")
            prev_cpt = str(out_cpt) if out_cpt.exists() else None

    if not last_stage:
        raise ValueError("FATAL: protocol.txt is empty!")

    shutil.copy2(prev_gro, "eq_final.gro")
    if prev_cpt and Path(prev_cpt).exists():
        shutil.copy2(prev_cpt, "eq_final.cpt")
    else:
        raise FileNotFoundError(
            "FATAL: Multi-stage equilibration finished without generating a velocity checkpoint (.cpt) file!"
        )

    shutil.copy2(f"{last_stage}.tpr", "eq_final.tpr")


if __name__ == "__main__":
    main()
