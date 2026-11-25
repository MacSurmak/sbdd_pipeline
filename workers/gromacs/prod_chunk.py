#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.gromacs.prod_chunk
=========================================================================================
ARCHITECTURAL ROLE:
  Executes an atomic production MD chunk (`1..N`) using GROMACS `grompp` (for chunk 1)
  or `convert-tpr -extend` + `mdrun -cpi -noappend` (for chunks >= 2).
=========================================================================================
"""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from core.runtime.executor import resolve_container_binary, run_isolated_cmd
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
    parser = argparse.ArgumentParser(description="Execute GROMACS production MD chunk")
    parser.add_argument("--prev_gro", required=True)
    parser.add_argument("--prev_cpt", required=True)
    parser.add_argument("--prev_tpr", required=True)
    parser.add_argument("--topol", required=True)
    parser.add_argument("--ndx", required=True)
    parser.add_argument("--chunk_ns", required=True)
    parser.add_argument("--chunk_idx", required=True)
    parser.add_argument("--cpus", required=True)
    parser.add_argument("--posre_files", nargs="+", required=True)
    parser.add_argument("--sys_name", required=True)
    parser.add_argument("--prod_flags", required=True)
    parser.add_argument("--maxwarn", type=int, required=True)
    args = parser.parse_args()

    for p in args.posre_files:
        pp = Path(p)
        if pp.is_symlink():
            real = pp.resolve()
            pp.unlink()
            shutil.copy2(real, pp)

    mdp_template = Path("prod.mdp") if Path("prod.mdp").exists() else Path("md.mdp")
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
    steps = int(round((float(args.chunk_ns) * 1000.0) / dt_ps))
    ext_ps = int(round(float(args.chunk_ns) * 1000.0))
    audit_jsonl = Path("grompp_audit.jsonl")
    audit_jsonl.write_text("", encoding="utf-8")
    gmx_bin = resolve_container_binary("gmx", "/opt/containers/bin/gmx")

    if int(args.chunk_idx) == 1:
        mdp = re.sub(r"nsteps\s*=.*", f"nsteps = {steps}", mdp_content)
        Path("md_run.mdp").write_text(mdp, encoding="utf-8")

        run_grompp_audited(
            cmd_without_maxwarn=[
                gmx_bin,
                "grompp",
                "-f",
                "md_run.mdp",
                "-o",
                "out.tpr",
                "-c",
                str(args.prev_gro),
                "-r",
                str(args.prev_gro),
                "-t",
                str(args.prev_cpt),
                "-p",
                str(args.topol),
                "-n",
                str(args.ndx),
            ],
            sys_name=str(args.sys_name),
            stage="prod_chunk_1",
            maxwarn=int(args.maxwarn),
            audit_jsonl_path=audit_jsonl,
            timeout_s=1800,
        )
        run_cmd = [
            gmx_bin,
            "mdrun",
            "-deffnm",
            f"md_{args.chunk_idx}",
            "-s",
            "out.tpr",
        ] + str(args.prod_flags).split()
        run_cmd.extend(["-ntomp", str(args.cpus)])
        _run_mdrun_live(run_cmd)
        shutil.copy2("out.tpr", "sys_ref.tpr")
    else:
        run_isolated_cmd(
            [
                gmx_bin,
                "convert-tpr",
                "-s",
                str(args.prev_tpr),
                "-extend",
                str(ext_ps),
                "-o",
                "out.tpr",
            ],
            desc=f"gmx convert-tpr [chunk {args.chunk_idx}]",
            timeout_s=600,
            env=None,
            input_text=None,
        )
        run_cmd = [
            gmx_bin,
            "mdrun",
            "-deffnm",
            f"md_{args.chunk_idx}",
            "-s",
            "out.tpr",
            "-cpi",
            str(args.prev_cpt),
            "-noappend",
        ] + str(args.prod_flags).split()
        run_cmd.extend(["-ntomp", str(args.cpus)])
        _run_mdrun_live(run_cmd)
        shutil.copy2("out.tpr", "sys_ref.tpr")

    prefix_part = f"md_{args.chunk_idx}.part"
    for fname in sorted(os.listdir(".")):
        for ext in ("gro", "cpt", "xtc"):
            if fname.startswith(prefix_part) and fname.endswith(f".{ext}"):
                Path(fname).rename(f"md_{args.chunk_idx}.{ext}")

    shutil.copy2(f"md_{args.chunk_idx}.gro", "out.gro")
    shutil.copy2(f"md_{args.chunk_idx}.cpt", "out.cpt")


if __name__ == "__main__":
    main()
