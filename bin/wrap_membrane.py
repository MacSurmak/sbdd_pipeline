#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Final, TextIO

SCRIPT_DIR: Final[Path] = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from parse_immers import parse_immers_datapar


def run_cmd(
    cmd: list[str], stdin_f: TextIO | None, stdout_f: TextIO | None
) -> None:
    print(f"Exec: {' '.join(cmd)}")
    res = subprocess.run(
        cmd,
        stdin=stdin_f,
        stdout=stdout_f,
        stderr=subprocess.STDOUT,
        env=os.environ.copy(),
        timeout=7200,
        check=False,
    )
    if res.returncode != 0:
        print(f"FATAL: Command failed: {' '.join(cmd)}", file=sys.stderr)
        sys.exit(res.returncode)


def cmd_packmol(args: argparse.Namespace) -> None:
    cmd = [
        "packmol-memgen",
        "--pdb",
        args.pdb,
        "--lipids",
        f"{args.upper_lipids}//{args.lower_lipids}",
        "--ratio",
        f"{args.upper_ratio}//{args.lower_ratio}",
        "--preoriented",
        "--dist",
        args.lipid_pad,
        "--dist_wat",
        args.wat_pad,
        "--nloop",
        str(args.nloop),
        "--nloop_all",
        str(args.nloop_all),
        "--salt",
        "--salt_c",
        "K+",
        "--saltcon",
        args.salt_conc,
        "--notprotonate",
        "-o",
        f"{args.out_id}_mem_complex",
    ]
    run_cmd(cmd, stdin_f=None, stdout_f=None)

    pdb1 = Path(f"{args.out_id}_mem_complex.pdb")
    pdb2 = Path(f"{args.out_id}_mem_complex_mempack.pdb")
    if pdb2.exists():
        pdb2.rename(pdb1)
    if not pdb1.exists():
        print("FATAL: Packmol failed to generate PDB", file=sys.stderr)
        sys.exit(1)


def cmd_immers(args: argparse.Namespace) -> None:
    res_lib = Path("/usr/local/share/immers/res.lib")
    if res_lib.exists():
        Path("res.lib").symlink_to(res_lib)

    with open("immers.inp", "w", encoding="utf-8") as f:
        f.write(
            f"2\nno\n{args.pdb}\n1\n{args.membrane_type}\nPlanar\n{args.membrane_topo}\n{args.membrane_chains}\n"
        )

    which_immers = shutil.which("immers")
    if which_immers is not None:
        immers_bin = which_immers
    elif Path("/opt/containers/bin/immers").exists():
        immers_bin = "/opt/containers/bin/immers"
    else:
        immers_bin = "/usr/local/bin/immers"

    with (
        open("immers.inp", "r", encoding="utf-8") as fin,
        open("immers.log", "w", encoding="utf-8") as fout,
    ):
        run_cmd([immers_bin], stdin_f=fin, stdout_f=fout)

    pdb_base = Path(args.pdb).stem
    out1, out2, final = (
        Path(f"{pdb_base}out.pdb"),
        Path("protout.pdb"),
        Path(f"{args.out_id}_oriented.pdb"),
    )

    if out1.exists():
        out1.rename(final)
    elif out2.exists():
        out2.rename(final)
    else:
        print("FATAL: Immers PDB not found", file=sys.stderr)
        sys.exit(1)

    parse_immers_datapar(
        datapar_path=Path("datapar1"),
        out_json=Path(f"{args.out_id}_membrane.json"),
        out_txt=Path(f"{args.out_id}_membrane.txt"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    p_pack = subparsers.add_parser("packmol")
    p_pack.add_argument("--pdb", required=True)
    p_pack.add_argument("--upper_lipids", required=True)
    p_pack.add_argument("--upper_ratio", required=True)
    p_pack.add_argument("--lower_lipids", required=True)
    p_pack.add_argument("--lower_ratio", required=True)
    p_pack.add_argument("--lipid_pad", required=True)
    p_pack.add_argument("--wat_pad", required=True)
    p_pack.add_argument("--nloop", required=True)
    p_pack.add_argument("--nloop_all", required=True)
    p_pack.add_argument("--salt_conc", required=True)
    p_pack.add_argument("--out_id", required=True)

    p_imm = subparsers.add_parser("immers")
    p_imm.add_argument("--pdb", required=True)
    p_imm.add_argument("--membrane_type", required=True)
    p_imm.add_argument("--membrane_topo", required=True)
    p_imm.add_argument("--membrane_chains", required=True)
    p_imm.add_argument("--out_id", required=True)

    args = parser.parse_args()
    if args.subcommand == "packmol":
        cmd_packmol(args)
    elif args.subcommand == "immers":
        cmd_immers(args)


if __name__ == "__main__":
    main()
