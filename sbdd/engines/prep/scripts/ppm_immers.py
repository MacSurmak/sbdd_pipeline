#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.membrane.ppm_immers
=========================================================================================
ARCHITECTURAL ROLE & DRY CONSOLIDATION:
  Executes the PPM 3.0 `immers` planar membrane orientation binary and parses its
  `datapar1` output into JSON (`thickness`, `tilt`, `dg`) and plain-text thickness
  deliverables in a single atomic worker (consolidating `cmd_immers` from
  `bin/wrap_membrane.py` and `bin/parse_immers.py`).
=========================================================================================
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Final
from sbdd.orchestration.runner import resolve_binary


_MIN_DATAPAR_FIELDS: Final[int] = 6


def parse_immers_datapar(datapar_path: Path, out_json: Path, out_txt: Path) -> None:
    """Parses PPM 3.0 `datapar1` output into JSON and plain-text thickness deliverables."""
    if not datapar_path.exists() or datapar_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: PPM 3.0 output {datapar_path} not found or empty. Immersion calculation failed."
        )

    with open(datapar_path, "r", encoding="utf-8") as f:
        parts = [p.strip() for p in f.readline().split(";")]
        if len(parts) < _MIN_DATAPAR_FIELDS:
            raise ValueError(
                f"FATAL: Malformed datapar1 record in {datapar_path}: '{parts}'"
            )
        data = {
            "thickness": float(parts[1]),
            "tilt": float(parts[3]),
            "dg": float(parts[5]),
        }

    out_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
    out_txt.write_text(str(data["thickness"]), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run PPM 3.0 planar membrane immersion and parse datapar1"
    )
    parser.add_argument("--pdb", required=True)
    parser.add_argument("--membrane_type", required=True)
    parser.add_argument("--membrane_topo", required=True)
    parser.add_argument("--membrane_chains", required=True)
    parser.add_argument("--out_id", required=True)
    parser.add_argument("--immers_bin", default="/opt/containers/bin/immers")
    args = parser.parse_args()

    res_lib = Path("/usr/local/share/immers/res.lib")
    local_res_lib = Path("res.lib")
    if res_lib.exists() and not local_res_lib.exists():
        local_res_lib.symlink_to(res_lib)

    inp_text = (
        f"2\nno\n{args.pdb}\n1\n{args.membrane_type}\n"
        f"Planar\n{args.membrane_topo}\n{args.membrane_chains}\n"
    )
    Path("immers.inp").write_text(inp_text, encoding="utf-8")

    immers_bin = str(resolve_binary(args.immers_bin))
    res = subprocess.run(
        [immers_bin],
        input=inp_text,
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        timeout=3600,
        check=False,
    )
    Path("immers.log").write_text(
        (res.stdout if res.stdout else "") + (res.stderr if res.stderr else ""),
        encoding="utf-8",
    )
    if res.returncode != 0:
        print(
            f"FATAL: PPM 3.0 immers failed (exit {res.returncode}):\n{res.stdout}\n{res.stderr}",
            file=sys.stderr,
        )
        sys.exit(res.returncode)

    pdb_base = Path(args.pdb).stem
    out1 = Path(f"{pdb_base}out.pdb")
    out2 = Path("protout.pdb")
    final_pdb = Path(f"{args.out_id}_oriented.pdb")

    if out1.exists():
        out1.rename(final_pdb)
    elif out2.exists():
        out2.rename(final_pdb)
    else:
        raise FileNotFoundError(
            "FATAL: PPM 3.0 immers finished without producing oriented PDB output!"
        )

    parse_immers_datapar(
        datapar_path=Path("datapar1"),
        out_json=Path(f"{args.out_id}_membrane.json"),
        out_txt=Path(f"{args.out_id}_membrane.txt"),
    )


if __name__ == "__main__":
    main()
