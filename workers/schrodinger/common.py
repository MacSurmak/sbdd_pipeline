"""
=========================================================================================
MODULE: workers.schrodinger.common
=========================================================================================
ARCHITECTURAL ROLE & DRY CONSOLIDATION:
  Centralizes runtime initialization, OpenMP/MKL thread-collision prevention, per-process
  `$SCHRODINGER_JOBDB` isolation in node-local `$SLURM_TMPDIR`, binary resolution
  (`get_tool`), log error distillation (`distill_schrodinger_errors`), and isolated
  command execution (`run_schrodinger_cmd`) for all Schrödinger container workers.
=========================================================================================
"""

import os
from pathlib import Path
import re
import subprocess
import sys
from schrodinger import structure
from schrodinger.structutils import build


def reorder_structure_for_update_groups(
    st: structure.Structure,
) -> structure.Structure:
    """
    Reorders atoms of a small-molecule Schrödinger Structure so that every heavy atom
    is immediately followed by its covalently bonded hydrogen atoms.
    Guarantees contiguous X-H constraint groups (Update Groups) in GROMACS topologies
    from the moment .mae and .sdf deliverables are born.
    """
    new_order: list[int] = []
    visited: set[int] = set()
    for atom in st.atom:
        idx = int(atom.index)
        if idx in visited or int(atom.atomic_number) == 1:
            continue
        new_order.append(idx)
        visited.add(idx)
        bonded_h = sorted(
            int(nbr.index)
            for nbr in atom.bonded_atoms
            if int(nbr.atomic_number) == 1 and int(nbr.index) not in visited
        )
        for h_idx in bonded_h:
            new_order.append(h_idx)
            visited.add(h_idx)

    for atom in st.atom:
        idx = int(atom.index)
        if idx not in visited:
            new_order.append(idx)
            visited.add(idx)

    if new_order == list(range(1, st.atom_total + 1)):
        return st
    return build.reorder_atoms(st, new_order)


def configure_schrodinger_Threading() -> None:
    """
    Prevents Intel MKL `libiomp5.so` vs GNU `libgomp.so` collision (`OMP: Error #15 SIGABRT`)
    inside Schrödinger internal Python `numpy.linalg.svd`.
    """
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def resolve_schrodinger_jobdb_env() -> dict[str, str]:
    """
    Configures single-threaded OpenMP/MKL execution for -NOJOBID Schrödinger tasks.
    Per-process $CONTAINER_HOME isolation in $SLURM_TMPDIR is managed natively by
    the /opt/containers/bin/schrodinger container wrapper.
    """
    configure_schrodinger_Threading()
    return os.environ.copy()


def collect_scratch_logs() -> str:
    """Collects all `.log` files in the current scratch directory without `glob()`."""
    logs_dump: list[str] = []
    for fname in sorted(os.listdir(".")):
        if fname.endswith(".log") and Path(fname).is_file():
            logs_dump.append(
                f"--- {fname} ---\n{Path(fname).read_text(errors='ignore')}"
            )
    return "\n".join(logs_dump) if logs_dump else "No .log files found in scratch."


def get_tool(tool_name: str) -> list[str]:
    """Resolves a Schrödinger executable from `$SCHRODINGER` or `$SCHRODINGER/utilities`."""
    if "SCHRODINGER" not in os.environ:
        print(
            "FATAL: Environment variable $SCHRODINGER is not defined! "
            "Process must be executed within the isolated Schrödinger Apptainer runtime.",
            file=sys.stderr,
        )
        sys.exit(1)

    schrod_dir = Path(os.environ["SCHRODINGER"]).resolve()
    if not schrod_dir.exists():
        print(
            f"FATAL: Directory $SCHRODINGER={schrod_dir} does not exist on this node.",
            file=sys.stderr,
        )
        sys.exit(1)

    bin_path = schrod_dir / tool_name
    if bin_path.exists() and os.access(bin_path, os.X_OK):
        return [str(bin_path)]

    util_path = schrod_dir / "utilities" / tool_name
    if util_path.exists() and os.access(util_path, os.X_OK):
        return [str(util_path)]

    print(
        f"FATAL: Schrödinger binary '{tool_name}' was not found at:\n"
        f"  - {bin_path}\n  - {util_path}",
        file=sys.stderr,
    )
    sys.exit(1)


def distill_schrodinger_errors(job_name: str, raw_stderr: str) -> str:
    """Extracts the primary root-cause error line from Schrödinger stderr and job logs."""
    critical_markers = (
        r"(lib.*\.so\..*?: cannot open shared object file: No such file or directory)",
        r"(Segmentation fault.*)",
        r"(License error.*)",
        r"(FlexLM Error.*)",
        r"(FATAL:.*)",
        r"(Error:.*)",
    )
    logs_to_check = [raw_stderr]
    if job_name:
        prime_log = Path(f"{job_name}.Prime.log")
        gen_log = Path(f"{job_name}.log")
        if prime_log.exists():
            logs_to_check.append(prime_log.read_text(errors="ignore"))
        if gen_log.exists():
            logs_to_check.append(gen_log.read_text(errors="ignore"))

    for log_text in logs_to_check:
        if not log_text:
            continue
        for marker in critical_markers:
            matches = re.findall(marker, log_text, re.IGNORECASE)
            if matches:
                return str(matches[0]).strip()
    return "Unknown internal Schrödinger error. See raw diagnostic logs."


def run_schrodinger_cmd(
    cmd: list[str], env: dict[str, str], job_name: str
) -> subprocess.CompletedProcess[str]:
    """Executes a Schrödinger binary with strict isolation and diagnostic error reporting."""
    print(f"Exec: {' '.join(cmd)}", flush=True)
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        timeout=86400,
        check=False,
    )
    if res.returncode != 0:
        distilled = distill_schrodinger_errors(job_name, res.stderr)
        print(
            f"FATAL: Schrödinger process failed! Exit Code {res.returncode}\n"
            f"Root Cause: {distilled}\n"
            f"--- RAW STDOUT ---\n{res.stdout}\n"
            f"--- RAW STDERR ---\n{res.stderr}",
            file=sys.stderr,
        )
        sys.exit(res.returncode)
    return res
