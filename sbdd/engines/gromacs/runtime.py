"""Shared runtime utilities for GROMACS equilibration and production MD workers."""

from __future__ import annotations

from collections.abc import Sequence
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Final

from sbdd.domain.errors import OrchestrationError
from sbdd.engines.gromacs.mdp import generate_mdp_protocol

DEFAULT_MDP_TEMPLATES_DIR: Final[Path] = (
    Path(__file__).resolve().parent.parent.parent / "assets" / "mdp"
)
MDRUN_TIMEOUT_S: Final[int] = 864000
GROMPP_TIMEOUT_S: Final[int] = 1800


def dereference_posre_symlinks(posre_files: Sequence[Path]) -> None:
    """Replaces symlinked position restraint `.itp` files with real local copies for Apptainer."""
    for pp in posre_files:
        if pp.is_symlink():
            real = pp.resolve()
            pp.unlink()
            shutil.copy2(real, pp)


def materialize_mdp_protocol_if_requested(
    work_dir: Path,
    mdp_params_json: str | None,
    templates_dir: Path,
) -> None:
    """Materializes GROMACS `.mdp` protocol files into `work_dir` when JSON params are provided."""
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
        pressure_bar=float(raw["pressure_bar"]) if "pressure_bar" in raw else 1.0,
    )


def run_mdrun_live(cmd: Sequence[str], *, cwd: Path) -> None:
    """Executes `gmx mdrun` with live console streaming and fail-fast exit-code enforcement."""
    full_cmd = list(cmd)
    if "-v" not in full_cmd:
        full_cmd.append("-v")
    print(f"Exec: {' '.join(full_cmd)}", flush=True)
    res = subprocess.run(
        full_cmd,
        cwd=cwd,
        env=os.environ.copy(),
        timeout=MDRUN_TIMEOUT_S,
        check=False,
    )
    if res.returncode != 0:
        raise OrchestrationError(
            f"FATAL: gmx mdrun failed with exit code {res.returncode}: {' '.join(full_cmd)}"
        )
