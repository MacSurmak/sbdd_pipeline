"""Shared runtime utilities for GROMACS equilibration and production MD workers."""

from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path
import shutil
import subprocess
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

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


class GromacsMdpParams(BaseModel):
    """Serializable physics parameters for generating system `.mdp` files on the compute node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_membrane: bool
    temperature: float = Field(gt=0.0, le=600.0)
    chunk_ns: float = Field(gt=0.0)
    dt_ps: str = Field(min_length=1)
    nstlist: int = Field(ge=1)
    verlet_buffer_tol: str = Field(min_length=1)
    tau_t: str = Field(min_length=1)
    compressibility_val: str = Field(min_length=1)
    tau_p: str = Field(min_length=1)
    disp_corr_val: Literal["no", "EnerPres"]
    lincs_order: int = Field(ge=4, le=12)
    lincs_iter: int = Field(ge=1, le=8)
    restraint_forces: tuple[int, ...] = Field(min_length=1)
    prod_restraints_fc: str = "0"
    pressure_bar: float = Field(default=1.0, gt=0.0, le=1000.0)


def materialize_mdp_protocol_if_requested(
    work_dir: Path,
    mdp_params_json: str | None,
    templates_dir: Path,
) -> None:
    """Materializes GROMACS `.mdp` protocol files into `work_dir` when JSON params are provided."""
    if not mdp_params_json:
        return
    params = GromacsMdpParams.model_validate_json(mdp_params_json)
    generate_mdp_protocol(
        templates_dir=templates_dir,
        outdir=work_dir,
        is_membrane=params.is_membrane,
        temperature=params.temperature,
        chunk_ns=params.chunk_ns,
        dt_ps=params.dt_ps,
        nstlist=params.nstlist,
        verlet_buffer_tol=params.verlet_buffer_tol,
        tau_t=params.tau_t,
        compressibility_val=params.compressibility_val,
        tau_p=params.tau_p,
        disp_corr_val=params.disp_corr_val,
        lincs_order=params.lincs_order,
        lincs_iter=params.lincs_iter,
        restraint_forces=list(params.restraint_forces),
        prod_restraints_fc=params.prod_restraints_fc,
        pressure_bar=params.pressure_bar,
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
