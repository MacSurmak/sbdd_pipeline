"""
=========================================================================================
MODULE: core.config.schemas.prep
=========================================================================================
ARCHITECTURAL ROLE:
  Validates receptor preparation (`preparation` in `project.yaml`), ligand microstate
  enumeration (`glide.ligprep` in `glide.yaml`), and PPM 3.0 planar membrane immersion
  (`membrane` in `membrane.yaml`) parameters prior to launching the `prepare` workflow.
=========================================================================================
"""

from typing import Final
from core.config.loader import ConfigDict, optional_section, require_section

VALID_PPM_MEMBRANE_CODES: Final[frozenset[str]] = frozenset(
    {
        "PMm",
        "PMp",
        "PMf",
        "Erf",
        "ERm",
        "GOL",
        "LYS",
        "END",
        "VAC",
        "MOM",
        "MIM",
        "THp",
        "THb",
        "GnO",
        "GnI",
        "GpI",
        "ARC",
        "LPC",
        "MPC",
        "OPC",
        "EPC",
        "MIC",
    }
)


def build_prep_args(config: ConfigDict) -> list[str]:
    """
    Validates and translates receptor, ligand, and membrane preparation settings into
    explicit Nextflow CLI flags. Crashes immediately if any required key is missing.
    """
    args: list[str] = []
    prep_cfg = require_section(config, "preparation", "project.yaml")

    for yaml_k, nf_k in (
        ("target_ph", "target_ph"),
        ("ph_tolerance", "ph_tolerance"),
        ("minimize_rmsd", "minimize_rmsd"),
    ):
        if yaml_k not in prep_cfg or prep_cfg[yaml_k] is None:
            raise ValueError(f"FATAL: 'preparation.{yaml_k}' is required!")
        args.extend([f"--{nf_k}", str(prep_cfg[yaml_k])])

    if "cap_termini" in prep_cfg:
        args.extend(
            ["--cap_termini", "true" if bool(prep_cfg["cap_termini"]) else "false"]
        )

    glide_cfg = require_section(config, "glide", "glide.yaml")
    lp_cfg = require_section(glide_cfg, "ligprep", "glide.yaml")
    for req_k in (
        "target_ph",
        "ph_tolerance",
        "force_field",
        "max_states",
        "batch_size",
        "cpus",
        "memory_gb",
    ):
        if req_k not in lp_cfg or lp_cfg[req_k] is None:
            raise ValueError(
                f"FATAL: 'glide.ligprep.{req_k}' is required in glide.yaml!"
            )

    b_size = int(str(lp_cfg["batch_size"]))
    lp_cpus = int(str(lp_cfg["cpus"]))
    lp_mem = int(str(lp_cfg["memory_gb"]))
    if b_size <= 0 or lp_cpus <= 0 or lp_mem <= 0:
        raise ValueError(
            "FATAL: 'glide.ligprep.batch_size', 'cpus', and 'memory_gb' must be positive integers!"
        )

    args.extend(
        [
            "--ligand_ph",
            str(lp_cfg["target_ph"]),
            "--ligand_ph_tol",
            str(lp_cfg["ph_tolerance"]),
            "--ligprep_ff",
            str(lp_cfg["force_field"]),
            "--max_states",
            str(lp_cfg["max_states"]),
            "--batch_size",
            str(b_size),
            "--ligprep_cpus",
            str(lp_cpus),
            "--ligprep_mem_gb",
            str(lp_mem),
        ]
    )

    mem_cfg = optional_section(config, "membrane")
    if "enabled" in mem_cfg and bool(mem_cfg["enabled"]):
        args.extend(["--membrane", "true"])
        mem_type = (
            str(mem_cfg["type"]).strip()
            if ("type" in mem_cfg and mem_cfg["type"] is not None)
            else ""
        )
        if mem_type not in VALID_PPM_MEMBRANE_CODES:
            raise ValueError(
                f"FATAL CONFIGURATION ERROR: Invalid 'membrane.type': '{mem_type}'! "
                f"PPM 3.0 requires an exact 3-letter code from the official table (case-sensitive):\n"
                f"{sorted(list(VALID_PPM_MEMBRANE_CODES))}"
            )

        mem_topo = (
            str(mem_cfg["topology"]).strip().lower()
            if ("topology" in mem_cfg and mem_cfg["topology"] is not None)
            else ""
        )
        if mem_topo not in ("in", "out"):
            raise ValueError(
                f"FATAL CONFIGURATION ERROR: Invalid 'membrane.topology': '{mem_topo}'! Must be 'in' or 'out'."
            )

        args.extend(["--membrane_type", mem_type, "--membrane_topo", mem_topo])

        if "chains" not in mem_cfg or not mem_cfg["chains"]:
            raise ValueError(
                "FATAL: 'membrane.chains' is required in membrane.yaml when membrane is enabled!"
            )
        chains = mem_cfg["chains"]
        args.extend(
            [
                "--membrane_chains",
                (
                    ",".join(str(c) for c in chains)
                    if isinstance(chains, list)
                    else str(chains)
                ),
            ]
        )
    else:
        args.extend(["--membrane", "false"])

    return args
