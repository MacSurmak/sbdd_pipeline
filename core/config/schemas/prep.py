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

from core.config.base import (
    ConfigDict,
    ConfigValue,
    optional_section,
    parse_bool,
    require_section,
)
from core.config.schemas.docking import build_rescore_config_dict

MIN_STATE_POPULATION_LOWER_BOUND: Final[float] = 0.0
MIN_STATE_POPULATION_UPPER_BOUND: Final[float] = 100.0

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


def _parse_min_state_population_pct(raw_val: ConfigValue) -> float:
    """Validates `preparation.min_state_population_pct` within [0.0, 100.0]."""
    val = float(str(raw_val))
    if not (
        MIN_STATE_POPULATION_LOWER_BOUND <= val <= MIN_STATE_POPULATION_UPPER_BOUND
    ):
        raise ValueError(
            "FATAL: 'preparation.min_state_population_pct' must be in [0.0, 100.0], "
            f"got {val}!"
        )
    return val


def build_prep_config_dict(config: ConfigDict) -> ConfigDict:
    """
    Validates receptor, ligand, and membrane preparation settings and returns a
    structured dictionary to be embedded directly in `prep_plan.json`.
    """
    prep_cfg = require_section(config, "preparation", "project.yaml")
    for yaml_k in (
        "target_ph",
        "ph_tolerance",
        "epik_max_states",
        "max_state_combinations",
        "min_state_population_pct",
        "minimize_rmsd",
        "cap_termini",
    ):
        if yaml_k not in prep_cfg or prep_cfg[yaml_k] is None:
            raise ValueError(f"FATAL: 'preparation.{yaml_k}' is required!")
    if float(str(prep_cfg["ph_tolerance"])) <= 0.0:
        raise ValueError(
            f"FATAL: 'preparation.ph_tolerance' must be strictly positive (e.g. 1.0 or 2.0), "
            f"got {prep_cfg['ph_tolerance']}! Epik interprets -pht as an energy window (pHt * 1.36 kcal/mol); "
            f"0.0 drops dominant physiological microstates."
        )
    epik_max_states = int(str(prep_cfg["epik_max_states"]))
    max_state_combos = int(str(prep_cfg["max_state_combinations"]))
    if epik_max_states <= 0 or max_state_combos <= 0:
        raise ValueError(
            "FATAL: 'preparation.epik_max_states' and 'preparation.max_state_combinations' must be positive integers!"
        )
    min_state_population_pct = _parse_min_state_population_pct(
        prep_cfg["min_state_population_pct"]
    )
    rescore_cfg = build_rescore_config_dict(config)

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

    mem_cfg = optional_section(config, "membrane")
    is_mem = (
        parse_bool(mem_cfg["enabled"], "membrane.enabled")
        if ("enabled" in mem_cfg and mem_cfg["enabled"] is not None)
        else False
    )
    mem_type = ""
    mem_topo = ""
    mem_chains = ""

    if is_mem:
        mem_type = (
            str(mem_cfg["type"]).strip()
            if ("type" in mem_cfg and mem_cfg["type"] is not None)
            else ""
        )
        if mem_type not in VALID_PPM_MEMBRANE_CODES:
            raise ValueError(
                f"FATAL CONFIGURATION ERROR: Invalid 'membrane.type': '{mem_type}'! "
                f"PPM 3.0 requires an exact 3-letter code from the official table:\n"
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
        if "chains" not in mem_cfg or not mem_cfg["chains"]:
            raise ValueError(
                "FATAL: 'membrane.chains' is required in membrane.yaml when membrane is enabled!"
            )
        chains = mem_cfg["chains"]
        mem_chains = (
            ",".join(str(c) for c in chains)
            if isinstance(chains, list)
            else str(chains)
        )

    return {
        "target_ph": float(str(prep_cfg["target_ph"])),
        "ph_tolerance": float(str(prep_cfg["ph_tolerance"])),
        "epik_max_states": epik_max_states,
        "max_state_combinations": max_state_combos,
        "min_state_population_pct": min_state_population_pct,
        "minimize_rmsd": float(str(prep_cfg["minimize_rmsd"])),
        "cap_termini": parse_bool(prep_cfg["cap_termini"], "preparation.cap_termini"),
        "membrane": is_mem,
        "membrane_type": mem_type,
        "membrane_topo": mem_topo,
        "membrane_chains": mem_chains,
        "prime_job_type": str(rescore_cfg["job_type"]),
        "ligand_ph": float(str(lp_cfg["target_ph"])),
        "ligand_ph_tol": float(str(lp_cfg["ph_tolerance"])),
        "ligprep_ff": int(str(lp_cfg["force_field"])),
        "max_states": int(str(lp_cfg["max_states"])),
        "batch_size": b_size,
    }


def build_prep_args(config: ConfigDict) -> list[str]:
    """
    Validates preparation config and returns strictly the Slurm hardware resource limits
    (`ligprep_cpus`, `ligprep_mem_gb`, `rescore_cpus`, `rescore_mem_gb`) required by `conf/modules.config`.
    """
    _ = build_prep_config_dict(config)
    glide_cfg = require_section(config, "glide", "glide.yaml")
    lp_cfg = require_section(glide_cfg, "ligprep", "glide.yaml")
    rescore_cfg = build_rescore_config_dict(config)
    return [
        "--ligprep_cpus",
        str(int(str(lp_cfg["cpus"]))),
        "--ligprep_mem_gb",
        str(int(str(lp_cfg["memory_gb"]))),
        "--rescore_cpus",
        str(int(str(rescore_cfg["cpus"]))),
        "--rescore_mem_gb",
        str(int(str(rescore_cfg["memory_gb"]))),
    ]
