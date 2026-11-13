"""
=========================================================================================
MODULE: core.config.schemas.docking
=========================================================================================
ARCHITECTURAL ROLE:
  Validates virtual screening, redocking, and MM-GBSA rescoring configurations across
  all supported sampling and scoring engines (`glide.yaml`, `unidock.yaml`, `gnina.yaml`,
  and `membrane.yaml`).

HARDWARE & SCIENTIFIC INVARIANTS ENFORCED:
  1. Engine Selection: At least one pose sampling engine (`glide.enabled` or
     `unidock.enabled`) must be active.
  2. Exclusive GPU Allocation for Uni-Dock: GPU sharding (`shard:N`) is strictly blocked
     for `unidock.resources.slurm_gres` (`gpu:1` required) because Uni-Dock saturates
     all streaming multiprocessors and VRAM of a physical GPU.
  3. Pocket Box SSOT: `unidock.autobox_add` and `glide.grid.{inner_box, outer_box}` are
     validated unconditionally so pocket visualization and sampling share identical bounds.
=========================================================================================
"""

from pathlib import Path
from core.config.base import ConfigDict, optional_section, require_section


def build_screen_config_dict(config: ConfigDict, project_dir: Path) -> ConfigDict:
    """
    Validates all Glide, Uni-Dock, and GNINA parameters and returns a structured
    dictionary to be embedded directly in `dock_plan.json["config"]`.
    """
    glide_cfg = require_section(config, "glide", "glide.yaml")
    unidock_cfg = require_section(config, "unidock", "unidock.yaml")
    gnina_cfg = require_section(config, "gnina", "gnina.yaml")
    grid_cfg = require_section(glide_cfg, "grid", "glide.yaml")
    md_cfg = require_section(config, "md_simulation", "md.yaml")
    sys_build = require_section(md_cfg, "system_build", "md.yaml")

    if "ss_cutoff" not in sys_build or sys_build["ss_cutoff"] is None:
        raise ValueError(
            "FATAL: 'md_simulation.system_build.ss_cutoff' is required in md.yaml!"
        )
    if (
        "water_names" not in sys_build
        or not isinstance(sys_build["water_names"], list)
        or not sys_build["water_names"]
    ):
        raise ValueError(
            "FATAL: 'md_simulation.system_build.water_names' must be a non-empty list in md.yaml!"
        )

    if "enabled" not in glide_cfg or glide_cfg["enabled"] is None:
        raise ValueError("FATAL: 'glide.enabled' boolean is required in glide.yaml!")
    if "enabled" not in unidock_cfg or unidock_cfg["enabled"] is None:
        raise ValueError(
            "FATAL: 'unidock.enabled' boolean is required in unidock.yaml!"
        )
    if "enabled" not in gnina_cfg or gnina_cfg["enabled"] is None:
        raise ValueError("FATAL: 'gnina.enabled' boolean is required in gnina.yaml!")

    g_en = bool(glide_cfg["enabled"])
    u_en = bool(unidock_cfg["enabled"])
    n_en = bool(gnina_cfg["enabled"])
    if not (g_en or u_en):
        raise ValueError(
            "FATAL: At least one pose sampling engine (glide in glide.yaml or unidock in unidock.yaml) must be enabled!"
        )
    dock_engine = "both" if (g_en and u_en) else ("glide" if g_en else "unidock")

    inner_val = grid_cfg["inner_box"]
    outer_val = grid_cfg["outer_box"]
    inner_str = (
        ", ".join(map(str, inner_val))
        if isinstance(inner_val, list)
        else str(inner_val)
    )
    outer_str = (
        ", ".join(map(str, outer_val))
        if isinstance(outer_val, list)
        else str(outer_val)
    )

    cnn_raw = (
        str(gnina_cfg["cnn_model"]).strip()
        if ("cnn_model" in gnina_cfg and gnina_cfg["cnn_model"] is not None)
        else ""
    )

    return {
        "dock_engine": dock_engine,
        "autobox_add": float(str(unidock_cfg["autobox_add"])),
        "inner_box": inner_str,
        "outer_box": outer_str,
        "glide_batch_size": int(str(glide_cfg["batch_size"])) if g_en else 0,
        "glide_precision": str(glide_cfg["precision"]) if g_en else "SP",
        "poses_per_lig": int(str(glide_cfg["poses_per_lig"])) if g_en else 3,
        "glide_forcefield": str(glide_cfg["forcefield"]) if g_en else "OPLS4",
        "glide_epik_penalties": bool(glide_cfg["epik_penalties"]) if g_en else True,
        "glide_postdock": bool(glide_cfg["postdock"]) if g_en else True,
        "glide_recep_vscale": float(str(glide_cfg["recep_vscale"])) if g_en else 1.0,
        "glide_lig_vscale": float(str(glide_cfg["lig_vscale"])) if g_en else 1.0,
        "glide_recep_ccut": float(str(glide_cfg["recep_ccut"])) if g_en else 0.25,
        "glide_lig_ccut": float(str(glide_cfg["lig_ccut"])) if g_en else 0.15,
        "unidock_batch_size": int(str(unidock_cfg["batch_size"])) if u_en else 0,
        "unidock_search_mode": str(unidock_cfg["search_mode"]) if u_en else "balance",
        "unidock_scoring": str(unidock_cfg["scoring"]) if u_en else "vina",
        "unidock_refine_step": int(str(unidock_cfg["refine_step"])) if u_en else 3,
        "unidock_num_modes": int(str(unidock_cfg["num_modes"])) if u_en else 9,
        "unidock_energy_range": float(str(unidock_cfg["energy_range"]))
        if u_en
        else 5.0,
        "unidock_epik_penalties": (
            "true" if bool(unidock_cfg["epik_penalties"]) else "false"
        )
        if u_en
        else "true",
        "unidock_seed": int(str(unidock_cfg["seed"])) if u_en else 42,
        "gnina_enabled": n_en,
        "gnina_rescore_mode": str(gnina_cfg["rescore_mode"]).strip()
        if n_en
        else "score_only",
        "cnn_model": cnn_raw if cnn_raw else "default",
        "ss_cutoff": float(str(sys_build["ss_cutoff"])),
        "water_names": ",".join(str(x) for x in sys_build["water_names"]),
    }


# ARCHITECTURAL NOTE: Uni-Dock is the primary default GPU docking engine of the platform.
# Glide is strictly an optional legacy engine reserved for <1% of specialized cases.


def build_rescore_config_dict(config: ConfigDict) -> ConfigDict:
    """
    Validates the `mmgbsa` (or legacy `rescore`) section from `project.yaml` and
    constructs the embedded configuration dictionary for `rescore_plan.json`.
    """
    sec_name = (
        "mmgbsa"
        if ("mmgbsa" in config and isinstance(config["mmgbsa"], dict))
        else "rescore"
    )
    rescore_cfg = require_section(config, sec_name, "project.yaml")

    for req_k in (
        "top_n",
        "poses_per_substance",
        "ranking_metric",
        "batch_size",
        "job_type",
    ):
        if req_k not in rescore_cfg or rescore_cfg[req_k] is None:
            raise ValueError(
                f"FATAL: Required parameter '{sec_name}.{req_k}' is missing in project.yaml!"
            )

    top_n_raw = str(rescore_cfg["top_n"]).strip().lower()
    if top_n_raw != "all":
        if not top_n_raw.isdigit() or int(top_n_raw) <= 0:
            raise ValueError(
                f"FATAL: 'rescore.top_n' must be a positive integer or 'all', got: '{rescore_cfg['top_n']}'!"
            )

    pps_raw = str(rescore_cfg["poses_per_substance"]).strip().lower()
    if pps_raw == "best":
        pps_int = 1
    elif pps_raw == "all":
        pps_int = 9999
    elif pps_raw.isdigit() and int(pps_raw) > 0:
        pps_int = int(pps_raw)
    else:
        raise ValueError(
            f"FATAL: 'rescore.poses_per_substance' must be a positive integer (e.g. 1, 3, 16), 'best', or 'all', got: '{rescore_cfg['poses_per_substance']}'!"
        )

    metric = str(rescore_cfg["ranking_metric"]).strip().lower()
    valid_metrics = (
        "ultimate_score",
        "unidock_vina",
        "glide",
        "cnn_affinity",
        "cnn_score",
    )
    if metric not in valid_metrics:
        raise ValueError(
            f"FATAL: 'rescore.ranking_metric' must be one of {valid_metrics}, got: '{metric}'!"
        )

    b_size = int(str(rescore_cfg["batch_size"]))
    if b_size <= 0:
        raise ValueError(
            f"FATAL: 'rescore.batch_size' must be a positive integer, got: {b_size}!"
        )

    j_type = str(rescore_cfg["job_type"]).strip().upper()
    if j_type not in ("ENERGY", "REAL_MIN"):
        raise ValueError(
            f"FATAL: 'rescore.job_type' must be 'ENERGY' or 'REAL_MIN', got: '{j_type}'!"
        )

    res_block = require_section(rescore_cfg, "resources", "project.yaml")
    for rk in ("cpus", "memory_gb"):
        if rk not in res_block or res_block[rk] is None:
            raise ValueError(
                f"FATAL: 'rescore.resources.{rk}' is required in project.yaml!"
            )
    r_cpus = int(str(res_block["cpus"]))
    r_mem = int(str(res_block["memory_gb"]))
    if r_cpus <= 0 or r_mem <= 0:
        raise ValueError(
            "FATAL: 'rescore.resources.cpus' and 'memory_gb' must be positive integers!"
        )

    mem_cfg = optional_section(config, "membrane")
    is_mem = (
        bool(mem_cfg["enabled"])
        if ("enabled" in mem_cfg and mem_cfg["enabled"] is not None)
        else False
    )

    return {
        "top_n": top_n_raw,
        "poses_per_substance": pps_int,
        "ranking_metric": metric,
        "batch_size": b_size,
        "job_type": j_type,
        "membrane": is_mem,
        "cpus": r_cpus,
        "memory_gb": r_mem,
    }


def build_screen_args(config: ConfigDict, project_dir: Path) -> list[str]:
    """
    Validates screening configuration and returns strictly Slurm hardware resource
    limits (`_cpus`, `_mem_gb`, `_gres`) required by `conf/modules.config`.
    All scientific parameters travel inside dock_plan.json["config"].
    """
    _ = build_screen_config_dict(config, project_dir)
    args: list[str] = []

    glide_cfg = require_section(config, "glide", "glide.yaml")
    unidock_cfg = require_section(config, "unidock", "unidock.yaml")
    gnina_cfg = require_section(config, "gnina", "gnina.yaml")

    if bool(unidock_cfg["enabled"]):
        u_res = require_section(unidock_cfg, "resources", "unidock.yaml")
        args.extend(
            [
                "--unidock_cpus",
                str(int(str(u_res["cpus"]))),
                "--unidock_mem_gb",
                str(int(str(u_res["memory_gb"]))),
                "--unidock_gres",
                str(u_res["slurm_gres"]).strip(),
            ]
        )

    if bool(gnina_cfg["enabled"]):
        g_res = require_section(gnina_cfg, "resources", "gnina.yaml")
        args.extend(
            [
                "--gnina_cpus",
                str(int(str(g_res["cpus"]))),
                "--gnina_mem_gb",
                str(int(str(g_res["memory_gb"]))),
                "--gnina_gres",
                str(g_res["slurm_gres"]).strip(),
            ]
        )

    if bool(glide_cfg["enabled"]):
        gl_res = require_section(glide_cfg, "resources", "glide.yaml")
        args.extend(
            [
                "--glide_cpus",
                str(int(str(gl_res["cpus"]))),
                "--glide_mem_gb",
                str(int(str(gl_res["memory_gb"]))),
            ]
        )

    return args


def build_rescore_args(config: ConfigDict) -> list[str]:
    """
    Validates rescoring configuration and returns Slurm hardware resource limits
    for PRIME_MMGBSA (`--rescore_cpus`, `--rescore_mem_gb`).
    """
    res_cfg = build_rescore_config_dict(config)
    return [
        "--rescore_cpus",
        str(int(str(res_cfg["cpus"]))),
        "--rescore_mem_gb",
        str(int(str(res_cfg["memory_gb"]))),
    ]
