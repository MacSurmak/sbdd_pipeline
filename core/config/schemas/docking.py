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
    _ = build_screen_args(config, project_dir)
    glide_cfg = require_section(config, "glide", "glide.yaml")
    unidock_cfg = require_section(config, "unidock", "unidock.yaml")
    gnina_cfg = require_section(config, "gnina", "gnina.yaml")
    grid_cfg = require_section(glide_cfg, "grid", "glide.yaml")

    g_en = bool(glide_cfg["enabled"])
    u_en = bool(unidock_cfg["enabled"])
    n_en = bool(gnina_cfg["enabled"])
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
    }


def build_rescore_config_dict(config: ConfigDict) -> ConfigDict:
    """Validates and constructs the embedded `config` dictionary for `rescore_plan.json`."""
    mem_cfg = optional_section(config, "membrane")
    return {
        "membrane": bool(mem_cfg["enabled"]) if "enabled" in mem_cfg else False,
        "prime_job_type": "ENERGY",
        "mmgbsa_batch_size": 10,
    }


def build_screen_args(config: ConfigDict, project_dir: Path) -> list[str]:
    """
    Validates and translates Glide, Uni-Dock, and GNINA configuration blocks into
    Nextflow CLI arguments for the `screen` / `dock` / `redock` workflows.
    """
    args: list[str] = []
    screen_cfg = optional_section(config, "screening")
    if "library_file" in screen_cfg and isinstance(screen_cfg["library_file"], str):
        lib_path = project_dir / screen_cfg["library_file"]
        if not lib_path.exists():
            lib_path = project_dir / "ligands" / screen_cfg["library_file"]
        if lib_path.exists():
            args.extend(["--library", str(lib_path.resolve())])

    funnel_cfg = optional_section(screen_cfg, "funnel")
    if not funnel_cfg:
        analysis_cfg = optional_section(config, "analysis")
        funnel_cfg = optional_section(analysis_cfg, "funnel")
    if funnel_cfg:
        if "top_frames_per_ligand" in funnel_cfg:
            args.extend(["--top_k_frames", str(funnel_cfg["top_frames_per_ligand"])])
        if "library_percentile_cutoff" in funnel_cfg:
            args.extend(
                ["--percentile_cutoff", str(funnel_cfg["library_percentile_cutoff"])]
            )
        if "benchmark_ligands" in funnel_cfg:
            benches = funnel_cfg["benchmark_ligands"]
            args.extend(
                [
                    "--benchmark_ligands",
                    (
                        " ".join(str(b) for b in benches)
                        if isinstance(benches, list)
                        else str(benches)
                    ),
                ]
            )

    glide_cfg = require_section(config, "glide", "glide.yaml")
    unidock_cfg = require_section(config, "unidock", "unidock.yaml")
    gnina_cfg = require_section(config, "gnina", "gnina.yaml")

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

    if g_en and u_en:
        args.extend(["--dock_engine", "both"])
    elif g_en:
        args.extend(["--dock_engine", "glide"])
    elif u_en:
        args.extend(["--dock_engine", "unidock"])
    else:
        raise ValueError(
            "FATAL: At least one pose sampling engine (glide in glide.yaml or unidock in unidock.yaml) must be enabled!"
        )

    if "autobox_add" not in unidock_cfg or unidock_cfg["autobox_add"] is None:
        raise ValueError("FATAL: 'unidock.autobox_add' is required in unidock.yaml!")
    if float(str(unidock_cfg["autobox_add"])) <= 0.0:
        raise ValueError(
            f"FATAL: 'unidock.autobox_add' must be positive, got: {unidock_cfg['autobox_add']}!"
        )
    args.extend(["--autobox_add", str(unidock_cfg["autobox_add"])])

    grid_cfg = require_section(glide_cfg, "grid", "glide.yaml")
    for yaml_k in ("inner_box", "outer_box"):
        if yaml_k not in grid_cfg or grid_cfg[yaml_k] is None:
            raise ValueError(f"FATAL: 'glide.grid.{yaml_k}' is required in glide.yaml!")
        val = grid_cfg[yaml_k]
        args.extend(
            [
                f"--{yaml_k}",
                ", ".join(map(str, val)) if isinstance(val, list) else str(val),
            ]
        )

    if u_en:
        for yaml_k, nf_k in (
            ("search_mode", "unidock_search_mode"),
            ("scoring", "unidock_scoring"),
            ("refine_step", "unidock_refine_step"),
            ("num_modes", "unidock_num_modes"),
            ("energy_range", "unidock_energy_range"),
            ("epik_penalties", "unidock_epik_penalties"),
            ("seed", "unidock_seed"),
            ("batch_size", "unidock_batch_size"),
        ):
            if yaml_k not in unidock_cfg or unidock_cfg[yaml_k] is None:
                raise ValueError(
                    f"FATAL: 'unidock.{yaml_k}' is required in unidock.yaml when Uni-Dock is enabled!"
                )
            val = unidock_cfg[yaml_k]
            if isinstance(val, bool):
                args.extend([f"--{nf_k}", "true" if val else "false"])
            else:
                args.extend([f"--{nf_k}", str(val)])

        if str(unidock_cfg["search_mode"]) not in ("fast", "balance", "detail"):
            raise ValueError(
                f"FATAL: 'unidock.search_mode' must be 'fast', 'balance', or 'detail', got: '{unidock_cfg['search_mode']}'!"
            )
        if str(unidock_cfg["scoring"]) not in ("vina", "vinardo", "ad4"):
            raise ValueError(
                f"FATAL: 'unidock.scoring' must be 'vina', 'vinardo', or 'ad4', got: '{unidock_cfg['scoring']}'!"
            )
        if (
            int(str(unidock_cfg["batch_size"])) <= 0
            or int(str(unidock_cfg["num_modes"])) <= 0
        ):
            raise ValueError(
                "FATAL: 'unidock.batch_size' and 'num_modes' must be positive integers!"
            )

        u_res = require_section(unidock_cfg, "resources", "unidock.yaml")
        for rk in ("cpus", "memory_gb", "slurm_gres"):
            if rk not in u_res or u_res[rk] is None or str(u_res[rk]).strip() == "":
                raise ValueError(
                    f"FATAL: 'unidock.resources.{rk}' is required in unidock.yaml!"
                )
        u_cpus = int(str(u_res["cpus"]))
        u_mem = int(str(u_res["memory_gb"]))
        u_gres = str(u_res["slurm_gres"]).strip()
        if u_cpus <= 0 or u_mem <= 0:
            raise ValueError(
                "FATAL: 'unidock.resources.cpus' and 'memory_gb' must be positive integers!"
            )
        if not u_gres.startswith("gpu:"):
            raise ValueError(
                f"FATAL CONFIGURATION ERROR: 'unidock.resources.slurm_gres' is set to '{u_gres}', "
                "but GPU sharding is strictly forbidden for Uni-Dock! "
                'Uni-Dock requires an exclusive physical GPU allocation (set slurm_gres: "gpu:1" in configs/unidock.yaml).'
            )
        args.extend(
            [
                "--unidock_cpus",
                str(u_cpus),
                "--unidock_mem_gb",
                str(u_mem),
                "--unidock_gres",
                u_gres,
            ]
        )
    else:
        args.extend(["--unidock_batch_size", "0"])

    args.extend(["--gnina_enabled", "true" if n_en else "false"])
    if n_en:
        if "rescore_mode" not in gnina_cfg or gnina_cfg["rescore_mode"] is None:
            raise ValueError(
                "FATAL: 'gnina.rescore_mode' is required in gnina.yaml when GNINA rescoring is enabled!"
            )
        r_mode = str(gnina_cfg["rescore_mode"]).strip()
        if r_mode not in ("score_only", "minimize"):
            raise ValueError(
                f"FATAL: 'gnina.rescore_mode' must be 'score_only' or 'minimize', got: '{r_mode}'!"
            )
        args.extend(["--gnina_rescore_mode", r_mode])

        g_res = require_section(gnina_cfg, "resources", "gnina.yaml")
        for rk in ("cpus", "memory_gb", "slurm_gres"):
            if rk not in g_res or g_res[rk] is None or str(g_res[rk]).strip() == "":
                raise ValueError(
                    f"FATAL: 'gnina.resources.{rk}' is required in gnina.yaml!"
                )
        g_cpus = int(str(g_res["cpus"]))
        g_mem = int(str(g_res["memory_gb"]))
        g_gres = str(g_res["slurm_gres"]).strip()
        if g_cpus <= 0 or g_mem <= 0:
            raise ValueError(
                "FATAL: 'gnina.resources.cpus' and 'memory_gb' must be positive integers!"
            )
        args.extend(
            [
                "--gnina_cpus",
                str(g_cpus),
                "--gnina_mem_gb",
                str(g_mem),
                "--gnina_gres",
                g_gres,
            ]
        )

        if "cnn_model" not in gnina_cfg or gnina_cfg["cnn_model"] is None:
            raise ValueError(
                'FATAL: \'gnina.cnn_model\' key is required in gnina.yaml (use "" for default ensemble)!'
            )
        cnn_val = str(gnina_cfg["cnn_model"]).strip()
        args.extend(["--cnn_model", cnn_val if cnn_val else "default"])

    if g_en:
        for yaml_k, nf_k in (
            ("precision", "glide_precision"),
            ("poses_per_lig", "poses_per_lig"),
            ("forcefield", "glide_forcefield"),
            ("epik_penalties", "glide_epik_penalties"),
            ("recep_vscale", "glide_recep_vscale"),
            ("lig_vscale", "glide_lig_vscale"),
            ("recep_ccut", "glide_recep_ccut"),
            ("lig_ccut", "glide_lig_ccut"),
            ("batch_size", "glide_batch_size"),
            ("postdock", "glide_postdock"),
        ):
            if yaml_k not in glide_cfg or glide_cfg[yaml_k] is None:
                raise ValueError(
                    f"FATAL: 'glide.{yaml_k}' is required in glide.yaml when Glide is enabled!"
                )
            val = glide_cfg[yaml_k]
            if isinstance(val, bool):
                args.extend([f"--{nf_k}", "true" if val else "false"])
            else:
                args.extend([f"--{nf_k}", str(val)])
        if int(str(glide_cfg["batch_size"])) <= 0:
            raise ValueError("FATAL: 'glide.batch_size' must be a positive integer!")

        gl_res = require_section(glide_cfg, "resources", "glide.yaml")
        for rk in ("cpus", "memory_gb"):
            if rk not in gl_res or gl_res[rk] is None:
                raise ValueError(
                    f"FATAL: 'glide.resources.{rk}' is required in glide.yaml!"
                )
        gl_cpus = int(str(gl_res["cpus"]))
        gl_mem = int(str(gl_res["memory_gb"]))
        if gl_cpus <= 0 or gl_mem <= 0:
            raise ValueError(
                "FATAL: 'glide.resources.cpus' and 'memory_gb' must be positive integers!"
            )
        args.extend(
            [
                "--glide_cpus",
                str(gl_cpus),
                "--glide_mem_gb",
                str(gl_mem),
            ]
        )

        lp_cfg = require_section(glide_cfg, "ligprep", "glide.yaml")
        for yaml_k, nf_k in (
            ("target_ph", "ligand_ph"),
            ("ph_tolerance", "ligand_ph_tol"),
            ("force_field", "ligprep_ff"),
            ("max_states", "max_states"),
        ):
            if yaml_k not in lp_cfg or lp_cfg[yaml_k] is None:
                raise ValueError(
                    f"FATAL: 'glide.ligprep.{yaml_k}' is required in glide.yaml!"
                )
            args.extend([f"--{nf_k}", str(lp_cfg[yaml_k])])
    else:
        args.extend(["--glide_batch_size", "0"])

    return args


def build_rescore_args(config: ConfigDict) -> list[str]:
    """Validates and builds Nextflow CLI arguments for standalone Prime MM-GBSA rescoring."""
    args: list[str] = []
    mem_cfg = optional_section(config, "membrane")
    if "enabled" in mem_cfg and bool(mem_cfg["enabled"]):
        args.extend(["--membrane", "true"])
    else:
        args.extend(["--membrane", "false"])
    return args
