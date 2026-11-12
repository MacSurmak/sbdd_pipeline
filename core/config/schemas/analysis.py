"""
=========================================================================================
MODULE: core.config.schemas.analysis
=========================================================================================
ARCHITECTURAL ROLE:
  Enforces the Single Source of Truth (SSOT) for post-MD trajectory analysis:
    1. `validate_analysis_sampling_config`: Guarantees that MM-PBSA, TICA/PCA clustering,
       and free-energy stratification share an identical `(start_ns, sample_interval_ps)`
       time grid so bijective Point-to-State projection is mathematically exact.
    2. `validate_mmpbsa_config`: Validates continuum solvation parameters (`gb_model`,
       `pb_fillratio`, `emem`, `indi`, `temperature`, `salt_conc`, `resources`).
    3. `validate_clustering_config`: Validates manifold dimensionality reduction,
       macro-basin partitioning, and Exclusion-First plateau detection parameters.
=========================================================================================
"""

from core.config.base import ConfigDict, optional_section, require_section


def validate_analysis_sampling_config(config: ConfigDict) -> dict[str, float]:
    """
    Central Single Source of Truth validation for trajectory sampling stride.
    Guarantees that MM-PBSA, Clustering, and Stratification share an identical time grid.
    """
    sampling_cfg = optional_section(config, "analysis_sampling")
    if not sampling_cfg:
        md_cfg = optional_section(config, "md_simulation")
        sampling_cfg = optional_section(md_cfg, "analysis_sampling")

    if not sampling_cfg:
        m_cfg = optional_section(config, "mmpbsa")
        if "start_ns" in m_cfg and "sample_interval_ps" in m_cfg:
            sampling_cfg = {
                "start_ns": m_cfg["start_ns"],
                "sample_interval_ps": m_cfg["sample_interval_ps"],
            }
        else:
            raise ValueError(
                "FATAL SSOT VIOLATION: Missing required 'analysis_sampling' configuration block in md.yaml!\n"
                "Both MM-PBSA and Clustering must derive their sampling stride from this single source of truth."
            )

    for key in ("start_ns", "sample_interval_ps"):
        if (
            key not in sampling_cfg
            or sampling_cfg[key] is None
            or sampling_cfg[key] == ""
        ):
            raise ValueError(
                f"FATAL: Missing required parameter 'analysis_sampling.{key}' in md.yaml! "
                "Silent fallbacks are strictly forbidden by architectural law."
            )

    start_ns = float(str(sampling_cfg["start_ns"]))
    interval_ps = float(str(sampling_cfg["sample_interval_ps"]))

    if start_ns < 0.0:
        raise ValueError(
            f"FATAL: 'analysis_sampling.start_ns' must be non-negative, got: {start_ns}"
        )
    if interval_ps <= 0.0:
        raise ValueError(
            f"FATAL: 'analysis_sampling.sample_interval_ps' must be positive, got: {interval_ps}"
        )

    return {"start_ns": start_ns, "sample_interval_ps": interval_ps}


def validate_mmpbsa_config(config: ConfigDict) -> ConfigDict:
    """Strict Fail-Fast validation of MM-PBSA thermodynamic parameters."""
    mmpbsa_cfg = require_section(config, "mmpbsa", "mmpbsa.yaml")

    sampling = validate_analysis_sampling_config(config)
    mmpbsa_cfg["start_ns"] = sampling["start_ns"]
    mmpbsa_cfg["sample_interval_ps"] = sampling["sample_interval_ps"]

    for key in ("temperature", "salt_conc", "per_residue_decomp"):
        if key not in mmpbsa_cfg or mmpbsa_cfg[key] is None or mmpbsa_cfg[key] == "":
            raise ValueError(
                f"FATAL: Missing required parameter 'mmpbsa.{key}' in mmpbsa.yaml! "
                "Silent fallbacks and default constants are strictly forbidden by architectural law."
            )

    if float(str(mmpbsa_cfg["temperature"])) <= 0.0:
        raise ValueError(
            f"FATAL: 'temperature' must be positive Kelvin, got: {mmpbsa_cfg['temperature']}"
        )

    if "method" not in mmpbsa_cfg or not mmpbsa_cfg["method"]:
        raise ValueError("FATAL: 'mmpbsa.method' is required in mmpbsa.yaml!")
    method = str(mmpbsa_cfg["method"]).strip().lower()
    if method not in ("auto", "gb", "pb"):
        raise ValueError(
            f"FATAL: Invalid mmpbsa.method: '{method}'. Must be 'auto', 'gb', or 'pb'."
        )

    res_block = require_section(mmpbsa_cfg, "resources", "mmpbsa.yaml")
    for r_key in ("cpus", "memory_gb"):
        if r_key not in res_block or res_block[r_key] is None:
            raise ValueError(
                f"FATAL: 'mmpbsa.resources.{r_key}' is required in mmpbsa.yaml!"
            )
    cpus_val = int(str(res_block["cpus"]))
    mem_val = int(str(res_block["memory_gb"]))
    if cpus_val <= 0 or mem_val <= 0:
        raise ValueError(
            "FATAL: 'mmpbsa.resources.cpus' and 'memory_gb' must be positive integers!"
        )
    mmpbsa_cfg["cpus"] = cpus_val
    mmpbsa_cfg["memory_gb"] = mem_val

    solv = require_section(mmpbsa_cfg, "solvation", "mmpbsa.yaml")
    for s_key in ("gb_model", "pb_fillratio", "emem", "indi"):
        if s_key not in solv or solv[s_key] is None:
            raise ValueError(
                f"FATAL: 'mmpbsa.solvation.{s_key}' is required in mmpbsa.yaml!"
            )

    mmpbsa_cfg["gb_model"] = int(str(solv["gb_model"]))
    mmpbsa_cfg["pb_fillratio"] = float(str(solv["pb_fillratio"]))
    mmpbsa_cfg["emem"] = float(str(solv["emem"]))
    mmpbsa_cfg["indi"] = float(str(solv["indi"]))

    return mmpbsa_cfg


def validate_clustering_config(config: ConfigDict) -> ConfigDict:
    """Strict Fail-Fast validation of conformational landscape clustering parameters."""
    md_cfg = require_section(config, "md_simulation", "md.yaml")
    cluster_cfg = require_section(md_cfg, "clustering", "md.yaml")

    sampling = validate_analysis_sampling_config(config)
    cluster_cfg["start_ns"] = sampling["start_ns"]
    cluster_cfg["sample_interval_ps"] = sampling["sample_interval_ps"]

    for key in (
        "align_group",
        "cluster_group",
        "dim_reduction",
        "algorithm",
        "tica_lag_ns",
        "variance_cutoff",
        "pocket_radius",
        "min_cluster_population",
        "temp_k",
        "auto_promote",
    ):
        if key not in cluster_cfg or cluster_cfg[key] is None or cluster_cfg[key] == "":
            raise ValueError(
                f"FATAL: Missing required clustering parameter 'md_simulation.clustering.{key}' in md.yaml! "
                "Silent fallbacks and default constants are strictly forbidden by architectural law."
            )

    dim_red = str(cluster_cfg["dim_reduction"]).strip().lower()
    if dim_red not in ("pca", "tica"):
        raise ValueError(
            f"FATAL: Unsupported dimensionality reduction method '{dim_red}' in md.yaml! "
            "Must be strictly 'pca' or 'tica'."
        )

    algo = str(cluster_cfg["algorithm"]).strip().lower()
    if algo not in ("hdbscan", "hierarchical", "auto_kmeans", "kmeans"):
        raise ValueError(
            f"FATAL: Unsupported clustering algorithm '{algo}' in md.yaml! "
            "Must be strictly 'hdbscan', 'hierarchical', 'auto_kmeans', or 'kmeans'."
        )

    for k_req in ("rmsd_cutoff", "n_clusters"):
        if k_req not in cluster_cfg or cluster_cfg[k_req] is None:
            raise ValueError(
                f"FATAL: Missing required clustering parameter 'md_simulation.clustering.{k_req}' in md.yaml!"
            )

    if algo == "hierarchical" and float(str(cluster_cfg["rmsd_cutoff"])) <= 0.0:
        raise ValueError(
            f"FATAL: 'rmsd_cutoff' must be positive for hierarchical clustering, got: {cluster_cfg['rmsd_cutoff']}"
        )

    if algo in ("kmeans", "auto_kmeans") and int(str(cluster_cfg["n_clusters"])) < 1:
        raise ValueError(
            f"FATAL: 'n_clusters' must be a positive integer >= 1, got: {cluster_cfg['n_clusters']}"
        )

    var_cut = float(str(cluster_cfg["variance_cutoff"]))
    if var_cut <= 0.0 or var_cut > 1.0:
        raise ValueError(
            f"FATAL: 'variance_cutoff' must be a fraction within (0.0, 1.0], got: {cluster_cfg['variance_cutoff']}"
        )

    if float(str(cluster_cfg["temp_k"])) <= 0.0:
        raise ValueError(
            f"FATAL: 'temp_k' must be a positive absolute temperature in Kelvin, got: {cluster_cfg['temp_k']}"
        )

    plateau_cfg = require_section(
        cluster_cfg, "plateau_detection", "configs/md.yaml (under clustering)"
    )

    for p_key in (
        "enabled",
        "paradigm",
        "smoothing_tau_ns",
        "significance_z_crit",
        "dilation_buffer_ns",
        "min_dwell_ns",
        "enforce_cluster_continuity",
    ):
        if (
            p_key not in plateau_cfg
            or plateau_cfg[p_key] is None
            or plateau_cfg[p_key] == ""
        ):
            raise ValueError(
                f"FATAL CONFIGURATION ERROR: Missing required parameter 'md_simulation.clustering.plateau_detection.{p_key}' "
                "in configs/md.yaml! All parameters must be explicitly specified."
            )

    p_paradigm = str(plateau_cfg["paradigm"]).strip().lower()
    valid_paradigms = ("adaptive_zscore", "macro_step", "running_range", "inverted_vel")
    if p_paradigm not in valid_paradigms:
        raise ValueError(
            f"FATAL: Invalid plateau_detection.paradigm: '{p_paradigm}'. Must be one of {list(valid_paradigms)}."
        )

    if float(str(plateau_cfg["smoothing_tau_ns"])) <= 0.0:
        raise ValueError("FATAL: plateau_detection.smoothing_tau_ns must be positive!")
    if float(str(plateau_cfg["significance_z_crit"])) <= 0.0:
        raise ValueError(
            "FATAL: plateau_detection.significance_z_crit must be positive!"
        )
    if float(str(plateau_cfg["dilation_buffer_ns"])) < 0.0:
        raise ValueError(
            "FATAL: plateau_detection.dilation_buffer_ns must be non-negative!"
        )
    if float(str(plateau_cfg["min_dwell_ns"])) <= 0.0:
        raise ValueError("FATAL: plateau_detection.min_dwell_ns must be positive!")

    return cluster_cfg


def build_clean_config_dict(config: ConfigDict) -> ConfigDict:
    """Validates and builds the embedded `config` dictionary for `clean_plan.json`."""
    md_cfg = require_section(config, "md_simulation", "md.yaml")
    sys_build = require_section(md_cfg, "system_build", "md.yaml")
    prod = require_section(md_cfg, "production", "md.yaml")
    mem_cfg = require_section(config, "membrane", "membrane.yaml")

    for pbc_k in ("pbc_center", "pbc_extract"):
        if pbc_k not in md_cfg or not md_cfg[pbc_k]:
            raise ValueError(f"FATAL: 'md_simulation.{pbc_k}' is required in md.yaml!")
    if "chunk_size_ns" not in prod or prod["chunk_size_ns"] is None:
        raise ValueError(
            "FATAL: 'md_simulation.production.chunk_size_ns' is required in md.yaml!"
        )
    if (
        "water_names" not in sys_build
        or not isinstance(sys_build["water_names"], list)
        or not sys_build["water_names"]
    ):
        raise ValueError(
            "FATAL: 'md_simulation.system_build.water_names' must be a non-empty list in md.yaml!"
        )
    if (
        "ion_names" not in sys_build
        or not isinstance(sys_build["ion_names"], list)
        or not sys_build["ion_names"]
    ):
        raise ValueError(
            "FATAL: 'md_simulation.system_build.ion_names' must be a non-empty list in md.yaml!"
        )

    lipid_list = (
        [str(x) for x in mem_cfg["lipid_names"]]
        if (
            "enabled" in mem_cfg
            and bool(mem_cfg["enabled"])
            and "lipid_names" in mem_cfg
            and isinstance(mem_cfg["lipid_names"], list)
        )
        else []
    )
    return {
        "pbc_center": str(md_cfg["pbc_center"]),
        "pbc_extract": str(md_cfg["pbc_extract"]),
        "chunk_size_ns": float(str(prod["chunk_size_ns"])),
        "water_names": ",".join(str(x) for x in sys_build["water_names"]),
        "ion_names": ",".join(str(x) for x in sys_build["ion_names"]),
        "lipid_names": ",".join(lipid_list),
    }


def build_metrics_config_dict(config: ConfigDict) -> ConfigDict:
    """Validates and builds the embedded `config` dictionary for `metrics_plan.json`."""
    md_cfg = require_section(config, "md_simulation", "md.yaml")
    metrics = require_section(md_cfg, "metrics", "md.yaml")
    for k in ("heavy_cutoff", "hyd_cutoff", "pol_cutoff"):
        if k not in metrics or metrics[k] is None:
            raise ValueError(
                f"FATAL: 'md_simulation.metrics.{k}' is required in md.yaml!"
            )
    return {
        "metric_heavy": float(str(metrics["heavy_cutoff"])),
        "metric_hyd": float(str(metrics["hyd_cutoff"])),
        "metric_pol": float(str(metrics["pol_cutoff"])),
    }


def build_cluster_config_dict(config: ConfigDict) -> ConfigDict:
    """Validates and builds the embedded `config` dictionary for `cluster_plan.json`."""
    val_c = validate_clustering_config(config)
    return {
        "align_group": str(val_c["align_group"]),
        "cluster_group": str(val_c["cluster_group"]),
        "dim_reduction": str(val_c["dim_reduction"]),
        "algorithm": str(val_c["algorithm"]),
        "start_ns": float(str(val_c["start_ns"])),
        "sample_interval_ps": float(str(val_c["sample_interval_ps"])),
        "tica_lag_ns": float(str(val_c["tica_lag_ns"])),
        "variance_cutoff": float(str(val_c["variance_cutoff"])),
        "pocket_radius": float(str(val_c["pocket_radius"])),
        "n_clusters": int(str(val_c["n_clusters"])),
        "rmsd_cutoff": float(str(val_c["rmsd_cutoff"])),
        "min_pop": float(str(val_c["min_cluster_population"])),
        "temp_k": float(str(val_c["temp_k"])),
    }


def build_mmpbsa_config_dict(config: ConfigDict) -> ConfigDict:
    """Validates and builds the embedded `config` dictionary for `mmpbsa_plan.json`."""
    val_m = validate_mmpbsa_config(config)
    mem_cfg = require_section(config, "membrane", "membrane.yaml")
    return {
        "start_ns": float(str(val_m["start_ns"])),
        "sample_interval_ps": float(str(val_m["sample_interval_ps"])),
        "temperature": float(str(val_m["temperature"])),
        "salt_conc": float(str(val_m["salt_conc"])),
        "membrane": bool(mem_cfg["enabled"]) if "enabled" in mem_cfg else False,
        "per_residue_decomp": bool(val_m["per_residue_decomp"]),
        "method": str(val_m["method"]),
        "gb_model": int(str(val_m["gb_model"])),
        "emem": float(str(val_m["emem"])),
        "indi": float(str(val_m["indi"])),
        "fillratio": float(str(val_m["pb_fillratio"])),
    }


def build_analyze_args(config: ConfigDict) -> list[str]:
    """Validates and builds Nextflow CLI arguments for the `md-analyze` workflow."""
    args: list[str] = []
    md_cfg = require_section(config, "md_simulation", "md.yaml")
    metrics = require_section(md_cfg, "metrics", "md.yaml")
    for k, flag in (
        ("heavy_cutoff", "--metric_heavy"),
        ("hyd_cutoff", "--metric_hyd"),
        ("pol_cutoff", "--metric_pol"),
    ):
        if k not in metrics or metrics[k] is None:
            raise ValueError(
                f"FATAL: 'md_simulation.metrics.{k}' is required in md.yaml!"
            )
        args.extend([flag, str(metrics[k])])

    for pbc_k in ("pbc_center", "pbc_extract"):
        if pbc_k not in md_cfg or not md_cfg[pbc_k]:
            raise ValueError(
                f"FATAL: 'md_simulation.{pbc_k}' is required in md.yaml!"
            )
        args.extend([f"--{pbc_k}", str(md_cfg[pbc_k])])

    sys_build = require_section(md_cfg, "system_build", "md.yaml")
    if (
        "water_names" not in sys_build
        or not isinstance(sys_build["water_names"], list)
        or not sys_build["water_names"]
    ):
        raise ValueError(
            "FATAL: 'md_simulation.system_build.water_names' must be a non-empty list in md.yaml!"
        )
    if (
        "ion_names" not in sys_build
        or not isinstance(sys_build["ion_names"], list)
        or not sys_build["ion_names"]
    ):
        raise ValueError(
            "FATAL: 'md_simulation.system_build.ion_names' must be a non-empty list in md.yaml!"
        )
    water_list = [str(x) for x in sys_build["water_names"]]
    ion_list = [str(x) for x in sys_build["ion_names"]]
    args.extend(["--water_names", ",".join(water_list)])
    args.extend(["--ion_names", ",".join(ion_list)])

    mem_cfg = require_section(config, "membrane", "membrane.yaml")
    if "enabled" not in mem_cfg or mem_cfg["enabled"] is None:
        raise ValueError("FATAL: 'membrane.enabled' is required in membrane.yaml!")
    if bool(mem_cfg["enabled"]):
        args.extend(["--membrane", "true"])
        if (
            "lipid_names" not in mem_cfg
            or not isinstance(mem_cfg["lipid_names"], list)
            or not mem_cfg["lipid_names"]
        ):
            raise ValueError(
                "FATAL: 'membrane.lipid_names' must be a non-empty list in membrane.yaml!"
            )
        lipid_list = [str(x) for x in mem_cfg["lipid_names"]]
        args.extend(["--lipid_names", ",".join(lipid_list)])
        if "thickness" in mem_cfg and mem_cfg["thickness"] is not None:
            args.extend(["--membrane_thickness", str(mem_cfg["thickness"])])
    else:
        args.extend(["--membrane", "false"])
        args.extend(["--lipid_names", ""])

    val_sampling = validate_analysis_sampling_config(config)
    args.extend(
        [
            "--analysis_start_ns",
            str(val_sampling["start_ns"]),
            "--analysis_sample_interval_ps",
            str(val_sampling["sample_interval_ps"]),
        ]
    )

    mmpbsa_cfg = optional_section(config, "mmpbsa")
    if "enabled" in mmpbsa_cfg and bool(mmpbsa_cfg["enabled"]):
        val_mmpbsa = validate_mmpbsa_config(config)
        args.extend(
            [
                "--per_residue_decomp",
                "true" if bool(val_mmpbsa["per_residue_decomp"]) else "false",
                "--mmpbsa_method",
                str(val_mmpbsa["method"]),
                "--mmpbsa_gb_model",
                str(val_mmpbsa["gb_model"]),
                "--mmpbsa_emem",
                str(val_mmpbsa["emem"]),
                "--mmpbsa_indi",
                str(val_mmpbsa["indi"]),
                "--mmpbsa_fillratio",
                str(val_mmpbsa["pb_fillratio"]),
                "--mmpbsa_cpus",
                str(val_mmpbsa["cpus"]),
                "--mmpbsa_mem_gb",
                str(val_mmpbsa["memory_gb"]),
            ]
        )

    prod = optional_section(md_cfg, "production")
    temp = (
        prod["temperature"]
        if ("temperature" in prod and prod["temperature"] is not None)
        else (
            mmpbsa_cfg["temperature"]
            if ("temperature" in mmpbsa_cfg and mmpbsa_cfg["temperature"] is not None)
            else None
        )
    )
    salt = (
        sys_build["salt_conc"]
        if ("salt_conc" in sys_build and sys_build["salt_conc"] is not None)
        else (
            mmpbsa_cfg["salt_conc"]
            if ("salt_conc" in mmpbsa_cfg and mmpbsa_cfg["salt_conc"] is not None)
            else None
        )
    )
    if temp is not None:
        args.extend(["--md_temperature", str(temp)])
    if salt is not None:
        args.extend(["--md_salt_conc", str(salt)])

    cluster_cfg = optional_section(md_cfg, "clustering")
    if cluster_cfg:
        val_cluster = validate_clustering_config(config)
        args.extend(
            [
                "--cluster_align_group",
                str(val_cluster["align_group"]),
                "--cluster_feature_group",
                str(val_cluster["cluster_group"]),
                "--cluster_dim_reduction",
                str(val_cluster["dim_reduction"]),
                "--cluster_algorithm",
                str(val_cluster["algorithm"]),
                "--cluster_rmsd_cutoff",
                str(val_cluster["rmsd_cutoff"]),
                "--cluster_tica_lag_ns",
                str(val_cluster["tica_lag_ns"]),
                "--cluster_variance_cutoff",
                str(val_cluster["variance_cutoff"]),
                "--cluster_n_clusters",
                str(val_cluster["n_clusters"]),
                "--cluster_pocket_radius",
                str(val_cluster["pocket_radius"]),
                "--cluster_min_pop",
                str(val_cluster["min_cluster_population"]),
                "--cluster_temp_k",
                str(val_cluster["temp_k"]),
                "--cluster_auto_promote",
                "true" if bool(val_cluster["auto_promote"]) else "false",
            ]
        )

    return args
