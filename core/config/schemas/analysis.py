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

from core.config.base import ConfigDict, optional_section, parse_bool, require_section


def validate_analysis_sampling_config(config: ConfigDict) -> dict[str, float]:
    """
    Central Single Source of Truth validation for trajectory sampling stride.
    Guarantees that MM-PBSA, Clustering, and Stratification share an identical time grid.
    """
    md_cfg = require_section(config, "md_simulation", "md.yaml")
    sampling_cfg = require_section(md_cfg, "analysis_sampling", "md.yaml")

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
    """Strict non-mutating Fail-Fast validation of MM-PBSA thermodynamic parameters."""
    mmpbsa_cfg = require_section(config, "mmpbsa", "mmpbsa.yaml")
    md_cfg = require_section(config, "md_simulation", "md.yaml")
    prod_cfg = require_section(md_cfg, "production", "md.yaml")
    sys_build = require_section(md_cfg, "system_build", "md.yaml")

    for dup_key in ("temperature", "salt_conc"):
        if dup_key in mmpbsa_cfg:
            raise ValueError(
                f"FATAL SSOT VIOLATION: Duplicate key 'mmpbsa.{dup_key}' is forbidden in mmpbsa.yaml! "
                "Specify temperature and salt_conc exclusively in configs/md.yaml."
            )

    sampling = validate_analysis_sampling_config(config)
    mmpbsa_out: ConfigDict = dict(mmpbsa_cfg)
    mmpbsa_out["start_ns"] = sampling["start_ns"]
    mmpbsa_out["sample_interval_ps"] = sampling["sample_interval_ps"]

    if (
        "per_residue_decomp" not in mmpbsa_cfg
        or mmpbsa_cfg["per_residue_decomp"] is None
        or mmpbsa_cfg["per_residue_decomp"] == ""
    ):
        raise ValueError(
            "FATAL: Missing required parameter 'mmpbsa.per_residue_decomp' in mmpbsa.yaml!"
        )
    mmpbsa_out["per_residue_decomp"] = parse_bool(
        mmpbsa_cfg["per_residue_decomp"], "mmpbsa.per_residue_decomp"
    )

    if (
        "temperature" not in prod_cfg
        or prod_cfg["temperature"] is None
        or prod_cfg["temperature"] == ""
    ):
        raise ValueError(
            "FATAL: Missing required parameter 'md_simulation.production.temperature' in md.yaml!"
        )
    eff_temp = float(str(prod_cfg["temperature"]))
    if eff_temp <= 0.0:
        raise ValueError(
            f"FATAL: 'md_simulation.production.temperature' must be positive Kelvin, got: {eff_temp}"
        )
    mmpbsa_out["temperature"] = eff_temp

    if (
        "salt_conc" not in sys_build
        or sys_build["salt_conc"] is None
        or sys_build["salt_conc"] == ""
    ):
        raise ValueError(
            "FATAL: Missing required parameter 'md_simulation.system_build.salt_conc' in md.yaml!"
        )
    mmpbsa_out["salt_conc"] = float(str(sys_build["salt_conc"]))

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
    mmpbsa_out["cpus"] = cpus_val
    mmpbsa_out["memory_gb"] = mem_val

    solv = require_section(mmpbsa_cfg, "solvation", "mmpbsa.yaml")
    for s_key in ("gb_model", "pb_fillratio", "emem", "indi"):
        if s_key not in solv or solv[s_key] is None:
            raise ValueError(
                f"FATAL: 'mmpbsa.solvation.{s_key}' is required in mmpbsa.yaml!"
            )

    mmpbsa_out["gb_model"] = int(str(solv["gb_model"]))
    mmpbsa_out["pb_fillratio"] = float(str(solv["pb_fillratio"]))
    mmpbsa_out["emem"] = float(str(solv["emem"]))
    mmpbsa_out["indi"] = float(str(solv["indi"]))

    return mmpbsa_out


def validate_clustering_config(config: ConfigDict) -> ConfigDict:
    """Strict non-mutating Fail-Fast validation of conformational landscape clustering parameters."""
    md_cfg = require_section(config, "md_simulation", "md.yaml")
    prod_cfg = require_section(md_cfg, "production", "md.yaml")
    cluster_cfg = require_section(md_cfg, "clustering", "md.yaml")

    if "temp_k" in cluster_cfg:
        raise ValueError(
            "FATAL SSOT VIOLATION: Duplicate key 'md_simulation.clustering.temp_k' is forbidden in md.yaml! "
            "Specify simulation temperature exclusively in md_simulation.production.temperature."
        )

    if (
        "temperature" not in prod_cfg
        or prod_cfg["temperature"] is None
        or prod_cfg["temperature"] == ""
    ):
        raise ValueError(
            "FATAL: Missing required parameter 'md_simulation.production.temperature' in md.yaml!"
        )
    eff_temp = float(str(prod_cfg["temperature"]))
    if eff_temp <= 0.0:
        raise ValueError(
            f"FATAL: 'md_simulation.production.temperature' must be positive Kelvin, got: {eff_temp}"
        )

    sampling = validate_analysis_sampling_config(config)
    cluster_out: ConfigDict = dict(cluster_cfg)
    cluster_out["start_ns"] = sampling["start_ns"]
    cluster_out["sample_interval_ps"] = sampling["sample_interval_ps"]
    cluster_out["temp_k"] = eff_temp

    for key in (
        "align_group",
        "cluster_group",
        "dim_reduction",
        "algorithm",
        "tica_lag_ns",
        "variance_cutoff",
        "pocket_radius",
        "min_cluster_population",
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

    cluster_out["auto_promote"] = parse_bool(
        cluster_cfg["auto_promote"], "md_simulation.clustering.auto_promote"
    )
    plateau_out: ConfigDict = dict(plateau_cfg)
    plateau_out["enabled"] = parse_bool(
        plateau_cfg["enabled"],
        "md_simulation.clustering.plateau_detection.enabled",
    )
    plateau_out["enforce_cluster_continuity"] = parse_bool(
        plateau_cfg["enforce_cluster_continuity"],
        "md_simulation.clustering.plateau_detection.enforce_cluster_continuity",
    )
    cluster_out["plateau_detection"] = plateau_out

    return cluster_out


def build_clean_config_dict(config: ConfigDict) -> ConfigDict:
    """Validates and builds the embedded `config` dictionary for `clean_plan.json`."""
    md_cfg = require_section(config, "md_simulation", "md.yaml")
    prod = require_section(md_cfg, "production", "md.yaml")

    for pbc_k in ("pbc_center", "pbc_extract"):
        if pbc_k not in md_cfg or not md_cfg[pbc_k]:
            raise ValueError(f"FATAL: 'md_simulation.{pbc_k}' is required in md.yaml!")
    if "chunk_size_ns" not in prod or prod["chunk_size_ns"] is None:
        raise ValueError(
            "FATAL: 'md_simulation.production.chunk_size_ns' is required in md.yaml!"
        )

    return {
        "pbc_center": str(md_cfg["pbc_center"]),
        "pbc_extract": str(md_cfg["pbc_extract"]),
        "chunk_size_ns": float(str(prod["chunk_size_ns"])),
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
    mem_cfg = optional_section(config, "membrane")
    is_mem = (
        parse_bool(mem_cfg["enabled"], "membrane.enabled")
        if ("enabled" in mem_cfg and mem_cfg["enabled"] is not None)
        else False
    )
    return {
        "start_ns": float(str(val_m["start_ns"])),
        "sample_interval_ps": float(str(val_m["sample_interval_ps"])),
        "temperature": float(str(val_m["temperature"])),
        "salt_conc": float(str(val_m["salt_conc"])),
        "membrane": is_mem,
        "per_residue_decomp": parse_bool(
            val_m["per_residue_decomp"], "mmpbsa.per_residue_decomp"
        ),
        "method": str(val_m["method"]),
        "gb_model": int(str(val_m["gb_model"])),
        "emem": float(str(val_m["emem"])),
        "indi": float(str(val_m["indi"])),
        "fillratio": float(str(val_m["pb_fillratio"])),
    }


def build_analyze_args(config: ConfigDict) -> list[str]:
    """
    Validates analysis configuration and returns strictly Slurm hardware resource
    limits for MM-PBSA when enabled. Manual `sbdd traj-mmpbsa` explicitly supplies
    MM-PBSA resources even if `mmpbsa.enabled` is false.
    """
    _ = build_clean_config_dict(config)
    _ = build_metrics_config_dict(config)
    _ = build_cluster_config_dict(config)
    args: list[str] = []

    mmpbsa_cfg = optional_section(config, "mmpbsa")
    if (
        mmpbsa_cfg
        and "enabled" in mmpbsa_cfg
        and parse_bool(mmpbsa_cfg["enabled"], "mmpbsa.enabled")
    ):
        val_m = validate_mmpbsa_config(config)
        args.extend(
            [
                "--mmpbsa_cpus",
                str(val_m["cpus"]),
                "--mmpbsa_mem_gb",
                str(val_m["memory_gb"]),
            ]
        )
    return args
