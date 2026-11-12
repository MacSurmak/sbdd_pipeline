"""
=========================================================================================
MODULE: core.config.schemas.md
=========================================================================================
ARCHITECTURAL ROLE:
  Validates all parameters governing:
    1. Small-molecule quantum/GNN parametrization (`validate_ligand_parametrization_config`,
       `build_parametrize_args`): ORCA 6 RESP, OpenFF AshGC GNN, and Antechamber AM1-BCC.
    2. MD system topology assembly (`build_md_setup_args`): AMBER ff19SB / Lipid21 / OPC3,
       Hydrogen Mass Repartitioning (HMR), Packmol-Memgen lipid bilayer packing, and
       rigid-body molecular de-clashing.
    3. Production MD simulation (`build_dynamics_args`): GPU shard division against
       `/etc/slurm/gres.conf`, timestep vs HMR verification, and static chunk bounds.
=========================================================================================
"""

from pathlib import Path
from core.config.loader import (
    SLURM_GRES_CONF_PATH,
    ConfigDict,
    require_section,
    resolve_cluster_gpu_shards,
)


def validate_ligand_parametrization_config(config: ConfigDict) -> ConfigDict:
    """Strict Fail-Fast validation for small-molecule charge and force-field parametrization."""
    md_cfg = require_section(config, "md_simulation", "md.yaml")
    param_cfg = require_section(md_cfg, "ligand_parametrization", "md.yaml")

    method = (
        str(param_cfg["method"]).strip()
        if ("method" in param_cfg and param_cfg["method"] is not None)
        else ""
    )
    if method not in ("resp", "bcc", "ashgc"):
        raise ValueError(
            f"FATAL: Invalid or missing 'md_simulation.ligand_parametrization.method': '{method}'. "
            "Supported methods are 'ashgc' (OpenFF GNN), 'resp' (ORCA 6 quantum ESP), or 'bcc' (AM1-BCC)."
        )

    ff = (
        str(param_cfg["forcefield"]).strip()
        if ("forcefield" in param_cfg and param_cfg["forcefield"] is not None)
        else ""
    )
    valid_forcefields = (
        "gaff",
        "gaff2",
        "openff-2.3.0",
        "openff-2.2.1",
        "openff-2.1.0",
    )
    if ff not in valid_forcefields:
        raise ValueError(
            f"FATAL: Invalid or missing 'md_simulation.ligand_parametrization.forcefield': '{ff}'. "
            f"Supported small molecule force fields are {list(valid_forcefields)}."
        )

    if method == "ashgc" and not ff.startswith("openff"):
        raise ValueError(
            f"FATAL: Charge method 'ashgc' (OpenFF GNN) requires an OpenFF force field, but got '{ff}'!"
        )

    if method == "resp":
        orca_cfg = require_section(param_cfg, "orca", "md.yaml")
        for k in ("nprocs", "maxcore_mb"):
            if k not in orca_cfg or orca_cfg[k] is None or str(orca_cfg[k]).strip() == "":
                raise ValueError(
                    f"FATAL: Required key 'md_simulation.ligand_parametrization.orca.{k}' is missing or empty in md.yaml!"
                )
        if int(str(orca_cfg["nprocs"])) <= 0:
            raise ValueError(
                f"FATAL: orca.nprocs must be a positive integer, got: {orca_cfg['nprocs']}"
            )
        if int(str(orca_cfg["maxcore_mb"])) <= 0:
            raise ValueError(
                f"FATAL: orca.maxcore_mb must be a positive integer, got: {orca_cfg['maxcore_mb']}"
            )
    elif method == "bcc":
        bcc_cfg = require_section(param_cfg, "bcc", "md.yaml")
        for k in ("scfconv", "grms_tol"):
            if k not in bcc_cfg or bcc_cfg[k] is None or str(bcc_cfg[k]).strip() == "":
                raise ValueError(
                    f"FATAL: Required key 'md_simulation.ligand_parametrization.bcc.{k}' is missing or empty in md.yaml!"
                )

    return param_cfg


def build_parametrize_args(config: ConfigDict) -> list[str]:
    """Builds Nextflow CLI arguments for the on-demand `parametrize` workflow."""
    param_cfg = validate_ligand_parametrization_config(config)
    method = str(param_cfg["method"])
    ff = str(param_cfg["forcefield"])
    args: list[str] = [
        "--param_method",
        method,
        "--param_ff",
        ff,
    ]
    if method == "resp":
        orca = require_section(param_cfg, "orca", "md.yaml")
        nprocs = int(str(orca["nprocs"]))
        maxcore = int(str(orca["maxcore_mb"]))
        total_mem_mb = (nprocs * maxcore) + 2048
        args.extend(
            [
                "--orca_nprocs",
                str(nprocs),
                "--orca_maxcore",
                str(maxcore),
                "--orca_total_mem_mb",
                str(total_mem_mb),
            ]
        )
    elif method == "bcc":
        bcc = require_section(param_cfg, "bcc", "md.yaml")
        args.extend(
            [
                "--bcc_scfconv",
                str(bcc["scfconv"]),
                "--bcc_grms_tol",
                str(bcc["grms_tol"]),
            ]
        )
    return args


def build_md_setup_args(config: ConfigDict) -> list[str]:
    """Validates and builds Nextflow CLI arguments for the `md-setup` topology workflow."""
    args: list[str] = []
    md_cfg = require_section(config, "md_simulation", "md.yaml")
    sys_build = require_section(md_cfg, "system_build", "md.yaml")

    for yaml_k, nf_k in (
        ("protein_forcefield", "protein_forcefield"),
        ("gaff_forcefield", "gaff_forcefield"),
        ("lipid_forcefield", "lipid_forcefield"),
        ("water_leaprc", "water_leaprc"),
        ("water_box", "water_box"),
        ("box_type", "box_type"),
        ("box_padding", "box_padding"),
        ("ss_cutoff", "ss_cutoff"),
        ("salt_conc", "md_salt_conc"),
        ("hmr_mass", "hmr_mass"),
    ):
        if yaml_k not in sys_build or sys_build[yaml_k] is None:
            raise ValueError(
                f"FATAL: 'md_simulation.system_build.{yaml_k}' is required!"
            )
        args.extend([f"--{nf_k}", str(sys_build[yaml_k])])

    if "hmr" not in sys_build or sys_build["hmr"] is None:
        raise ValueError(
            "FATAL: 'md_simulation.system_build.hmr' boolean is required in md.yaml!"
        )
    if float(str(sys_build["hmr_mass"])) <= 1.008:
        raise ValueError(
            "FATAL: 'md_simulation.system_build.hmr_mass' must be > 1.008 Da!"
        )
    args.extend(["--hmr", "true" if bool(sys_build["hmr"]) else "false"])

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
    args.extend(
        ["--water_names", ",".join(str(x) for x in sys_build["water_names"])]
    )
    args.extend(["--ion_names", ",".join(str(x) for x in sys_build["ion_names"])])

    mem_cfg = require_section(config, "membrane", "membrane.yaml")
    if "enabled" not in mem_cfg or mem_cfg["enabled"] is None:
        raise ValueError(
            "FATAL: 'membrane' section with explicit 'enabled' boolean is required in membrane.yaml!"
        )

    if bool(mem_cfg["enabled"]):
        args.extend(["--membrane", "true"])
        lipids = require_section(mem_cfg, "lipids", "membrane.yaml")
        upper = require_section(lipids, "upper_leaflet", "membrane.yaml")
        lower = require_section(lipids, "lower_leaflet", "membrane.yaml")
        for flag, leaflet, key in (
            ("--upper_lipids", upper, "composition"),
            ("--upper_ratio", upper, "ratio"),
            ("--lower_lipids", lower, "composition"),
            ("--lower_ratio", lower, "ratio"),
        ):
            if key not in leaflet or not leaflet[key]:
                raise ValueError(
                    f"FATAL: Membrane is enabled but {flag.replace('--', '')} is missing in membrane.yaml!"
                )
            args.extend([flag, str(leaflet[key])])

        pad_cfg = require_section(mem_cfg, "padding", "membrane.yaml")
        if (
            "lipid_padding" not in pad_cfg
            or pad_cfg["lipid_padding"] is None
            or "box_padding" not in pad_cfg
            or pad_cfg["box_padding"] is None
        ):
            raise ValueError(
                "FATAL: 'membrane.padding.lipid_padding' and 'membrane.padding.box_padding' are required in membrane.yaml!"
            )
        args.extend(["--lipid_padding", str(pad_cfg["lipid_padding"])])
        idx_bp = args.index("--box_padding")
        args[idx_bp + 1] = str(pad_cfg["box_padding"])

        pack_cfg = require_section(mem_cfg, "packing", "membrane.yaml")
        if (
            "nloop" not in pack_cfg
            or pack_cfg["nloop"] is None
            or "nloop_all" not in pack_cfg
            or pack_cfg["nloop_all"] is None
        ):
            raise ValueError(
                "FATAL: 'membrane.packing.nloop' and 'membrane.packing.nloop_all' must be explicitly specified in membrane.yaml!"
            )
        nloop_val = int(str(pack_cfg["nloop"]))
        nloop_all_val = int(str(pack_cfg["nloop_all"]))
        if nloop_val <= 0 or nloop_all_val <= 0:
            raise ValueError(
                "FATAL: 'membrane.packing.nloop' and 'nloop_all' must be positive integers!"
            )
        args.extend(
            [
                "--packmol_nloop",
                str(nloop_val),
                "--packmol_nloop_all",
                str(nloop_all_val),
            ]
        )

        if (
            "lipid_names" not in mem_cfg
            or not isinstance(mem_cfg["lipid_names"], list)
            or not mem_cfg["lipid_names"]
        ):
            raise ValueError(
                "FATAL: 'membrane.lipid_names' must be a non-empty list in membrane.yaml!"
            )
        args.extend(
            ["--lipid_names", ",".join(str(x) for x in mem_cfg["lipid_names"])]
        )
    else:
        args.extend(["--membrane", "false"])
        args.extend(["--lipid_names", ""])

    declash = require_section(md_cfg, "declash", "md.yaml")
    for yaml_k, nf_k in (
        ("cutoff", "declash_cutoff"),
        ("niter", "declash_niter"),
        ("damping", "declash_damping"),
        ("max_move", "declash_max_move"),
        ("jitter", "declash_jitter"),
        ("tolerance", "declash_tol"),
    ):
        if yaml_k not in declash or declash[yaml_k] is None:
            raise ValueError(f"FATAL: 'md_simulation.declash.{yaml_k}' is required!")
        args.extend([f"--{nf_k}", str(declash[yaml_k])])

    if (
        "restraint_forces" not in sys_build
        or not isinstance(sys_build["restraint_forces"], list)
        or not sys_build["restraint_forces"]
    ):
        raise ValueError(
            "FATAL: 'restraint_forces' must be a non-empty list of force constants!"
        )
    args.extend(
        [
            "--md_restraints_fc",
            ",".join(str(x) for x in sys_build["restraint_forces"]),
        ]
    )

    prod_cfg = require_section(md_cfg, "production", "md.yaml")
    if "restraints_fc" not in prod_cfg or prod_cfg["restraints_fc"] is None:
        raise ValueError(
            "FATAL: 'md_simulation.production.restraints_fc' is required in md.yaml!"
        )
    prod_fc_val = int(float(str(prod_cfg["restraints_fc"])))
    args.extend(["--prod_restraints_fc", str(prod_fc_val)])
    if prod_fc_val > 0:
        if "restraints_group" not in prod_cfg or not prod_cfg["restraints_group"]:
            raise ValueError(
                "FATAL: 'md_simulation.production.restraints_group' is required when restraints_fc > 0!"
            )
        args.extend(["--prod_restraints_group", str(prod_cfg["restraints_group"])])

    return args


def build_dynamics_args(config: ConfigDict, project_dir: Path) -> list[str]:
    """Validates and builds Nextflow CLI arguments for chunked production MD (`dynamics`)."""
    args: list[str] = ["--run_md", "true"]
    md_cfg = require_section(config, "md_simulation", "md.yaml")
    exec_cfg = require_section(md_cfg, "execution", "md.yaml")

    for k in (
        "minim_flags",
        "eq_flags",
        "prod_flags",
        "cpus",
        "memory_gb",
        "jobs_per_gpu",
    ):
        if k not in exec_cfg or exec_cfg[k] is None:
            raise ValueError(
                f"FATAL: 'md_simulation.execution.{k}' is required in md.yaml!"
            )
    md_cpus = int(str(exec_cfg["cpus"]))
    md_mem_gb = int(str(exec_cfg["memory_gb"]))
    jobs_per_gpu = int(str(exec_cfg["jobs_per_gpu"]))
    if md_cpus <= 0 or md_mem_gb <= 0 or jobs_per_gpu <= 0:
        raise ValueError(
            "FATAL: 'md_simulation.execution.cpus', 'memory_gb', and 'jobs_per_gpu' must be positive integers!"
        )

    total_gpu_shards = resolve_cluster_gpu_shards(SLURM_GRES_CONF_PATH)
    if total_gpu_shards % jobs_per_gpu != 0:
        raise ValueError(
            f"FATAL: 'md_simulation.execution.jobs_per_gpu' ({jobs_per_gpu}) must evenly divide "
            f"the cluster GPU shard capacity ({total_gpu_shards} in {SLURM_GRES_CONF_PATH})!"
        )
    shards_per_job = total_gpu_shards // jobs_per_gpu

    for k in ("minim_flags", "eq_flags", "prod_flags"):
        args.extend([f"--{k}", str(exec_cfg[k])])
    args.extend(
        [
            "--md_cpus",
            str(md_cpus),
            "--md_mem_gb",
            str(md_mem_gb),
            "--md_gres",
            f"shard:{shards_per_job}",
        ]
    )

    prod_cfg = require_section(md_cfg, "production", "md.yaml")
    sys_build = require_section(md_cfg, "system_build", "md.yaml")
    if "hmr" not in sys_build or sys_build["hmr"] is None:
        raise ValueError(
            "FATAL: 'md_simulation.system_build.hmr' is required in md.yaml!"
        )

    for yaml_k, nf_k in (
        ("total_time_ns", "md_total_ns"),
        ("chunk_size_ns", "md_chunk_ns"),
        ("replicates", "md_replicates"),
        ("dt_ps", "md_dt"),
        ("compressibility", "md_compressibility"),
        ("tau_p", "md_tau_p"),
    ):
        if yaml_k not in prod_cfg or prod_cfg[yaml_k] is None:
            raise ValueError(f"FATAL: 'md_simulation.production.{yaml_k}' is required!")
        args.extend([f"--{nf_k}", str(prod_cfg[yaml_k])])

    if float(str(prod_cfg["dt_ps"])) > 0.0025 and not bool(sys_build["hmr"]):
        raise ValueError(
            "FATAL: Timestep dt_ps > 0.0025 ps requires 'md_simulation.system_build.hmr: true' in md.yaml!"
        )

    tot_ns = float(str(prod_cfg["total_time_ns"]))
    chk_ns = float(str(prod_cfg["chunk_size_ns"]))
    if chk_ns <= 0 or tot_ns <= 0:
        raise ValueError("FATAL: total_time_ns and chunk_size_ns must be positive!")
    num_chunks = int(round(tot_ns / chk_ns))
    if abs(tot_ns - num_chunks * chk_ns) > 1e-4:
        raise ValueError(
            f"FATAL: total_time_ns ({tot_ns}) must be an exact multiple of chunk_size_ns ({chk_ns})!"
        )
    if num_chunks < 1 or num_chunks > 20:
        raise ValueError(
            f"FATAL: Required number of MD chunks ({num_chunks}) exceeds supported static DAG limit (1..20)!"
        )

    if "restraints_fc" not in prod_cfg or prod_cfg["restraints_fc"] is None:
        raise ValueError(
            "FATAL: 'md_simulation.production.restraints_fc' is required in md.yaml!"
        )
    prod_fc_val = int(float(str(prod_cfg["restraints_fc"])))
    args.extend(["--prod_restraints_fc", str(prod_fc_val)])
    if prod_fc_val > 0:
        if "restraints_group" not in prod_cfg or not prod_cfg["restraints_group"]:
            raise ValueError(
                "FATAL: 'md_simulation.production.restraints_group' is required when restraints_fc > 0!"
            )
        args.extend(["--prod_restraints_group", str(prod_cfg["restraints_group"])])

    protocol_dir = project_dir / "configs" / "md_protocol"
    if not protocol_dir.exists():
        raise FileNotFoundError(
            f"FATAL: MD Protocol directory not found: {protocol_dir}. Run 'sbdd md-init' first."
        )
    args.extend(["--md_protocol", str(protocol_dir.resolve())])

    return args
