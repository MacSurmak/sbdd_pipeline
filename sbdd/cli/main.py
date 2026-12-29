"""Thin v2 CLI entrypoint (`sbdd`) delegating to orchestration and monitoring."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from rich.console import Console

from sbdd.cli.db_cmds import handle_db_command, register_db_subcommands
from sbdd.cli.doctor import run_doctor
from sbdd.cli.monitor import run_monitor
from sbdd.cli.project_cmds import (
    PROJECT_SUBCOMMANDS,
    handle_project_command,
    register_project_subcommands,
)
from sbdd.config import ConfigRepository
from sbdd.engines.admet import register_admet_adapters
from sbdd.engines.docking import register_docking_adapters
from sbdd.engines.analysis import register_analysis_adapters
from sbdd.engines.gromacs import register_gromacs_adapters
from sbdd.engines.md_setup import register_md_setup_adapters
from sbdd.engines.param import register_param_adapters
from sbdd.engines.prep.adapters import register_prep_adapters
from sbdd.orchestration import EngineRegistry, run_worker_spec_file, run_worker_spec_key
from sbdd.storage import NfsArtifactStore

DEFAULT_WATCH_PORT: Final[int] = 8088



def build_parser() -> argparse.ArgumentParser:
    """Constructs the v2 CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="sbdd",
        description="SBDD Pipeline v2 — Modular Slurm + Python HPC Drug Discovery Platform",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    register_project_subcommands(subparsers)
    register_db_subcommands(subparsers)

    p_watch = subparsers.add_parser(
        "watch",
        help="Monitor real-time task progress via cluster UDP telemetry",
    )
    p_watch.add_argument(
        "--port",
        type=int,
        default=DEFAULT_WATCH_PORT,
        help="Telemetry relay UDP port (default: 8088)",
    )

    p_doctor = subparsers.add_parser(
        "doctor",
        help="Validate /etc/sbdd/pipeline.yaml, ArtifactStore, Slurm, and container tools",
    )
    p_doctor.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Explicit path to pipeline.yaml (defaults to SBDD_PIPELINE_CONFIG or /etc/sbdd/pipeline.yaml)",
    )

    p_worker = subparsers.add_parser(
        "worker",
        help="Execute a serialized TaskSpec JSON inside node-local $SLURM_TMPDIR",
    )
    p_worker.add_argument(
        "spec_ref",
        type=str,
        help="ArtifactStore spec URI (store://<key>) or local TaskSpec JSON path",
    )
    p_worker.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Explicit path to pipeline.yaml",
    )
    return parser


def dispatch(argv: Sequence[str] | None = None) -> int:
    """Parses CLI arguments and executes the selected v2 command."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand in PROJECT_SUBCOMMANDS:
        return handle_project_command(args, console=Console())
    if args.subcommand == "db":
        return handle_db_command(args, console=Console())
    if args.subcommand == "watch":
        run_monitor(port=args.port)
        return 0
    if args.subcommand == "doctor":
        return run_doctor(config_path=args.config)
    if args.subcommand == "worker":
        pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
        if pipeline_cfg.storage.backend != "nfs" or pipeline_cfg.storage.nfs_root is None:
            raise RuntimeError(
                f"Unsupported storage backend for worker CLI: {pipeline_cfg.storage.backend!r}"
            )
        store = NfsArtifactStore(root_dir=pipeline_cfg.storage.nfs_root)
        registry = EngineRegistry()
        register_prep_adapters(
            registry,
            schrodinger_bin=pipeline_cfg.tools.schrodinger_bin,
            immers_bin=pipeline_cfg.tools.immers_bin,
        )
        register_docking_adapters(registry, unidock_bin=pipeline_cfg.tools.unidock_bin)
        register_admet_adapters(registry)
        register_param_adapters(registry, orca_bin=pipeline_cfg.tools.orca_bin)
        register_md_setup_adapters(registry, gromacs_bin=pipeline_cfg.tools.gromacs_bin)
        register_gromacs_adapters(registry, gromacs_bin=pipeline_cfg.tools.gromacs_bin)
        register_analysis_adapters(
            registry,
            gromacs_bin=pipeline_cfg.tools.gromacs_bin,
            schrodinger_bin=pipeline_cfg.tools.schrodinger_bin,
            gmx_mmpbsa_bin=pipeline_cfg.tools.gmx_mmpbsa_bin,
            mpirun_bin=pipeline_cfg.tools.mpirun_bin,
        )
        if args.spec_ref.startswith("store://"):
            result = run_worker_spec_key(
                spec_key=args.spec_ref.removeprefix("store://"),
                store=store,
                registry=registry,
                tmpdir_env_var=pipeline_cfg.slurm.tmpdir_env_var,
            )
        else:
            result = run_worker_spec_file(
                spec_path=Path(args.spec_ref),
                store=store,
                registry=registry,
                tmpdir_env_var=pipeline_cfg.slurm.tmpdir_env_var,
            )
        return 0 if result.status == "succeeded" else 1
    raise RuntimeError(f"Unhandled subcommand: {args.subcommand!r}")


def main(argv: Sequence[str] | None = None) -> None:
    """Console script entrypoint for `sbdd`."""
    sys.exit(dispatch(argv))


if __name__ == "__main__":
    main()
