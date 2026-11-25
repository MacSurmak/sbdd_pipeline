"""
File: cli/main.py
Description: Main CLI entrypoint for `sbdd` orchestrator tool.

ARCHITECTURAL LAWS:
  1. ZERO CLI ALIASES: Every command and flag MUST have strictly ONE canonical word/name.
     Never add flag/command aliases or attempt to guess user intent.
  2. DOCKING ENGINE POLICY: Uni-Dock is the sole primary docking engine of the platform.
     Glide, GNINA, and Prime MM-GBSA are legacy/optional tools and must never drive
     pipeline architecture or cache keys.
"""

import argparse
import sys
from typing import Final
from rich.console import Console
from cli.commands.add import add_fasta, add_ligand, add_receptor, add_traj
from cli.commands.dock import run_dock, run_redock
from cli.commands.dynamics import run_dynamics
from cli.commands.heal import run_heal
from cli.commands.md_setup import run_md_setup
from cli.commands.prep import run_prep
from cli.commands.promote import run_promote
from cli.commands.project import run_clean, run_init, run_md_init, run_status
from cli.commands.rescore import run_rescore
from cli.commands.analysis import (
    run_clean_traj,
    run_cluster,
    run_extract_medoids,
    run_flag_traj,
    run_metrics,
    run_mmpbsa,
    run_stratify,
)
from cli.commands.rm import remove_entity, remove_library_substances
from cli.commands.select_hits import run_select_hits
from cli.views.monitor import run_monitor
from cli.views.tree import print_tree

console: Final[Console] = Console()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="sbdd", description="SBDD Pipeline Nextflow HPC Orchestrator CLI"
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Available subcommands")

    # 0. add (Database Registration)
    p_add = subparsers.add_parser(
        "add", help="Register external files into the project database"
    )
    add_subs = p_add.add_subparsers(dest="add_type", required=True)

    # 0.1 add structure / receptor
    p_add_rec = add_subs.add_parser(
        "structure",
        help="Import macromolecular structure(s) into a Target",
    )
    p_add_rec.add_argument(
        "path",
        nargs="+",
        help="Path(s) or glob to structure file(s) (.pdb, .cif, .mae)",
    )
    p_add_rec.add_argument(
        "--target", help="Parent target name (e.g. RyR1, TSPO). Defaults to file stem."
    )
    p_add_rec.add_argument("--name", help="Unique identifier for this structural frame")
    p_add_rec.add_argument(
        "--cofactors",
        nargs="*",
        default=[],
        help="Cofactor residue names to retain (e.g. ATP, NADH, FAD)",
    )
    p_add_rec.add_argument(
        "--ions",
        nargs="*",
        default=[],
        help="Explicit ion residue names to retain (e.g. MG, ZN, CA, CL)",
    )
    p_add_rec.add_argument(
        "--ligand", help="Native ligand residue name inside structure (e.g. KVR, BTN)"
    )
    p_add_rec.add_argument(
        "--fasta", help="Explicit path to reference FASTA sequence for the target"
    )

    # 0.2 add fasta
    p_add_fasta = add_subs.add_parser(
        "fasta", help="Import reference FASTA sequence for a Target"
    )
    p_add_fasta.add_argument("path", help="Path to the .fasta file")

    # 0.3 add ligand
    p_add_lig = add_subs.add_parser(
        "ligand", help="Register a ligand library or individual molecule"
    )
    p_add_lig.add_argument("path", help="Path to the ligand file (.sdf)")
    p_add_lig.add_argument(
        "--name", help="Identifier for ligand (optional for multi-molecule SDF)"
    )
    p_add_lig.add_argument(
        "--library",
        help="Library name tag for Many-to-Many association (default: stem of input SDF file)",
    )
    p_add_lig.add_argument(
        "--force", action="store_true", help="Overwrite if name exists"
    )

    # 0.4 add traj
    p_add_traj = add_subs.add_parser(
        "traj", help="Register an existing MD trajectory replicate linked to a System"
    )
    p_add_traj.add_argument(
        "--system",
        required=True,
        help="Name of the System in DB (e.g. 9ZKE_crystal_holo)",
    )
    p_add_traj.add_argument(
        "--replicate",
        type=int,
        default=1,
        help="Replicate index (1, 2, 3...)",
    )
    p_add_traj.add_argument(
        "--raw-dir",
        help="Path to directory containing raw chunk files md_*.xtc and sys_ref.tpr",
    )
    p_add_traj.add_argument(
        "--xtc",
        help="Path to raw .xtc file or primary chunk (optional if --raw-dir is provided)",
    )
    p_add_traj.add_argument(
        "--tpr",
        required=True,
        help="Path to .tpr file (e.g. sys_ref.tpr)",
    )
    p_add_traj.add_argument(
        "--length_ns",
        type=float,
        default=0.0,
        help="Total simulation length in nanoseconds (e.g. 100.0)",
    )
    p_add_traj.add_argument(
        "--name",
        help="Unique name for this trajectory (default: <system>_rep<replicate>)",
    )
    p_add_traj.add_argument(
        "--clean-xtc",
        help="Explicit path to pre-cleaned .xtc (optional, if already cleaned)",
    )
    p_add_traj.add_argument(
        "--ref-pdb",
        help="Explicit path to dry reference .pdb (optional, if already cleaned)",
    )
    # 0.4 tree (strictly single canonical command name, zero aliases)
    p_tree = subparsers.add_parser(
        "tree", help="Show database lineage tree"
    )
    p_tree.add_argument(
        "--library",
        help="Expand detailed tree for a specific ligand library",
    )
    p_tree.add_argument(
        "--substance",
        help="Inspect specific substance lineage by name or InChIKey",
    )

    # 0.4 rm
    p_rm = subparsers.add_parser(
        "rm", help="Remove an item from the database by name or wipe library ligands"
    )
    p_rm.add_argument(
        "target", nargs="?", default=None, help="Name of the item to remove"
    )
    p_rm.add_argument(
        "--library",
        action="store_true",
        help="Remove all imported screening library substances while preserving crystal/medoid systems",
    )

    # Common options for orchestration
    def add_common_wf_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--local", action="store_true", help="Run locally without Slurm")
        p.add_argument(
            "--no-resume",
            action="store_true",
            help="Start from scratch without -resume",
        )
        p.add_argument(
            "--urgent",
            action="store_true",
            help="Route tasks to urgent Slurm partition",
        )

    # 1. init
    p_init = subparsers.add_parser("init", help="Initialize new project workspace")
    p_init.add_argument(
        "directory",
        nargs="?",
        default=".",
        help="Target project directory (default: current)",
    )
    p_init.add_argument(
        "--name", help="Explicit project name (default: auto-generated random name)"
    )
    p_init.add_argument(
        "--force", action="store_true", help="Overwrite existing templates"
    )

    # 1.5 heal
    p_heal = subparsers.add_parser(
        "heal", help="Physically repair missing loops in broken crystal frames via AI"
    )
    p_heal.add_argument("--target", help="Limit healing to specific Target")
    add_common_wf_args(p_heal)

    # 2. prep / prepare
    p_prep = subparsers.add_parser(
        "prep",
        help="Prepare raw receptor frames and in-situ poses into ready systems",
    )
    p_prep.add_argument(
        "--target",
        help="Prepare all raw frames for a specific Target",
    )
    p_prep.add_argument(
        "--frames",
        help="Comma-separated list of specific ReceptorFrame names to prepare",
    )
    add_common_wf_args(p_prep)

    # 3. dock (strictly single canonical command name and flags, zero aliases)
    p_dock = subparsers.add_parser(
        "dock",
        help="Run virtual screening / cross-docking of library ligands into ReceptorFrames (primary engine: Uni-Dock)",
    )
    p_dock.add_argument(
        "--target", help="Parent target name to dock into its ready frames"
    )
    p_dock.add_argument(
        "--frames",
        help="Comma-separated list of specific ready ReceptorFrame names",
    )
    p_dock.add_argument(
        "--library",
        help="Comma-separated list of Library names to dock (e.g. chembl_actives)",
    )
    p_dock.add_argument(
        "--ligands",
        help="Comma-separated list of ligand names from DB (default: all ready ligands in selected scope)",
    )
    p_dock.add_argument("--name", help="Name for the output DockingRun in DB")
    p_dock.add_argument(
        "--force",
        action="store_true",
        help="Bypass SQLite param_hash docking cache and recompute all selected pairs",
    )
    add_common_wf_args(p_dock)

    # 3.05 redock
    p_redock = subparsers.add_parser(
        "redock",
        help="Run 1-to-1 validation redocking of native ligands into their ReceptorFrames",
    )
    p_redock.add_argument(
        "--target", help="Parent target name to redock into its ready frames"
    )
    p_redock.add_argument(
        "--frames",
        help="Comma-separated list of specific ready ReceptorFrame names",
    )
    p_redock.add_argument("--name", help="Name for the output DockingRun in DB")
    add_common_wf_args(p_redock)

    # 3.1 select-hits
    p_hits = subparsers.add_parser(
        "select-hits",
        help="Select top candidate hits from docking rankings and promote to Systems",
    )
    p_hits.add_argument(
        "--poses", help="Name of PoseSet in DB to select hits from (default: latest)"
    )
    p_hits.add_argument(
        "--top", type=int, default=5, help="Number of top hits to extract (default: 5)"
    )
    p_hits.add_argument(
        "--system-prefix",
        default="hit",
        help="Prefix for generated Holo systems (default: hit)",
    )

    # 3.6 promote (DockedPose -> 3NF MD System)
    p_promote = subparsers.add_parser(
        "promote",
        help="Promote explicit (substance, frame, mode) docked poses into raw MD Systems",
    )
    p_promote.add_argument(
        "--file",
        help="CSV/TSV manifest with required columns: substance,frame,mode (optional: name)",
    )
    p_promote.add_argument("--substance", help="Substance name or InChIKey")
    p_promote.add_argument("--frame", help="Ready ReceptorFrame name")
    p_promote.add_argument("--mode", type=int, help="1-based docked pose mode index")
    p_promote.add_argument(
        "--run", help="Optional DockingRun name to disambiguate cached param_hash"
    )
    p_promote.add_argument("--name", help="Optional custom System name (single-pose mode)")
    p_promote.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing System with the same name",
    )

    # 4. mmgbsa / mm-gbsa
    p_rescore = subparsers.add_parser(
        "mmgbsa",
        help="Run standalone Prime MM-GBSA free energy evaluation on docked poses",
    )
    p_rescore.add_argument(
        "--run",
        default=None,
        help="Specific DockingRun identifier to evaluate in Prime MM-GBSA (defaults to latest)",
    )
    add_common_wf_args(p_rescore)

    # 5. md-init
    subparsers.add_parser(
        "md-init", help="Initialize editable MD protocol playlist"
    )

    # 5.5 md-setup
    p_mdsetup = subparsers.add_parser(
        "md-setup", help="Prepare MD topologies for raw systems (tLEaP/Declash)"
    )
    p_mdsetup.add_argument(
        "--systems",
        "--system",
        dest="systems",
        help="Comma-separated list of specific System names to setup",
    )
    p_mdsetup.add_argument(
        "--target", help="Setup all raw systems for a specific Target"
    )
    p_mdsetup.add_argument(
        "--force",
        action="store_true",
        help="Rebuild MD system topologies even for systems already in ready state",
    )
    p_mdsetup.add_argument(
        "--reparametrize",
        action="store_true",
        help="Force re-parametrization of small molecule quantum states (ORCA/Antechamber)",
    )
    add_common_wf_args(p_mdsetup)

    # 6. md / dynamics
    p_dyn = subparsers.add_parser(
        "dynamics",
        help="Execute chunked MD simulations for ready System(s) using protocol.txt playlist",
    )
    p_dyn.add_argument(
        "--systems",
        "--system",
        dest="systems",
        help="Comma-separated list of physical System names to simulate (from 'sbdd tree')",
    )
    p_dyn.add_argument(
        "--target", help="Simulate all ready Systems belonging to a specific Target"
    )
    p_dyn.add_argument(
        "--maxwarn",
        default=None,
        help="Explicit per-system grompp maxwarn overrides in format 'SYS=N[,SYS2=M]' (default: 0 for all)",
    )
    add_common_wf_args(p_dyn)

    # 7. traj-mmpbsa
    p_mmpbsa = subparsers.add_parser(
        "traj-mmpbsa",
        help="Run standalone MM-PBSA free energy calculation on clean trajectories",
    )
    p_mmpbsa.add_argument("--systems", help="Limit to specific System names")
    p_mmpbsa.add_argument("--target", help="Limit to specific Target")
    p_mmpbsa.add_argument(
        "--traj", help="Explicit comma-separated list of Trajectory names"
    )
    add_common_wf_args(p_mmpbsa)

    # 7.5 traj-stratify (Conformation-conditioned MM-PBSA energy stratification)
    p_strat = subparsers.add_parser(
        "traj-stratify",
        help="Stratify independent MM-PBSA evaluations across conformational macro-basins and compute Boltzmann total",
    )
    p_strat.add_argument(
        "--system", help="Physical system name to stratify (e.g. sys_RY12_clean_KVR)"
    )
    p_strat.add_argument(
        "--all",
        action="store_true",
        help="Stratify all eligible systems in the database",
    )
    p_strat.add_argument(
        "--clustering", help="Explicit name of the ClusteringRun to stratify against"
    )
    p_strat.add_argument(
        "--temp-k",
        type=float,
        help="Simulation temperature in Kelvin (default from DB)",
    )

    # 7.0 traj-flag
    p_flag = subparsers.add_parser(
        "traj-flag",
        help="Flag or disable a trajectory (e.g. ligand drifted/unbound) to exclude from clustering",
    )
    p_flag.add_argument("trajectory", help="Name of the Trajectory record in DB")
    p_flag.add_argument(
        "--status",
        choices=["cleaned", "drifted", "failed", "disabled", "raw"],
        default="drifted",
        help="Target QC status (default: drifted)",
    )
    p_flag.add_argument(
        "--disable", action="store_true", help="Shortcut to set status='disabled'"
    )
    p_flag.add_argument(
        "--enable", action="store_true", help="Shortcut to restore status='cleaned'"
    )

    # 7.1 traj-clean
    p_clean_tr = subparsers.add_parser(
        "traj-clean",
        help="Remove solvent, fix PBC, center on protein, and fit trajectory for all uncleaned runs",
    )
    p_clean_tr.add_argument(
        "--systems",
        help="Limit to specific System names",
    )
    p_clean_tr.add_argument(
        "--target",
        help="Limit to specific Target",
    )
    p_clean_tr.add_argument(
        "--traj", help="Explicit comma-separated list of Trajectory names"
    )
    add_common_wf_args(p_clean_tr)

    # 7.2 traj-metrics
    p_metrics = subparsers.add_parser(
        "traj-metrics",
        help="Calculate RMSD (protein, ligand, and cofactors), RMSF, and contacts for cleaned trajectories",
    )
    p_metrics.add_argument("--systems", help="Limit to specific System names")
    p_metrics.add_argument("--target", help="Limit to specific Target")
    p_metrics.add_argument(
        "--traj", help="Explicit comma-separated list of Trajectory names"
    )
    add_common_wf_args(p_metrics)

    # 8. traj-cluster
    p_cluster = subparsers.add_parser(
        "traj-cluster",
        help="Cluster clean MD trajectory ensembles using PCA/TICA + UMAP macro-basins (Preview by default)",
    )
    p_cluster.add_argument(
        "--systems",
        help="Limit clustering to specific System names",
    )
    p_cluster.add_argument(
        "--target",
        help="Limit clustering to a specific Target",
    )
    p_cluster.add_argument(
        "--traj", help="Explicit comma-separated list of Trajectory names"
    )
    p_cluster.add_argument(
        "--align-group",
        help="Basis group for coordinate superimposition (default from md.yaml, e.g. Backbone)",
    )
    p_cluster.add_argument(
        "--cluster-group",
        "--group",
        dest="cluster_group",
        help="Feature group for manifold reduction (e.g. Pocket, Backbone, Ligand, 'Pocket + Ligand')",
    )
    p_cluster.add_argument(
        "--dim-reduction",
        choices=["pca", "tica"],
        help="Dimensionality reduction engine: pca or tica (default from md.yaml)",
    )
    p_cluster.add_argument(
        "--algorithm",
        choices=["hdbscan", "hierarchical", "auto_kmeans", "kmeans"],
        help="Clustering algorithm (default from md.yaml: hdbscan)",
    )
    p_cluster.add_argument(
        "--rmsd-cutoff",
        type=float,
        help="Heavy-atom RMSD distance threshold in Å for hierarchical clustering (default: 1.5)",
    )
    p_cluster.add_argument(
        "--n-clusters",
        "-k",
        type=int,
        help="Number of physical macro-basins to partition (strictly for kmeans)",
    )
    p_cluster.add_argument(
        "--min-population",
        type=float,
        help="Population threshold (%%) for automated basin recommendation (default: 5.0)",
    )
    p_cluster.add_argument(
        "--name",
        help="Explicit identifier for the ClusteringRun record in database",
    )
    p_cluster.add_argument(
        "--save",
        action="store_true",
        help="Commit analytical clustering run and frame labeling into SQLite 3NF",
    )
    p_cluster.add_argument(
        "--overwrite",
        action="store_true",
        help="Cleanly overwrite an existing ClusteringRun of the same name in database",
    )
    p_cluster.add_argument(
        "--auto",
        "--yes",
        dest="auto",
        action="store_true",
        help="Headless non-interactive execution: automatically save clustering run into DB",
    )
    p_cluster.add_argument(
        "--force",
        action="store_true",
        help="Force re-clustering and bypass Nextflow caching",
    )
    add_common_wf_args(p_cluster)

    # 8.1 traj-extract-medoids (On-demand extraction of 3D receptor structures for docking)
    p_extract = subparsers.add_parser(
        "traj-extract-medoids",
        help="Extract 3D physical medoid receptor structures from a saved ClusteringRun for ensemble docking",
    )
    p_extract.add_argument(
        "--clustering",
        required=True,
        help="Explicit name of the ClusteringRun in database",
    )
    p_extract.add_argument(
        "--system",
        help="Optional specific System name to restrict extraction",
    )
    p_extract.add_argument(
        "--ranks",
        help="Comma-separated ranks to extract as ReceptorFrames (default: all)",
    )
    add_common_wf_args(p_extract)

    # 9. clean
    subparsers.add_parser(
        "clean", help="Clean /shared/work scratch directory for current project"
    )

    # 9. status
    subparsers.add_parser(
        "status", help="Inspect Slurm queue and Nextflow job status"
    )

    # 10. watch / progress
    p_watch = subparsers.add_parser(
        "watch",
        help="Monitor real-time task progress via cluster UDP telemetry",
    )
    p_watch.add_argument(
        "--port",
        type=int,
        default=8088,
        help="Telemetry relay UDP port (default: 8088)",
    )

    args = parser.parse_args()

    if not args.subcommand:
        parser.print_help()
        sys.exit(0)

    subcmd = args.subcommand

    if subcmd == "add":
        if args.add_type == "structure":
            add_receptor(
                paths=args.path if isinstance(args.path, list) else [args.path],
                target=args.target,
                name=args.name,
                cofactors=args.cofactors,
                ions=args.ions,
                ligand=args.ligand,
                fasta=args.fasta,
            )
        elif args.add_type == "fasta":
            add_fasta(path=args.path)
        elif args.add_type == "ligand":
            add_ligand(
                path=args.path,
                name=args.name,
                library=args.library,
                force=args.force,
            )
        elif args.add_type == "traj":
            add_traj(
                system=args.system,
                tpr=args.tpr,
                xtc=args.xtc,
                raw_dir=args.raw_dir,
                replicate=args.replicate,
                name=args.name,
                length_ns=args.length_ns,
                clean_xtc=args.clean_xtc,
                ref_pdb=args.ref_pdb,
            )
    elif subcmd == "tree":
        print_tree(library=args.library, substance=args.substance)
    elif subcmd == "rm":
        if args.library:
            remove_library_substances()
        elif args.target:
            for t_name in [x.strip() for x in args.target.split(",") if x.strip()]:
                remove_entity(name=t_name)
        else:
            console.print(
                "[bold red]FATAL: Specify an entity name or pass --library to 'sbdd rm'.[/bold red]"
            )
            sys.exit(1)
    elif subcmd == "init":
        run_init(directory=args.directory, name=args.name, force=args.force)
    elif subcmd == "heal":
        run_heal(
            target=args.target,
            urgent=args.urgent,
            local=args.local,
            resume=not args.no_resume,
        )
    elif subcmd == "md-init":
        run_md_init()
    elif subcmd == "status":
        run_status()
    elif subcmd == "clean":
        run_clean()
    elif subcmd == "prep":
        run_prep(
            target=args.target,
            frames=(
                [f.strip() for f in args.frames.split(",") if f.strip()]
                if args.frames
                else None
            ),
            urgent=args.urgent,
            local=args.local,
            resume=not args.no_resume,
        )
    elif subcmd == "dock":
        run_dock(
            target=args.target,
            frame_names=(
                [f.strip() for f in args.frames.split(",") if f.strip()]
                if args.frames
                else None
            ),
            library_names=(
                [lib.strip() for lib in args.library.split(",") if lib.strip()]
                if args.library
                else None
            ),
            ligand_names=(
                [n.strip() for n in args.ligands.split(",") if n.strip()]
                if args.ligands
                else None
            ),
            name=args.name,
            force=args.force,
            urgent=args.urgent,
            local=args.local,
            resume=not args.no_resume,
        )
    elif subcmd == "redock":
        run_redock(
            target=args.target,
            frame_names=(
                [f.strip() for f in args.frames.split(",") if f.strip()]
                if args.frames
                else None
            ),
            name=args.name,
            urgent=args.urgent,
            local=args.local,
            resume=not args.no_resume,
        )
    elif subcmd == "promote":
        run_promote(
            manifest_file=args.file,
            substance=args.substance,
            frame=args.frame,
            mode=args.mode,
            run_name=args.run,
            name=args.name,
            force=args.force,
        )
    elif subcmd == "mmgbsa":
        run_rescore(
            run_name=args.run,
            urgent=args.urgent,
            local=args.local,
            resume=not args.no_resume,
        )
    elif subcmd == "select-hits":
        run_select_hits(
            poses_name=args.poses,
            top_n=args.top,
            system_prefix=args.system_prefix,
        )
    elif subcmd == "md-setup":
        run_md_setup(
            systems=(
                [s.strip() for s in args.systems.split(",") if s.strip()]
                if args.systems
                else None
            ),
            target=args.target,
            force=args.force,
            reparametrize=args.reparametrize,
            urgent=args.urgent,
            local=args.local,
            resume=not args.no_resume,
        )
    elif subcmd == "dynamics":
        run_dynamics(
            systems=(
                [s.strip() for s in args.systems.split(",") if s.strip()]
                if args.systems
                else None
            ),
            target=args.target,
            urgent=args.urgent,
            local=args.local,
            resume=not args.no_resume,
            maxwarn=args.maxwarn,
        )
    elif subcmd == "traj-flag":
        run_flag_traj(
            trajectory=args.trajectory,
            status=args.status,
            disable=args.disable,
            enable=args.enable,
        )
    elif subcmd == "traj-clean":
        run_clean_traj(
            systems=(
                [s.strip() for s in args.systems.split(",") if s.strip()]
                if args.systems
                else None
            ),
            target=args.target,
            traj_names=(
                [t.strip() for t in args.traj.split(",") if t.strip()]
                if args.traj
                else None
            ),
            urgent=args.urgent,
            local=args.local,
            resume=not args.no_resume,
        )
    elif subcmd == "traj-mmpbsa":
        run_mmpbsa(
            systems=(
                [s.strip() for s in args.systems.split(",") if s.strip()]
                if args.systems
                else None
            ),
            target=args.target,
            traj_names=(
                [t.strip() for t in args.traj.split(",") if t.strip()]
                if args.traj
                else None
            ),
            urgent=args.urgent,
            local=args.local,
            resume=not args.no_resume,
        )
    elif subcmd == "traj-stratify":
        run_stratify(
            system=args.system,
            all_systems=args.all,
            clustering=args.clustering,
            temp_k=args.temp_k,
        )
    elif subcmd == "traj-metrics":
        run_metrics(
            systems=(
                [s.strip() for s in args.systems.split(",") if s.strip()]
                if args.systems
                else None
            ),
            target=args.target,
            traj_names=(
                [t.strip() for t in args.traj.split(",") if t.strip()]
                if args.traj
                else None
            ),
            urgent=args.urgent,
            local=args.local,
            resume=not args.no_resume,
        )
    elif subcmd == "traj-cluster":
        run_cluster(
            systems=(
                [s.strip() for s in args.systems.split(",") if s.strip()]
                if args.systems
                else None
            ),
            target=args.target,
            traj_names=(
                [t.strip() for t in args.traj.split(",") if t.strip()]
                if args.traj
                else None
            ),
            align_group=args.align_group,
            cluster_group=args.cluster_group,
            dim_reduction=args.dim_reduction,
            algorithm=args.algorithm,
            n_clusters=args.n_clusters,
            rmsd_cutoff=args.rmsd_cutoff,
            min_population=args.min_population,
            name=args.name,
            save=args.save,
            overwrite=args.overwrite,
            auto=args.auto,
            force=args.force,
            urgent=args.urgent,
            local=args.local,
            resume=not args.no_resume,
        )
    elif subcmd == "traj-extract-medoids":
        run_extract_medoids(
            clustering=args.clustering,
            system=args.system,
            ranks=args.ranks,
            urgent=args.urgent,
            local=args.local,
            resume=not args.no_resume,
        )
    elif subcmd == "watch":
        run_monitor(port=args.port)


if __name__ == "__main__":
    main()
