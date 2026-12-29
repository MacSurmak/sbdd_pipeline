"""Thin CLI subcommand handlers for v2 project lifecycle, import, prep, dock, redock, reconcile, and tables."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
import tempfile
from typing import Final

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.markup import escape
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

from sbdd.cli.views import (
    render_docking_table,
    render_prep_summary_table,
    render_project_status,
    render_project_tree,
    render_substance_lineage,
    render_resolved_config_table,
    render_slurm_queue_status,
)
from sbdd.config import (
    DEFAULT_PIPELINE_CONFIG_PATH,
    ConfigRepository,
    ScopeType,
    list_project_membrane_presets,
    resolve_effective_config,
    set_config_override,
    unset_config_override,
)
from sbdd.db import project_session
from sbdd.engines.gromacs import print_grompp_audit_jsonl
from sbdd.orchestration import (
    PROJECT_CONFIG_FILENAME,
    SlurmEngine,
    SlurmWaitSnapshot,
    format_job_id_ranges,
    SlurmJobSubmission,
    TaskResult,
    get_project_tree_snapshot,
    clean_project_scratch,
    get_substance_lineage,
    query_slurm_queue,
    remove_all_libraries,
    remove_entity,
    import_fasta,
    import_ligands,
    import_receptor,
    init_project,
    open_store_from_pipeline,
    reconcile_prep_manifest,
    run_prep,
)
from sbdd.orchestration.docking_service import (
    DockingReconcileResult,
    export_docking_tables,
    reconcile_docking_manifest,
    run_dock,
    run_redock,
)
from sbdd.orchestration.profile_service import (
    DEFAULT_ADMET_BATCH_SIZE,
    reconcile_profile_manifest,
    run_profile,
)
from sbdd.orchestration.md_setup_service import (
    reconcile_md_setup_manifest,
    run_md_setup,
)
from sbdd.orchestration.analysis_service import (
    TrajectoryMetricsSummaryRow,
    flag_trajectory,
    run_clean_traj,
    run_md_metrics,
)
from sbdd.orchestration.free_energy_service import (
    MmpbsaReplicatePreview,
    SystemStratifyResult,
    run_mmpbsa,
    run_stratify,
)
from sbdd.orchestration.cluster_service import (
    ClusterSystemPreview,
    run_cluster,
    run_extract_medoids,
)
from sbdd.orchestration.dynamics_service import (
    reconcile_dynamics_manifest,
    run_dynamics,
)
from sbdd.orchestration.promote_service import run_promote
from sbdd.orchestration.param_service import (
    reconcile_param_manifest,
    run_param,
)
from sbdd.storage import ArtifactStore


PROJECT_SUBCOMMANDS: Final[frozenset[str]] = frozenset(
    {
        "init",
        "add",
        "tree",
        "status",
        "prep",
        "dock",
        "redock",
        "config",
        "tables",
        "profile",
        "param",
        "md-setup",
        "promote",
        "dynamics",
        "clean-traj",
        "flag-traj",
        "metrics",
        "cluster",
        "extract-medoids",
        "mmpbsa",
        "stratify",
        "rm",
        "clean",
    }
)


def _register_docking_subcommands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_dock = subparsers.add_parser(
        "dock", help="Run GPU Uni-Dock virtual screening with 3NF physical param_hash caching"
    )
    p_dock.add_argument("--name", default=None, help="DockingRun name")
    p_dock.add_argument("--target", default=None, help="Dock only into frames of this Target")
    p_dock.add_argument("--frames", nargs="*", default=None, help="Dock only into named ReceptorFrames")
    p_dock.add_argument("--library", default=None, help="Dock only ligands from comma-separated Library name(s)")
    p_dock.add_argument("--ligands", nargs="*", default=None, help="Dock only named/InChIKey ligands")
    p_dock.add_argument("--ref-ligand", type=Path, default=None, help="Override pocket reference ligand")
    p_dock.add_argument("--box-dims", default=None, help="Override box size as 'sx,sy,sz' in Angstroms")
    p_dock.add_argument("--force", action="store_true", help="Bypass 3NF param_hash cache and overwrite docked poses")
    p_dock.add_argument("--local", action="store_true", help="Execute Uni-Dock locally via NodeRunner")
    p_dock.add_argument("--urgent", action="store_true", help="Submit Slurm jobs to urgent partition")
    p_dock.add_argument("--nodelist", default=None, help="Pin Slurm jobs to specific node(s), e.g. bigcomp,RTX4060")
    p_dock.add_argument("--exclude", default=None, help="Exclude specific Slurm node(s), e.g. andrey-MS-7C96")
    p_dock.add_argument("--config", type=Path, default=None, help="Explicit pipeline.yaml path")

    p_redock = subparsers.add_parser(
        "redock", help="Run 1-to-1 holo cognate redocking with automorphism-aware in-situ RMSD"
    )
    p_redock.add_argument("--name", default=None, help="DockingRun name")
    p_redock.add_argument("--target", default=None, help="Redock only holo frames of this Target")
    p_redock.add_argument("--frames", nargs="*", default=None, help="Redock only named ReceptorFrames")
    p_redock.add_argument("--box-dims", default=None, help="Override box size as 'sx,sy,sz' in Angstroms")
    p_redock.add_argument("--force", action="store_true", help="Bypass 3NF param_hash cache and overwrite redocked poses")
    p_redock.add_argument("--local", action="store_true", help="Execute locally via NodeRunner")
    p_redock.add_argument("--urgent", action="store_true", help="Submit Slurm jobs to urgent partition")
    p_redock.add_argument("--nodelist", default=None, help="Pin Slurm jobs to specific node(s), e.g. bigcomp,RTX4060")
    p_redock.add_argument("--exclude", default=None, help="Exclude specific Slurm node(s), e.g. andrey-MS-7C96")
    p_redock.add_argument("--config", type=Path, default=None, help="Explicit pipeline.yaml path")

    p_tables = subparsers.add_parser(
        "tables", help="Display ranked screening/redocking tables and export CSV/TSV"
    )
    p_tables.add_argument("--run", default=None, help="Filter by DockingRun name")
    p_tables.add_argument(
        "--mode",
        default=None,
        choices=("screening", "redocking"),
        help="Filter by docking run mode",
    )
    p_tables.add_argument("--out", type=Path, default=None, help="Optional CSV/TSV export file path")
    p_tables.add_argument(
        "--format",
        dest="fmt",
        default="csv",
        choices=("csv", "tsv"),
        help="Export delimiter format",
    )

    p_param = subparsers.add_parser(
        "param",
        help="Parametrize ligand/cofactor SubstanceStates (ORCA RESP / AshGC / AM1-BCC)",
    )
    p_param.add_argument(
        "--system",
        default=None,
        help="Comma-separated MdSystem names to parametrize",
    )
    p_param.add_argument(
        "--state",
        default=None,
        help="Comma-separated SubstanceState hashes to parametrize",
    )
    p_param.add_argument(
        "--forcefield",
        choices=("openff-2.3.0", "openff-2.2.1", "gaff2", "gaff"),
        default=None,
        help="Override ligand forcefield from project.yaml",
    )
    p_param.add_argument(
        "--charge-method",
        dest="charge_method",
        choices=("resp", "ashgc", "bcc"),
        default=None,
        help="Override ligand charge method from project.yaml",
    )
    p_param.add_argument(
        "--reparametrize",
        action="store_true",
        help="Ignore cached mol2/frcmod topologies and recompute",
    )
    p_param.add_argument(
        "--local",
        action="store_true",
        help="Execute parametrization locally instead of submitting Slurm CPU jobs",
    )
    p_param.add_argument(
        "--urgent",
        action="store_true",
        help="Submit Slurm jobs to the urgent partition",
    )
    p_param.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        help="Report cache status and missing states without launching jobs",
    )
    p_param.add_argument("--nodelist", default=None, help="Slurm --nodelist constraint")
    p_param.add_argument("--exclude", default=None, help="Slurm --exclude constraint")
    p_param.add_argument("--config", type=Path, default=None, help="Path to pipeline.yaml")

    p_profile = subparsers.add_parser(
        "profile",
        help="Compute 2D RDKit physchem/SA/alerts, backfill LE, and run CPU ADMET-AI 2.0.1",
    )
    p_profile.add_argument(
        "--library", default=None, help="Profile only substances from comma-separated Library name(s)"
    )
    p_profile.add_argument(
        "--run", default=None, help="Profile substances from a named DockingRun"
    )
    p_profile.add_argument(
        "--top", type=int, default=None, help="Limit --run profiling to top-K unique substances"
    )
    p_profile.add_argument(
        "--ligands", nargs="*", default=None, help="Profile specific named/InChIKey substances"
    )
    p_profile.add_argument(
        "--physchem-only",
        action="store_true",
        help="Run deterministic RDKit physchem/QED/SA/alert profiling only (skip ADMET-AI)",
    )
    p_profile.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_ADMET_BATCH_SIZE,
        help="Molecules per CPU ADMET-AI Slurm batch (default: 500)",
    )
    p_profile.add_argument(
        "--force", action="store_true", help="Recompute and overwrite cached profiles"
    )
    p_profile.add_argument(
        "--local", action="store_true", help="Execute ADMET-AI locally via NodeRunner"
    )
    p_profile.add_argument(
        "--urgent", action="store_true", help="Submit ADMET-AI Slurm jobs to urgent partition"
    )
    p_profile.add_argument(
        "--nodelist", default=None, help="Pin ADMET-AI Slurm jobs to specific node(s)"
    )
    p_profile.add_argument(
        "--exclude", default=None, help="Exclude specific Slurm node(s) from ADMET-AI jobs"
    )
    p_profile.add_argument(
        "--config", type=Path, default=None, help="Explicit pipeline.yaml path"
    )


def _register_md_setup_subcommand(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_md_setup = subparsers.add_parser(
        "md-setup",
        help="Build solvated/membrane GROMACS topologies with lazy parametrization and Spectral HMR",
    )
    p_md_setup.add_argument(
        "--systems",
        nargs="*",
        default=None,
        help="Assemble only named MdSystem(s)",
    )
    p_md_setup.add_argument(
        "--target",
        default=None,
        help="Assemble only MdSystem(s) belonging to this Target",
    )
    p_md_setup.add_argument(
        "--force",
        action="store_true",
        help="Rebuild MdSystem(s) even if already in state='ready'",
    )
    p_md_setup.add_argument(
        "--reparametrize",
        action="store_true",
        help="Force recomputation of ligand/cofactor mol2/frcmod topologies",
    )
    p_md_setup.add_argument(
        "--local",
        action="store_true",
        help="Execute MD setup locally via NodeRunner instead of Slurm",
    )
    p_md_setup.add_argument(
        "--urgent",
        action="store_true",
        help="Submit Slurm jobs to urgent partition",
    )
    p_md_setup.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        help="Inspect pending systems and missing ligand states without launching jobs",
    )
    p_md_setup.add_argument("--nodelist", default=None, help="Slurm --nodelist constraint")
    p_md_setup.add_argument("--exclude", default=None, help="Slurm --exclude constraint")
    p_md_setup.add_argument("--config", type=Path, default=None, help="Path to pipeline.yaml")


def _register_dynamics_subcommand(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_dyn = subparsers.add_parser(
        "dynamics",
        help="Run GPU GROMACS equilibration and chained production MD chunks (afterok)",
    )
    p_dyn.add_argument(
        "--systems",
        nargs="*",
        default=None,
        help="Simulate only named ready MdSystem(s)",
    )
    p_dyn.add_argument(
        "--target",
        default=None,
        help="Simulate only ready MdSystem(s) belonging to this Target",
    )
    p_dyn.add_argument(
        "--maxwarn",
        default=None,
        help="Allow up to N grompp warnings globally (e.g. '1') or per system (e.g. 'sysA=1,sysB=2' or '1,sysB=2')",
    )
    p_dyn.add_argument(
        "--force",
        action="store_true",
        help="Re-run equilibration and all production chunks even if already completed",
    )
    p_dyn.add_argument(
        "--local",
        action="store_true",
        help="Execute MD chains locally via NodeRunner instead of Slurm",
    )
    p_dyn.add_argument(
        "--urgent",
        action="store_true",
        help="Submit GPU Slurm jobs to urgent partition",
    )
    p_dyn.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        help="Inspect pending replicates and chunks without launching GPU jobs",
    )
    p_dyn.add_argument("--nodelist", default=None, help="Slurm --nodelist constraint")
    p_dyn.add_argument("--exclude", default=None, help="Slurm --exclude constraint")
    p_dyn.add_argument("--config", type=Path, default=None, help="Path to pipeline.yaml")


def _register_promote_subcommand(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_prom = subparsers.add_parser(
        "promote",
        help="Promote docked pose(s) into raw 3NF MdSystem records ready for sbdd md-setup",
    )
    p_prom.add_argument(
        "--file",
        dest="manifest_file",
        type=Path,
        default=None,
        help="Batch CSV/TSV manifest with columns substance,frame,mode[,name]",
    )
    p_prom.add_argument(
        "--substance",
        default=None,
        help="Substance name or InChIKey (single-pose promotion)",
    )
    p_prom.add_argument(
        "--frame",
        default=None,
        help="Ready ReceptorFrame name (single-pose promotion)",
    )
    p_prom.add_argument(
        "--mode",
        type=int,
        default=None,
        help="1-based Uni-Dock mode index (single-pose promotion)",
    )
    p_prom.add_argument(
        "--run",
        default=None,
        help="Optional DockingRun name to disambiguate multiple cached param_hashes",
    )
    p_prom.add_argument(
        "--name",
        default=None,
        help="Custom MdSystem name (default: <frame>_<substance>)",
    )
    p_prom.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing MdSystem with the same name",
    )
    p_prom.add_argument("--config", type=Path, default=None, help="Path to pipeline.yaml")


def _register_config_subcommands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_cfg = subparsers.add_parser(
        "config", help="Inspect or override effective project/target/frame/system configuration"
    )
    cfg_sub = p_cfg.add_subparsers(dest="config_action", required=True)

    p_cfg_show = cfg_sub.add_parser("show", help="Show effective resolved configuration with sources")
    p_cfg_show.add_argument("--target", default=None, help="Resolve effective config for a Target")
    p_cfg_show.add_argument("--frame", default=None, help="Resolve effective config for a ReceptorFrame")
    p_cfg_show.add_argument("--system", default=None, help="Resolve effective config for an MdSystem")
    p_cfg_show.add_argument("--all", action="store_true", dest="show_all", help="Include all hidden SOTA defaults")

    p_cfg_set = cfg_sub.add_parser("set", help="Set Pydantic-validated DB override(s) on a Target, Frame, or System")
    p_cfg_set.add_argument("--target", default=None, help="Target name")
    p_cfg_set.add_argument("--frame", default=None, help="ReceptorFrame name")
    p_cfg_set.add_argument("--system", default=None, help="MdSystem name")
    p_cfg_set.add_argument(
        "assignments",
        nargs="+",
        help="One or more dotted key=value pairs (e.g. conditions.water=opc3)",
    )

    p_cfg_unset = cfg_sub.add_parser("unset", help="Remove DB override(s) from a Target, Frame, or System")
    p_cfg_unset.add_argument("--target", default=None, help="Target name")
    p_cfg_unset.add_argument("--frame", default=None, help="ReceptorFrame name")
    p_cfg_unset.add_argument("--system", default=None, help="MdSystem name")
    p_cfg_unset.add_argument("keys", nargs="+", help="One or more dotted keys to unset")

    cfg_sub.add_parser("presets", help="List available membrane presets in ./presets/membranes/")


def _register_analysis_subcommands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_clean = subparsers.add_parser(
        "clean-traj",
        help="Concatenate chunks, repair PBC, rot+trans fit, and strip solvent/membrane in scratch.",
    )
    p_clean.add_argument("--systems", nargs="+", default=None)
    p_clean.add_argument("--target", default=None)
    p_clean.add_argument("--traj", nargs="+", default=None)
    p_clean.add_argument("--force", action="store_true")
    p_clean.add_argument("--urgent", action="store_true")
    p_clean.add_argument("--local", action="store_true")
    p_clean.add_argument("--dry-run", action="store_true")
    p_clean.add_argument("--config", type=Path, default=None)

    p_flag = subparsers.add_parser(
        "flag-traj",
        help="Flag a trajectory replicate as drifted, disabled, or re-enabled.",
    )
    p_flag.add_argument("trajectory", help="Trajectory replicate name (e.g. sys_rep1).")
    p_flag.add_argument(
        "--status",
        choices=("raw", "cleaned", "drifted", "disabled"),
        default="drifted",
    )
    p_flag.add_argument("--disable", action="store_true")
    p_flag.add_argument("--enable", action="store_true")

    p_metrics = subparsers.add_parser(
        "metrics",
        help="Compute protein/ligand/cofactor RMSD, C-alpha RMSF, and contacts on cleaned trajectories.",
    )
    p_metrics.add_argument("--systems", nargs="+", default=None)
    p_metrics.add_argument("--target", default=None)
    p_metrics.add_argument("--traj", nargs="+", default=None)
    p_metrics.add_argument("--force", action="store_true")
    p_metrics.add_argument("--urgent", action="store_true")
    p_metrics.add_argument("--local", action="store_true")
    p_metrics.add_argument("--dry-run", action="store_true")
    p_metrics.add_argument("--config", type=Path, default=None)

    p_cluster = subparsers.add_parser(
        "cluster",
        help="Run conformational macro-basin clustering (TICA/PCA + UMAP + FES).",
    )
    p_cluster.add_argument("--systems", nargs="+", default=None)
    p_cluster.add_argument("--target", default=None)
    p_cluster.add_argument("--traj", nargs="+", default=None)
    p_cluster.add_argument("--align", default=None)
    p_cluster.add_argument("--cluster-group", default=None)
    p_cluster.add_argument("--dim-reduction", choices=["tica", "pca"], default=None)
    p_cluster.add_argument(
        "--algorithm",
        choices=["hdbscan", "hierarchical", "auto_kmeans", "kmeans"],
        default=None,
    )
    p_cluster.add_argument("--n-clusters", type=int, default=None)
    p_cluster.add_argument("--rmsd-cutoff", type=float, default=None)
    p_cluster.add_argument("--min-population", type=float, default=None)
    p_cluster.add_argument("--name", default=None)
    p_cluster.add_argument("--no-save", action="store_true")
    p_cluster.add_argument("--overwrite", action="store_true")
    p_cluster.add_argument("--urgent", action="store_true")
    p_cluster.add_argument("--local", action="store_true")
    p_cluster.add_argument("--dry-run", action="store_true")
    p_cluster.add_argument("--config", type=Path, default=None)

    p_med = subparsers.add_parser(
        "extract-medoids",
        help="Extract 3D medoid complexes (PDB/SDF + MAE) from a saved ClusteringRun.",
    )
    p_med.add_argument("--clustering", required=True)
    p_med.add_argument("--system", default=None)
    p_med.add_argument("--ranks", nargs="+", default=None)
    p_med.add_argument("--urgent", action="store_true")
    p_med.add_argument("--local", action="store_true")
    p_med.add_argument("--dry-run", action="store_true")
    p_med.add_argument("--config", type=Path, default=None)

    _register_free_energy_subcommands(subparsers)


def _register_free_energy_subcommands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_mm = subparsers.add_parser(
        "mmpbsa",
        help="Run continuum MM-PBSA/MM-GBSA binding free-energy evaluation on cleaned MD trajectories.",
    )
    p_mm.add_argument("--systems", nargs="+", default=None)
    p_mm.add_argument("--target", default=None)
    p_mm.add_argument("--traj", nargs="+", default=None)
    p_mm.add_argument("--membrane-thickness", type=float, default=None)
    p_mm.add_argument("--cpus", type=int, default=None)
    p_mm.add_argument("--urgent", action="store_true")
    p_mm.add_argument("--local", action="store_true")
    p_mm.add_argument("--dry-run", action="store_true")
    p_mm.add_argument("--config", type=Path, default=None)

    p_st = subparsers.add_parser(
        "stratify",
        help="Project per-replicate MM-PBSA dG(t) onto conformational macro-basins with plateau gating.",
    )
    p_st.add_argument("--system", default=None)
    p_st.add_argument("--all", dest="all_systems", action="store_true")
    p_st.add_argument("--clustering", default=None)
    p_st.add_argument("--no-plateau", action="store_true")
    p_st.add_argument("--config", type=Path, default=None)


def register_project_subcommands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Attaches v2 project lifecycle, import, prep, dock, redock, reconcile, and tables subcommands."""
    p_init = subparsers.add_parser("init", help="Initialize a new SBDD v2 project")
    p_init.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=Path("."),
        help="Existing target project directory (default: current directory)",
    )
    p_init.add_argument("--name", default=None, help="Project identifier")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing project.yaml")

    p_add = subparsers.add_parser(
        "add", help="Import receptors, FASTA sequences, or ligand libraries into 3NF DB"
    )
    add_sub = p_add.add_subparsers(dest="add_kind", required=True)

    p_add_rec = add_sub.add_parser("receptor", help="Import receptor PDB/mmCIF structure(s)")
    p_add_rec.add_argument("pdb_paths", nargs="+", type=Path, help="Path(s) to receptor PDB/CIF")
    p_add_rec.add_argument("--target", default=None, help="Target identifier (default: file stem)")
    p_add_rec.add_argument("--frame", default=None, help="ReceptorFrame base name (single-file import)")
    p_add_rec.add_argument(
        "--source-type",
        default="crystal",
        choices=("crystal", "af3", "colabfold", "md_medoid"),
        help="Experimental or modeled origin of the structure",
    )
    p_add_rec.add_argument(
        "--membrane",
        required=True,
        help="Membrane preset name from ./presets/membranes/ or 'none' for soluble proteins",
    )
    p_add_rec.add_argument(
        "--chains",
        default=None,
        help="Transmembrane chain IDs for PPM 3.0 orientation (e.g. A,B,C,D); required when --membrane != none",
    )
    p_add_rec.add_argument(
        "--topo",
        default=None,
        choices=("in", "out"),
        help="N-terminus topology for PPM 3.0 ('in' cytosolic / 'out' extracellular); required when --membrane != none",
    )
    p_add_rec.add_argument("--ligand", default=None, help="Native ligand 3-letter residue name")
    p_add_rec.add_argument("--cofactors", nargs="*", default=[], help="Cofactor residue names")
    p_add_rec.add_argument("--ions", nargs="*", default=[], help="Ion residue names")
    p_add_rec.add_argument("--fasta", type=Path, default=None, help="Reference FASTA for construct clamping")
    p_add_rec.add_argument("--ref-ligand", type=Path, default=None, help="Reference ligand SDF/PDB")
    p_add_rec.add_argument("--config", type=Path, default=None, help="Explicit pipeline.yaml path")

    p_add_fasta = add_sub.add_parser("fasta", help="Import FASTA reference sequences for Targets")
    p_add_fasta.add_argument("fasta_path", type=Path, help="Path to FASTA file")

    p_add_lig = add_sub.add_parser("ligand", help="Import an SDF or SMILES ligand library")
    p_add_lig.add_argument("input_path", type=Path, help="Path to .sdf or .smi/.smiles")
    p_add_lig.add_argument("--library", default=None, help="Screening library name (default: file stem)")
    p_add_lig.add_argument("--name", default=None, help="Override molecule title (single-record or prefix)")
    p_add_lig.add_argument("--force", action="store_true", help="Overwrite existing raw SDFs in store")
    p_add_lig.add_argument("--config", type=Path, default=None, help="Explicit pipeline.yaml path")

    p_prep = subparsers.add_parser(
        "prep", help="Run two-phase receptor (Epik + PrepWizard + Prime) and ligand (LigPrep) preparation"
    )
    p_prep.add_argument("--target", default=None, help="Prepare only frames for this Target")
    p_prep.add_argument("--frames", nargs="*", default=None, help="Prepare only named ReceptorFrames")
    p_prep.add_argument("--local", action="store_true", help="Execute tasks locally via NodeRunner")
    p_prep.add_argument("--urgent", action="store_true", help="Submit Slurm jobs to urgent partition")
    p_prep.add_argument("--nodelist", default=None, help="Pin Slurm jobs to specific node(s), e.g. bigcomp,RTX4060")
    p_prep.add_argument("--exclude", default=None, help="Exclude specific Slurm node(s), e.g. andrey-MS-7C96")
    p_prep.add_argument("--config", type=Path, default=None, help="Explicit pipeline.yaml path")

    _register_docking_subcommands(subparsers)
    _register_md_setup_subcommand(subparsers)
    _register_promote_subcommand(subparsers)
    _register_dynamics_subcommand(subparsers)
    _register_analysis_subcommands(subparsers)

    _register_config_subcommands(subparsers)

    p_tree = subparsers.add_parser("tree", help="Display 3NF relational lineage tree")
    p_tree.add_argument(
        "--library",
        default=None,
        help="Expand and inspect all substances in a specific screening Library",
    )
    p_tree.add_argument(
        "--substance",
        default=None,
        help="Inspect full 3NF lineage and docking cache for a Substance name or InChIKey",
    )
    subparsers.add_parser("status", help="Display project entity counts and live Slurm queue")

    p_rm = subparsers.add_parser(
        "rm", help="Remove a named 3NF entity (CASCADE) or purge all screening libraries"
    )
    p_rm.add_argument(
        "name",
        nargs="?",
        default=None,
        help="Exact name, InChIKey, or state_hash of the 3NF entity to delete",
    )
    p_rm.add_argument(
        "--libraries",
        action="store_true",
        help="Remove all screening libraries, screening runs, and non-structural substances",
    )

    p_clean = subparsers.add_parser(
        "clean", help="Clean local scratch/manifests/logs and ephemeral ArtifactStore _runs/ keys"
    )
    p_clean.add_argument("--config", type=Path, default=None, help="Explicit pipeline.yaml path")


def _handle_add_command(args: argparse.Namespace, *, console: Console) -> int:
    if args.add_kind == "fasta":
        fasta_res = import_fasta(Path.cwd().resolve(), fasta_path=args.fasta_path)
        console.print(
            f"[green]Updated reference sequences[/green] for {len(fasta_res.updated_targets)} target(s)"
        )
        return 0

    pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
    store = open_store_from_pipeline(pipeline_cfg)
    if args.add_kind == "receptor":
        for struct_path in args.pdb_paths:
            t_name = args.target if args.target else struct_path.stem
            f_name = args.frame if (len(args.pdb_paths) == 1 and args.frame) else None
            rec_res = import_receptor(
                Path.cwd().resolve(),
                store,
                pdb_path=struct_path,
                target_name=t_name,
                frame_name=f_name,
                source_type=args.source_type,
                membrane_preset=args.membrane,
                membrane_chains=args.chains,
                membrane_topo=args.topo,
                ligand_resname=args.ligand,
                cofactor_resnames=args.cofactors,
                ion_resnames=args.ions,
                fasta_path=args.fasta,
                reference_ligand_path=args.ref_ligand,
                schrodinger_bin=pipeline_cfg.tools.schrodinger_bin,
            )
            for fr in rec_res.frames:
                console.print(
                    f"[green]Imported receptor[/green] {rec_res.target_name}/{fr.frame_name} "
                    f"({fr.state}, {fr.pose_count} poses, sys={fr.system_name}) -> {fr.artifact_key}"
                )
        return 0

    lig_res = import_ligands(
        Path.cwd().resolve(),
        store,
        input_path=args.input_path,
        library_name=args.library,
        name=args.name,
        force=args.force,
    )
    console.print(
        f"[green]Imported library '{lig_res.library_name}'[/green]: "
        f"{lig_res.unique_substances} unique substances "
        f"({lig_res.total_records} records, {lig_res.failed_records} failed)"
    )
    return 0




def _print_store_grompp_audits(
    store: ArtifactStore,
    audit_keys: Sequence[str],
    *,
    console: Console,
    warnings_only: bool = False,
) -> None:
    if not audit_keys:
        return
    with tempfile.TemporaryDirectory(prefix="sbdd_grompp_audit_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, key in enumerate(audit_keys):
            if not store.exists(key):
                continue
            local_audit = tmp_root / f"audit_{idx}.jsonl"
            store.get_file(key, local_audit)
            print_grompp_audit_jsonl(local_audit, console, warnings_only=warnings_only)


def _print_store_log_tail(
    store: ArtifactStore,
    *,
    label: str,
    log_key: str | None,
    console: Console,
) -> bool:
    if log_key is None or not store.exists(log_key):
        return False
    text = store.read_bytes(log_key).decode("utf-8", errors="replace")
    lines = text.splitlines()
    tail = "\n".join(lines[-30:]) if lines else "(empty)"
    console.print(f"[yellow]{label} (store://{log_key}):[/yellow]\n{tail}")
    return True


def _print_slurm_failure_logs(
    submitted_jobs: Sequence[SlurmJobSubmission],
    *,
    failed_or_pending_ids: set[str],
    store: ArtifactStore,
    log_dir: Path | None,
    console: Console,
) -> None:
    for sub in submitted_jobs:
        if sub.task_id not in failed_or_pending_ids:
            continue
        console.print(
            f"[red]Task '{sub.task_id}' (Slurm job {sub.slurm_job_id}) failed/missing receipt.[/red]"
        )
        if store.exists(sub.receipt_key):
            receipt = TaskResult.model_validate_json(
                store.read_bytes(sub.receipt_key).decode("utf-8", errors="replace")
            )
            printed_any = _print_store_log_tail(
                store, label="stderr", log_key=receipt.stderr_log_key, console=console
            )
            printed_any = (
                _print_store_log_tail(
                    store, label="stdout", log_key=receipt.stdout_log_key, console=console
                )
                or printed_any
            )
            if not printed_any and receipt.error_message:
                console.print(f"[yellow]error_message:[/yellow]\n{receipt.error_message}")
            continue
        if log_dir is None:
            console.print(
                f"[yellow]No receipt in ArtifactStore; inspect `sacct -X -j {sub.slurm_job_id}`.[/yellow]"
            )
            continue
        err_log = log_dir / f"{sub.task_id}_{sub.slurm_job_id}.err"
        out_log = log_dir / f"{sub.task_id}_{sub.slurm_job_id}.out"
        found_local = False
        for label, log_path in (("stderr", err_log), ("stdout", out_log)):
            if log_path.is_file():
                found_local = True
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                tail = "\n".join(lines[-30:]) if lines else "(empty)"
                console.print(f"[yellow]{label} ({log_path}):[/yellow]\n{tail}")
        if not found_local:
            console.print(
                f"[yellow]No receipt in ArtifactStore (bootstrap failure before worker start); "
                f"check `sacct -X -j {sub.slurm_job_id}` or worker-local {err_log}[/yellow]"
            )


def _handle_prep_command(args: argparse.Namespace, *, console: Console) -> int:
    pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
    store = open_store_from_pipeline(pipeline_cfg)
    proj_dir = Path.cwd().resolve()
    slurm_engine = SlurmEngine(
        cluster_config=pipeline_cfg.slurm,
        nodelist=args.nodelist,
        exclude=args.exclude,
    )

    for _phase_iter in range(2):
        res = run_prep(
            proj_dir,
            pipeline_cfg,
            store,
            target=args.target,
            frames=args.frames,
            local=args.local,
            urgent=args.urgent,
            slurm_engine=slurm_engine,
            pipeline_config_path=args.config,
        )
        if res.phase == "up_to_date":
            if _phase_iter == 0:
                console.print(
                    "[green]No raw frames or substances found to prepare. Up to date.[/green]"
                )
            return 0
        if res.mode == "slurm":
            job_ids = [s.slurm_job_id for s in res.submitted_jobs]
            console.print(
                f"[cyan]Submitted {len(job_ids)} Slurm job(s)[/cyan] "
                f"(phase={res.phase}, jobs={format_job_id_ranges(job_ids)}, "
                f"logs={res.slurm_log_dir})."
            )
            prep_manifest = res.manifest_path

            def _reconcile_prep_live(
                *, manifest: Path | None = prep_manifest
            ) -> tuple[str, int]:
                p_rec = reconcile_prep_manifest(proj_dir, store, manifest_path=manifest)
                n_fail = len(p_rec.failed_tasks)
                return f"failed={n_fail}", n_fail

            _wait_for_slurm_jobs_live(
                slurm_engine,
                job_ids,
                cwd=proj_dir,
                label=res.phase,
                console=console,
                on_done_increment=_reconcile_prep_live,
            )
            rec = reconcile_prep_manifest(proj_dir, store, manifest_path=res.manifest_path)
            console.print(
                f"[green]Reconciled ({rec.phase})[/green]: "
                f"epik={rec.reconciled_epik_substances}, "
                f"branches={rec.reconciled_branches}, "
                f"ligprep={rec.reconciled_ligprep_substances}, "
                f"pending={len(rec.pending_tasks)}, "
                f"failed={len(rec.failed_tasks)}"
            )
            if rec.summary_rows:
                render_prep_summary_table(rec.summary_rows, console=console)
            bad_ids = set(rec.failed_tasks) | set(rec.pending_tasks)
            if bad_ids:
                _print_slurm_failure_logs(
                    res.submitted_jobs,
                    failed_or_pending_ids=bad_ids,
                    store=store,
                    log_dir=res.slurm_log_dir,
                    console=console,
                )
                return 1
            if res.phase == "phase1_epik":
                continue
            return 0
        console.print(
            f"[green]Prepared {res.reconciled_branches} receptor branch(es) and "
            f"{res.reconciled_substances} LigPrep substance(s).[/green]"
        )
        render_prep_summary_table(res.summary_rows, console=console)
        if res.phase == "phase1_epik":
            continue
        return 0
    return 0



_MAX_VISIBLE_RUNNING_JOBS: Final[int] = 20


def _render_slurm_wait_view(
    label: str,
    snap: SlurmWaitSnapshot,
    *,
    detail: str | None = None,
    failed_count: int = 0,
) -> RenderableType:
    """Builds a compact live Rich view of Slurm progress, active nodes, and running jobs."""
    header = Text()
    header.append(f"[{label}] ", style="bold cyan")
    done_style = "bold red" if failed_count > 0 else "bold green"
    header.append(f"Done: {snap.done}/{snap.total}", style=done_style)
    if detail:
        header.append(f" ({detail})", style="bold red" if failed_count > 0 else "green")
    header.append(f" | Running: {snap.running}", style="bold yellow")
    header.append(f" | Pending: {snap.pending}", style="dim")
    if snap.other > 0:
        header.append(f" | Other: {snap.other}", style="magenta")
    if snap.nodes_summary:
        nodes_txt = ", ".join(f"{node} ({cnt})" for node, cnt in snap.nodes_summary)
        header.append(f" | Nodes: {nodes_txt}", style="cyan")

    running_jobs = [
        j for j in snap.active_jobs if j.state in ("RUNNING", "R", "COMPLETING", "CG")
    ]
    if not running_jobs:
        return header

    table = Table(show_header=True, box=None, pad_edge=False)
    table.add_column("Job ID", style="cyan", no_wrap=True)
    table.add_column("Task", style="white")
    table.add_column("Node", style="green", no_wrap=True)
    table.add_column("State", style="yellow", no_wrap=True)
    table.add_column("Elapsed", style="dim", no_wrap=True)

    for job in running_jobs[:_MAX_VISIBLE_RUNNING_JOBS]:
        table.add_row(
            escape(job.job_id),
            escape(job.name),
            escape(job.node),
            escape(job.state),
            escape(job.elapsed),
        )
    if len(running_jobs) > _MAX_VISIBLE_RUNNING_JOBS:
        overflow = len(running_jobs) - _MAX_VISIBLE_RUNNING_JOBS
        table.add_row("", f"... +{overflow} more running", "", "", "")
    return Group(header, table)


def _wait_for_slurm_jobs_live(
    slurm_engine: SlurmEngine,
    job_ids: Sequence[str],
    *,
    cwd: Path,
    label: str,
    console: Console,
    on_done_increment: Callable[[], tuple[str, int] | None] | None = None,
    on_interrupt: Callable[[], None] | None = None,
) -> None:
    initial = SlurmWaitSnapshot(
        total=len(job_ids),
        done=0,
        running=0,
        pending=len(job_ids),
        other=0,
        active_jobs=(),
        nodes_summary=(),
    )
    last_done = [0]
    live_detail: list[str | None] = [None]
    live_failed = [0]

    def _on_poll(snap: SlurmWaitSnapshot) -> None:
        if on_done_increment is not None and snap.done > last_done[0]:
            last_done[0] = snap.done
            status_info = on_done_increment()
            if status_info is not None:
                live_detail[0], live_failed[0] = status_info
        live.update(
            _render_slurm_wait_view(
                label,
                snap,
                detail=live_detail[0],
                failed_count=live_failed[0],
            )
        )

    with Live(
        _render_slurm_wait_view(label, initial),
        console=console,
        refresh_per_second=4,
        transient=True,
    ) as live:
        try:
            slurm_engine.wait_for_jobs(
                job_ids,
                cwd=cwd,
                on_poll=_on_poll,
            )
        except KeyboardInterrupt:
            cb = on_interrupt if on_interrupt is not None else on_done_increment
            if cb is not None:
                cb()
            raise


def _reconcile_docking_with_progress(
    proj_dir: Path,
    store: ArtifactStore,
    *,
    manifest_path: Path | None,
    console: Console,
) -> DockingReconcileResult:
    """Runs docking manifest reconciliation with a live Rich progress bar and ETA."""
    with Progress(
        TextColumn("[cyan]Reconciling docking[/cyan]"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        TextColumn("{task.fields[current]}"),
        console=console,
        transient=True,
    ) as progress:
        bar_id = progress.add_task("reconcile", total=None, current="starting")

        def _on_progress(done: int, total: int, task_id: str) -> None:
            progress.update(
                bar_id,
                total=total,
                completed=done,
                current=escape(task_id),
            )

        return reconcile_docking_manifest(
            proj_dir,
            store,
            manifest_path=manifest_path,
            progress_callback=_on_progress,
        )


def _handle_dock_or_redock(
    args: argparse.Namespace, *, is_redock: bool, console: Console
) -> int:
    pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
    store = open_store_from_pipeline(pipeline_cfg)
    slurm_engine = SlurmEngine(
        cluster_config=pipeline_cfg.slurm,
        nodelist=args.nodelist,
        exclude=args.exclude,
    )
    if is_redock:
        res = run_redock(
            Path.cwd().resolve(),
            pipeline_cfg,
            store,
            run_name=args.name,
            target=args.target,
            frames=args.frames,
            box_dims=args.box_dims,
            force=args.force,
            local=args.local,
            urgent=args.urgent,
            slurm_engine=slurm_engine,
            pipeline_config_path=args.config,
        )
    else:
        res = run_dock(
            Path.cwd().resolve(),
            pipeline_cfg,
            store,
            run_name=args.name,
            target=args.target,
            frames=args.frames,
            library=args.library,
            ligands=args.ligands,
            ref_ligand=args.ref_ligand,
            box_dims=args.box_dims,
            force=args.force,
            local=args.local,
            urgent=args.urgent,
            slurm_engine=slurm_engine,
            pipeline_config_path=args.config,
        )
    if res.execution_mode == "cache_hit":
        console.print(
            f"[bold green]100% SQLite param_hash cache hit[/bold green] "
            f"({res.cache_hits} pair(s), run='{res.run_name}')."
        )
        render_docking_table(res.rows, title=f"Docking Run: {res.run_name}", console=console)
        return 0
    if res.execution_mode == "slurm":
        proj_dir = Path.cwd().resolve()
        job_ids = [s.slurm_job_id for s in res.submitted_jobs]
        console.print(
            f"[cyan]Submitted {len(job_ids)} Uni-Dock Slurm job(s)[/cyan] "
            f"(cached={res.cache_hits}, run='{res.run_name}', "
            f"jobs={format_job_id_ranges(job_ids)}, logs={res.slurm_log_dir})."
        )
        def _reconcile_dock_on_interrupt() -> None:
            reconcile_docking_manifest(proj_dir, store, manifest_path=res.manifest_path)

        _wait_for_slurm_jobs_live(
            slurm_engine,
            job_ids,
            cwd=proj_dir,
            label=f"dock:{res.run_name}",
            console=console,
            on_interrupt=_reconcile_dock_on_interrupt,
        )
        d_rec = _reconcile_docking_with_progress(
            proj_dir, store, manifest_path=res.manifest_path, console=console
        )
        console.print(
            f"[green]Reconciled docking run '{d_rec.run_name}'[/green]: "
            f"new={d_rec.reconciled_pairs}, cached={d_rec.cached_pairs}, "
            f"pending={len(d_rec.pending_tasks)}, failed={len(d_rec.failed_tasks)}"
        )
        render_docking_table(d_rec.rows, title=f"Docking Run: {d_rec.run_name}", console=console)
        bad_ids = set(d_rec.failed_tasks) | set(d_rec.pending_tasks)
        if bad_ids:
            _print_slurm_failure_logs(
                res.submitted_jobs,
                failed_or_pending_ids=bad_ids,
                store=store,
                log_dir=res.slurm_log_dir,
                console=console,
            )
            return 1
        return 0
    console.print(
        f"[green]Completed {res.mode} run '{res.run_name}'[/green] "
        f"(docked={res.delta_count}, cached={res.cache_hits})."
    )
    render_docking_table(res.rows, title=f"Docking Run: {res.run_name}", console=console)
    return 0


def _handle_tables_command(args: argparse.Namespace, *, console: Console) -> int:
    rows = export_docking_tables(
        Path.cwd().resolve(),
        run_name=args.run,
        mode=args.mode,
        out_path=args.out,
        fmt=args.fmt,
    )
    render_docking_table(rows, console=console)
    if args.out is not None:
        console.print(
            f"[green]Exported {len(rows)} row(s)[/green] to {args.out.expanduser().resolve()}"
        )
    return 0


def _handle_profile_command(args: argparse.Namespace, *, console: Console) -> int:
    proj_dir = Path.cwd().resolve()
    physchem_only = bool(args.physchem_only)
    pipeline_cfg = None
    store = None
    slurm_engine = None
    if not physchem_only:
        pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
        store = open_store_from_pipeline(pipeline_cfg)
        slurm_engine = SlurmEngine(
            cluster_config=pipeline_cfg.slurm,
            nodelist=args.nodelist,
            exclude=args.exclude,
        )

    res = run_profile(
        proj_dir,
        library=args.library,
        run_name=args.run,
        top_k=args.top,
        ligands=args.ligands,
        physchem_only=physchem_only,
        force=bool(args.force),
        batch_size=int(args.batch_size),
        local=bool(args.local),
        urgent=bool(args.urgent),
        pipeline_cfg=pipeline_cfg,
        store=store,
        pipeline_config_path=args.config,
        slurm_engine=slurm_engine,
    )
    console.print(
        f"[green]Profiled {res.total_substances} substance(s)[/green]: "
        f"physchem_new={res.physchem_computed}, "
        f"physchem_cached={res.physchem_cached}, "
        f"le_backfilled={res.le_backfilled} "
        f"[dim](hash={res.param_hash[:12]})[/dim]"
    )
    if res.admet_execution_mode == "skipped":
        return 0
    if res.admet_execution_mode == "cache_hit":
        console.print(
            f"[bold green]100% SQLite ADMET-AI cache hit[/bold green] "
            f"({res.admet_cached} substance(s))."
        )
        return 0
    if res.admet_execution_mode == "local":
        console.print(
            f"[green]Completed local ADMET-AI profiling[/green]: "
            f"new={res.admet_computed}, cached={res.admet_cached}."
        )
        return 0

    assert slurm_engine is not None and store is not None
    job_ids = [s.slurm_job_id for s in res.submitted_jobs]
    console.print(
        f"[cyan]Submitted {len(job_ids)} ADMET-AI CPU Slurm job(s)[/cyan] "
        f"(cached={res.admet_cached}, jobs={format_job_id_ranges(job_ids)}, "
        f"logs={res.slurm_log_dir})."
    )
    def _reconcile_profile_live() -> tuple[str, int]:
        pr_rec = reconcile_profile_manifest(proj_dir, store, manifest_path=res.manifest_path)
        n_fail = len(pr_rec.failed_tasks)
        return f"ingested={pr_rec.admet_ingested}, failed={n_fail}", n_fail

    _wait_for_slurm_jobs_live(
        slurm_engine,
        job_ids,
        cwd=proj_dir,
        label="admet:profile",
        console=console,
        on_done_increment=_reconcile_profile_live,
    )
    p_rec = reconcile_profile_manifest(proj_dir, store, manifest_path=res.manifest_path)
    console.print(
        f"[green]Reconciled ADMET-AI profile[/green]: "
        f"new={p_rec.admet_ingested}, cached={res.admet_cached}, "
        f"pending={len(p_rec.pending_tasks)}, failed={len(p_rec.failed_tasks)}"
    )
    bad_ids = set(p_rec.failed_tasks) | set(p_rec.pending_tasks)
    if bad_ids:
        _print_slurm_failure_logs(
            res.submitted_jobs,
            failed_or_pending_ids=bad_ids,
            store=store,
            log_dir=res.slurm_log_dir,
            console=console,
        )
        return 1
    return 0




def _resolve_cli_config_scope(args: argparse.Namespace) -> tuple[ScopeType, str]:
    choices: list[tuple[ScopeType, str]] = []
    if args.target is not None:
        choices.append(("target", str(args.target)))
    if args.frame is not None:
        choices.append(("frame", str(args.frame)))
    if args.system is not None:
        choices.append(("system", str(args.system)))
    if len(choices) != 1:
        raise ValueError("Specify exactly one of --target, --frame, or --system.")
    return choices[0]


def _parse_key_value_pairs(raw_items: Sequence[str]) -> dict[str, str]:
    assignments: dict[str, str] = {}
    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"Expected key=value assignment, got {item!r}")
        key, val = item.split("=", 1)
        clean_key = key.strip()
        if not clean_key:
            raise ValueError(f"Empty key in assignment {item!r}")
        assignments[clean_key] = val.strip()
    return assignments


def _handle_config_command(args: argparse.Namespace, *, console: Console) -> int:
    project_dir = Path.cwd().resolve()
    if args.config_action == "presets":
        names = list_project_membrane_presets(project_dir)
        if not names:
            console.print("[yellow]No membrane presets found in ./presets/membranes/[/yellow]")
        else:
            console.print("[bold cyan]Membrane presets (./presets/membranes/):[/bold cyan]")
            for name in names:
                console.print(f"  - {name}")
        return 0

    cfg_path = project_dir / PROJECT_CONFIG_FILENAME
    base_cfg = ConfigRepository.load_project_config(cfg_path)

    if args.config_action == "show":
        raw_yaml = json.loads(ConfigRepository.load_project_yaml_json(cfg_path))
        with project_session(project_dir, create_if_missing=False) as session:
            _, entries = resolve_effective_config(
                base_cfg,
                raw_yaml_dict=raw_yaml,
                session=session,
                target_name=args.target,
                frame_name=args.frame,
                system_name=args.system,
            )
        scope_label = args.system or args.frame or args.target or base_cfg.project_id
        render_resolved_config_table(
            entries,
            title=f"Effective Configuration: {scope_label}",
            show_all=bool(args.show_all),
            console=console,
        )
        return 0

    scope_type, scope_name = _resolve_cli_config_scope(args)
    if args.config_action == "set":
        assignments = _parse_key_value_pairs(args.assignments)
        with project_session(project_dir, create_if_missing=False) as session:
            set_config_override(
                session,
                base_cfg,
                scope_type=scope_type,
                scope_name=scope_name,
                assignments=assignments,
            )
        console.print(
            f"[green]Saved {len(assignments)} override(s)[/green] on {scope_type} '{scope_name}'"
        )
        return 0

    with project_session(project_dir, create_if_missing=False) as session:
        removed = unset_config_override(
            session,
            scope_type=scope_type,
            scope_name=scope_name,
            keys=args.keys,
        )
    console.print(
        f"[green]Removed {removed} override(s)[/green] from {scope_type} '{scope_name}'"
    )
    return 0



def _handle_rm_command(args: argparse.Namespace, *, console: Console) -> int:
    proj_dir = Path.cwd().resolve()
    if args.libraries and args.name is not None:
        raise ValueError("Specify either an entity name or --libraries, not both.")
    if not args.libraries and args.name is None:
        raise ValueError("Specify an entity name to remove or pass --libraries.")

    if args.libraries:
        purge = remove_all_libraries(proj_dir)
        console.print(
            f"[bold green]Removed {purge.removed_libraries} library tag(s), "
            f"{purge.removed_substances} library substance(s), "
            f"{purge.removed_screening_runs} screening DockingRun(s), and "
            f"{purge.pruned_states} orphaned raw microstate(s). "
            f"Crystal systems and parameterized states preserved.[/bold green]"
        )
        return 0

    res = remove_entity(proj_dir, str(args.name))
    if not res.deleted:
        console.print(f"[bold red]Item '{res.name}' not found in database.[/bold red]")
        return 1
    suffix = f" {res.detail}" if res.detail else ""
    console.print(f"[bold green]Deleted {res.entity_type} '{res.name}'{suffix}.[/bold green]")
    return 0


def _handle_clean_command(args: argparse.Namespace, *, console: Console) -> int:
    proj_dir = Path.cwd().resolve()
    store = None
    if args.config is not None:
        pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
        store = open_store_from_pipeline(pipeline_cfg)
    else:
        env_cfg = os.environ["SBDD_PIPELINE_CONFIG"] if "SBDD_PIPELINE_CONFIG" in os.environ else ""
        default_cfg = Path(env_cfg).expanduser() if env_cfg else DEFAULT_PIPELINE_CONFIG_PATH
        if default_cfg.is_file():
            pipeline_cfg = ConfigRepository.load_pipeline_config(path=default_cfg)
            store = open_store_from_pipeline(pipeline_cfg)

    cleaned = clean_project_scratch(proj_dir, store=store)
    local_desc = ", ".join(cleaned.removed_local_paths) if cleaned.removed_local_paths else "none"
    console.print(
        f"[green]Cleaned project scratch[/green]: "
        f"local=[cyan]{local_desc}[/cyan], "
        f"store _runs/ keys removed={cleaned.removed_store_keys}"
    )
    return 0



def _handle_param_command(args: argparse.Namespace, *, console: Console) -> int:
    proj_dir = Path.cwd().resolve()
    pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
    store = open_store_from_pipeline(pipeline_cfg)
    slurm_engine = SlurmEngine(
        cluster_config=pipeline_cfg.slurm,
        nodelist=args.nodelist,
        exclude=args.exclude,
    )
    res = run_param(
        proj_dir,
        store,
        pipeline_cfg,
        system=args.system,
        state=args.state,
        forcefield=args.forcefield,
        charge_method=args.charge_method,
        reparametrize=bool(args.reparametrize),
        local=bool(args.local),
        urgent=bool(args.urgent),
        dry_run=bool(args.dry_run),
        pipeline_config_path=args.config,
        slurm_engine=slurm_engine,
    )
    if res.execution_mode == "cache_hit":
        console.print(
            f"[green]All {res.total_states} state(s) already cached[/green] "
            f"({res.forcefield} / {res.charge_method})."
        )
        return 0
    if res.execution_mode == "dry_run":
        console.print(
            f"[cyan]Dry-run param[/cyan]: total={res.total_states}, "
            f"cached={res.cached_states}, missing={res.missing_states} "
            f"({res.forcefield} / {res.charge_method})."
        )
        return 0
    if res.execution_mode == "local":
        console.print(
            f"[green]Parametrized {res.reconciled_states} state(s) locally[/green] "
            f"(cached={res.cached_states}, {res.forcefield} / {res.charge_method})."
        )
        return 0

    job_ids = [sub.slurm_job_id for sub in res.submitted_jobs]
    console.print(
        f"[cyan]Submitted {len(job_ids)} param Slurm job(s)[/cyan] "
        f"(cached={res.cached_states}, {res.forcefield}/{res.charge_method}, "
        f"jobs={format_job_id_ranges(job_ids)}, logs={res.slurm_log_dir})."
    )
    if job_ids:
        def _reconcile_param_live() -> tuple[str, int]:
            pm_rec = reconcile_param_manifest(proj_dir, store, manifest_path=res.manifest_path)
            n_fail = len(pm_rec.failed_tasks)
            return f"states={pm_rec.parametrized_states}, failed={n_fail}", n_fail

        _wait_for_slurm_jobs_live(
            slurm_engine,
            job_ids,
            cwd=proj_dir,
            label=f"param:{res.forcefield}/{res.charge_method}",
            console=console,
            on_done_increment=_reconcile_param_live,
        )
        rec = reconcile_param_manifest(proj_dir, store, manifest_path=res.manifest_path)
        console.print(
            f"[green]Reconciled ligand parametrization[/green]: "
            f"states={rec.parametrized_states}, "
            f"pending={len(rec.pending_tasks)}, failed={len(rec.failed_tasks)}"
        )
        bad_ids = set(rec.failed_tasks) | set(rec.pending_tasks)
        if bad_ids:
            _print_slurm_failure_logs(
                res.submitted_jobs,
                failed_or_pending_ids=bad_ids,
                store=store,
                log_dir=res.slurm_log_dir,
                console=console,
            )
            return 1
    return 0


def _handle_md_setup_command(args: argparse.Namespace, *, console: Console) -> int:
    proj_dir = Path.cwd().resolve()
    pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
    store = open_store_from_pipeline(pipeline_cfg)
    slurm_engine = SlurmEngine(
        cluster_config=pipeline_cfg.slurm,
        nodelist=args.nodelist,
        exclude=args.exclude,
    )
    res = run_md_setup(
        proj_dir,
        store,
        pipeline_cfg,
        systems=args.systems,
        target=args.target,
        force=bool(args.force),
        reparametrize=bool(args.reparametrize),
        local=bool(args.local),
        urgent=bool(args.urgent),
        dry_run=bool(args.dry_run),
        pipeline_config_path=args.config,
        slurm_engine=slurm_engine,
    )
    if res.execution_mode == "cache_hit":
        console.print("[green]No raw MdSystems found to setup. Topologies are up to date![/green]")
        return 0
    if res.execution_mode == "dry_run":
        console.print(
            f"[cyan]Dry-run md-setup[/cyan]: systems={res.total_systems}, "
            f"missing_param_states={res.missing_param_states}."
        )
        return 0
    if res.execution_mode == "param_pending" and res.param_result is not None:
        p_jobs = [sub.slurm_job_id for sub in res.param_result.submitted_jobs]
        console.print(
            f"[cyan]Submitted {len(p_jobs)} lazy parametrization Slurm job(s)[/cyan] "
            f"(jobs={format_job_id_ranges(p_jobs)}, logs={res.param_result.slurm_log_dir})."
        )
        if p_jobs:
            param_manifest = res.param_result.manifest_path

            def _reconcile_lazy_param_live() -> tuple[str, int]:
                pm_rec = reconcile_param_manifest(proj_dir, store, manifest_path=param_manifest)
                n_fail = len(pm_rec.failed_tasks)
                return f"states={pm_rec.parametrized_states}, failed={n_fail}", n_fail

            _wait_for_slurm_jobs_live(
                slurm_engine,
                p_jobs,
                cwd=proj_dir,
                label=f"param:{res.param_result.forcefield}/{res.param_result.charge_method}",
                console=console,
                on_done_increment=_reconcile_lazy_param_live,
            )
        p_rec = reconcile_param_manifest(
            proj_dir, store, manifest_path=res.param_result.manifest_path
        )
        bad_p = set(p_rec.failed_tasks) | set(p_rec.pending_tasks)
        if bad_p:
            _print_slurm_failure_logs(
                res.param_result.submitted_jobs,
                failed_or_pending_ids=bad_p,
                store=store,
                log_dir=res.param_result.slurm_log_dir,
                console=console,
            )
            return 1
        res = run_md_setup(
            proj_dir,
            store,
            pipeline_cfg,
            systems=args.systems,
            target=args.target,
            force=bool(args.force),
            reparametrize=False,
            local=False,
            urgent=bool(args.urgent),
            dry_run=False,
            pipeline_config_path=args.config,
            slurm_engine=slurm_engine,
        )
    if res.execution_mode == "local":
        console.print(
            f"[green]MD setup completed locally[/green]: {res.reconciled_systems} system(s) ready."
        )
        return 0

    job_ids = [sub.slurm_job_id for sub in res.submitted_jobs]
    console.print(
        f"[cyan]Submitted {len(job_ids)} md-setup Slurm job(s)[/cyan] "
        f"(systems={res.total_systems}, jobs={format_job_id_ranges(job_ids)}, "
        f"logs={res.slurm_log_dir})."
    )
    if job_ids:
        def _reconcile_md_setup_live() -> tuple[str, int]:
            md_rec = reconcile_md_setup_manifest(proj_dir, store, manifest_path=res.manifest_path)
            n_fail = len(md_rec.failed_tasks)
            return f"ready={md_rec.ready_systems}, failed={n_fail}", n_fail

        _wait_for_slurm_jobs_live(
            slurm_engine,
            job_ids,
            cwd=proj_dir,
            label="md-setup",
            console=console,
            on_done_increment=_reconcile_md_setup_live,
        )
        rec = reconcile_md_setup_manifest(proj_dir, store, manifest_path=res.manifest_path)
        console.print(
            f"[green]Reconciled MD system setup[/green]: "
            f"ready={rec.ready_systems}, "
            f"pending={len(rec.pending_tasks)}, failed={len(rec.failed_tasks)}"
        )
        bad_ids = set(rec.failed_tasks) | set(rec.pending_tasks)
        if bad_ids:
            _print_slurm_failure_logs(
                res.submitted_jobs,
                failed_or_pending_ids=bad_ids,
                store=store,
                log_dir=res.slurm_log_dir,
                console=console,
            )
            return 1
    return 0


def _handle_dynamics_command(args: argparse.Namespace, *, console: Console) -> int:
    proj_dir = Path.cwd().resolve()
    pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
    store = open_store_from_pipeline(pipeline_cfg)
    slurm_engine = SlurmEngine(
        cluster_config=pipeline_cfg.slurm,
        nodelist=args.nodelist,
        exclude=args.exclude,
    )
    res = run_dynamics(
        proj_dir,
        store,
        pipeline_cfg,
        systems=args.systems,
        target=args.target,
        maxwarn=args.maxwarn,
        force=bool(args.force),
        local=bool(args.local),
        urgent=bool(args.urgent),
        dry_run=bool(args.dry_run),
        pipeline_config_path=args.config,
        slurm_engine=slurm_engine,
    )
    if res.execution_mode == "cache_hit":
        console.print(
            "[green]All ready MdSystems already have completed trajectories. Nothing to do![/green]"
        )
        return 0
    if res.execution_mode == "dry_run":
        console.print(
            f"[cyan]Dry-run dynamics[/cyan]: systems={res.total_systems}, "
            f"replicates={res.total_replicates_dispatched}, "
            f"equil_tasks={res.total_equil_tasks}, chunk_tasks={res.total_chunk_tasks}."
        )
        return 0
    if res.execution_mode == "local":
        _print_store_grompp_audits(store, res.grompp_audit_keys, console=console)
        console.print(
            f"[green]MD dynamics completed locally[/green]: "
            f"replicates={res.total_replicates_dispatched}, completed_chunks={res.completed_chunks}."
        )
        return 0

    job_ids = [sub.slurm_job_id for sub in res.submitted_jobs]
    console.print(
        f"[cyan]Submitted {len(job_ids)} chained GPU dynamics Slurm job(s)[/cyan] "
        f"(replicates={res.total_replicates_dispatched}, equil={res.total_equil_tasks}, "
        f"chunks={res.total_chunk_tasks}, jobs={format_job_id_ranges(job_ids)}, "
        f"logs={res.slurm_log_dir})."
    )
    if job_ids:
        seen_audit_keys: set[str] = set()

        def _flush_new_grompp_warnings(audit_keys: Sequence[str]) -> None:
            new_keys = [k for k in audit_keys if k not in seen_audit_keys]
            if not new_keys:
                return
            seen_audit_keys.update(new_keys)
            _print_store_grompp_audits(
                store, new_keys, console=console, warnings_only=True
            )

        def _reconcile_dynamics_live() -> tuple[str, int]:
            live_rec = reconcile_dynamics_manifest(
                proj_dir, store, manifest_path=res.manifest_path
            )
            _flush_new_grompp_warnings(live_rec.grompp_audit_keys)
            n_fail = len(live_rec.failed_tasks)
            detail = (
                f"eq={live_rec.equilibrated_replicates}, "
                f"chunks={live_rec.completed_chunks}, failed={n_fail}"
            )
            return detail, n_fail

        _wait_for_slurm_jobs_live(
            slurm_engine,
            job_ids,
            cwd=proj_dir,
            label="dynamics",
            console=console,
            on_done_increment=_reconcile_dynamics_live,
        )
        rec = reconcile_dynamics_manifest(proj_dir, store, manifest_path=res.manifest_path)
        _flush_new_grompp_warnings(rec.grompp_audit_keys)
        console.print(
            f"[green]Reconciled MD dynamics[/green]: "
            f"equilibrated={rec.equilibrated_replicates}, "
            f"completed_chunks={rec.completed_chunks}, "
            f"pending={len(rec.pending_tasks)}, failed={len(rec.failed_tasks)}"
        )
        bad_ids = set(rec.failed_tasks) | set(rec.pending_tasks)
        if bad_ids:
            _print_slurm_failure_logs(
                res.submitted_jobs,
                failed_or_pending_ids=bad_ids,
                store=store,
                log_dir=res.slurm_log_dir,
                console=console,
            )
            return 1
    return 0


def _handle_promote_command(args: argparse.Namespace, *, console: Console) -> int:
    proj_dir = Path.cwd().resolve()
    pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
    store = open_store_from_pipeline(pipeline_cfg)
    res = run_promote(
        proj_dir,
        store,
        manifest_file=args.manifest_file,
        substance=args.substance,
        frame=args.frame,
        mode=args.mode,
        run_name=args.run,
        name=args.name,
        force=bool(args.force),
    )
    console.print(
        f"[bold green]Promoted {len(res.promoted)} docked pose(s) to raw MdSystem(s):[/bold green]"
    )
    for item in res.promoted:
        vina_str = f"{item.vina_affinity:.3f}" if item.vina_affinity is not None else "N/A"
        env_tag = "membrane" if item.membrane else "soluble"
        console.print(
            f"  * [cyan]{item.system_name}[/cyan] "
            f"(state={item.state_hash}, charge={item.formal_charge:+d}, "
            f"Vina={vina_str}, {env_tag}, cofactors={item.cofactor_count})"
        )
    sys_list = " ".join(item.system_name for item in res.promoted)
    console.print(f"[dim]Next step: sbdd md-setup --systems {sys_list}[/dim]")
    return 0


def _handle_tree_command(args: argparse.Namespace, *, console: Console) -> int:
    proj_dir = Path.cwd().resolve()
    if args.substance:
        lineage = get_substance_lineage(proj_dir, args.substance)
        if lineage is None:
            console.print(
                f"[bold red]Substance '{args.substance}' not found in database.[/bold red]"
            )
            return 1
        render_substance_lineage(lineage, console=console)
        return 0
    snap = get_project_tree_snapshot(proj_dir, library=args.library)
    render_project_tree(
        snap,
        project_name=proj_dir.name,
        console=console,
        library_filter=args.library,
    )
    return 0

def _handle_init_command(args: argparse.Namespace, *, console: Console) -> int:
    res = init_project(args.directory, project_id=args.name, force=args.force)
    console.print(
        f"[green]Initialized SBDD v2 project[/green] '{res.project_id}' at {res.project_dir}"
    )
    return 0


def _handle_status_command(args: argparse.Namespace, *, console: Console) -> int:
    del args
    proj_dir = Path.cwd().resolve()
    snap = get_project_tree_snapshot(proj_dir)
    render_project_status(snap, project_name=proj_dir.name, console=console)
    render_slurm_queue_status(query_slurm_queue(), console=console)
    return 0


def _render_metrics_table(
    rows: tuple[TrajectoryMetricsSummaryRow, ...],
    *,
    console: Console,
) -> None:
    tbl = Table(title="MD Stability Metrics Summary")
    tbl.add_column("Trajectory", style="cyan")
    tbl.add_column("Len (ns)", justify="right")
    tbl.add_column("Prot BB Mean/Last (A)", justify="right")
    tbl.add_column("Lig Heavy Mean/Last (A)", justify="right")
    for row in rows:
        len_s = f"{row.cleaned_end_ns:.1f}" if row.cleaned_end_ns is not None else "-"
        bb_s = (
            f"{row.prot_bb_rmsd_mean_a:.2f} / {row.prot_bb_rmsd_last_a:.2f}"
            if row.prot_bb_rmsd_mean_a is not None and row.prot_bb_rmsd_last_a is not None
            else "-"
        )
        lig_s = (
            f"{row.lig_heavy_rmsd_mean_a:.2f} / {row.lig_heavy_rmsd_last_a:.2f}"
            if row.lig_heavy_rmsd_mean_a is not None and row.lig_heavy_rmsd_last_a is not None
            else "-"
        )
        tbl.add_row(row.trajectory_name, len_s, bb_s, lig_s)
    console.print(tbl)


def _handle_clean_traj_command(args: argparse.Namespace, *, console: Console) -> int:
    proj_dir = Path.cwd().resolve()
    pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
    store = open_store_from_pipeline(pipeline_cfg)
    res = run_clean_traj(
        proj_dir,
        store,
        pipeline_cfg,
        systems=args.systems,
        target=args.target,
        traj_names=args.traj,
        force=args.force,
        urgent=args.urgent,
        local=args.local,
        dry_run=args.dry_run,
    )
    if res.execution_mode == "cache_hit":
        console.print(
            f"[green]All {res.total_replicates} trajectory replicate(s) are already cleaned.[/green]"
        )
        return 0
    if res.execution_mode == "dry_run":
        console.print(
            f"[yellow]Dry-run:[/yellow] {res.dispatched_tasks}/{res.total_replicates} "
            "trajectory replicate(s) would be cleaned."
        )
        return 0
    if res.execution_mode == "local":
        console.print(
            f"[green]Cleaned {res.cleaned_trajectories} trajectory replicate(s) locally.[/green]"
        )
        return 0
    job_ids = [s.slurm_job_id for s in res.submitted_jobs]
    console.print(
        f"[cyan]Submitted {len(job_ids)} trajectory cleaning Slurm job(s)[/cyan] "
        f"(jobs={job_ids[0]}..{job_ids[-1]}, logs={res.slurm_log_dir})."
    )
    return 0


def _handle_flag_traj_command(args: argparse.Namespace, *, console: Console) -> int:
    proj_dir = Path.cwd().resolve()
    res = flag_trajectory(
        proj_dir,
        trajectory_name=args.trajectory,
        status=args.status,
        disable=args.disable,
        enable=args.enable,
    )
    console.print(
        f"[green]Updated trajectory '{res.trajectory_name}':[/green] "
        f"'{res.old_status}' -> '{res.new_status}'"
    )
    return 0


def _handle_metrics_command(args: argparse.Namespace, *, console: Console) -> int:
    proj_dir = Path.cwd().resolve()
    pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
    store = open_store_from_pipeline(pipeline_cfg)
    res = run_md_metrics(
        proj_dir,
        store,
        pipeline_cfg,
        systems=args.systems,
        target=args.target,
        traj_names=args.traj,
        force=args.force,
        urgent=args.urgent,
        local=args.local,
        dry_run=args.dry_run,
    )
    if res.execution_mode == "cache_hit":
        if res.rows:
            _render_metrics_table(res.rows, console=console)
        else:
            console.print(
                "[yellow]No cleaned trajectories found. Run 'sbdd clean-traj' first.[/yellow]"
            )
        return 0
    if res.execution_mode == "dry_run":
        console.print(
            f"[yellow]Dry-run:[/yellow] {res.dispatched_tasks}/{res.total_replicates} "
            "cleaned trajectory replicate(s) would compute metrics."
        )
        return 0
    if res.execution_mode == "local":
        console.print(
            f"[green]Computed metrics for {res.computed_trajectories} trajectory replicate(s).[/green]"
        )
        if res.rows:
            _render_metrics_table(res.rows, console=console)
        return 0
    job_ids = [s.slurm_job_id for s in res.submitted_jobs]
    console.print(
        f"[cyan]Submitted {len(job_ids)} MD metrics Slurm job(s)[/cyan] "
        f"(jobs={job_ids[0]}..{job_ids[-1]}, logs={res.slurm_log_dir})."
    )
    return 0



def _render_cluster_preview(preview: ClusterSystemPreview, *, console: Console) -> None:
    tbl = Table(
        title=(
            f"Macro-Basins: {preview.system_name} "
            f"({preview.cluster_group} / {preview.algorithm} / {preview.dim_reduction})"
        )
    )
    tbl.add_column("Rank", justify="right", style="cyan")
    tbl.add_column("Pop (%)", justify="right")
    tbl.add_column("Frames", justify="right")
    tbl.add_column("Medoid Rep")
    tbl.add_column("Time (ns)", justify="right")
    tbl.add_column("Spread (A)", justify="right")
    for b in preview.basins:
        tbl.add_row(
            f"#{b.rank}",
            f"{b.population_pct:.1f}",
            str(b.population_count),
            b.medoid_replicate,
            f"{b.medoid_time_ns:.2f}",
            f"{b.compactness_spread:.2f}",
        )
    console.print(tbl)


def _handle_cluster_command(args: argparse.Namespace, *, console: Console) -> int:
    proj_dir = Path.cwd().resolve()
    pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
    store = open_store_from_pipeline(pipeline_cfg)
    res = run_cluster(
        proj_dir,
        store,
        pipeline_cfg,
        systems=args.systems,
        target=args.target,
        traj_names=args.traj,
        align_group=args.align,
        cluster_group=args.cluster_group,
        dim_reduction=args.dim_reduction,
        algorithm=args.algorithm,
        n_clusters=args.n_clusters,
        rmsd_cutoff=args.rmsd_cutoff,
        min_population=args.min_population,
        run_name=args.name,
        save=(not args.no_save),
        overwrite=args.overwrite,
        urgent=args.urgent,
        local=args.local,
        dry_run=args.dry_run,
    )
    if res.execution_mode == "empty":
        console.print(
            "[yellow]No cleaned trajectories found to cluster. Run 'sbdd clean-traj' first.[/yellow]"
        )
        return 0
    if res.execution_mode == "dry_run":
        console.print(
            f"[yellow]Dry-run:[/yellow] {res.dispatched_tasks}/{res.total_systems} "
            "system(s) would run clustering."
        )
        return 0
    if res.execution_mode == "local":
        for preview in res.previews:
            _render_cluster_preview(preview, console=console)
        console.print(
            f"[green]Completed clustering for {len(res.previews)} system(s) "
            f"(saved_runs={res.saved_runs}).[/green]"
        )
        return 0
    job_ids = [s.slurm_job_id for s in res.submitted_jobs]
    console.print(
        f"[cyan]Submitted {len(job_ids)} clustering Slurm job(s)[/cyan] "
        f"(jobs={job_ids[0]}..{job_ids[-1]}, logs={res.slurm_log_dir})."
    )
    return 0


def _handle_extract_medoids_command(args: argparse.Namespace, *, console: Console) -> int:
    proj_dir = Path.cwd().resolve()
    pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
    store = open_store_from_pipeline(pipeline_cfg)
    res = run_extract_medoids(
        proj_dir,
        store,
        pipeline_cfg,
        clustering=args.clustering,
        system=args.system,
        ranks=args.ranks,
        urgent=args.urgent,
        local=args.local,
        dry_run=args.dry_run,
    )
    if res.execution_mode == "empty":
        console.print("[yellow]No matching clusters found to extract.[/yellow]")
        return 0
    if res.execution_mode == "dry_run":
        console.print(
            f"[yellow]Dry-run:[/yellow] {res.dispatched_tasks}/{res.total_systems} "
            "medoid extraction task(s) would be dispatched."
        )
        return 0
    if res.execution_mode == "local":
        console.print(
            f"[green]Extracted medoids locally:[/green] "
            f"frames={res.frames_upserted}, poses={res.poses_upserted}, systems={res.systems_upserted}."
        )
        return 0
    job_ids = [s.slurm_job_id for s in res.submitted_jobs]
    console.print(
        f"[cyan]Submitted {len(job_ids)} medoid extraction Slurm job(s)[/cyan] "
        f"(jobs={job_ids[0]}..{job_ids[-1]}, logs={res.slurm_log_dir})."
    )
    return 0




def _render_mmpbsa_preview_table(
    previews: Sequence[MmpbsaReplicatePreview], *, console: Console
) -> None:
    if not previews:
        return
    tbl = Table(title="MM-PBSA / MM-GBSA Binding Free Energies")
    tbl.add_column("System", style="cyan")
    tbl.add_column("Rep", justify="right")
    tbl.add_column("Method")
    tbl.add_column("Frames", justify="right")
    tbl.add_column("dG Mean (kcal/mol)", justify="right", style="green")
    tbl.add_column("dG SEM", justify="right")
    tbl.add_column("Decomp")
    for p in previews:
        tbl.add_row(
            p.system_name,
            f"rep_{p.replicate}",
            p.method.upper(),
            str(p.n_frames),
            f"{p.delta_g_mean:.2f}",
            f"{p.delta_g_sem:.2f}",
            "yes" if p.has_decomp else "no",
        )
    console.print(tbl)


def _render_stratify_table(res: SystemStratifyResult, *, console: Console) -> None:
    tbl = Table(
        title=(
            f"Stratified MM-PBSA: {res.system_name} [{res.clustering_name}] "
            f"(Eq dG = {res.equilibrium_mean_delta_g:.2f} +- {res.equilibrium_sem_delta_g:.2f} kcal/mol, "
            f"{res.equilibrium_samples}/{res.total_samples} pts)"
        )
    )
    tbl.add_column("Basin", justify="right", style="cyan")
    tbl.add_column("State")
    tbl.add_column("Pop %", justify="right")
    tbl.add_column("Eq/Total", justify="right")
    tbl.add_column("dG Mean (kcal/mol)", justify="right", style="green")
    tbl.add_column("dG SEM", justify="right")
    tbl.add_column("dG Std", justify="right")
    for c in res.clusters:
        dg_m = f"{c.delta_g_mean:.2f}" if c.delta_g_mean is not None else "transient"
        dg_se = f"{c.delta_g_sem:.2f}" if c.delta_g_sem is not None else "-"
        dg_sd = f"{c.delta_g_std:.2f}" if c.delta_g_std is not None else "-"
        tbl.add_row(
            f"#{c.cluster_id}",
            c.equilibrium_state,
            f"{c.population_fraction * 100.0:.1f}%",
            f"{c.plateau_samples}/{c.total_samples}",
            dg_m,
            dg_se,
            dg_sd,
        )
    console.print(tbl)


def _handle_mmpbsa_command(args: argparse.Namespace, *, console: Console) -> int:
    proj_dir = Path.cwd().resolve()
    pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
    store = open_store_from_pipeline(pipeline_cfg)
    res = run_mmpbsa(
        proj_dir,
        store,
        pipeline_cfg,
        systems=args.systems,
        target=args.target,
        traj_names=args.traj,
        membrane_thickness=args.membrane_thickness,
        cpus=args.cpus,
        urgent=args.urgent,
        local=args.local,
        dry_run=args.dry_run,
    )
    if res.execution_mode == "empty":
        console.print("[yellow]No cleaned trajectories found for MM-PBSA. Run 'sbdd clean-traj' first.[/yellow]")
        return 0
    if res.execution_mode == "dry_run":
        console.print(
            f"[yellow]Dry-run:[/yellow] {res.dispatched_tasks}/{res.total_replicates} "
            "MM-PBSA replicate task(s) would be dispatched."
        )
        return 0
    if res.execution_mode == "local":
        console.print(
            f"[green]Completed MM-PBSA locally:[/green] saved {res.replicates_saved} replicate(s)."
        )
        _render_mmpbsa_preview_table(res.previews, console=console)
        return 0
    job_ids = [s.slurm_job_id for s in res.submitted_jobs]
    console.print(
        f"[cyan]Submitted {len(job_ids)} MM-PBSA Slurm job(s)[/cyan] "
        f"(jobs={job_ids[0]}..{job_ids[-1]}, logs={res.slurm_log_dir})."
    )
    if res.previews:
        _render_mmpbsa_preview_table(res.previews, console=console)
    return 0


def _handle_stratify_command(args: argparse.Namespace, *, console: Console) -> int:
    proj_dir = Path.cwd().resolve()
    pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
    store = open_store_from_pipeline(pipeline_cfg)
    results = run_stratify(
        proj_dir,
        store,
        system=args.system,
        all_systems=args.all_systems,
        clustering=args.clustering,
        plateau_enabled=(not args.no_plateau),
    )
    if not results:
        console.print("[yellow]No systems stratified.[/yellow]")
        return 0
    for item in results:
        _render_stratify_table(item, console=console)
    return 0


def handle_project_command(
    args: argparse.Namespace, *, console: Console
) -> int:
    """Dispatches v2 project lifecycle, import, prep, dock, redock, reconcile, and tables CLI commands."""
    if args.subcommand in ("dock", "redock"):
        return _handle_dock_or_redock(
            args, is_redock=(args.subcommand == "redock"), console=console
        )
    handlers = {
        "init": _handle_init_command,
        "add": _handle_add_command,
        "prep": _handle_prep_command,
        "config": _handle_config_command,
        "tables": _handle_tables_command,
        "profile": _handle_profile_command,
        "param": _handle_param_command,
        "md-setup": _handle_md_setup_command,
        "promote": _handle_promote_command,
        "dynamics": _handle_dynamics_command,
        "clean-traj": _handle_clean_traj_command,
        "flag-traj": _handle_flag_traj_command,
        "metrics": _handle_metrics_command,
        "cluster": _handle_cluster_command,
        "extract-medoids": _handle_extract_medoids_command,
        "mmpbsa": _handle_mmpbsa_command,
        "stratify": _handle_stratify_command,
        "tree": _handle_tree_command,
        "rm": _handle_rm_command,
        "clean": _handle_clean_command,
        "status": _handle_status_command,
    }
    handler = handlers.get(str(args.subcommand))
    if handler is None:
        raise RuntimeError(f"Unhandled subcommand: {args.subcommand!r}")
    return handler(args, console=console)
