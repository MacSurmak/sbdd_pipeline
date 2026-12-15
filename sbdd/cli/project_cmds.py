"""Thin CLI subcommand handlers for v2 project lifecycle, import, prep, reconcile, tree, and status."""

from __future__ import annotations

import argparse
from pathlib import Path
from rich.console import Console

from sbdd.cli.views import (
    render_prep_summary_table,
    render_project_status,
    render_project_tree,
)
from sbdd.config import ConfigRepository
from sbdd.orchestration import (
    get_project_tree_snapshot,
    import_fasta,
    import_ligands,
    import_receptor,
    init_project,
    open_store_from_pipeline,
    reconcile_prep_manifest,
    run_prep,
)


def register_project_subcommands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Attaches v2 project lifecycle, import, prep, and reconcile subcommands."""
    p_init = subparsers.add_parser("init", help="Initialize a new SBDD v2 project")
    p_init.add_argument("directory", type=Path, help="Target project directory")
    p_init.add_argument("--name", default=None, help="Project identifier")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing project.yaml")

    p_add = subparsers.add_parser(
        "add", help="Import receptors, FASTA sequences, or ligand libraries into 3NF DB"
    )
    add_sub = p_add.add_subparsers(dest="add_kind", required=True)

    p_add_rec = add_sub.add_parser("receptor", help="Import receptor PDB/mmCIF structure(s)")
    p_add_rec.add_argument("pdb_paths", nargs="+", type=Path, help="Path(s) to receptor PDB/CIF")
    p_add_rec.add_argument("--project", type=Path, default=Path("."), help="Project directory")
    p_add_rec.add_argument("--target", default=None, help="Target identifier (default: file stem)")
    p_add_rec.add_argument("--frame", default=None, help="ReceptorFrame base name (single-file import)")
    p_add_rec.add_argument(
        "--source-type",
        default="crystal",
        choices=("crystal", "af3", "colabfold", "md_medoid"),
        help="Experimental or modeled origin of the structure",
    )
    p_add_rec.add_argument("--ligand", default=None, help="Native ligand 3-letter residue name")
    p_add_rec.add_argument("--cofactors", nargs="*", default=[], help="Cofactor residue names")
    p_add_rec.add_argument("--ions", nargs="*", default=[], help="Ion residue names")
    p_add_rec.add_argument("--fasta", type=Path, default=None, help="Reference FASTA for construct clamping")
    p_add_rec.add_argument("--ref-ligand", type=Path, default=None, help="Reference ligand SDF/PDB")
    p_add_rec.add_argument("--config", type=Path, default=None, help="Explicit pipeline.yaml path")

    p_add_fasta = add_sub.add_parser("fasta", help="Import FASTA reference sequences for Targets")
    p_add_fasta.add_argument("fasta_path", type=Path, help="Path to FASTA file")
    p_add_fasta.add_argument("--project", type=Path, default=Path("."), help="Project directory")

    p_add_lig = add_sub.add_parser("ligand", help="Import an SDF or SMILES ligand library")
    p_add_lig.add_argument("input_path", type=Path, help="Path to .sdf or .smi/.smiles")
    p_add_lig.add_argument("--project", type=Path, default=Path("."), help="Project directory")
    p_add_lig.add_argument("--library", default=None, help="Screening library name (default: file stem)")
    p_add_lig.add_argument("--name", default=None, help="Override molecule title (single-record or prefix)")
    p_add_lig.add_argument("--force", action="store_true", help="Overwrite existing raw SDFs in store")
    p_add_lig.add_argument("--config", type=Path, default=None, help="Explicit pipeline.yaml path")

    p_prep = subparsers.add_parser(
        "prep", help="Run two-phase receptor (Epik + PrepWizard + Prime) and ligand (LigPrep) preparation"
    )
    p_prep.add_argument("--project", type=Path, default=Path("."), help="Project directory")
    p_prep.add_argument("--target", default=None, help="Prepare only frames for this Target")
    p_prep.add_argument("--frames", nargs="*", default=None, help="Prepare only named ReceptorFrames")
    p_prep.add_argument("--local", action="store_true", help="Execute tasks locally via NodeRunner")
    p_prep.add_argument("--urgent", action="store_true", help="Submit Slurm jobs to urgent partition")
    p_prep.add_argument("--config", type=Path, default=None, help="Explicit pipeline.yaml path")

    p_rec = subparsers.add_parser(
        "reconcile", help="Commit completed Slurm preparation receipts into 3NF SQLite"
    )
    p_rec.add_argument("--project", type=Path, default=Path("."), help="Project directory")
    p_rec.add_argument("--manifest", type=Path, default=None, help="Explicit prep_manifest.json path")
    p_rec.add_argument("--config", type=Path, default=None, help="Explicit pipeline.yaml path")

    p_tree = subparsers.add_parser("tree", help="Display 3NF relational lineage tree")
    p_tree.add_argument("--project", type=Path, default=Path("."), help="Project directory")

    p_status = subparsers.add_parser("status", help="Display project entity counts")
    p_status.add_argument("--project", type=Path, default=Path("."), help="Project directory")


def _handle_add_command(args: argparse.Namespace, *, console: Console) -> int:
    if args.add_kind == "fasta":
        fasta_res = import_fasta(args.project, fasta_path=args.fasta_path)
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
                args.project,
                store,
                pdb_path=struct_path,
                target_name=t_name,
                frame_name=f_name,
                source_type=args.source_type,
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
        args.project,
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


def _handle_prep_command(args: argparse.Namespace, *, console: Console) -> int:
    pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
    store = open_store_from_pipeline(pipeline_cfg)
    res = run_prep(
        args.project,
        pipeline_cfg,
        store,
        target=args.target,
        frames=args.frames,
        local=args.local,
        urgent=args.urgent,
        pipeline_config_path=args.config,
    )
    if res.phase == "up_to_date":
        console.print("[green]No raw frames or substances found to prepare. Up to date.[/green]")
        return 0
    if res.mode == "slurm":
        console.print(
            f"[cyan]Submitted {len(res.submitted_jobs)} Slurm job(s)[/cyan] "
            f"(phase={res.phase}, manifest={res.manifest_path}). "
            "Run `sbdd reconcile` once jobs complete."
        )
        return 0
    console.print(
        f"[green]Prepared {res.reconciled_branches} receptor branch(es) and "
        f"{res.reconciled_substances} LigPrep substance(s).[/green]"
    )
    render_prep_summary_table(res.summary_rows, console=console)
    return 0


def _handle_reconcile_command(args: argparse.Namespace, *, console: Console) -> int:
    pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
    store = open_store_from_pipeline(pipeline_cfg)
    rec = reconcile_prep_manifest(args.project, store, manifest_path=args.manifest)
    console.print(
        f"[green]Reconciled ({rec.phase})[/green]: "
        f"epik={rec.reconciled_epik_substances}, "
        f"branches={rec.reconciled_branches}, "
        f"ligprep={rec.reconciled_ligprep_substances}, "
        f"pending={len(rec.pending_tasks)}, "
        f"failed={len(rec.failed_tasks)}"
    )
    render_prep_summary_table(rec.summary_rows, console=console)
    return 1 if rec.failed_tasks else 0


def handle_project_command(
    args: argparse.Namespace, *, console: Console
) -> int:
    """Dispatches v2 project lifecycle, import, prep, and reconcile CLI commands."""
    if args.subcommand == "init":
        res = init_project(
            args.directory,
            project_id=args.name,
            force=args.force,
        )
        console.print(
            f"[green]Initialized SBDD v2 project[/green] '{res.project_id}' at {res.project_dir}"
        )
        return 0
    if args.subcommand == "add":
        return _handle_add_command(args, console=console)
    if args.subcommand == "prep":
        return _handle_prep_command(args, console=console)
    if args.subcommand == "reconcile":
        return _handle_reconcile_command(args, console=console)
    if args.subcommand == "tree":
        snap = get_project_tree_snapshot(args.project)
        render_project_tree(
            snap, project_name=args.project.resolve().name, console=console
        )
        return 0
    if args.subcommand == "status":
        snap = get_project_tree_snapshot(args.project)
        render_project_status(
            snap, project_name=args.project.resolve().name, console=console
        )
        return 0
    raise RuntimeError(f"Unhandled subcommand: {args.subcommand!r}")
