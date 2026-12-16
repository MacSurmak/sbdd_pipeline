"""Thin CLI subcommand handlers for v2 project lifecycle, import, prep, dock, redock, reconcile, and tables."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from rich.console import Console

from sbdd.cli.views import (
    render_docking_table,
    render_prep_summary_table,
    render_project_status,
    render_project_tree,
)
from sbdd.config import ConfigRepository
from sbdd.orchestration import (
    PREP_MANIFEST_FILENAME,
    get_project_tree_snapshot,
    import_fasta,
    import_ligands,
    import_receptor,
    init_project,
    open_store_from_pipeline,
    reconcile_prep_manifest,
    SlurmEngine,
    SlurmJobSubmission,
    run_prep,
)
from sbdd.orchestration.docking_service import (
    DOCKING_MANIFEST_FILENAME,
    export_docking_tables,
    reconcile_docking_manifest,
    run_dock,
    run_redock,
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
    p_dock.add_argument("--library", default=None, help="Dock only ligands from this Library")
    p_dock.add_argument("--ligands", nargs="*", default=None, help="Dock only named/InChIKey ligands")
    p_dock.add_argument("--ref-ligand", type=Path, default=None, help="Override pocket reference ligand")
    p_dock.add_argument("--box-dims", default=None, help="Override box size as 'sx,sy,sz' in Angstroms")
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


def register_project_subcommands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Attaches v2 project lifecycle, import, prep, dock, redock, reconcile, and tables subcommands."""
    p_init = subparsers.add_parser("init", help="Initialize a new SBDD v2 project")
    p_init.add_argument("directory", type=Path, help="Existing target project directory")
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

    p_rec = subparsers.add_parser(
        "reconcile", help="Commit completed Slurm prep or docking receipts into 3NF SQLite"
    )
    p_rec.add_argument(
        "--stage",
        default="auto",
        choices=("auto", "prep", "docking"),
        help="Stage manifest to reconcile (default: auto-detect)",
    )
    p_rec.add_argument("--manifest", type=Path, default=None, help="Explicit manifest JSON path")
    p_rec.add_argument("--config", type=Path, default=None, help="Explicit pipeline.yaml path")

    subparsers.add_parser("tree", help="Display 3NF relational lineage tree")
    subparsers.add_parser("status", help="Display project entity counts")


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




def _print_slurm_failure_logs(
    submitted_jobs: Sequence[SlurmJobSubmission],
    *,
    failed_or_pending_ids: set[str],
    log_dir: Path | None,
    console: Console,
) -> None:
    if log_dir is None:
        return
    for sub in submitted_jobs:
        if sub.task_id not in failed_or_pending_ids:
            continue
        err_log = log_dir / f"{sub.task_id}_{sub.slurm_job_id}.err"
        out_log = log_dir / f"{sub.task_id}_{sub.slurm_job_id}.out"
        console.print(
            f"[red]Task '{sub.task_id}' (Slurm job {sub.slurm_job_id}) failed/missing receipt.[/red]"
        )
        for label, log_path in (("stderr", err_log), ("stdout", out_log)):
            if log_path.is_file():
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                tail = "\n".join(lines[-25:]) if lines else "(empty)"
                console.print(f"[yellow]{label} ({log_path}):[/yellow]\n{tail}")
            else:
                console.print(f"[yellow]{label} log not found at {log_path}[/yellow]")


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
                f"(phase={res.phase}, jobs={','.join(job_ids)}, logs={res.slurm_log_dir}). "
                "Waiting for completion..."
            )
            slurm_engine.wait_for_jobs(job_ids, cwd=proj_dir)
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
            f"(cached={res.cache_hits}, run='{res.run_name}', jobs={','.join(job_ids)}, "
            f"logs={res.slurm_log_dir}). Waiting for completion..."
        )
        slurm_engine.wait_for_jobs(job_ids, cwd=proj_dir)
        d_rec = reconcile_docking_manifest(proj_dir, store, manifest_path=res.manifest_path)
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


def _handle_reconcile_command(args: argparse.Namespace, *, console: Console) -> int:
    pipeline_cfg = ConfigRepository.load_pipeline_config(path=args.config)
    store = open_store_from_pipeline(pipeline_cfg)
    proj_dir = Path.cwd().resolve()

    stage = args.stage
    if stage == "auto":
        has_dock = (proj_dir / DOCKING_MANIFEST_FILENAME).is_file()
        has_prep = (proj_dir / PREP_MANIFEST_FILENAME).is_file()
        if args.manifest is not None:
            stage = "docking" if "dock" in args.manifest.name.lower() else "prep"
        elif has_dock and not has_prep:
            stage = "docking"
        elif has_prep and not has_dock:
            stage = "prep"
        elif has_dock and has_prep:
            dock_mtime = (proj_dir / DOCKING_MANIFEST_FILENAME).stat().st_mtime
            prep_mtime = (proj_dir / PREP_MANIFEST_FILENAME).stat().st_mtime
            stage = "docking" if dock_mtime >= prep_mtime else "prep"
        else:
            raise FileNotFoundError(
                f"FATAL: Neither {PREP_MANIFEST_FILENAME} nor {DOCKING_MANIFEST_FILENAME} found in {proj_dir}."
            )

    if stage == "docking":
        d_rec = reconcile_docking_manifest(proj_dir, store, manifest_path=args.manifest)
        console.print(
            f"[green]Reconciled docking run '{d_rec.run_name}'[/green]: "
            f"new={d_rec.reconciled_pairs}, cached={d_rec.cached_pairs}, "
            f"pending={len(d_rec.pending_tasks)}, failed={len(d_rec.failed_tasks)}"
        )
        render_docking_table(d_rec.rows, title=f"Docking Run: {d_rec.run_name}", console=console)
        return 1 if d_rec.failed_tasks else 0

    rec = reconcile_prep_manifest(proj_dir, store, manifest_path=args.manifest)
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


def handle_project_command(
    args: argparse.Namespace, *, console: Console
) -> int:
    """Dispatches v2 project lifecycle, import, prep, dock, redock, reconcile, and tables CLI commands."""
    if args.subcommand == "init":
        res = init_project(args.directory, project_id=args.name, force=args.force)
        console.print(
            f"[green]Initialized SBDD v2 project[/green] '{res.project_id}' at {res.project_dir}"
        )
        return 0
    if args.subcommand == "add":
        return _handle_add_command(args, console=console)
    if args.subcommand == "prep":
        return _handle_prep_command(args, console=console)
    if args.subcommand in ("dock", "redock"):
        return _handle_dock_or_redock(
            args, is_redock=(args.subcommand == "redock"), console=console
        )
    if args.subcommand == "reconcile":
        return _handle_reconcile_command(args, console=console)
    if args.subcommand == "tables":
        return _handle_tables_command(args, console=console)
    if args.subcommand == "tree":
        snap = get_project_tree_snapshot(Path.cwd().resolve())
        render_project_tree(snap, project_name=Path.cwd().resolve().name, console=console)
        return 0
    if args.subcommand == "status":
        snap = get_project_tree_snapshot(Path.cwd().resolve())
        render_project_status(snap, project_name=Path.cwd().resolve().name, console=console)
        return 0
    raise RuntimeError(f"Unhandled subcommand: {args.subcommand!r}")
