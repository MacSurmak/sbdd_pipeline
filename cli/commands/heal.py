"""
File: cli/commands/heal.py
Description: Resolves broken crystal structures using physical AI inpainting.
"""

import json
from pathlib import Path
import sys
from typing import Final
from rich.console import Console
from cli.views.gap_selector import select_gaps_interactive
from sbdd.domain.chem.gaps import detect_structure_gaps
from core.config import build_nextflow_args, load_project_configs
from core.db import ReceptorFrame, Target, get_session
from core.runtime.orchestrator import execute_nextflow

console: Final[Console] = Console()


def run_heal(
    target: str | None,
    urgent: bool,
    local: bool,
    resume: bool,
) -> None:
    """Resolves broken crystal structures using physical AI inpainting."""
    cwd = Path.cwd()
    session = get_session()

    query = session.query(ReceptorFrame).filter_by(state="broken")
    if target:
        t = session.query(Target).filter_by(name=target).first()
        if not t:
            console.print(f"[bold red]FATAL: Target '{target}' not found.[/bold red]")
            sys.exit(1)
        query = query.filter_by(target_id=t.id)

    broken_frames = query.all()
    if not broken_frames:
        console.print(
            "[bold green]✓ No broken frames found. Everything is whole and ready to prep![/bold green]"
        )
        session.close()
        return

    # Check for missing FASTA sequences and prompt interactively
    targets_needing_fasta = set(
        f.target for f in broken_frames if not f.target.reference_sequence
    )
    for t in targets_needing_fasta:
        console.print(
            f"\n[bold yellow]Target '{t.name}' has broken frames but NO reference FASTA sequence.[/bold yellow]"
        )
        console.print(
            "Paste the complete FASTA sequence below. Press [bold]Enter[/bold], then [bold]Ctrl+D[/bold] to submit:"
        )
        seq_input = sys.stdin.read()

        clean_seq = "".join(
            [
                line.strip()
                for line in seq_input.splitlines()
                if not line.startswith(">")
            ]
        )
        if not clean_seq:
            console.print(
                "[bold red]FATAL: Empty sequence provided. Cannot heal without reference.[/bold red]"
            )
            sys.exit(1)

        t.reference_sequence = clean_seq.upper()
        session.commit()
        console.print(f"[green]✓ Sequence saved for Target '{t.name}'[/green]")

    heal_plan = []
    for f in broken_frames:
        raw_pdb_path = Path(f.path).resolve()
        gap_report = detect_structure_gaps(raw_pdb_path, str(f.target.reference_sequence))
        selected_pairs = select_gaps_interactive(f.name, gap_report, console)
        heal_plan.append(
            {
                "target_name": f.target.name,
                "frame_id": f.name,
                "path_raw": str(raw_pdb_path),
                "fasta_seq": f.target.reference_sequence,
                "heal_gaps": [[s, e] for s, e in selected_pairs],
            }
        )

    plan_file = cwd / "heal_plan.json"
    with open(plan_file, "w", encoding="utf-8") as pf:
        json.dump({"items": heal_plan}, pf, indent=2)
    (cwd / "heal_receipt.tsv").unlink(missing_ok=True)

    console.print(
        f"[bold cyan]Dispatching {len(heal_plan)} frame(s) to AI surgical healing module...[/bold cyan]"
    )

    configs = load_project_configs(cwd)
    nf_args = build_nextflow_args(configs, cwd, entrypoint="heal")
    nf_args.extend(["--heal_plan", str(plan_file.resolve())])

    if urgent:
        nf_args.extend(["--queue", "urgent"])

    profile_name = "local" if local else "slurm"

    ret_code = execute_nextflow(
        "heal",
        nf_args,
        cwd,
        profile=profile_name,
        resume=resume,
        auto_clean=False,
        configs=configs,
    )

    if ret_code != 0:
        console.print("[bold red]Nextflow healing failed.[/bold red]")
        sys.exit(ret_code)

    receipt = cwd / "heal_receipt.tsv"
    if not receipt.exists() or receipt.stat().st_size == 0:
        console.print(
            "[bold red]FATAL: Execution receipt not found. Pipeline failed silently.[/bold red]"
        )
        sys.exit(1)

    planned_frame_names = {str(item["frame_id"]) for item in heal_plan}
    healed_names: set[str] = set()
    with open(receipt, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split("\t")
            if len(parts) != 2:
                session.close()
                raise ValueError(
                    f"FATAL: Corrupted line in {receipt} (expected 2 columns): '{line.strip()}'"
                )
            frame_name, healed_path = parts
            if frame_name not in planned_frame_names:
                session.close()
                raise KeyError(
                    f"FATAL: Healed frame '{frame_name}' from {receipt} was not in heal plan!"
                )
            h_path = Path(healed_path).resolve()
            if not h_path.exists() or h_path.stat().st_size == 0:
                session.close()
                raise FileNotFoundError(
                    f"FATAL: Healed PDB deliverable missing or empty for '{frame_name}': {h_path}"
                )
            frame = session.query(ReceptorFrame).filter_by(name=frame_name).first()
            if not frame:
                session.close()
                raise KeyError(
                    f"FATAL: Healed frame '{frame_name}' from {receipt} not found in database!"
                )
            frame.path = str(h_path)
            frame.state = "raw"
            frame.source_type = "crystal_healed"
            healed_names.add(frame_name)

    missing_healed = sorted(planned_frame_names - healed_names)
    if missing_healed:
        session.close()
        raise RuntimeError(
            f"FATAL: Incomplete healing receipt {receipt}: missing frame(s) {missing_healed}!"
        )

    session.commit()
    session.close()

    console.print(
        f"\n[bold green]✓ Successfully healed {len(healed_names)} frame(s)! They are now in 'raw' state.[/bold green]"
    )
    console.print("[dim]Use 'sbdd prep' to process them for docking or MD.[/dim]")
