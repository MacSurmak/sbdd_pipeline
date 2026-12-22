"""
=========================================================================================
MODULE: sbdd.engines.gromacs.grompp
=========================================================================================
ARCHITECTURAL ROLE:
  Provides strict, auditable execution of `gmx grompp` using explicit per-system
  `-maxwarn` values passed explicitly from the orchestration layer
  and mandatory verbatim capture of every `WARNING` and `NOTE` emitted by GROMACS
  into a structured JSONL receipt (`grompp_audit.jsonl`).
=========================================================================================
"""

from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Final

from rich.console import Console
from rich.markup import escape

_DIAG_HEADER_RE: Final[re.Pattern[str]] = re.compile(r"^\s*(WARNING|NOTE)\s+\d+\b")


@dataclass(frozen=True)
class GromppAuditRecord:
    """Structured verbatim capture of all WARNING and NOTE blocks from one grompp call."""

    sys_name: str
    stage: str
    maxwarn: int
    returncode: int
    warnings: tuple[str, ...]
    notes: tuple[str, ...]


def parse_maxwarn_spec(
    raw_spec: str | None, valid_systems: set[str]
) -> dict[str, int]:
    """
    Parses an explicit per-system `--maxwarn` CLI specification (`SYS=N[,SYS2=M]`).
    Fails fast on malformed entries, negative counts, duplicate systems, or unknown systems.
    """
    if raw_spec is None or raw_spec.strip() == "":
        return {}
    result: dict[str, int] = {}
    for raw_token in raw_spec.split(","):
        token = raw_token.strip()
        if not token:
            continue
        if "=" not in token:
            raise ValueError(
                f"FATAL: Invalid --maxwarn entry '{token}'. Expected strict per-system format 'SYS=N'!"
            )
        sys_key, val_str = token.split("=", 1)
        sys_name = sys_key.strip()
        val_clean = val_str.strip()
        if not sys_name or not val_clean.isdigit():
            raise ValueError(
                f"FATAL: Invalid --maxwarn entry '{token}'. Expected non-negative integer in 'SYS=N'!"
            )
        if sys_name not in valid_systems:
            raise ValueError(
                f"FATAL: Unknown system '{sys_name}' in --maxwarn! "
                f"Dispatched systems: {sorted(valid_systems)}"
            )
        if sys_name in result:
            raise ValueError(
                f"FATAL: Duplicate system '{sys_name}' in --maxwarn specification!"
            )
        result[sys_name] = int(val_clean)
    return result


def _append_diag_block(
    warnings: list[str],
    notes: list[str],
    kind: str | None,
    lines: list[str],
) -> None:
    """Appends a completed WARNING or NOTE block to its target list."""
    if kind is None or not lines:
        return
    block = "\n".join(lines).strip()
    if kind == "WARNING":
        warnings.append(block)
    else:
        notes.append(block)


def parse_grompp_diagnostics(
    output_text: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extracts every verbatim WARNING and NOTE block emitted by gmx grompp."""
    warnings: list[str] = []
    notes: list[str] = []
    current_kind: str | None = None
    current_lines: list[str] = []

    for raw_line in output_text.splitlines():
        header_match = _DIAG_HEADER_RE.match(raw_line)
        if header_match is not None:
            _append_diag_block(warnings, notes, current_kind, current_lines)
            current_kind = header_match.group(1)
            current_lines = [raw_line.rstrip()]
            continue
        if current_kind is not None:
            stripped = raw_line.strip()
            if stripped == "" or stripped.startswith("---"):
                _append_diag_block(warnings, notes, current_kind, current_lines)
                current_kind = None
                current_lines = []
            else:
                current_lines.append(raw_line.rstrip())
    _append_diag_block(warnings, notes, current_kind, current_lines)
    return tuple(warnings), tuple(notes)


def run_grompp_audited(
    cmd_without_maxwarn: Sequence[str],
    sys_name: str,
    stage: str,
    maxwarn: int,
    audit_jsonl_path: Path,
    timeout_s: int,
    *,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """
    Executes `gmx grompp` with an explicit integer `-maxwarn`, captures every WARNING
    and NOTE verbatim, appends a JSONL receipt line, prints diagnostics to stdout,
    and fails fast on any non-zero exit code.
    """
    if maxwarn < 0:
        raise ValueError(
            f"FATAL: maxwarn must be a non-negative integer, got {maxwarn} for '{sys_name}'!"
        )
    cmd = [*cmd_without_maxwarn, "-maxwarn", str(maxwarn)]
    print(f"[gmx grompp [{stage}] maxwarn={maxwarn}] Exec: {' '.join(cmd)}", flush=True)
    res = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        timeout=timeout_s,
        check=False,
    )
    warnings, notes = parse_grompp_diagnostics(f"{res.stdout}\n{res.stderr}")
    payload = {
        "sys_name": sys_name,
        "stage": stage,
        "maxwarn": maxwarn,
        "returncode": res.returncode,
        "warnings": list(warnings),
        "notes": list(notes),
    }
    with open(audit_jsonl_path, "a", encoding="utf-8") as audit_fh:
        audit_fh.write(json.dumps(payload) + "\n")

    if warnings or notes:
        print(
            f"[grompp audit] {sys_name} [{stage}] (maxwarn={maxwarn}): "
            f"{len(warnings)} WARNING(s), {len(notes)} NOTE(s)",
            flush=True,
        )
        for w in warnings:
            print(f"  [GROMPP WARNING] {w}", flush=True)
        for n in notes:
            print(f"  [GROMPP NOTE] {n}", flush=True)

    if res.returncode != 0:
        print(
            f"FATAL: gmx grompp [{stage}] failed with exit code {res.returncode}!\n"
            f"Command: {' '.join(cmd)}\n"
            f"--- STDOUT ---\n{res.stdout}\n"
            f"--- STDERR ---\n{res.stderr}",
            file=sys.stderr,
            flush=True,
        )
        raise RuntimeError(
            f"FATAL: gmx grompp [{stage}] for '{sys_name}' failed with exit code {res.returncode}."
        )
    return res


def print_grompp_audit_jsonl(audit_file: Path, console: Console) -> None:
    """Prints all captured grompp WARNING and NOTE diagnostics from the collected JSONL receipt."""
    if not audit_file.exists() or audit_file.stat().st_size == 0:
        return

    records: list[GromppAuditRecord] = []
    for raw_line in audit_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        data = json.loads(line)
        warnings = tuple(str(x) for x in data["warnings"])
        notes = tuple(str(x) for x in data["notes"])
        if warnings or notes:
            records.append(
                GromppAuditRecord(
                    sys_name=str(data["sys_name"]),
                    stage=str(data["stage"]),
                    maxwarn=int(data["maxwarn"]),
                    returncode=int(data["returncode"]),
                    warnings=warnings,
                    notes=notes,
                )
            )

    if not records:
        return

    console.rule("[bold yellow]GROMPP Diagnostics Audit (WARNING / NOTE)[/bold yellow]")
    for rec in records:
        tag = f"{escape(rec.sys_name)} [{escape(rec.stage)}] (maxwarn={rec.maxwarn})"
        for w in rec.warnings:
            status = (
                f"SKIPPED via maxwarn={rec.maxwarn}"
                if rec.returncode == 0
                else f"FAILED exit={rec.returncode}"
            )
            console.print(f"[bold red]WARNING ({status}) — {tag}:[/bold red]")
            console.print(f"[yellow]{escape(w)}[/yellow]")
        for n in rec.notes:
            console.print(f"[cyan]NOTE — {tag}:[/cyan]")
            console.print(f"[dim]{escape(n)}[/dim]")
