"""
=========================================================================================
MODULE: cli.views.gap_selector
=========================================================================================
ARCHITECTURAL ROLE:
  Provides a zero-dependency pseudo-graphic terminal checkbox TUI (`rich.live.Live` +
  POSIX raw keyboard input) allowing the user to interactively select which missing-loop
  gaps to inpaint with ColabFold and which large disordered linkers to leave broken for
  ACE/NME capping, with live domain/window preview.
=========================================================================================
"""

import sys
import termios
import tty
from typing import Final

from rich.console import Console
from rich.live import Live
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from sbdd.domain.chem.gaps import (
    LARGE_IDR_GAP_THRESHOLD,
    SHORT_LOOP_PRESET_THRESHOLD,
    StructureGapReport,
    plan_domain_and_window_inpainting,
)

_SEQ_PREVIEW_MAX: Final[int] = 28


def _read_key() -> str:
    """Reads one logical keypress (including ANSI arrow escape sequences) from stdin."""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            seq = sys.stdin.read(2)
            if seq == "[A":
                return "UP"
            if seq == "[B":
                return "DOWN"
            return "ESC"
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def _render_selector_panel(
    frame_id: str,
    report: StructureGapReport,
    selected: set[tuple[int, int]],
    cursor: int,
) -> Panel:
    """Renders the live checkbox table and ColabFold domain/window execution preview."""
    table = Table(expand=True, show_header=True, header_style="bold cyan")
    table.add_column("", width=2, no_wrap=True)
    table.add_column("Heal", width=5, no_wrap=True)
    table.add_column("#", width=3, justify="right")
    table.add_column("Crystal Range", width=16, no_wrap=True)
    table.add_column("Len", width=8, justify="right")
    table.add_column("Sequence Preview", ratio=1)
    table.add_column("Note", width=14, no_wrap=True)

    for idx, gap in enumerate(report.internal_gaps):
        key = (gap.orig_start, gap.orig_end)
        is_sel = key in selected
        pointer = "[bold cyan]>[/bold cyan]" if idx == cursor else " "
        box = "[bold green]✔[/bold green]" if is_sel else "[dim]·[/dim]"
        seq_prev = (
            gap.sequence
            if len(gap.sequence) <= _SEQ_PREVIEW_MAX
            else f"{gap.sequence[:12]}...{gap.sequence[-12:]}"
        )
        is_large = gap.length >= LARGE_IDR_GAP_THRESHOLD
        len_str = (
            f"[bold yellow]{gap.length} aa[/bold yellow]"
            if is_large
            else f"{gap.length} aa"
        )
        note = "[yellow]LARGE IDR[/yellow]" if is_large else "[dim]loop[/dim]"
        row_style = "on grey15" if idx == cursor else ""
        table.add_row(
            pointer,
            box,
            str(gap.gap_idx),
            f"{gap.cryst_left}..{gap.cryst_right}",
            len_str,
            escape(seq_prev),
            note,
            style=row_style,
        )

    windows = plan_domain_and_window_inpainting(
        len(report.clamped_seq), report.internal_gaps, selected
    )
    offset = report.first_resolved - 1
    if windows:
        win_desc = ", ".join(
            f"[{w.start + offset}..{w.end + offset}] ({w.end - w.start + 1} aa, {len(w.gaps)}g)"
            for w in windows
        )
    else:
        win_desc = "None (0 gaps selected — crystal will be kept as-is)"

    subtitle = (
        f"[bold]Keys:[/bold] ↑/↓ move | Space toggle | a all/none | "
        f"s <= {SHORT_LOOP_PRESET_THRESHOLD} aa only | Enter confirm | q abort\n"
        f"[bold cyan]ColabFold runs ({len(windows)}):[/bold cyan] {escape(win_desc)}"
    )
    title = (
        f"[bold cyan]Loop Healing Selection: {escape(frame_id)}[/bold cyan] "
        f"[dim](chain {escape(report.chain_id)}, clamped {len(report.clamped_seq)} aa, "
        f"{len(selected)}/{len(report.internal_gaps)} selected)[/dim]"
    )
    return Panel(table, title=title, subtitle=subtitle, border_style="cyan")


def select_gaps_interactive(
    frame_id: str,
    report: StructureGapReport,
    console: Console,
) -> list[tuple[int, int]]:
    """
    Interactively prompts the user to select gaps for ColabFold inpainting.
    Returns an ordered list of `(orig_start, orig_end)` tuples.
    Raises `KeyboardInterrupt` if the user aborts with `q` or Ctrl+C.
    """
    if not report.internal_gaps:
        return []

    all_keys: list[tuple[int, int]] = [
        (g.orig_start, g.orig_end) for g in report.internal_gaps
    ]
    if not sys.stdin.isatty():
        return all_keys

    selected: set[tuple[int, int]] = set(all_keys)
    cursor = 0
    n_gaps = len(report.internal_gaps)

    with Live(
        _render_selector_panel(frame_id, report, selected, cursor),
        console=console,
        auto_refresh=False,
        transient=False,
    ) as live:
        while True:
            key = _read_key()
            if key in ("UP", "k"):
                cursor = (cursor - 1) % n_gaps
            elif key in ("DOWN", "j"):
                cursor = (cursor + 1) % n_gaps
            elif key == " ":
                cur_gap = report.internal_gaps[cursor]
                gkey = (cur_gap.orig_start, cur_gap.orig_end)
                if gkey in selected:
                    selected.remove(gkey)
                else:
                    selected.add(gkey)
            elif key in ("a", "A"):
                if len(selected) == n_gaps:
                    selected.clear()
                else:
                    selected = set(all_keys)
            elif key in ("s", "S"):
                selected = {
                    (g.orig_start, g.orig_end)
                    for g in report.internal_gaps
                    if g.length <= SHORT_LOOP_PRESET_THRESHOLD
                }
            elif key in ("\r", "\n"):
                break
            elif key in ("q", "Q", "\x03"):
                raise KeyboardInterrupt("Healing selection aborted by user.")
            live.update(
                _render_selector_panel(frame_id, report, selected, cursor),
                refresh=True,
            )

    return [
        (g.orig_start, g.orig_end)
        for g in report.internal_gaps
        if (g.orig_start, g.orig_end) in selected
    ]
