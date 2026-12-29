"""Real-time 20 FPS cluster telemetry monitor (`sbdd watch`).

Listens on the local UDP fanout stream (default `127.0.0.1:8088`) using
non-blocking `select.select` I/O and renders hierarchical parent/subtask
progress bars with strict Rich markup escaping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json
import math
import re
import select
import signal
import socket
import threading
import time
from types import FrameType
from typing import Final, TypeAlias
from rich.console import Console, RenderableType
from rich.markup import escape
from rich.progress import BarColumn, Progress, Task, TaskID, TextColumn
from rich.table import Column

TelemetryValue: TypeAlias = (
    str
    | int
    | float
    | bool
    | None
    | dict[str, "TelemetryValue"]
    | list["TelemetryValue"]
)
TelemetryDict: TypeAlias = dict[str, TelemetryValue]

CPU_ONLY_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "glide",
        "prime",
        "prepwizard",
        "orca",
        "mmpbsa",
        "packmol",
        "declash",
        "admet_ai",
    }
)

_STEPS_GIGA: Final[float] = 1e9
_STEPS_MEGA: Final[float] = 1e6
_STEPS_KILO: Final[float] = 1e3
_STEPS_HUNDRED_K: Final[float] = 100e3
_NS_PER_US: Final[float] = 1000.0
_SECS_PER_DAY: Final[float] = 86400.0
_SECS_PER_HOUR: Final[float] = 3600.0
_SECS_PER_MIN: Final[float] = 60.0
_STALE_TASK_TIMEOUT_S: Final[float] = 20.0
_POLL_SLEEP_S: Final[float] = 0.05
_UDP_BUFFER_BYTES: Final[int] = 65535
_NS_DAY_STEP_FACTOR: Final[float] = 86.4
_MB_PER_GB: Final[float] = 1024.0
_CHUNK_WRAP_RE: Final[re.Pattern[str]] = re.compile(
    r"^RUN_MD_CHUNK_\d+_(.+?)\s+(\(#\d+\))\s*\([^)]*\)$"
)
_SBDD_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:sbdd_)?(?:docking_|prep_|dock_|ligprep_|prepwizard_|epik_|prime_)+"
)
_TRAILING_SLURM_ID_RE: Final[re.Pattern[str]] = re.compile(r"\s*\(\d+\)$")
_TRAILING_HEX_HASH_RE: Final[re.Pattern[str]] = re.compile(r"_[0-9a-f]{10,16}$")
_BATCH_NUM_RE: Final[re.Pattern[str]] = re.compile(r"_batch(\d+)")
_MAX_DISPLAY_NAME_LEN: Final[int] = 28
_DESC_COL_MAX_WIDTH: Final[int] = 30
_COMPACT_BAR_WIDTH: Final[int] = 14
_TOOL_SHORT_TAGS: Final[tuple[tuple[str, str], ...]] = (
    ("unidock", "UD"),
    ("ligprep", "LP"),
    ("prepwizard", "PW"),
    ("epik_states", "EP"),
    ("prime_mmgbsa", "PM"),
    ("ppm_immers", "PPM"),
    ("admet_ai", "ADMET"),
    ("gromacs_trjconv", "TC"),
    ("md_metrics", "MT"),
    ("md_cluster", "CL"),
    ("md_medoids", "ME"),
    ("gmx_mmpbsa", "MM"),
)


class HierarchicalProgress(Progress):
    """Renders parent tasks immediately followed by their nested subtasks."""

    def __init__(
        self,
        *columns: TextColumn | BarColumn,
        console: Console,
    ) -> None:
        self.ordered_bar_ids: list[TaskID] = []
        super().__init__(*columns, console=console)

    def get_renderables(self) -> list[RenderableType]:
        task_by_id: dict[TaskID, Task] = {t.id: t for t in self.tasks}
        ordered_tasks: list[Task] = []
        seen_ids: set[TaskID] = set()
        for bar_id in self.ordered_bar_ids:
            if bar_id in task_by_id and bar_id not in seen_ids:
                ordered_tasks.append(task_by_id[bar_id])
                seen_ids.add(bar_id)
        for task in self.tasks:
            if task.id not in seen_ids:
                ordered_tasks.append(task)
        return [self.make_tasks_table(ordered_tasks)]


@dataclass(frozen=True, slots=True)
class TaskTelemetryRecord:
    """Immutable snapshot of a single active cluster task."""

    task_id: str
    last_seen: float
    real_step: int = 0
    packet_time: float = 0.0
    rate_steps_s: float = 0.0
    total: int = 1
    dt_ps: float | None = None
    raw_step_info: str = ""
    node: str = "node"
    gpu: str = "GPU"
    power: str = "-- W"
    speed: str = "--"
    eta: str = "--:--"
    display_name: str = ""
    is_subtask: bool = False
    parent_id: str | None = None
    subtask_label: str = ""


@dataclass(frozen=True, slots=True)
class MonitorState:
    """Live monitor state container decoupled from socket and terminal I/O."""

    tasks: dict[str, TaskTelemetryRecord] = field(default_factory=dict)
    children: dict[str, set[str]] = field(default_factory=dict)

    def remove_task_tree(self, task_id: str) -> list[str]:
        """Removes a task and any nested children, returning removed IDs."""
        removed: list[str] = []
        record = self.tasks.pop(task_id, None)
        if record is not None:
            removed.append(task_id)
            if record.parent_id is not None and record.parent_id in self.children:
                self.children[record.parent_id].discard(task_id)
        for child_id in list(self.children.pop(task_id, set())):
            if child_id in self.tasks:
                del self.tasks[child_id]
                removed.append(child_id)
        return removed

    def ingest_payload(self, payload: TelemetryDict, now: float) -> list[str]:
        """Updates state from a decoded telemetry JSON dict; returns exited IDs."""
        task_id = _dict_str(payload, "task", "unknown")
        if task_id == "unknown":
            return []
        if _dict_str(payload, "event", "update") == "exit":
            return self.remove_task_tree(task_id)

        record = _build_task_record(task_id=task_id, payload=payload, now=now)
        self.tasks[task_id] = record
        if record.is_subtask and record.parent_id is not None:
            self.children.setdefault(record.parent_id, set()).add(task_id)
        return []

    def evict_stale(
        self, now: float, *, timeout_s: float = _STALE_TASK_TIMEOUT_S
    ) -> list[str]:
        """Evicts tasks that have not emitted telemetry within `timeout_s`."""
        removed: list[str] = []
        stale_ids = [
            tid for tid, rec in self.tasks.items() if now - rec.last_seen > timeout_s
        ]
        for tid in stale_ids:
            removed.extend(self.remove_task_tree(tid))
        return removed


def _dict_str(data: TelemetryDict, key: str, empty_val: str) -> str:
    raw = data.get(key)
    if raw is not None and str(raw).strip() != "":
        return str(raw).strip()
    return empty_val


def _dict_int(data: TelemetryDict, key: str, empty_val: int) -> int:
    raw = data.get(key)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = int(raw)
        if val > 0:
            return val
    return empty_val


def _dict_float(data: TelemetryDict, key: str) -> float | None:
    raw = data.get(key)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    return None


def _dict_sub(data: TelemetryDict, key: str) -> TelemetryDict:
    raw = data.get(key)
    if isinstance(raw, dict):
        return raw
    return {}


def format_steps(n: int | float | None) -> str:
    """Formats step counts into readable metric units (units, K, M, G)."""
    if n is None or not math.isfinite(float(n)):
        return "?"
    val = float(n)
    abs_val = abs(val)
    if abs_val >= _STEPS_GIGA:
        return f"{val / _STEPS_GIGA:.2f}G"
    if abs_val >= _STEPS_MEGA:
        return f"{val / _STEPS_MEGA:.2f}M"
    if abs_val >= _STEPS_KILO:
        if abs_val >= _STEPS_HUNDRED_K:
            return f"{val / _STEPS_KILO:.0f}K"
        return f"{val / _STEPS_KILO:.1f}K"
    return str(int(round(val)))


def format_time_ns(ps: float | None) -> str:
    """Formats picoseconds into physical simulation time (ps, ns, us)."""
    if ps is None or not math.isfinite(float(ps)):
        return ""
    ns = ps / _NS_PER_US
    abs_ns = abs(ns)
    if abs_ns >= _NS_PER_US:
        return f"{ns / _NS_PER_US:.2f} us"
    if abs_ns >= 1.0:
        return f"{ns:.1f} ns"
    return f"{ps:.1f} ps"


def format_eta(seconds_left: float | None, now: datetime | None = None) -> str:
    """Formats remaining seconds into duration and projected completion timestamp."""
    if seconds_left is None or not math.isfinite(seconds_left) or seconds_left < 0:
        return "--:--"

    current = now if now is not None else datetime.now()
    finish_dt = current + timedelta(seconds=seconds_left)

    if seconds_left >= _SECS_PER_DAY:
        days = int(seconds_left // _SECS_PER_DAY)
        hours = int((seconds_left % _SECS_PER_DAY) // _SECS_PER_HOUR)
        dur_str = f"{days}d {hours:02d}h"
    elif seconds_left >= _SECS_PER_HOUR:
        hours = int(seconds_left // _SECS_PER_HOUR)
        mins = int((seconds_left % _SECS_PER_HOUR) // _SECS_PER_MIN)
        dur_str = f"{hours}h {mins:02d}m"
    elif seconds_left >= _SECS_PER_MIN:
        mins = int(seconds_left // _SECS_PER_MIN)
        secs = int(seconds_left % _SECS_PER_MIN)
        dur_str = f"{mins}m {secs:02d}s"
    else:
        dur_str = f"{int(seconds_left)}s"

    if finish_dt.year != current.year:
        date_str = finish_dt.strftime("%d.%m.%Y %H:%M")
    elif (finish_dt.date() - current.date()).days > 0:
        date_str = finish_dt.strftime("%d.%m %H:%M")
    else:
        date_str = finish_dt.strftime("%H:%M")

    return f"{dur_str} (ETA: {date_str})"


def _format_hardware_fields(tool_raw: str, payload: TelemetryDict) -> tuple[str, str]:
    hw = _dict_sub(payload, "hardware")
    if tool_raw in CPU_ONLY_TOOLS:
        cores = _dict_int(_dict_sub(hw, "cpu"), "allocated_cores", 1)
        ram_used = _dict_float(_dict_sub(hw, "memory"), "ram_used_mb")
        power = f"{ram_used / _MB_PER_GB:>4.1f} GB" if ram_used and ram_used > 0.0 else "-- W"
        return f"CPU ({cores}c)", power

    hw_gpu = _dict_sub(hw, "gpu")
    gpu_name = _dict_str(hw_gpu, "model", "GPU")
    if "RTX" in gpu_name:
        gpu_short = "RTX " + gpu_name.split("RTX")[-1].strip()
    elif any(token in gpu_name for token in ("Tesla", "A100", "H100")):
        gpu_short = gpu_name.split()[-1]
    else:
        gpu_short = gpu_name

    gpu_util = hw_gpu.get("utilization_gpu_pct")
    gpu_str = f"{gpu_short} ({gpu_util}%)" if gpu_util is not None else gpu_short
    p_watts = _dict_float(hw_gpu, "power_watts")
    power_str = f"{p_watts:>5.1f} W" if p_watts is not None else "-- W"
    return gpu_str, power_str


def _lookup_tool_short_tag(tool_raw: str) -> str:
    for key, tag in _TOOL_SHORT_TAGS:
        if key == tool_raw:
            return tag
    return tool_raw.upper()


def _truncate_middle(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    suffix_match = re.search(r"(_b\d+|_rep\d+|\s*\([^)]+\))$", text)
    suffix = suffix_match.group(1) if suffix_match else text[-6:]
    head_len = max(4, max_len - len(suffix) - 1)
    return f"{text[:head_len].rstrip('_')}…{suffix}"


def _format_display_name(task_id: str, tool_raw: str) -> str:
    clean_name = task_id.strip()
    match_wrap = _CHUNK_WRAP_RE.match(clean_name)
    if match_wrap:
        clean_name = f"MD: {match_wrap.group(1)} {match_wrap.group(2)}"
    elif ":" in clean_name and not clean_name.startswith(("EQ:", "MD:", "SWISH:")):
        clean_name = clean_name.split(":")[-1].strip()
    else:
        clean_name = _TRAILING_SLURM_ID_RE.sub("", clean_name).strip()
        clean_name = _SBDD_PREFIX_RE.sub("", clean_name)
        clean_name = _TRAILING_HEX_HASH_RE.sub("", clean_name)
        clean_name = _BATCH_NUM_RE.sub(r"_b\1", clean_name)

    if tool_raw not in ("mdrun", "gmx", "gromacs"):
        short_tag = _lookup_tool_short_tag(tool_raw)
        tag_prefix = f"[{short_tag}] "
        if not clean_name.upper().startswith(f"[{short_tag}]"):
            clean_name = tag_prefix + clean_name
    return _truncate_middle(clean_name, _MAX_DISPLAY_NAME_LEN)


def _resolve_rep_speed(perf: TelemetryDict) -> float:
    instant = _dict_float(perf, "instant_ns_day")
    if instant is not None:
        return instant
    cumulative = _dict_float(perf, "cumulative_ns_day")
    if cumulative is not None:
        return cumulative
    return 0.0


def _build_task_record(
    task_id: str, payload: TelemetryDict, now: float
) -> TaskTelemetryRecord:
    tool_raw = _dict_str(payload, "tool", "mdrun").lower()
    parent_id = _dict_str(payload, "parent_task", "")
    is_sub = bool(payload.get("is_subtask")) or parent_id != ""
    step = _dict_int(payload, "display_step", _dict_int(payload, "step", 0))
    total = _dict_int(payload, "display_total", _dict_int(payload, "total", 1))
    dt_ps = _dict_float(payload, "dt_ps")

    perf = _dict_sub(payload, "performance")
    rep_speed = _resolve_rep_speed(perf)
    if rep_speed > 0.0 and dt_ps is not None and dt_ps > 0.0:
        rate_steps_s = rep_speed / (dt_ps * _NS_DAY_STEP_FACTOR)
    else:
        rate_steps_s = 0.0

    gpu_str, power_str = _format_hardware_fields(tool_raw=tool_raw, payload=payload)
    multisim = _dict_sub(_dict_sub(payload, "simulation"), "multisim")
    n_reps = _dict_int(multisim, "replicas", 1) if bool(multisim.get("enabled")) else 1
    if n_reps > 1 and rep_speed > 0.0:
        agg_raw = _dict_float(perf, "aggregate_instant_ns_day")
        agg_speed = agg_raw if agg_raw is not None else rep_speed * n_reps
        speed_str = f"{rep_speed:>4.1f} ns/d [Agg: {agg_speed:>5.1f} ({n_reps}x)]"
    else:
        speed_str = _dict_str(payload, "speed", "--")

    return TaskTelemetryRecord(
        task_id=task_id,
        last_seen=now,
        real_step=step,
        packet_time=now,
        rate_steps_s=rate_steps_s,
        total=total,
        dt_ps=dt_ps,
        raw_step_info=_dict_str(payload, "step_info", ""),
        node=_dict_str(payload, "node", "node"),
        gpu=gpu_str,
        power=power_str,
        speed=speed_str,
        eta=_dict_str(payload, "eta", "--:--"),
        display_name=_format_display_name(task_id=task_id, tool_raw=tool_raw),
        is_subtask=is_sub,
        parent_id=parent_id if (is_sub and parent_id != "") else None,
        subtask_label=_dict_str(payload, "subtask_label", task_id) if is_sub else "",
    )


def compute_interpolated_step(record: TaskTelemetryRecord, now: float) -> tuple[int, str]:
    """Computes smooth interpolated step count and Rich step_info markup."""
    if record.dt_ps is not None and record.dt_ps > 0.0:
        time_delta = now - record.packet_time
        if record.rate_steps_s > 0.0 and time_delta > 0.0:
            interp = min(record.total, int(record.real_step + record.rate_steps_s * time_delta))
        else:
            interp = record.real_step
        time_str = f" [dim]({format_time_ns(interp * record.dt_ps)})[/dim]"
        return interp, f"[cyan]{format_steps(interp)}/{format_steps(record.total)}[/cyan]{time_str}"

    step_info = (
        record.raw_step_info
        if record.raw_step_info != ""
        else f"[cyan]{format_steps(record.real_step)}/{format_steps(record.total)}[/cyan]"
    )
    return record.real_step, step_info


def _sync_progress_bars(
    progress: HierarchicalProgress,
    state: MonitorState,
    task_bars: dict[str, TaskID],
    removed_ids: list[str],
    now: float,
) -> None:
    for removed_id in removed_ids:
        bar_id = task_bars.pop(removed_id, None)
        if bar_id is not None:
            progress.remove_task(bar_id)

    for task_id, record in state.tasks.items():
        interp_step, step_info = compute_interpolated_step(record=record, now=now)
        if record.is_subtask:
            label = record.subtask_label if record.subtask_label != "" else (record.display_name or task_id)
            desc = f"  [dim]└──[/dim] [bold cyan]{escape(label)}[/bold cyan]"
            node_display = ""
            gpu = ""
            power = ""
            speed = record.speed
            eta = ""
        else:
            desc = f"[green]{escape(record.display_name or task_id)}[/green]"
            node_display = f"({escape(record.node)})"
            gpu = escape(record.gpu)
            power = record.power
            speed = record.speed
            eta = record.eta

        if task_id not in task_bars:
            task_bars[task_id] = progress.add_task(
                desc,
                total=record.total,
                completed=interp_step,
                node_display=node_display,
                gpu=gpu,
                power=power,
                speed=speed,
                step_info=step_info,
                eta=eta,
            )
        else:
            progress.update(
                task_bars[task_id],
                description=desc,
                total=record.total,
                completed=interp_step,
                node_display=node_display,
                gpu=gpu,
                power=power,
                speed=speed,
                step_info=step_info,
                eta=eta,
            )

    ordered: list[TaskID] = []
    for task_id, record in state.tasks.items():
        if not record.is_subtask and task_id in task_bars:
            ordered.append(task_bars[task_id])
            for child_id in sorted(state.children.get(task_id, set())):
                if child_id in task_bars:
                    ordered.append(task_bars[child_id])
    progress.ordered_bar_ids = ordered


def _drain_udp_socket(sock: socket.socket, state: MonitorState, now: float) -> list[str]:
    removed: list[str] = []
    while True:
        ready, _, _ = select.select([sock], [], [], 0.0)
        if not ready:
            break
        data, _ = sock.recvfrom(_UDP_BUFFER_BYTES)
        raw_text = data.decode("utf-8", errors="ignore").strip()
        if not raw_text.startswith("{"):
            continue
        payload: TelemetryDict = json.loads(raw_text)
        removed.extend(state.ingest_payload(payload=payload, now=now))
    return removed


def run_monitor(port: int, console: Console | None = None) -> None:
    """Renders real-time cluster progress bars from UDP telemetry until SIGINT."""
    out = console if console is not None else Console()
    out.rule("[bold cyan]SBDD Cluster Live Monitor (MD / Docking / QM / Analysis)[/bold cyan]")
    out.print(f"[dim]Live telemetry from 127.0.0.1:{port}... Press Ctrl+C to exit.[/dim]\n")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if hasattr(socket, "SO_REUSEPORT"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    sock.bind(("", port))
    sock.setblocking(False)

    stop_event = threading.Event()

    def _handle_sigint(_signum: int, _frame: FrameType | None) -> None:
        stop_event.set()

    previous_handler = signal.signal(signal.SIGINT, _handle_sigint)
    progress = HierarchicalProgress(
        TextColumn(
            "[bold cyan]{task.description}",
            table_column=Column(no_wrap=True, max_width=_DESC_COL_MAX_WIDTH),
        ),
        TextColumn(
            "[bold yellow]{task.fields[node_display]}[/bold yellow]",
            table_column=Column(no_wrap=True),
        ),
        BarColumn(bar_width=_COMPACT_BAR_WIDTH),
        TextColumn(
            "[progress.percentage]{task.percentage:>3.0f}%",
            table_column=Column(no_wrap=True),
        ),
        TextColumn(
            "{task.fields[step_info]}",
            table_column=Column(no_wrap=True),
        ),
        TextColumn(
            "[bold green]{task.fields[speed]}[/bold green]",
            table_column=Column(no_wrap=True),
        ),
        TextColumn(
            "[magenta]{task.fields[gpu]}[/magenta]",
            table_column=Column(no_wrap=True),
        ),
        TextColumn(
            "[yellow]{task.fields[power]}[/yellow]",
            table_column=Column(no_wrap=True),
        ),
        TextColumn(
            "[dim]{task.fields[eta]}[/dim]",
            table_column=Column(no_wrap=True),
        ),
        console=out,
    )
    state = MonitorState()
    task_bars: dict[str, TaskID] = {}

    try:
        with progress:
            while not stop_event.is_set():
                now = time.time()
                removed = _drain_udp_socket(sock=sock, state=state, now=now)
                removed.extend(state.evict_stale(now=now))
                _sync_progress_bars(
                    progress=progress,
                    state=state,
                    task_bars=task_bars,
                    removed_ids=removed,
                    now=now,
                )
                time.sleep(_POLL_SLEEP_S)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        sock.close()
        out.print("\n[yellow]Monitoring stopped.[/yellow]")
