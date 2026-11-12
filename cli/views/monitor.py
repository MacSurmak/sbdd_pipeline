"""
=========================================================================================
MODULE: cli.views.monitor
=========================================================================================
ARCHITECTURAL ROLE:
  Implements the real-time 20 FPS cluster telemetry monitor (`sbdd watch`) listening on
  the local UDP fanout stream (`127.0.0.1:8088`).

KEY INVARIANTS:
  1. Non-blocking I/O via `select.select` (zero `socket.timeout` exception swallowing).
  2. Public Rich `HierarchicalProgress(Progress)` subclass that nests child subtasks
     (`└── ...`) directly beneath their parent task using `self.tasks` and
     `self.make_tasks_table()`.
  3. Strict Rich markup escaping (`rich.markup.escape`) on all dynamic node/task strings.
=========================================================================================
"""

from datetime import datetime, timedelta
import json
import math
import re
import select
import socket
import sys
import time
from typing import Final
from rich.console import Console, RenderableType
from rich.markup import escape
from rich.progress import (
    BarColumn,
    Progress,
    Task,
    TaskID,
    TextColumn,
)

type TelemetryValue = (
    str
    | int
    | float
    | bool
    | None
    | dict[str, "TelemetryValue"]
    | list["TelemetryValue"]
)
type TelemetryDict = dict[str, TelemetryValue]


class HierarchicalProgress(Progress):
    """
    Renders parent tasks followed immediately by their nested child subtasks
    using strictly the public `self.tasks` property and `self.make_tasks_table()`.
    """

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
        for t in self.tasks:
            if t.id not in seen_ids:
                ordered_tasks.append(t)
        return [self.make_tasks_table(ordered_tasks)]


console: Final[Console] = Console()

CPU_ONLY_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "glide",
        "prime",
        "prepwizard",
        "orca",
        "mmpbsa",
        "packmol",
        "declash",
    }
)


def _dict_str(d: TelemetryDict, key: str, empty_val: str) -> str:
    if key in d and d[key] is not None and str(d[key]).strip() != "":
        return str(d[key]).strip()
    return empty_val


def _dict_int(d: TelemetryDict, key: str, empty_val: int) -> int:
    if key in d and isinstance(d[key], (int, float)) and not isinstance(d[key], bool):
        val = int(d[key])
        if val > 0:
            return val
    return empty_val


def _dict_sub(d: TelemetryDict, key: str) -> TelemetryDict:
    if key in d and isinstance(d[key], dict):
        return d[key]
    return {}


def format_steps(n: int | float | None) -> str:
    """Formats step counts into readable metric units (units, K, M, G)."""
    if n is None or not math.isfinite(float(n)):
        return "?"
    val = float(n)
    abs_val = abs(val)
    if abs_val >= 1e9:
        return f"{val / 1e9:.2f}G"
    if abs_val >= 1e6:
        return f"{val / 1e6:.2f}M"
    if abs_val >= 1e3:
        if abs_val >= 100e3:
            return f"{val / 1e3:.0f}K"
        return f"{val / 1e3:.1f}K"
    return str(int(round(val)))


def format_time_ns(ps: float | None) -> str:
    """Formats picoseconds into physical simulation time (ps, ns, us)."""
    if ps is None or not math.isfinite(float(ps)):
        return ""
    ns = ps / 1000.0
    abs_ns = abs(ns)
    if abs_ns >= 1000.0:
        return f"{ns / 1000.0:.2f} us"
    if abs_ns >= 1.0:
        return f"{ns:.1f} ns"
    return f"{ps:.1f} ps"


def format_eta(seconds_left: float | None) -> str:
    """Formats remaining seconds into duration and projected completion timestamp."""
    if seconds_left is None or not math.isfinite(seconds_left) or seconds_left < 0:
        return "--:--"

    now = datetime.now()
    finish_dt = now + timedelta(seconds=seconds_left)

    if seconds_left >= 86400:
        days = int(seconds_left // 86400)
        hours = int((seconds_left % 86400) // 3600)
        dur_str = f"{days}d {hours:02d}h"
    elif seconds_left >= 3600:
        hours = int(seconds_left // 3600)
        mins = int((seconds_left % 3600) // 60)
        dur_str = f"{hours}h {mins:02d}m"
    elif seconds_left >= 60:
        mins = int(seconds_left // 60)
        secs = int(seconds_left % 60)
        dur_str = f"{mins}m {secs:02d}s"
    else:
        dur_str = f"{int(seconds_left)}s"

    if finish_dt.year != now.year:
        date_str = finish_dt.strftime("%d.%m.%Y %H:%M")
    elif (finish_dt.date() - now.date()).days > 0:
        date_str = finish_dt.strftime("%d.%m %H:%M")
    else:
        date_str = finish_dt.strftime("%H:%M")

    return f"{dur_str} (ETA: {date_str})"


def run_monitor(port: int) -> None:
    """Renders real-time cluster progress bars from UDP telemetry."""
    console.rule(
        "[bold cyan]SBDD Cluster Live Monitor (MD / Docking / QM / Analysis)[/bold cyan]"
    )
    console.print(
        f"[dim]Live telemetry from 127.0.0.1:{port}... Press Ctrl+C to exit.[/dim]\n"
    )

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if hasattr(socket, "SO_REUSEPORT"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    sock.bind(("", port))
    sock.setblocking(False)

    progress = HierarchicalProgress(
        TextColumn("[bold cyan]{task.description}"),
        TextColumn("[bold yellow]{task.fields[node_display]}[/bold yellow]"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TextColumn("{task.fields[step_info]}"),
        TextColumn("[bold green]{task.fields[speed]}[/bold green]"),
        TextColumn("[magenta]{task.fields[gpu]}[/magenta]"),
        TextColumn("[yellow]{task.fields[power]}[/yellow]"),
        TextColumn("[dim]{task.fields[eta]}[/dim]"),
        console=console,
    )

    task_bars: dict[str, TaskID] = {}
    last_seen: dict[str, float] = {}

    task_real_step: dict[str, int] = {}
    task_packet_time: dict[str, float] = {}
    task_rate_steps_s: dict[str, float] = {}
    task_totals: dict[str, int] = {}
    task_dts: dict[str, float | None] = {}
    task_raw_step_info: dict[str, str] = {}
    task_nodes: dict[str, str] = {}
    task_gpus: dict[str, str] = {}
    task_powers: dict[str, str] = {}
    task_speeds: dict[str, str] = {}
    task_etas: dict[str, str] = {}
    task_names: dict[str, str] = {}

    task_parents: dict[str, str] = {}
    task_children: dict[str, set[str]] = {}
    task_is_subtask: dict[str, bool] = {}
    task_subtask_label: dict[str, str] = {}

    try:
        with progress:
            while True:
                now = time.time()

                while True:
                    ready, _, _ = select.select([sock], [], [], 0.0)
                    if not ready:
                        break
                    data, _ = sock.recvfrom(65535)
                    raw_text = data.decode("utf-8", errors="ignore").strip()
                    if not raw_text.startswith("{"):
                        continue
                    payload: TelemetryDict = json.loads(raw_text)
                    t_id = _dict_str(payload, "task", "unknown")
                    if t_id == "unknown":
                        continue

                    if _dict_str(payload, "event", "update") == "exit":
                        if t_id in task_bars:
                            progress.remove_task(task_bars[t_id])
                            del task_bars[t_id]
                        if t_id in task_parents:
                            p_id = task_parents.pop(t_id)
                            if p_id in task_children:
                                task_children[p_id].discard(t_id)
                        if t_id in task_children:
                            for child_id in list(task_children.pop(t_id)):
                                if child_id in task_bars:
                                    progress.remove_task(task_bars[child_id])
                                    del task_bars[child_id]
                                task_parents.pop(child_id, None)
                                last_seen.pop(child_id, None)
                                task_real_step.pop(child_id, None)

                        last_seen.pop(t_id, None)
                        task_real_step.pop(t_id, None)
                        continue

                    last_seen[t_id] = now
                    tool_raw = _dict_str(payload, "tool", "mdrun").lower()
                    parent_id = _dict_str(payload, "parent_task", "")
                    is_sub_flag = (
                        bool(payload["is_subtask"])
                        if "is_subtask" in payload
                        else False
                    )
                    is_sub = is_sub_flag if is_sub_flag else bool(parent_id != "")
                    task_is_subtask[t_id] = is_sub

                    if is_sub and parent_id != "":
                        task_parents[t_id] = parent_id
                        if parent_id not in task_children:
                            task_children[parent_id] = set()
                        task_children[parent_id].add(t_id)
                        task_subtask_label[t_id] = _dict_str(
                            payload, "subtask_label", t_id
                        )

                    raw_step = _dict_int(payload, "step", 0)
                    step = _dict_int(payload, "display_step", raw_step)
                    raw_total = _dict_int(payload, "total", 1)
                    total = _dict_int(payload, "display_total", raw_total)

                    dt_ps: float | None = None
                    if (
                        "dt_ps" in payload
                        and isinstance(payload["dt_ps"], (int, float))
                        and not isinstance(payload["dt_ps"], bool)
                    ):
                        dt_ps = float(payload["dt_ps"])

                    task_real_step[t_id] = step
                    task_packet_time[t_id] = now
                    task_totals[t_id] = total
                    task_dts[t_id] = dt_ps
                    task_raw_step_info[t_id] = _dict_str(payload, "step_info", "")

                    perf = _dict_sub(payload, "performance")
                    rep_speed: float = 0.0
                    if "instant_ns_day" in perf and isinstance(
                        perf["instant_ns_day"], (int, float)
                    ):
                        rep_speed = float(perf["instant_ns_day"])
                    elif "cumulative_ns_day" in perf and isinstance(
                        perf["cumulative_ns_day"], (int, float)
                    ):
                        rep_speed = float(perf["cumulative_ns_day"])

                    if rep_speed > 0.0 and dt_ps is not None and dt_ps > 0.0:
                        task_rate_steps_s[t_id] = rep_speed / (dt_ps * 86.4)
                    else:
                        task_rate_steps_s[t_id] = 0.0

                    hw = _dict_sub(payload, "hardware")
                    hw_gpu = _dict_sub(hw, "gpu")
                    hw_cpu = _dict_sub(hw, "cpu")
                    hw_mem = _dict_sub(hw, "memory")

                    if tool_raw in CPU_ONLY_TOOLS:
                        cores = _dict_int(hw_cpu, "allocated_cores", 1)
                        task_gpus[t_id] = f"CPU ({cores}c)"
                        if "ram_used_mb" in hw_mem and isinstance(
                            hw_mem["ram_used_mb"], (int, float)
                        ):
                            ram_used = float(hw_mem["ram_used_mb"])
                            task_powers[t_id] = (
                                f"{ram_used / 1024.0:>4.1f} GB"
                                if ram_used > 0.0
                                else "-- W"
                            )
                        else:
                            task_powers[t_id] = "-- W"
                    else:
                        gpu_name = _dict_str(hw_gpu, "model", "GPU")
                        if "RTX" in gpu_name:
                            gpu_short = "RTX " + gpu_name.split("RTX")[-1].strip()
                        elif (
                            "Tesla" in gpu_name
                            or "A100" in gpu_name
                            or "H100" in gpu_name
                        ):
                            gpu_short = gpu_name.split()[-1]
                        else:
                            gpu_short = gpu_name

                        if (
                            "utilization_gpu_pct" in hw_gpu
                            and hw_gpu["utilization_gpu_pct"] is not None
                        ):
                            gpu_util = hw_gpu["utilization_gpu_pct"]
                            task_gpus[t_id] = f"{gpu_short} ({gpu_util}%)"
                        else:
                            task_gpus[t_id] = gpu_short

                        if "power_watts" in hw_gpu and isinstance(
                            hw_gpu["power_watts"], (int, float)
                        ):
                            p_watts = float(hw_gpu["power_watts"])
                            task_powers[t_id] = f"{p_watts:>5.1f} W"
                        else:
                            task_powers[t_id] = "-- W"

                    sim_block = _dict_sub(payload, "simulation")
                    multisim = _dict_sub(sim_block, "multisim")
                    ms_enabled = (
                        bool(multisim["enabled"]) if "enabled" in multisim else False
                    )
                    n_reps = _dict_int(multisim, "replicas", 1) if ms_enabled else 1

                    if n_reps > 1 and rep_speed > 0.0:
                        if "aggregate_instant_ns_day" in perf and isinstance(
                            perf["aggregate_instant_ns_day"], (int, float)
                        ):
                            agg_speed = float(perf["aggregate_instant_ns_day"])
                        else:
                            agg_speed = rep_speed * n_reps
                        task_speeds[t_id] = (
                            f"{rep_speed:>4.1f} ns/d [Agg: {agg_speed:>5.1f} ({n_reps}x)]"
                        )
                    else:
                        task_speeds[t_id] = _dict_str(payload, "speed", "--")

                    task_etas[t_id] = _dict_str(payload, "eta", "--:--")
                    task_nodes[t_id] = _dict_str(payload, "node", "node")

                    clean_name = t_id.strip()
                    m_chunk_wrap = re.match(
                        r"^RUN_MD_CHUNK_\d+_(.+?)\s+(\(#\d+\))\s*\([^)]*\)$",
                        clean_name,
                    )
                    if m_chunk_wrap:
                        clean_name = (
                            f"MD: {m_chunk_wrap.group(1)} {m_chunk_wrap.group(2)}"
                        )
                    elif ":" in clean_name and not clean_name.startswith(
                        ("EQ:", "MD:", "SWISH:")
                    ):
                        clean_name = clean_name.split(":")[-1].strip()

                    if tool_raw not in ("mdrun", "gmx", "gromacs"):
                        tag_prefix = f"[{tool_raw.upper()}] "
                        if not clean_name.upper().startswith(
                            f"[{tool_raw.upper()}]"
                        ):
                            clean_name = tag_prefix + clean_name

                    task_names[t_id] = clean_name

                for t_id in list(task_bars.keys()):
                    t_last = last_seen[t_id] if t_id in last_seen else now
                    if now - t_last > 20.0:
                        progress.remove_task(task_bars[t_id])
                        del task_bars[t_id]
                        if t_id in task_parents:
                            p_id = task_parents.pop(t_id)
                            if p_id in task_children:
                                task_children[p_id].discard(t_id)
                        if t_id in task_children:
                            for child_id in list(task_children.pop(t_id)):
                                if child_id in task_bars:
                                    progress.remove_task(task_bars[child_id])
                                    del task_bars[child_id]
                                task_parents.pop(child_id, None)
                                last_seen.pop(child_id, None)
                                task_real_step.pop(child_id, None)
                        last_seen.pop(t_id, None)
                        task_real_step.pop(t_id, None)

                for t_id, real_st in list(task_real_step.items()):
                    t_last = last_seen[t_id] if t_id in last_seen else now
                    if now - t_last > 20.0:
                        continue

                    rate_s = (
                        task_rate_steps_s[t_id]
                        if t_id in task_rate_steps_s
                        else 0.0
                    )
                    pkt_t = (
                        task_packet_time[t_id] if t_id in task_packet_time else now
                    )
                    time_delta = now - pkt_t
                    total_st = task_totals[t_id] if t_id in task_totals else 1
                    dt_ps = task_dts[t_id] if t_id in task_dts else None
                    is_sub = (
                        task_is_subtask[t_id] if t_id in task_is_subtask else False
                    )

                    if dt_ps is not None and dt_ps > 0.0:
                        if rate_s > 0.0 and time_delta > 0.0:
                            interpolated_st = min(
                                total_st, int(real_st + rate_s * time_delta)
                            )
                        else:
                            interpolated_st = real_st
                        t_str = (
                            f" [dim]({format_time_ns(interpolated_st * dt_ps)})[/dim]"
                        )
                        step_info = f"[cyan]{format_steps(interpolated_st)}/{format_steps(total_st)}[/cyan]{t_str}"
                    else:
                        interpolated_st = real_st
                        raw_info = (
                            task_raw_step_info[t_id]
                            if t_id in task_raw_step_info
                            else ""
                        )
                        step_info = (
                            raw_info
                            if raw_info != ""
                            else f"[cyan]{format_steps(interpolated_st)}/{format_steps(total_st)}[/cyan]"
                        )

                    t_display_name = (
                        task_names[t_id] if t_id in task_names else t_id
                    )
                    if is_sub:
                        lbl = (
                            task_subtask_label[t_id]
                            if (
                                t_id in task_subtask_label
                                and task_subtask_label[t_id] != ""
                            )
                            else t_display_name
                        )
                        desc = f"  [dim]└──[/dim] [bold cyan]{escape(lbl)}[/bold cyan]"
                        f_node_display = ""
                        f_gpu = ""
                        f_power = ""
                        f_speed = task_speeds[t_id] if t_id in task_speeds else ""
                        f_eta = ""
                    else:
                        desc = f"[green]{escape(t_display_name)}[/green]"
                        node_val = (
                            task_nodes[t_id] if t_id in task_nodes else "node"
                        )
                        gpu_val = task_gpus[t_id] if t_id in task_gpus else "GPU"
                        f_node_display = f"({escape(node_val)})"
                        f_gpu = escape(gpu_val)
                        f_power = (
                            task_powers[t_id] if t_id in task_powers else "-- W"
                        )
                        f_speed = (
                            task_speeds[t_id] if t_id in task_speeds else "--"
                        )
                        f_eta = (
                            task_etas[t_id] if t_id in task_etas else "--:--"
                        )

                    if t_id not in task_bars:
                        task_bars[t_id] = progress.add_task(
                            desc,
                            total=float(total_st),
                            completed=float(interpolated_st),
                            node_display=f_node_display,
                            gpu=f_gpu,
                            power=f_power,
                            speed=f_speed,
                            step_info=step_info,
                            eta=f_eta,
                        )
                    else:
                        progress.update(
                            task_bars[t_id],
                            description=desc,
                            total=float(total_st),
                            completed=float(interpolated_st),
                            node_display=f_node_display,
                            gpu=f_gpu,
                            power=f_power,
                            speed=f_speed,
                            step_info=step_info,
                            eta=f_eta,
                        )

                new_order: list[TaskID] = []
                root_ids = [
                    t
                    for t in task_bars
                    if not (t in task_is_subtask and task_is_subtask[t])
                ]
                for r_id in root_ids:
                    new_order.append(task_bars[r_id])
                    if r_id in task_children:
                        for c_id in sorted(task_children[r_id]):
                            if c_id in task_bars:
                                new_order.append(task_bars[c_id])
                progress.ordered_bar_ids = new_order

                time.sleep(0.05)

    except KeyboardInterrupt:
        sock.close()
        console.print("\n[yellow]Monitoring stopped.[/yellow]")
        sys.exit(0)
