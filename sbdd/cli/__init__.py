"""Thin v2 CLI package (`sbdd`)."""

from sbdd.cli.doctor import DoctorCheck, collect_doctor_checks, run_doctor
from sbdd.cli.main import build_parser, dispatch, main
from sbdd.cli.monitor import (
    CPU_ONLY_TOOLS,
    HierarchicalProgress,
    MonitorState,
    TaskTelemetryRecord,
    compute_interpolated_step,
    format_eta,
    format_steps,
    format_time_ns,
    run_monitor,
)

__all__ = [
    "CPU_ONLY_TOOLS",
    "DoctorCheck",
    "HierarchicalProgress",
    "MonitorState",
    "TaskTelemetryRecord",
    "build_parser",
    "collect_doctor_checks",
    "compute_interpolated_step",
    "dispatch",
    "format_eta",
    "format_steps",
    "format_time_ns",
    "main",
    "run_doctor",
    "run_monitor",
]
