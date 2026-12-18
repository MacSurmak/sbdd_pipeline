"""Combat unit tests for UDP telemetry emission and NodeRunner integration."""

from __future__ import annotations

import json
from pathlib import Path
import select
import socket
import sys
from typing import Final
import pytest

from sbdd.cli.monitor import MonitorState, _format_display_name
from sbdd.domain.errors import SubprocessExecutionError
from sbdd.orchestration.contracts import CommandSpec, ResourceSpec, TaskSpec
from sbdd.orchestration.runner import NodeRunner
from sbdd.engines.docking.unidock import (
    _count_completed_outputs,
    _run_unidock_with_progress,
)
from sbdd.orchestration.telemetry import (
    NullTelemetrySink,
    TaskTelemetrySession,
    default_telemetry_sink,
    TelemetryDict,
    UdpTelemetrySink,
    _parse_nvidia_smi_line,
    sample_ram_used_mb,
)
from sbdd.storage.nfs import NfsArtifactStore

_MIN_LIFECYCLE_PACKETS: Final[int] = 4
_LIFECYCLE_TOTAL_STEPS: Final[int] = 3
_SIMPLE_SESSION_EVENTS: Final[int] = 2


class _RecordingSink:
    def __init__(self) -> None:
        self.events: list[TelemetryDict] = []

    def emit(self, payload: TelemetryDict) -> None:
        self.events.append(payload)


def _drain_udp_packets(sock: socket.socket) -> list[TelemetryDict]:
    packets: list[TelemetryDict] = []
    while True:
        readable, _, _ = select.select([sock], [], [], 0.2)
        if not readable:
            break
        raw, _ = sock.recvfrom(65535)
        packets.append(json.loads(raw.decode("utf-8")))
    return packets


def test_node_runner_emits_live_udp_packets_consumed_by_monitor(
    tmp_path: Path,
) -> None:
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    store = NfsArtifactStore(store_dir)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as listener:
        listener.bind(("127.0.0.1", 0))
        _, bound_port = listener.getsockname()

        sink = UdpTelemetrySink(host="127.0.0.1", port=int(bound_port))
        runner = NodeRunner(
            store,
            scratch_root=tmp_path / "scratch",
            telemetry_sink=sink,
        )

        spec = TaskSpec(
            task_id="dock_batch_001",
            stage="docking",
            engine="unidock",
            param_hash="a" * 64,
            inputs=(),
            output_prefix="docking/test",
            command=CommandSpec(
                argv=(
                    sys.executable,
                    "-c",
                    "from pathlib import Path; Path('out.txt').write_text('ok')",
                ),
                timeout_seconds=30,
                resources=ResourceSpec(cpus=4, mem_gb=4, walltime_minutes=5),
            ),
        )

        def _collect(
            work_dir: Path,
        ) -> tuple[dict[str, tuple[Path, str]], dict[str, float | int | str | bool]]:
            return {"out": (work_dir / "out.txt", "txt")}, {"ok": True}

        result = runner.execute_task(spec, collect_outputs=_collect, publish_receipt=False)
        assert result.status == "succeeded"

        packets = _drain_udp_packets(listener)

    assert len(packets) >= _MIN_LIFECYCLE_PACKETS
    steps = [p.get("step_info") for p in packets if p.get("event") == "update"]
    assert "Stage-In" in steps
    assert "Running unidock" in steps
    assert "Stage-Out" in steps
    assert packets[-1] == {"task": "dock_batch_001", "event": "exit"}

    state = MonitorState()
    for idx, pkt in enumerate(packets[:-1]):
        state.ingest_payload(pkt, now=100.0 + idx)
    assert "dock_batch_001" in state.tasks
    assert state.tasks["dock_batch_001"].total == _LIFECYCLE_TOTAL_STEPS
    removed = state.ingest_payload(packets[-1], now=200.0)
    assert removed == ["dock_batch_001"]
    assert "dock_batch_001" not in state.tasks


def test_node_runner_emits_exit_packet_on_subprocess_failure(tmp_path: Path) -> None:
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    store = NfsArtifactStore(store_dir)
    sink = _RecordingSink()
    runner = NodeRunner(
        store,
        scratch_root=tmp_path / "scratch",
        telemetry_sink=sink,
    )
    spec = TaskSpec(
        task_id="prep_fail_001",
        stage="prep",
        engine="prepwizard",
        param_hash="b" * 64,
        inputs=(),
        output_prefix="prep/test",
        command=CommandSpec(
            argv=(sys.executable, "-c", "import sys; sys.exit(2)"),
            timeout_seconds=30,
            resources=ResourceSpec(cpus=2, mem_gb=4, walltime_minutes=5),
        ),
    )

    def _collect(
        work_dir: Path,
    ) -> tuple[dict[str, tuple[Path, str]], dict[str, float | int | str | bool]]:
        del work_dir
        return {}, {}

    with pytest.raises(SubprocessExecutionError):
        runner.execute_task(spec, collect_outputs=_collect, publish_receipt=False)

    assert sink.events[-1] == {"task": "prep_fail_001", "event": "exit"}


def test_task_telemetry_session_rejects_invalid_env_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SBDD_TELEMETRY_PORT", "99999")
    with pytest.raises(ValueError, match="SBDD_TELEMETRY_PORT"):
        UdpTelemetrySink.from_env()


def test_task_telemetry_session_without_heartbeat() -> None:
    sink = _RecordingSink()
    with TaskTelemetrySession(
        sink,
        task_id="task_1",
        tool="unidock",
        allocated_cores=2,
        heartbeat_interval_s=0.0,
    ) as session:
        session.emit_phase(step=1, total=2, step_info="Running")
    assert len(sink.events) == _SIMPLE_SESSION_EVENTS
    assert sink.events[0]["event"] == "update"
    assert sink.events[1]["event"] == "exit"


def test_nvidia_smi_parser_and_monitor_rendering() -> None:
    parsed = _parse_nvidia_smi_line("NVIDIA GeForce RTX 4090, 95, 385.24")
    assert parsed == {
        "model": "NVIDIA GeForce RTX 4090",
        "utilization_gpu_pct": 95,
        "power_watts": 385.2,
    }
    state = MonitorState()
    state.ingest_payload(
        {
            "task": "dock_gpu_01",
            "tool": "unidock",
            "event": "update",
            "step": 250,
            "total": 500,
            "step_info": "250/500 ligs",
            "hardware": {"gpu": parsed, "cpu": {"allocated_cores": 4}},
        },
        now=100.0,
    )
    rec = state.tasks["dock_gpu_01"]
    assert rec.gpu == "RTX 4090 (95%)"
    assert rec.power == "385.2 W"
    assert sample_ram_used_mb() > 0.0


def test_unidock_runner_emits_per_ligand_progress_udp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "out_ligs"
    out_dir.mkdir()
    log_path = tmp_path / "unidock.log"
    worker_py = (
        "from pathlib import Path; import time; "
        f"d = Path({str(out_dir)!r}); "
        "(d / 'lig_000001_out.pdbqt').write_text('MODEL 1 ENDMDL'); "
        "time.sleep(0.05); "
        "(d / 'lig_000002_out.pdbqt').write_text('MODEL 1 ENDMDL')"
    )
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as listener:
        listener.bind(("127.0.0.1", 0))
        _, bound_port = listener.getsockname()
        monkeypatch.setenv("SBDD_TELEMETRY_HOST", "127.0.0.1")
        monkeypatch.setenv("SBDD_TELEMETRY_PORT", str(bound_port))
        monkeypatch.setenv("SBDD_TELEMETRY_TASK_ID", "dock_batch_live")

        rc = _run_unidock_with_progress(
            [sys.executable, "-c", worker_py],
            out_log_path=log_path,
            out_dir=out_dir,
            total_ligands=3,
            poll_interval_s=0.02,
        )
        packets = _drain_udp_packets(listener)

    assert rc == 0
    expected_done = 2
    assert _count_completed_outputs(out_dir) == expected_done
    assert any(p.get("step_info") == "2/3 ligs" for p in packets)


def test_default_telemetry_sink_deduplicates_under_slurm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SBDD_TELEMETRY_HOST", raising=False)
    monkeypatch.delenv("SBDD_TELEMETRY_PORT", raising=False)
    monkeypatch.setenv("SLURM_JOB_ID", "29392")
    assert isinstance(default_telemetry_sink(), NullTelemetrySink)

    monkeypatch.setenv("SBDD_TELEMETRY_HOST", "127.0.0.1")
    assert isinstance(default_telemetry_sink(), UdpTelemetrySink)

    monkeypatch.delenv("SBDD_TELEMETRY_HOST", raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert isinstance(default_telemetry_sink(), UdpTelemetrySink)


def test_monitor_display_name_compacts_long_slurm_unidock_names() -> None:
    compact = _format_display_name(
        "sbdd_docking_dock_26IV_central_umotif_ctd_batch001_7bc71cd32c45 (29392)",
        "unidock",
    )
    max_len = 28
    assert len(compact) <= max_len
    assert compact.startswith("[UD] ")
    assert compact.endswith("_b001")
    assert "7bc71cd32c45" not in compact
