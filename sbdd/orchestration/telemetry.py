"""Non-blocking UDP task telemetry emitter compatible with `sbdd watch`."""

from __future__ import annotations

import json
import os
from pathlib import Path
import resource
import shutil
import socket
import subprocess
import threading
from types import TracebackType
from typing import Final, Protocol, TypeAlias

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

DEFAULT_TELEMETRY_HOST: Final[str] = "127.0.0.1"
DEFAULT_TELEMETRY_PORT: Final[int] = 8088
_MAX_UDP_PORT: Final[int] = 65535
HEARTBEAT_INTERVAL_S: Final[float] = 5.0
TELEMETRY_HOST_ENV: Final[str] = "SBDD_TELEMETRY_HOST"
TELEMETRY_PORT_ENV: Final[str] = "SBDD_TELEMETRY_PORT"
TELEMETRY_TASK_ID_ENV: Final[str] = "SBDD_TELEMETRY_TASK_ID"
SLURM_JOB_ID_ENV: Final[str] = "SLURM_JOB_ID"
_NVIDIA_SMI_TIMEOUT_S: Final[int] = 2
_NVIDIA_SMI_FIELDS: Final[int] = 3
_KB_PER_MB: Final[float] = 1024.0
_MIN_VMRSS_PARTS: Final[int] = 2


class TelemetrySink(Protocol):
    """Sink interface for structured task telemetry packets."""

    def emit(self, payload: TelemetryDict) -> None:
        """Emits a single JSON-serializable telemetry packet."""


class NullTelemetrySink:
    """No-op telemetry sink for offline or unit-test runs."""

    def emit(self, payload: TelemetryDict) -> None:
        """Discards telemetry payload without network I/O."""
        del payload


def sample_ram_used_mb() -> float:
    """Samples live process resident memory in MiB from `/proc/self/status` or `rusage`."""
    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        for line in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= _MIN_VMRSS_PARTS and parts[1].isdigit():
                    return round(int(parts[1]) / _KB_PER_MB, 1)
    ru_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(ru_kb) / _KB_PER_MB, 1)


def _parse_nvidia_smi_line(line: str) -> TelemetryDict | None:
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < _NVIDIA_SMI_FIELDS:
        return None
    model = parts[0]
    if not model:
        return None
    gpu_info: TelemetryDict = {"model": model}
    util_raw = parts[1].replace("%", "").strip()
    if util_raw.isdigit():
        gpu_info["utilization_gpu_pct"] = int(util_raw)
    power_raw = parts[2].replace("W", "").strip()
    if power_raw and power_raw.replace(".", "", 1).isdigit():
        gpu_info["power_watts"] = round(float(power_raw), 1)
    return gpu_info


def _resolve_gpu_query_id() -> str | None:
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        return None
    first = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0].strip()
    if first and first.isdigit():
        return first
    return None


def sample_gpu_hardware() -> TelemetryDict | None:
    """Queries live GPU model, utilization %, and power draw via `nvidia-smi`."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return None
    cmd = [
        nvidia_smi,
        "--query-gpu=name,utilization.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    gpu_id = _resolve_gpu_query_id()
    if gpu_id is not None:
        cmd.extend(["-i", gpu_id])
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        timeout=_NVIDIA_SMI_TIMEOUT_S,
        check=False,
    )
    if res.returncode != 0:
        return None
    for raw_line in res.stdout.splitlines():
        stripped = raw_line.strip()
        if stripped:
            return _parse_nvidia_smi_line(stripped)
    return None


def sample_hardware(*, allocated_cores: int, uses_gpu: bool) -> TelemetryDict:
    """Builds the live `hardware` telemetry block consumed by `sbdd watch`."""
    hw: TelemetryDict = {
        "cpu": {"allocated_cores": max(1, allocated_cores)},
        "memory": {"ram_used_mb": sample_ram_used_mb()},
    }
    if uses_gpu:
        gpu_info = sample_gpu_hardware()
        if gpu_info is not None:
            hw["gpu"] = gpu_info
    return hw


class UdpTelemetrySink:
    """Unconnected IPv4 UDP datagram emitter targeting `sbdd watch`."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_TELEMETRY_HOST,
        port: int = DEFAULT_TELEMETRY_PORT,
    ) -> None:
        self._host = host
        self._port = port

    @property
    def host(self) -> str:
        """Target UDP host."""
        return self._host

    @property
    def port(self) -> int:
        """Target UDP port."""
        return self._port

    @classmethod
    def from_env(cls) -> UdpTelemetrySink:
        """Resolves UDP host/port from explicit environment variables or defaults."""
        host = DEFAULT_TELEMETRY_HOST
        if TELEMETRY_HOST_ENV in os.environ and os.environ[TELEMETRY_HOST_ENV].strip():
            host = os.environ[TELEMETRY_HOST_ENV].strip()

        port = DEFAULT_TELEMETRY_PORT
        if TELEMETRY_PORT_ENV in os.environ and os.environ[TELEMETRY_PORT_ENV].strip():
            raw_port = os.environ[TELEMETRY_PORT_ENV].strip()
            parsed = int(raw_port)
            if parsed <= 0 or parsed > _MAX_UDP_PORT:
                raise ValueError(
                    f"{TELEMETRY_PORT_ENV} must be between 1 and {_MAX_UDP_PORT}, got {parsed}"
                )
            port = parsed
        return cls(host=host, port=port)

    def emit(self, payload: TelemetryDict) -> None:
        """Serializes `payload` as UTF-8 JSON and sends one non-blocking UDP datagram."""
        datagram = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.sendto(datagram, (self._host, self._port))



def default_telemetry_sink() -> TelemetrySink:
    """
    Resolves the default telemetry sink:
      - Explicit `SBDD_TELEMETRY_HOST` / `SBDD_TELEMETRY_PORT` -> `UdpTelemetrySink.from_env()`.
      - Inside a Slurm job (`SLURM_JOB_ID` set) without explicit host/port -> `NullTelemetrySink()`
        so local workers do not duplicate packets already emitted by the cluster daemon.
      - Local runs outside Slurm -> `UdpTelemetrySink.from_env()`.
    """
    explicit_target = (
        (TELEMETRY_HOST_ENV in os.environ and bool(os.environ[TELEMETRY_HOST_ENV].strip()))
        or (TELEMETRY_PORT_ENV in os.environ and bool(os.environ[TELEMETRY_PORT_ENV].strip()))
    )
    if explicit_target:
        return UdpTelemetrySink.from_env()
    if SLURM_JOB_ID_ENV in os.environ and os.environ[SLURM_JOB_ID_ENV].strip():
        return NullTelemetrySink()
    return UdpTelemetrySink.from_env()

class TaskTelemetrySession:
    """Lifecycle-scoped telemetry emitter with live hardware sampling and exit event."""

    def __init__(
        self,
        sink: TelemetrySink,
        *,
        task_id: str,
        tool: str,
        allocated_cores: int,
        uses_gpu: bool = False,
        heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S,
    ) -> None:
        self._sink = sink
        self._task_id = task_id
        self._tool = tool
        self._allocated_cores = max(1, allocated_cores)
        self._uses_gpu = uses_gpu
        self._node = socket.gethostname()
        self._heartbeat_interval_s = heartbeat_interval_s
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._latest_state: tuple[int, int, str, str, str] | None = None
        self._thread: threading.Thread | None = None

    def _build_payload(
        self,
        *,
        step: int,
        total: int,
        step_info: str,
        speed: str,
        eta: str,
    ) -> TelemetryDict:
        return {
            "task": self._task_id,
            "tool": self._tool,
            "event": "update",
            "step": step,
            "total": total,
            "step_info": step_info,
            "speed": speed,
            "eta": eta,
            "node": self._node,
            "hardware": sample_hardware(
                allocated_cores=self._allocated_cores,
                uses_gpu=self._uses_gpu,
            ),
        }

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(self._heartbeat_interval_s):
            with self._lock:
                state = self._latest_state
            if state is not None:
                step, total, step_info, speed, eta = state
                self._sink.emit(
                    self._build_payload(
                        step=step,
                        total=total,
                        step_info=step_info,
                        speed=speed,
                        eta=eta,
                    )
                )

    def __enter__(self) -> TaskTelemetrySession:
        if self._heartbeat_interval_s > 0.0:
            thread = threading.Thread(
                target=self._heartbeat_loop,
                name=f"sbdd-telemetry-{self._task_id}",
                daemon=True,
            )
            self._thread = thread
            thread.start()
        return self

    def emit_phase(
        self,
        *,
        step: int,
        total: int,
        step_info: str,
        speed: str = "--",
        eta: str = "--:--",
    ) -> None:
        """Records and emits an active phase update with live hardware metrics."""
        with self._lock:
            self._latest_state = (step, total, step_info, speed, eta)
        self._sink.emit(
            self._build_payload(
                step=step,
                total=total,
                step_info=step_info,
                speed=speed,
                eta=eta,
            )
        )

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        del exc_type, exc_val, exc_tb
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._sink.emit({"task": self._task_id, "event": "exit"})
