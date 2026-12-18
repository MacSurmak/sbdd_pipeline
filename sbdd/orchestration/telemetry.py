"""Non-blocking UDP task telemetry emitter compatible with `sbdd watch`."""

from __future__ import annotations

import json
import os
import socket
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


class TelemetrySink(Protocol):
    """Sink interface for structured task telemetry packets."""

    def emit(self, payload: TelemetryDict) -> None:
        """Emits a single JSON-serializable telemetry packet."""


class NullTelemetrySink:
    """No-op telemetry sink for offline or unit-test runs."""

    def emit(self, payload: TelemetryDict) -> None:
        """Discards telemetry payload without network I/O."""
        del payload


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
                    f"{TELEMETRY_PORT_ENV} must be between 1 and 65535, got {parsed}"
                )
            port = parsed
        return cls(host=host, port=port)

    def emit(self, payload: TelemetryDict) -> None:
        """Serializes `payload` as UTF-8 JSON and sends one non-blocking UDP datagram."""
        datagram = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.sendto(datagram, (self._host, self._port))


class TaskTelemetrySession:
    """Lifecycle-scoped telemetry emitter with background heartbeat and exit event."""

    def __init__(
        self,
        sink: TelemetrySink,
        *,
        task_id: str,
        tool: str,
        allocated_cores: int,
        heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S,
    ) -> None:
        self._sink = sink
        self._task_id = task_id
        self._tool = tool
        self._allocated_cores = max(1, allocated_cores)
        self._node = socket.gethostname()
        self._heartbeat_interval_s = heartbeat_interval_s
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._latest_payload: TelemetryDict | None = None
        self._thread: threading.Thread | None = None

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(self._heartbeat_interval_s):
            with self._lock:
                payload = self._latest_payload
            if payload is not None:
                self._sink.emit(payload)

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

    def emit_phase(self, *, step: int, total: int, step_info: str) -> None:
        """Records and emits an active phase update matching `sbdd watch` schema."""
        payload: TelemetryDict = {
            "task": self._task_id,
            "tool": self._tool,
            "event": "update",
            "step": step,
            "total": total,
            "step_info": step_info,
            "node": self._node,
            "hardware": {
                "cpu": {"allocated_cores": self._allocated_cores},
            },
        }
        with self._lock:
            self._latest_payload = payload
        self._sink.emit(payload)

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
