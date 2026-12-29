"""Isolated ProcessRunner and 3-phase $SLURM_TMPDIR NodeRunner for SBDD v2."""

from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Final, TypeAlias
import uuid

from sbdd.domain.errors import (
    ArtifactIntegrityError,
    OrchestrationError,
    StorageError,
    SubprocessExecutionError,
)
from sbdd.orchestration.contracts import (
    CommandSpec,
    TaskOutputArtifact,
    TaskResult,
    TaskSpec,
)
from sbdd.orchestration.telemetry import (
    TELEMETRY_TASK_ID_ENV,
    TaskTelemetrySession,
    TelemetrySink,
    default_telemetry_sink,
)
from sbdd.storage.protocol import ArtifactStore

STDERR_TAIL_MAX_CHARS: Final[int] = 2000
SLURM_TMPDIR_ENV: Final[str] = "SLURM_TMPDIR"
SBDD_IN_DIR_ENV: Final[str] = "SBDD_IN_DIR"
SBDD_WORK_DIR_ENV: Final[str] = "SBDD_WORK_DIR"
EXECUTION_INFRA_ERROR_CODE: Final[int] = -1

OutputCollector: TypeAlias = Callable[
    [Path],
    tuple[dict[str, tuple[Path, str]], dict[str, float | int | str | bool]],
]


def resolve_node_scratch_dir(
    *,
    explicit_scratch: Path | None = None,
    tmpdir_env_var: str = SLURM_TMPDIR_ENV,
) -> Path:
    """
    Resolves node-local scratch root with strict precedence:
    explicit argument > $<tmpdir_env_var> > system temporary directory.
    """
    if explicit_scratch is not None:
        scratch_dir = explicit_scratch.expanduser().resolve()
    elif tmpdir_env_var in os.environ and os.environ[tmpdir_env_var].strip():
        scratch_dir = Path(os.environ[tmpdir_env_var].strip()).expanduser().resolve()
    else:
        scratch_dir = Path(tempfile.gettempdir()).resolve()
    scratch_dir.mkdir(parents=True, exist_ok=True)
    return scratch_dir


DEFAULT_CONTAINERS_BIN_DIR: Final[Path] = Path("/opt/containers/bin")


def resolve_binary(
    binary_name: str,
    *,
    containers_bin_dir: Path | None = None,
    prefer_containers: bool = False,
) -> Path:
    """
    Deterministically resolves an executable from PATH or configured `containers_bin_dir`.
    When `prefer_containers=True` and `binary_name` is a bare name, checks
    `containers_bin_dir` before PATH. Raises OrchestrationError if unavailable.
    """
    is_bare_name = "/" not in binary_name and os.sep not in binary_name
    if prefer_containers and is_bare_name and containers_bin_dir is not None:
        candidate = containers_bin_dir.expanduser().resolve() / binary_name
        if candidate.exists() and candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    found = shutil.which(binary_name)
    if found is not None:
        return Path(found).resolve()

    if containers_bin_dir is not None:
        candidate = containers_bin_dir.expanduser().resolve() / binary_name
        if candidate.exists() and candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    raise OrchestrationError(
        f"Required executable '{binary_name}' not found in PATH"
        + (
            f" or under '{containers_bin_dir}'"
            if containers_bin_dir is not None
            else ""
        )
    )


@dataclass(frozen=True, slots=True)
class ProcessResult:
    """Structured result of a completed isolated external subprocess."""

    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_seconds: float


class ProcessRunner:
    """Shell-free isolated subprocess runner raising SubprocessExecutionError (never sys.exit)."""

    def run(
        self,
        command: CommandSpec,
        *,
        cwd: Path,
        stdin_text: str | None = None,
        base_env: dict[str, str] | None = None,
    ) -> ProcessResult:
        """Executes `command` inside `cwd` with explicit env isolation and hard timeout."""
        resolved_cwd = cwd.resolve()
        if not resolved_cwd.exists() or not resolved_cwd.is_dir():
            raise OrchestrationError(
                f"ProcessRunner working directory does not exist: {resolved_cwd}"
            )

        effective_env = (
            dict(base_env) if base_env is not None else os.environ.copy()
        )
        effective_env.update(command.env_overrides)

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                list(command.argv),
                cwd=resolved_cwd,
                input=stdin_text,
                capture_output=True,
                text=True,
                env=effective_env,
                timeout=command.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout_raw = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout if exc.stdout is not None else "")
            )
            stderr_raw = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr if exc.stderr is not None else "")
            )
            raise SubprocessExecutionError(
                f"Command timed out after {command.timeout_seconds}s: {' '.join(command.argv)}",
                argv=command.argv,
                returncode=EXECUTION_INFRA_ERROR_CODE,
                stderr_tail=stderr_raw[-STDERR_TAIL_MAX_CHARS:],
                stdout_text=stdout_raw,
                stderr_text=stderr_raw,
            ) from exc
        except OSError as exc:
            raise SubprocessExecutionError(
                f"Failed to launch command {' '.join(command.argv)}: {exc}",
                argv=command.argv,
                returncode=EXECUTION_INFRA_ERROR_CODE,
                stderr_tail=str(exc),
            ) from exc

        elapsed = max(0.0, time.monotonic() - t0)
        if proc.returncode != 0:
            stderr_text = proc.stderr if proc.stderr is not None else ""
            stdout_text = proc.stdout if proc.stdout is not None else ""
            detail = stderr_text.strip()
            if not detail:
                detail = stdout_text.strip()
            tail = detail[-STDERR_TAIL_MAX_CHARS:]
            msg = f"Command exited with code {proc.returncode}: {' '.join(command.argv)}"
            if tail:
                msg = f"{msg}\n{tail}"
            raise SubprocessExecutionError(
                msg,
                argv=command.argv,
                returncode=proc.returncode,
                stderr_tail=tail,
                stdout_text=stdout_text,
                stderr_text=stderr_text,
            )

        return ProcessResult(
            argv=command.argv,
            returncode=0,
            stdout=proc.stdout,
            stderr=proc.stderr,
            duration_seconds=elapsed,
        )


class NodeRunner:
    """
    Enforces the 3-phase `$SLURM_TMPDIR` execution law:
      1. Stage-In: copy declared inputs from ArtifactStore into `<scratch>/in/` with SHA-256 check.
      2. Compute: execute external binary strictly inside `<scratch>/work/`.
      3. Atomic Stage-Out: publish validated outputs + `task_result.json` to ArtifactStore.
    On failure, atomically publishes a `status='failed'` receipt, wipes scratch, and re-raises
    so Slurm records non-zero exit status and blocks downstream `--dependency=afterok` jobs.
    """

    def __init__(
        self,
        store: ArtifactStore,
        *,
        process_runner: ProcessRunner | None = None,
        scratch_root: Path | None = None,
        tmpdir_env_var: str = SLURM_TMPDIR_ENV,
        telemetry_sink: TelemetrySink | None = None,
    ) -> None:
        self._store = store
        self._runner = process_runner if process_runner is not None else ProcessRunner()
        self._scratch_root = scratch_root
        self._tmpdir_env_var = tmpdir_env_var
        self._telemetry_sink = (
            telemetry_sink
            if telemetry_sink is not None
            else default_telemetry_sink()
        )

    def _publish_receipt(self, spec: TaskSpec, result: TaskResult) -> None:
        receipt_key = f"{spec.output_prefix}/{spec.task_id}_result.json"
        payload = (result.model_dump_json(indent=2) + "\n").encode("utf-8")
        self._store.put_bytes(receipt_key, payload, overwrite=True)

    def _publish_process_logs(
        self,
        spec: TaskSpec,
        *,
        stdout_text: str,
        stderr_text: str,
    ) -> tuple[str | None, str | None]:
        stdout_key: str | None = None
        stderr_key: str | None = None
        if stdout_text:
            stdout_key = f"{spec.output_prefix}/{spec.task_id}.out"
            self._store.put_bytes(stdout_key, stdout_text.encode("utf-8"), overwrite=True)
        if stderr_text:
            stderr_key = f"{spec.output_prefix}/{spec.task_id}.err"
            self._store.put_bytes(stderr_key, stderr_text.encode("utf-8"), overwrite=True)
        return stdout_key, stderr_key

    def _stage_in_all(self, spec: TaskSpec, in_dir: Path) -> None:
        for inp in spec.inputs:
            dest = in_dir / inp.local_filename
            self._store.get_file(
                inp.artifact_key,
                dest,
                expected_sha256=inp.expected_sha256,
            )

    def _stage_out_all(
        self,
        spec: TaskSpec,
        work_dir: Path,
        collected_files: dict[str, tuple[Path, str]],
    ) -> tuple[TaskOutputArtifact, ...]:
        resolved_work = work_dir.resolve()
        published: list[TaskOutputArtifact] = []
        for logical_name, (local_path, kind) in sorted(collected_files.items()):
            resolved_out = local_path.resolve()
            if not resolved_out.is_relative_to(resolved_work):
                raise OrchestrationError(
                    f"Collected output '{logical_name}' escapes work_dir: {resolved_out}"
                )
            if not resolved_out.exists() or not resolved_out.is_file():
                raise OrchestrationError(
                    f"Collected output '{logical_name}' missing on disk: {resolved_out}"
                )
            rel_posix = resolved_out.relative_to(resolved_work).as_posix()
            target_key = f"{spec.output_prefix}/{rel_posix}"
            ref = self._store.put_file(target_key, resolved_out, overwrite=True)
            published.append(
                TaskOutputArtifact(
                    logical_name=logical_name,
                    artifact_key=ref.key,
                    sha256=ref.sha256,
                    size_bytes=ref.size_bytes,
                    kind=kind,
                )
            )
        return tuple(published)

    def execute_task(
        self,
        spec: TaskSpec,
        *,
        collect_outputs: OutputCollector,
        publish_receipt: bool = True,
    ) -> TaskResult:
        """Runs a single TaskSpec in isolated scratch, publishing TaskResult and re-raising on failure."""
        scratch_base = resolve_node_scratch_dir(explicit_scratch=self._scratch_root, tmpdir_env_var=self._tmpdir_env_var)
        task_dir = scratch_base / f"sbdd_task_{spec.task_id}_{uuid.uuid4().hex[:12]}"
        in_dir = task_dir / "in"
        work_dir = task_dir / "work"
        in_dir.mkdir(parents=True, exist_ok=True)
        work_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.monotonic()
        with TaskTelemetrySession(
            self._telemetry_sink,
            task_id=spec.task_id,
            tool=spec.engine,
            allocated_cores=spec.command.resources.cpus,
            uses_gpu=spec.command.resources.gpus > 0,
        ) as telemetry:
            try:
                telemetry.emit_phase(step=1, total=3, step_info="Stage-In")
                self._stage_in_all(spec, in_dir)

                merged_env = dict(spec.command.env_overrides)
                merged_env[SBDD_IN_DIR_ENV] = str(in_dir)
                merged_env[SBDD_WORK_DIR_ENV] = str(work_dir)
                merged_env[TELEMETRY_TASK_ID_ENV] = spec.task_id
                effective_cmd = spec.command.model_copy(
                    update={"env_overrides": merged_env}
                )

                telemetry.emit_phase(
                    step=2, total=3, step_info=f"Running {spec.engine}"
                )
                proc_res = self._runner.run(effective_cmd, cwd=work_dir)

                telemetry.emit_phase(step=3, total=3, step_info="Stage-Out")
                stdout_key, stderr_key = self._publish_process_logs(
                    spec, stdout_text=proc_res.stdout, stderr_text=proc_res.stderr
                )
                collected_files, metrics = collect_outputs(work_dir)
                outputs = self._stage_out_all(spec, work_dir, collected_files)
                result = TaskResult(
                    task_id=spec.task_id,
                    stage=spec.stage,
                    engine=spec.engine,
                    param_hash=spec.param_hash,
                    status="succeeded",
                    exit_code=0,
                    duration_seconds=max(0.0, time.monotonic() - t0),
                    outputs=outputs,
                    metrics=metrics,
                    stdout_log_key=stdout_key,
                    stderr_log_key=stderr_key,
                )
                if publish_receipt:
                    self._publish_receipt(spec, result)
                return result
            except SubprocessExecutionError as exc:
                err_detail = str(exc)
                if publish_receipt:
                    stdout_key, stderr_key = self._publish_process_logs(
                        spec, stdout_text=exc.stdout_text, stderr_text=exc.stderr_text
                    )
                    self._publish_receipt(
                        spec,
                        TaskResult(
                            task_id=spec.task_id,
                            stage=spec.stage,
                            engine=spec.engine,
                            param_hash=spec.param_hash,
                            status="failed",
                            exit_code=exc.returncode,
                            duration_seconds=max(0.0, time.monotonic() - t0),
                            error_message=err_detail,
                            stdout_log_key=stdout_key,
                            stderr_log_key=stderr_key,
                        ),
                    )
                raise
            except (ArtifactIntegrityError, StorageError, OrchestrationError) as exc:
                if publish_receipt:
                    self._publish_receipt(
                        spec,
                        TaskResult(
                            task_id=spec.task_id,
                            stage=spec.stage,
                            engine=spec.engine,
                            param_hash=spec.param_hash,
                            status="failed",
                            exit_code=EXECUTION_INFRA_ERROR_CODE,
                            duration_seconds=max(0.0, time.monotonic() - t0),
                            error_message=str(exc),
                        ),
                    )
                raise
            finally:
                shutil.rmtree(task_dir, ignore_errors=True)
