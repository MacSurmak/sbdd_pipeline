"""Native Slurm submission engine (stdin batch script, --requeue, --dependency=afterok, MPS shards)."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
import shlex
import time
from typing import Final

from sbdd.config.pipeline import PipelineConfig, SlurmClusterConfig
from sbdd.domain.errors import OrchestrationError
from sbdd.orchestration.contracts import CommandSpec, ResourceSpec, TaskSpec
from sbdd.orchestration.runner import ProcessRunner

SLURM_JOB_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9]+$")
_SLURM_JOB_NAME_MAX_LEN: Final[int] = 32
_TRAILING_HASH_RE: Final[re.Pattern[str]] = re.compile(r"_[0-9a-f]{10,16}$")
_BATCH_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"_batch(\d+)")
_REDUNDANT_TASK_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:sbdd_)?(?:docking_|prep_|profiling_|dock_|ligprep_|prepwizard_|epik_|prime_|admet_)+"
)
_ENGINE_SHORT_TAGS: Final[tuple[tuple[str, str], ...]] = (
    ("unidock", "ud"),
    ("ligprep", "lp"),
    ("prepwizard", "pw"),
    ("epik_states", "ep"),
    ("prime_mmgbsa", "pm"),
    ("ppm_immers", "ppm"),
    ("transfer_heterogens", "th"),
    ("admet_ai", "admet"),
    ("gromacs_equil", "eq"),
    ("gromacs_prod", "md"),
    ("gromacs_trjconv", "tc"),
    ("md_metrics", "mt"),
    ("md_cluster", "cl"),
    ("md_medoids", "me"),
    ("gmx_mmpbsa", "mm"),
)


def _lookup_engine_tag(engine: str, stage: str) -> str:
    lowered = engine.lower()
    for key, tag in _ENGINE_SHORT_TAGS:
        if key == lowered:
            return tag
    return stage[:4].lower()


def format_slurm_job_name(spec: TaskSpec) -> str:
    """Builds a concise, <=32-char Slurm `--job-name` preserving engine tag and batch suffix."""
    tag = _lookup_engine_tag(spec.engine, spec.stage)
    core = _REDUNDANT_TASK_PREFIX_RE.sub("", spec.task_id.strip())
    core = _TRAILING_HASH_RE.sub("", core)
    core = _BATCH_TOKEN_RE.sub(r"_b\1", core)
    core = re.sub(r"[^A-Za-z0-9_.-]+", "_", core).strip("_")
    candidate = f"{tag}_{core}" if core else tag
    if len(candidate) <= _SLURM_JOB_NAME_MAX_LEN:
        return candidate
    suffix_match = re.search(r"(_b\d+|_rep\d+|_\d+)$", candidate)
    suffix = suffix_match.group(1) if suffix_match else candidate[-6:]
    head_budget = _SLURM_JOB_NAME_MAX_LEN - len(suffix) - 1
    head = candidate[: max(1, head_budget)].rstrip("_")
    return f"{head}_{suffix.lstrip('_')}"
SLURM_HOSTLIST_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_.,\[\]-]+$")
DEFAULT_SBATCH_TIMEOUT_S: Final[int] = 60
MINUTES_PER_HOUR: Final[int] = 60
HOURS_PER_DAY: Final[int] = 24


def format_slurm_walltime(minutes: int) -> str:
    """Formats walltime minutes into Slurm `D-HH:MM:00` or `HH:MM:00` format."""
    if minutes < 1:
        raise OrchestrationError(f"Walltime minutes must be >= 1, got {minutes}")
    total_hours, rem_minutes = divmod(minutes, MINUTES_PER_HOUR)
    days, hours = divmod(total_hours, HOURS_PER_DAY)
    if days > 0:
        return f"{days}-{hours:02d}:{rem_minutes:02d}:00"
    return f"{hours:02d}:{rem_minutes:02d}:00"


def build_sbatch_script(worker_argv: Sequence[str]) -> str:
    """Builds a real Slurm batch script (`#!/usr/bin/env bash`) piped to `sbatch` via stdin."""
    if not worker_argv:
        raise OrchestrationError("worker_argv must be non-empty for Slurm submission")
    escaped_cmd = shlex.join(worker_argv)
    return f"#!/usr/bin/env bash\nset -euo pipefail\nexec {escaped_cmd}\n"


def resolve_slurm_log_dir(pipeline_cfg: PipelineConfig) -> Path:
    """Returns the worker-local directory for Slurm bootstrap stdout/stderr logs (NFS-free)."""
    return pipeline_cfg.slurm.worker_log_dir


def _validate_slurm_hostlist(value: str, flag_name: str) -> str:
    cleaned = value.strip()
    if not cleaned or not SLURM_HOSTLIST_RE.match(cleaned):
        raise OrchestrationError(
            f"Invalid Slurm {flag_name} specification: {value!r}"
        )
    return cleaned


def _format_gpu_gres(gres_gpu: str, gpus: int) -> str:
    """Formats Slurm GPU `--gres` specification from cluster `gres_gpu` and requested GPU count."""
    cleaned = gres_gpu.strip()
    parts = cleaned.split(":")
    if parts and parts[-1].isdigit():
        prefix = ":".join(parts[:-1])
        return f"{prefix}:{gpus}" if prefix else f"gpu:{gpus}"
    return f"{cleaned}:{gpus}"


def build_sbatch_argv(
    spec: TaskSpec,
    *,
    log_dir: Path,
    afterok_job_ids: Sequence[str] = (),
    cluster_config: SlurmClusterConfig | None = None,
    sbatch_bin: str = "sbatch",
    nodelist: str | None = None,
    exclude: str | None = None,
) -> tuple[str, ...]:
    """Builds shell-free `sbatch --parsable ...` flags (batch script is supplied via stdin)."""
    res: ResourceSpec = spec.command.resources
    resolved_logs = log_dir.expanduser().resolve()
    partition = (
        res.partition
        if res.partition
        else (cluster_config.partition if cluster_config is not None else "main")
    )
    args: list[str] = [
        sbatch_bin,
        "--parsable",
        f"--job-name={format_slurm_job_name(spec)}",
        f"--partition={partition}",
        f"--cpus-per-task={res.cpus}",
        f"--mem={res.mem_gb}G",
        f"--time={format_slurm_walltime(res.walltime_minutes)}",
        f"--chdir={resolved_logs}",
        f"--output={resolved_logs / f'{spec.task_id}_%j.out'}",
        f"--error={resolved_logs / f'{spec.task_id}_%j.err'}",
    ]
    if cluster_config is not None and cluster_config.default_qos:
        args.append(f"--qos={cluster_config.default_qos}")
    if res.requeue:
        args.append("--requeue")
    if res.gpus > 0:
        gres_spec = (
            _format_gpu_gres(cluster_config.gres_gpu, res.gpus)
            if cluster_config is not None
            else f"gpu:{res.gpus}"
        )
        args.append(f"--gres={gres_spec}")
    elif res.gpu_shards > 0:
        args.append(f"--gres=shard:{res.gpu_shards}")

    if nodelist is not None:
        args.append(f"--nodelist={_validate_slurm_hostlist(nodelist, '--nodelist')}")
    if exclude is not None:
        args.append(f"--exclude={_validate_slurm_hostlist(exclude, '--exclude')}")

    if afterok_job_ids:
        for dep_id in afterok_job_ids:
            if not SLURM_JOB_ID_RE.match(dep_id):
                raise OrchestrationError(f"Invalid Slurm dependency job ID: {dep_id!r}")
        args.append(f"--dependency=afterok:{':'.join(afterok_job_ids)}")
        args.append("--kill-on-invalid-dep=yes")

    return tuple(args)


@dataclass(frozen=True, slots=True)
class SlurmActiveJob:
    """Snapshot of a single active Slurm job parsed from `squeue`."""

    job_id: str
    state: str
    name: str
    node: str
    elapsed: str


@dataclass(frozen=True, slots=True)
class SlurmWaitSnapshot:
    """Aggregated Slurm queue progress for a tracked set of submitted job IDs."""

    total: int
    done: int
    running: int
    pending: int
    other: int
    active_jobs: tuple[SlurmActiveJob, ...]
    nodes_summary: tuple[tuple[str, int], ...]


def format_job_id_ranges(job_ids: Sequence[str]) -> str:
    """Compresses contiguous numeric Slurm job IDs into compact ranges (e.g. 29346..29389)."""
    cleaned = [jid.strip() for jid in job_ids if jid.strip()]
    if not cleaned:
        return ""
    numeric: list[int] = []
    non_numeric: list[str] = []
    seen_other: set[str] = set()
    for token in cleaned:
        if token.isdigit():
            numeric.append(int(token))
        elif token not in seen_other:
            seen_other.add(token)
            non_numeric.append(token)

    parts: list[str] = []
    if numeric:
        sorted_nums = sorted(set(numeric))
        start = sorted_nums[0]
        prev = sorted_nums[0]
        for val in sorted_nums[1:]:
            if val == prev + 1:
                prev = val
            else:
                parts.append(f"{start}..{prev}" if start != prev else str(start))
                start = val
                prev = val
        parts.append(f"{start}..{prev}" if start != prev else str(start))

    parts.extend(non_numeric)
    return ", ".join(parts)


_SQUEUE_DETAIL_FIELDS: Final[int] = 5


def _parse_squeue_wait_output(
    stdout: str, target_ids: set[str]
) -> tuple[SlurmActiveJob, ...]:
    active: list[SlurmActiveJob] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "|" in line:
            cols = line.split("|", maxsplit=_SQUEUE_DETAIL_FIELDS - 1)
            padded = cols + [""] * (_SQUEUE_DETAIL_FIELDS - len(cols))
            jid = padded[0].strip()
            if jid not in target_ids:
                continue
            raw_state = padded[1].strip().upper()
            state = raw_state if raw_state else "RUNNING"
            name = padded[2].strip()
            node = padded[3].strip()
            elapsed = padded[4].strip()
            active.append(
                SlurmActiveJob(
                    job_id=jid,
                    state=state,
                    name=name,
                    node=node,
                    elapsed=elapsed,
                )
            )
        elif SLURM_JOB_ID_RE.match(line) and line in target_ids:
            active.append(
                SlurmActiveJob(
                    job_id=line,
                    state="RUNNING",
                    name="",
                    node="",
                    elapsed="",
                )
            )
    return tuple(active)


def _build_wait_snapshot(
    total: int, active_jobs: tuple[SlurmActiveJob, ...]
) -> SlurmWaitSnapshot:
    running = 0
    pending = 0
    other = 0
    node_counts: dict[str, int] = {}
    for job in active_jobs:
        if job.state in ("RUNNING", "R", "COMPLETING", "CG"):
            running += 1
            if job.node and not job.node.startswith("("):
                node_counts[job.node] = node_counts.get(job.node, 0) + 1
        elif job.state in ("PENDING", "PD", "CONFIGURING", "CF"):
            pending += 1
        else:
            other += 1
    done = max(0, total - len(active_jobs))
    nodes_summary = tuple(sorted(node_counts.items(), key=lambda item: (-item[1], item[0])))
    return SlurmWaitSnapshot(
        total=total,
        done=done,
        running=running,
        pending=pending,
        other=other,
        active_jobs=active_jobs,
        nodes_summary=nodes_summary,
    )


@dataclass(frozen=True, slots=True)
class SlurmJobSubmission:
    """Immutable record of a submitted Slurm job and its expected receipt artifact key."""

    task_id: str
    slurm_job_id: str
    receipt_key: str
    dependency_job_ids: tuple[str, ...] = ()


class SlurmEngine:
    """
    Pure-Python Slurm orchestrator replacing Nextflow.
    Submits real `#!` batch scripts via `sbatch` stdin, honoring `SlurmClusterConfig`
    (`default_qos`, `max_concurrent_jobs`), `--requeue`, MPS shards, and `--dependency=afterok`.
    """

    def __init__(
        self,
        *,
        cluster_config: SlurmClusterConfig | None = None,
        process_runner: ProcessRunner | None = None,
        sbatch_bin: str = "sbatch",
        squeue_bin: str = "squeue",
        scancel_bin: str = "scancel",
        nodelist: str | None = None,
        exclude: str | None = None,
    ) -> None:
        self._cluster_config = cluster_config
        self._runner = process_runner if process_runner is not None else ProcessRunner()
        self._sbatch_bin = sbatch_bin
        self._squeue_bin = squeue_bin
        self._scancel_bin = scancel_bin
        self._nodelist = (
            _validate_slurm_hostlist(nodelist, "--nodelist")
            if nodelist is not None
            else None
        )
        self._exclude = (
            _validate_slurm_hostlist(exclude, "--exclude")
            if exclude is not None
            else None
        )

    def submit_task(
        self,
        spec: TaskSpec,
        *,
        worker_argv: Sequence[str],
        log_dir: Path,
        afterok_job_ids: Sequence[str] = (),
    ) -> SlurmJobSubmission:
        """Submits a single TaskSpec by piping a `#!` batch script into `sbatch --parsable`."""
        resolved_logs = log_dir.expanduser().resolve()
        resolved_logs.mkdir(parents=True, exist_ok=True)
        script_body = build_sbatch_script(worker_argv)
        argv = build_sbatch_argv(
            spec,
            log_dir=resolved_logs,
            afterok_job_ids=afterok_job_ids,
            cluster_config=self._cluster_config,
            sbatch_bin=self._sbatch_bin,
            nodelist=self._nodelist,
            exclude=self._exclude,
        )
        proc = self._runner.run(
            CommandSpec(argv=argv, timeout_seconds=DEFAULT_SBATCH_TIMEOUT_S),
            cwd=resolved_logs,
            stdin_text=script_body,
        )
        raw_out = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
        job_id = raw_out.split(";")[0].strip()
        if not SLURM_JOB_ID_RE.match(job_id):
            raise OrchestrationError(
                f"Unexpected non-numeric Slurm job ID from sbatch: {proc.stdout!r}"
            )
        receipt_key = f"{spec.output_prefix}/{spec.task_id}_result.json"
        return SlurmJobSubmission(
            task_id=spec.task_id,
            slurm_job_id=job_id,
            receipt_key=receipt_key,
            dependency_job_ids=tuple(afterok_job_ids),
        )

    def submit_batch(
        self,
        specs: Sequence[TaskSpec],
        *,
        worker_argv_factory: Callable[[TaskSpec], Sequence[str]],
        log_dir: Path,
    ) -> list[SlurmJobSubmission]:
        """Submits an independent fan-out batch, enforcing `SlurmClusterConfig.max_concurrent_jobs`."""
        if (
            self._cluster_config is not None
            and len(specs) > self._cluster_config.max_concurrent_jobs
        ):
            raise OrchestrationError(
                f"Batch size ({len(specs)}) exceeds cluster max_concurrent_jobs "
                f"({self._cluster_config.max_concurrent_jobs}); chunk batch before submission"
            )
        return [
            self.submit_task(
                spec,
                worker_argv=worker_argv_factory(spec),
                log_dir=log_dir,
            )
            for spec in specs
        ]

    def submit_chain(
        self,
        specs: Sequence[TaskSpec],
        *,
        worker_argv_factory: Callable[[TaskSpec], Sequence[str]],
        log_dir: Path,
        initial_afterok_job_ids: Sequence[str] = (),
    ) -> list[SlurmJobSubmission]:
        """Submits a sequential `--dependency=afterok` chain (e.g. dynamic MD chunks 1..N)."""
        submissions: list[SlurmJobSubmission] = []
        deps: tuple[str, ...] = tuple(initial_afterok_job_ids)
        for spec in specs:
            sub = self.submit_task(
                spec,
                worker_argv=worker_argv_factory(spec),
                log_dir=log_dir,
                afterok_job_ids=deps,
            )
            submissions.append(sub)
            deps = (sub.slurm_job_id,)
        return submissions

    def query_active_job_ids(self, job_ids: Sequence[str], *, cwd: Path) -> set[str]:
        """Returns the subset of `job_ids` currently active (PENDING/RUNNING) in `squeue`."""
        if not job_ids:
            return set()
        for jid in job_ids:
            if not SLURM_JOB_ID_RE.match(jid):
                raise OrchestrationError(f"Invalid Slurm job ID for squeue query: {jid!r}")
        argv = (
            self._squeue_bin,
            "--noheader",
            "--format=%i",
            f"--jobs={','.join(job_ids)}",
        )
        proc = self._runner.run(
            CommandSpec(argv=argv, timeout_seconds=DEFAULT_SBATCH_TIMEOUT_S),
            cwd=cwd,
        )
        active: set[str] = set()
        for line in proc.stdout.splitlines():
            token = line.strip()
            if token and SLURM_JOB_ID_RE.match(token):
                active.add(token)
        return active

    def cancel_jobs(self, job_ids: Sequence[str], *, cwd: Path) -> None:
        """Cancels the specified Slurm job IDs via `scancel`."""
        if not job_ids:
            return
        for jid in job_ids:
            if not SLURM_JOB_ID_RE.match(jid):
                raise OrchestrationError(f"Invalid Slurm job ID for scancel: {jid!r}")
        argv = (self._scancel_bin, *job_ids)
        self._runner.run(
            CommandSpec(argv=argv, timeout_seconds=DEFAULT_SBATCH_TIMEOUT_S),
            cwd=cwd,
        )

    def wait_for_jobs(
        self,
        job_ids: Sequence[str],
        *,
        cwd: Path,
        poll_interval_s: float = 2.0,
        on_poll: Callable[[SlurmWaitSnapshot], None] | None = None,
    ) -> None:
        """Polls `squeue --me` until all specified Slurm job IDs leave the active queue."""
        target_ids = {jid.strip() for jid in job_ids if jid.strip()}
        if not target_ids:
            return
        for jid in target_ids:
            if not SLURM_JOB_ID_RE.match(jid):
                raise OrchestrationError(f"Invalid Slurm job ID for wait: {jid!r}")
        total = len(target_ids)
        argv = (
            self._squeue_bin,
            "--noheader",
            "--format=%i|%T|%j|%N|%M",
            "--me",
        )
        while True:
            proc = self._runner.run(
                CommandSpec(argv=argv, timeout_seconds=DEFAULT_SBATCH_TIMEOUT_S),
                cwd=cwd,
            )
            active_jobs = _parse_squeue_wait_output(proc.stdout, target_ids)
            if on_poll is not None:
                on_poll(_build_wait_snapshot(total, active_jobs))
            if not active_jobs:
                return
            time.sleep(poll_interval_s)
