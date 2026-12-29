"""Compute-node worker bridge wiring TaskSpec JSON <-> EngineRegistry <-> NodeRunner."""

from pathlib import Path
from pydantic import ValidationError

from sbdd.domain.errors import OrchestrationError
from sbdd.orchestration.contracts import TaskResult, TaskSpec
from sbdd.orchestration.registry import EngineRegistry
from sbdd.orchestration.runner import SLURM_TMPDIR_ENV, NodeRunner
from sbdd.storage.protocol import ArtifactStore


def execute_registered_task(
    spec: TaskSpec,
    *,
    registry: EngineRegistry,
    store: ArtifactStore,
    scratch_root: Path | None = None,
    tmpdir_env_var: str = SLURM_TMPDIR_ENV,
    publish_receipt: bool = True,
) -> TaskResult:
    """
    Executes `spec` on a compute node by resolving its `EngineAdapter` from `registry`
    and delegating 3-phase `$SLURM_TMPDIR` execution + atomic stage-out to `NodeRunner`.
    """
    adapter = registry.get(spec.stage, spec.engine)
    runner = NodeRunner(store, scratch_root=scratch_root, tmpdir_env_var=tmpdir_env_var)

    def _collect(
        work_dir: Path,
    ) -> tuple[dict[str, tuple[Path, str]], dict[str, float | int | str | bool]]:
        raw_files, metrics = adapter.collect_outputs(work_dir, spec.output_prefix)
        typed_files: dict[str, tuple[Path, str]] = {}
        for logical_name, file_path in raw_files.items():
            suffix_clean = file_path.suffix.lstrip(".").lower()
            ext_kind = suffix_clean if suffix_clean else "file"
            typed_files[logical_name] = (file_path, ext_kind)
        return typed_files, metrics

    return runner.execute_task(
        spec,
        collect_outputs=_collect,
        publish_receipt=publish_receipt,
    )


def run_worker_spec_file(
    spec_path: Path,
    *,
    registry: EngineRegistry,
    store: ArtifactStore,
    scratch_root: Path | None = None,
    tmpdir_env_var: str = SLURM_TMPDIR_ENV,
    publish_receipt: bool = True,
) -> TaskResult:
    """Loads a serialized `TaskSpec` JSON file on a Slurm compute node and executes it."""
    resolved = spec_path.expanduser().resolve()
    if not resolved.exists() or not resolved.is_file():
        raise OrchestrationError(f"TaskSpec JSON file not found: {resolved}")
    try:
        spec = TaskSpec.model_validate_json(resolved.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise OrchestrationError(f"Invalid TaskSpec JSON at {resolved}: {exc}") from exc

    return execute_registered_task(
        spec,
        registry=registry,
        store=store,
        scratch_root=scratch_root,
        tmpdir_env_var=tmpdir_env_var,
        publish_receipt=publish_receipt,
    )


def run_worker_spec_key(
    spec_key: str,
    *,
    registry: EngineRegistry,
    store: ArtifactStore,
    scratch_root: Path | None = None,
    tmpdir_env_var: str = SLURM_TMPDIR_ENV,
    publish_receipt: bool = True,
) -> TaskResult:
    """Loads a serialized `TaskSpec` JSON directly from `ArtifactStore` and executes it."""
    if not store.exists(spec_key):
        raise OrchestrationError(f"TaskSpec artifact not found in store: {spec_key!r}")
    raw_bytes = store.read_bytes(spec_key)
    try:
        spec = TaskSpec.model_validate_json(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValidationError) as exc:
        raise OrchestrationError(
            f"Invalid TaskSpec JSON in store key {spec_key!r}: {exc}"
        ) from exc

    return execute_registered_task(
        spec,
        registry=registry,
        store=store,
        scratch_root=scratch_root,
        tmpdir_env_var=tmpdir_env_var,
        publish_receipt=publish_receipt,
    )
