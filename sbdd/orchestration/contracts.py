"""Canonical stage contracts, task specs, and JSON receipt DTOs for SBDD v2 orchestration."""

import math
from collections.abc import Sequence
import re
from typing import Final, Literal, TypeAlias
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sbdd.domain.errors import StorageError
from sbdd.storage.protocol import validate_artifact_key

StageName: TypeAlias = Literal[
    "prep",
    "docking",
    "profiling",
    "param",
    "md_setup",
    "md_run",
    "analysis",
    "clustering",
    "mmpbsa",
]
TaskStatus: TypeAlias = Literal["pending", "running", "succeeded", "failed", "preempted"]
PartitionName: TypeAlias = Literal["urgent", "main", "background"]

_IDENT_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_BASENAME_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,254}$")


def _check_identifier(value: str, label: str) -> str:
    if not _IDENT_RE.match(value):
        raise ValueError(
            f"{label} must match [A-Za-z0-9][A-Za-z0-9._-]{{0,127}}, got {value!r}"
        )
    return value


def _check_sha256(value: str) -> str:
    lowered = value.lower()
    if not _SHA256_RE.match(lowered):
        raise ValueError(f"Expected 64-char lowercase hex SHA-256, got {value!r}")
    return lowered


def _check_artifact_key(value: str) -> str:
    try:
        return validate_artifact_key(value)
    except StorageError as exc:
        raise ValueError(str(exc)) from exc


class ResourceSpec(BaseModel):
    """Declarative Slurm compute resource request for a single task."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cpus: int = Field(default=1, ge=1, le=256)
    mem_gb: int = Field(default=4, ge=1, le=2048)
    gpus: int = Field(default=0, ge=0, le=8)
    gpu_shards: int = Field(default=0, ge=0, le=12)
    walltime_minutes: int = Field(default=60, ge=1, le=43200)
    partition: PartitionName = "main"
    requeue: bool = True

    @model_validator(mode="after")
    def _validate_gpu_vs_shards(self) -> "ResourceSpec":
        if self.gpus > 0 and self.gpu_shards > 0:
            raise ValueError(
                "ResourceSpec cannot request both whole `gpus` and MPS `gpu_shards` simultaneously"
            )
        return self


class CommandSpec(BaseModel):
    """Shell-free argv command specification for isolated subprocess execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    argv: tuple[str, ...]
    env_overrides: dict[str, str] = Field(default_factory=dict)
    timeout_seconds: int = Field(default=3600, ge=1)
    resources: ResourceSpec = Field(default_factory=ResourceSpec)

    @field_validator("argv")
    @classmethod
    def _validate_argv(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("CommandSpec.argv must contain at least one token")
        for token in value:
            if not token or "\x00" in token:
                raise ValueError(f"Invalid empty or NUL token in CommandSpec.argv: {token!r}")
        return value


class TaskInputArtifact(BaseModel):
    """Declared input artifact to be staged from ArtifactStore into $SLURM_TMPDIR/in/."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    logical_name: str
    artifact_key: str
    local_filename: str
    expected_sha256: str | None = None

    @field_validator("logical_name")
    @classmethod
    def _validate_logical_name(cls, value: str) -> str:
        return _check_identifier(value, "logical_name")

    @field_validator("artifact_key")
    @classmethod
    def _validate_key(cls, value: str) -> str:
        return _check_artifact_key(value)

    @field_validator("local_filename")
    @classmethod
    def _validate_local_filename(cls, value: str) -> str:
        if not _BASENAME_RE.match(value) or value.startswith(".tmp."):
            raise ValueError(
                f"local_filename must be a safe basename without path separators: {value!r}"
            )
        return value

    @field_validator("expected_sha256")
    @classmethod
    def _validate_expected_sha(cls, value: str | None) -> str | None:
        return _check_sha256(value) if value is not None else None


class TaskOutputArtifact(BaseModel):
    """Published output artifact recorded in TaskResult after atomic stage-out."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    logical_name: str
    artifact_key: str
    sha256: str
    size_bytes: int = Field(ge=0)
    kind: str

    @field_validator("logical_name")
    @classmethod
    def _validate_logical_name(cls, value: str) -> str:
        return _check_identifier(value, "logical_name")

    @field_validator("artifact_key")
    @classmethod
    def _validate_key(cls, value: str) -> str:
        return _check_artifact_key(value)

    @field_validator("sha256")
    @classmethod
    def _validate_sha(cls, value: str) -> str:
        return _check_sha256(value)

    @field_validator("kind")
    @classmethod
    def _validate_kind(cls, value: str) -> str:
        return _check_identifier(value, "kind")


class TaskSpec(BaseModel):
    """Immutable execution contract sent from SlurmEngine to NodeRunner."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    stage: StageName
    engine: str
    param_hash: str
    inputs: tuple[TaskInputArtifact, ...]
    output_prefix: str
    command: CommandSpec
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @field_validator("task_id")
    @classmethod
    def _validate_task_id(cls, value: str) -> str:
        return _check_identifier(value, "task_id")

    @field_validator("engine")
    @classmethod
    def _validate_engine(cls, value: str) -> str:
        return _check_identifier(value, "engine")

    @field_validator("param_hash")
    @classmethod
    def _validate_param_hash(cls, value: str) -> str:
        return _check_sha256(value)

    @field_validator("output_prefix")
    @classmethod
    def _validate_output_prefix(cls, value: str) -> str:
        return _check_artifact_key(value)

    @model_validator(mode="after")
    def _validate_unique_inputs(self) -> "TaskSpec":
        logical_names: set[str] = set()
        local_names: set[str] = set()
        for item in self.inputs:
            if item.logical_name in logical_names:
                raise ValueError(f"Duplicate input logical_name: {item.logical_name!r}")
            if item.local_filename in local_names:
                raise ValueError(f"Duplicate input local_filename: {item.local_filename!r}")
            logical_names.add(item.logical_name)
            local_names.add(item.local_filename)
        return self


class TaskResult(BaseModel):
    """Atomic JSON receipt (`task_result.json`) produced by NodeRunner for the Single-Writer DB."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    stage: StageName
    engine: str
    param_hash: str
    status: TaskStatus
    exit_code: int
    duration_seconds: float = Field(ge=0.0)
    outputs: tuple[TaskOutputArtifact, ...] = ()
    metrics: dict[str, float | int | str | bool] = Field(default_factory=dict)
    error_message: str | None = None
    stdout_log_key: str | None = None
    stderr_log_key: str | None = None

    @field_validator("task_id")
    @classmethod
    def _validate_task_id(cls, value: str) -> str:
        return _check_identifier(value, "task_id")

    @field_validator("engine")
    @classmethod
    def _validate_engine(cls, value: str) -> str:
        return _check_identifier(value, "engine")

    @field_validator("param_hash")
    @classmethod
    def _validate_param_hash(cls, value: str) -> str:
        return _check_sha256(value)

    @field_validator("stdout_log_key", "stderr_log_key")
    @classmethod
    def _validate_log_key(cls, value: str | None) -> str | None:
        return _check_artifact_key(value) if value is not None else None

    @model_validator(mode="after")
    def _validate_status_invariants(self) -> "TaskResult":
        if self.status == "succeeded":
            if self.exit_code != 0:
                raise ValueError(
                    f"TaskResult with status='succeeded' must have exit_code=0, got {self.exit_code}"
                )
            if self.error_message is not None:
                raise ValueError(
                    "TaskResult with status='succeeded' must not carry error_message"
                )
        if self.status == "failed" and (
            self.error_message is None or not self.error_message.strip()
        ):
            raise ValueError("TaskResult with status='failed' must provide non-empty error_message")
        return self


class PreparedReceptor(BaseModel):
    """Canonical convergence DTO for any receptor preparation engine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_name: str
    frame_name: str
    artifact_key: str
    ph: float = Field(ge=0.0, le=14.0)
    environment: Literal["aqueous", "membrane"]
    cofactor_keys: tuple[str, ...] = ()

    @field_validator("artifact_key")
    @classmethod
    def _validate_key(cls, value: str) -> str:
        return _check_artifact_key(value)

    @field_validator("cofactor_keys")
    @classmethod
    def _validate_cofactor_keys(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_check_artifact_key(k) for k in value)


class PreparedLigand(BaseModel):
    """Canonical convergence DTO for any ligand microstate preparation engine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    inchikey: str = Field(min_length=27, max_length=27)
    state_hash: str = Field(min_length=12, max_length=32)
    isomeric_smiles: str = Field(min_length=1)
    formal_charge: int
    artifact_key: str
    state_penalty: float | None = None

    @field_validator("artifact_key")
    @classmethod
    def _validate_key(cls, value: str) -> str:
        return _check_artifact_key(value)


class DockingPoseRecord(BaseModel):
    """Single 3D binding mode scored strictly by physical binding energy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode_index: int = Field(ge=1)
    vina_affinity: float
    insitu_rmsd: float | None = Field(default=None, ge=0.0)
    artifact_key: str

    @field_validator("vina_affinity")
    @classmethod
    def _validate_finite_affinity(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(f"vina_affinity must be finite, got {value!r}")
        return value

    @field_validator("artifact_key")
    @classmethod
    def _validate_key(cls, value: str) -> str:
        return _check_artifact_key(value)


class DockingPoseSet(BaseModel):
    """Canonical convergence DTO for docking engines, enforcing ascending physical energy order."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    receptor_frame_name: str
    substance_inchikey: str = Field(min_length=27, max_length=27)
    engine: str
    param_hash: str
    poses: tuple[DockingPoseRecord, ...]

    @field_validator("param_hash")
    @classmethod
    def _validate_param_hash(cls, value: str) -> str:
        return _check_sha256(value)

    @model_validator(mode="after")
    def _validate_nonempty_and_energy_sorted(self) -> "DockingPoseSet":
        if not self.poses:
            raise ValueError("DockingPoseSet.poses must contain at least one pose")
        affinities = [p.vina_affinity for p in self.poses]
        if affinities != sorted(affinities):
            raise ValueError(
                "DockingPoseSet.poses must be strictly sorted by vina_affinity ascending "
                f"(strongest physical binding energy first), got {affinities}"
            )
        return self


def split_csv_tokens(values: Sequence[str] | str | None) -> list[str]:
    """Splits comma-separated CLI/service tokens into deduplicated non-empty strings."""
    if values is None:
        return []
    raw_items = [values] if isinstance(values, str) else list(values)
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        for part in item.split(","):
            tok = part.strip()
            if tok and tok not in seen:
                seen.add(tok)
                out.append(tok)
    return out
