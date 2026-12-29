"""System-level infrastructure configuration schema (/etc/sbdd/pipeline.yaml)."""

from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StorageConfig(BaseModel):
    """Artifact storage backend configuration (NFS today, S3/RustFS tomorrow)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: Literal["nfs", "s3"] = "nfs"
    nfs_root: Path | None = None
    s3_endpoint: str | None = None
    s3_bucket: str | None = None

    @model_validator(mode="after")
    def _validate_backend_requirements(self) -> "StorageConfig":
        if self.backend == "nfs":
            if self.nfs_root is None:
                raise ValueError("nfs_root is required when storage.backend is 'nfs'")
            if not self.nfs_root.is_absolute():
                raise ValueError(
                    f"storage.nfs_root must be an absolute path, got: {self.nfs_root}"
                )
        elif self.backend == "s3":
            if not self.s3_endpoint or not self.s3_endpoint.strip():
                raise ValueError("s3_endpoint is required when storage.backend is 's3'")
            if not self.s3_bucket or not self.s3_bucket.strip():
                raise ValueError("s3_bucket is required when storage.backend is 's3'")
        return self


class SlurmClusterConfig(BaseModel):
    """Cluster Slurm scheduling defaults and node-local scratch policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    partition: str = Field(min_length=1)
    default_qos: str | None = None
    gres_gpu: str = Field(default="gpu:1", min_length=1)
    gpu_shards: int = Field(default=12, ge=1, le=128)
    max_concurrent_jobs: int = Field(default=8, ge=1)
    tmpdir_env_var: str = Field(default="SLURM_TMPDIR", min_length=1)
    worker_log_dir: Path = Field(default=Path("/tmp"))

    @field_validator("worker_log_dir")
    @classmethod
    def _validate_worker_log_dir(cls, value: Path) -> Path:
        if not value.is_absolute():
            raise ValueError(
                f"slurm.worker_log_dir must be an absolute worker-local path, got: {value}"
            )
        return value


class ToolRuntimeConfig(BaseModel):
    """External computational chemistry binaries and container images."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schrodinger_bin: str = Field(default="/opt/containers/bin/schrodinger", min_length=1)
    schrodinger_sif: Path | None = None
    schrodinger_bind_paths: tuple[Path, ...] = ()
    immers_bin: str = Field(default="/opt/containers/bin/immers", min_length=1)
    gromacs_bin: str = Field(default="gmx", min_length=1)
    gmx_mmpbsa_bin: str = Field(default="gmx_MMPBSA", min_length=1)
    mpirun_bin: str = Field(default="mpirun", min_length=1)
    unidock_bin: str = Field(default="unidock", min_length=1)
    orca_bin: str = Field(default="/opt/containers/bin/orca", min_length=1)
    amber_home: Path | None = None
    conda_env: str = Field(default="sbdd_env", min_length=1)


class PipelineConfig(BaseModel):
    """Top-level infrastructure configuration for a deployment cluster."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[2] = 2
    cluster_name: str = Field(min_length=1)
    storage: StorageConfig
    slurm: SlurmClusterConfig
    tools: ToolRuntimeConfig = Field(default_factory=ToolRuntimeConfig)
