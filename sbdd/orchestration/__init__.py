"""Orchestration layer: contracts, engine registry, NodeRunner, SlurmEngine, worker, and reconcile."""

from sbdd.orchestration.contracts import (
    CommandSpec,
    DockingPoseRecord,
    DockingPoseSet,
    PartitionName,
    PreparedLigand,
    PreparedReceptor,
    ResourceSpec,
    StageName,
    TaskInputArtifact,
    TaskOutputArtifact,
    TaskResult,
    TaskSpec,
    TaskStatus,
)
from sbdd.orchestration.reconcile import (
    DockingDeltaPlan,
    PlannedMdChunk,
    ReconcileSummary,
    compute_docking_delta,
    compute_missing_md_chunks,
    reconcile_receipts,
)
from sbdd.orchestration.registry import EngineAdapter, EngineRegistry
from sbdd.orchestration.runner import (
    NodeRunner,
    OutputCollector,
    ProcessResult,
    ProcessRunner,
    resolve_binary,
    resolve_node_scratch_dir,
)
from sbdd.orchestration.slurm import (
    SlurmEngine,
    SlurmJobSubmission,
    build_sbatch_argv,
    build_sbatch_script,
    format_slurm_walltime,
)
from sbdd.orchestration.worker import execute_registered_task, run_worker_spec_file

__all__ = [
    "CommandSpec",
    "DockingDeltaPlan",
    "DockingPoseRecord",
    "DockingPoseSet",
    "EngineAdapter",
    "EngineRegistry",
    "NodeRunner",
    "OutputCollector",
    "PartitionName",
    "PlannedMdChunk",
    "PreparedLigand",
    "PreparedReceptor",
    "ProcessResult",
    "ProcessRunner",
    "ReconcileSummary",
    "ResourceSpec",
    "SlurmEngine",
    "SlurmJobSubmission",
    "StageName",
    "TaskInputArtifact",
    "TaskOutputArtifact",
    "TaskResult",
    "TaskSpec",
    "TaskStatus",
    "build_sbatch_argv",
    "build_sbatch_script",
    "compute_docking_delta",
    "compute_missing_md_chunks",
    "execute_registered_task",
    "format_slurm_walltime",
    "reconcile_receipts",
    "resolve_binary",
    "resolve_node_scratch_dir",
    "run_worker_spec_file",
]
