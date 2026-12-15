"""Orchestration layer: contracts, engine registry, NodeRunner, SlurmEngine, and reconciliation."""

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
    format_slurm_walltime,
)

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
    "compute_docking_delta",
    "compute_missing_md_chunks",
    "format_slurm_walltime",
    "reconcile_receipts",
    "resolve_binary",
    "resolve_node_scratch_dir",
]
