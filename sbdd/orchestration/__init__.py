"""Orchestration layer: canonical stage contracts, engine registry, and 3-phase NodeRunner."""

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
from sbdd.orchestration.registry import EngineAdapter, EngineRegistry
from sbdd.orchestration.runner import (
    NodeRunner,
    OutputCollector,
    ProcessResult,
    ProcessRunner,
    resolve_binary,
    resolve_node_scratch_dir,
)

__all__ = [
    "CommandSpec",
    "DockingPoseRecord",
    "DockingPoseSet",
    "EngineAdapter",
    "EngineRegistry",
    "NodeRunner",
    "OutputCollector",
    "PartitionName",
    "PreparedLigand",
    "PreparedReceptor",
    "ProcessResult",
    "ProcessRunner",
    "ResourceSpec",
    "StageName",
    "TaskInputArtifact",
    "TaskOutputArtifact",
    "TaskResult",
    "TaskSpec",
    "TaskStatus",
    "resolve_binary",
    "resolve_node_scratch_dir",
]
