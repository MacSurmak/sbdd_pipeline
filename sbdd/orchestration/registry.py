"""Plug-and-play EngineAdapter ABC and stateless EngineRegistry for SBDD v2."""

from abc import ABC, abstractmethod
from pathlib import Path
from pydantic import BaseModel

from sbdd.domain.errors import OrchestrationError
from sbdd.orchestration.contracts import CommandSpec, ResourceSpec, StageName


class EngineAdapter(ABC):
    """
    Universal plug-and-play contract for scientific compute engines (Uni-Dock,
    GROMACS, AMBER, Schrödinger Prep, OpenBabel/PDBFixer, MM-PBSA, etc.).
    """

    @property
    @abstractmethod
    def stage(self) -> StageName:
        """Pipeline stage handled by this engine adapter."""

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """Unique lowercase identifier for this engine within its stage."""

    @abstractmethod
    def config_schema(self) -> type[BaseModel]:
        """Returns the Pydantic v2 config model class used for validation and param_hash."""

    @abstractmethod
    def default_resources(self) -> ResourceSpec:
        """Returns default Slurm resource requirements (CPUs, RAM, GPU/shards, walltime)."""

    @abstractmethod
    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        """Builds a shell-free CommandSpec operating strictly inside local `$SLURM_TMPDIR/work`."""

    @abstractmethod
    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        """
        Validates raw engine outputs inside `work_dir` and returns:
        `(logical_name -> local_output_path, scalar_metrics)`.
        """


class EngineRegistry:
    """Explicit dependency-injected registry mapping `(stage, engine_name)` -> `EngineAdapter`."""

    def __init__(self) -> None:
        self._adapters: dict[tuple[StageName, str], EngineAdapter] = {}

    def register(self, adapter: EngineAdapter) -> None:
        """Registers an EngineAdapter, failing fast on duplicate `(stage, engine_name)`."""
        key: tuple[StageName, str] = (adapter.stage, adapter.engine_name)
        if key in self._adapters:
            raise OrchestrationError(
                f"Engine adapter already registered for stage={adapter.stage!r}, "
                f"engine={adapter.engine_name!r}"
            )
        self._adapters[key] = adapter

    def has(self, stage: StageName, engine_name: str) -> bool:
        """Returns True if an adapter is registered for `(stage, engine_name)`."""
        return (stage, engine_name) in self._adapters

    def get(self, stage: StageName, engine_name: str) -> EngineAdapter:
        """Fetches the registered adapter or raises OrchestrationError listing valid choices."""
        key: tuple[StageName, str] = (stage, engine_name)
        if key not in self._adapters:
            available = sorted(
                eng for (stg, eng) in self._adapters if stg == stage
            )
            raise OrchestrationError(
                f"No engine adapter registered for stage={stage!r}, engine={engine_name!r}; "
                f"available for stage={stage!r}: {available}"
            )
        return self._adapters[key]

    def list_engines(self, *, stage: StageName | None = None) -> list[tuple[StageName, str]]:
        """Returns sorted `(stage, engine_name)` pairs, optionally filtered by `stage`."""
        pairs = [
            key
            for key in self._adapters
            if stage is None or key[0] == stage
        ]
        pairs.sort()
        return pairs


def require_input_path(staged_inputs: dict[str, Path], key: str, engine: str) -> Path:
    """Fetches a required staged input path or raises OrchestrationError."""
    if key not in staged_inputs:
        raise OrchestrationError(
            f"Engine {engine!r} missing required staged input {key!r}; "
            f"available: {sorted(staged_inputs)}"
        )
    return staged_inputs[key]


def require_output_file(work_dir: Path, rel_name: str, engine: str) -> Path:
    """Verifies a required non-empty output file inside `work_dir` or raises OrchestrationError."""
    candidate = (work_dir / rel_name).resolve()
    if not candidate.is_file() or candidate.stat().st_size == 0:
        raise OrchestrationError(
            f"Engine {engine!r} failed to produce required non-empty output {rel_name!r} in {work_dir}."
        )
    return candidate
