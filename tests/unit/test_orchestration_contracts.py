"""Combat-grade invariant and registry tests for sbdd.orchestration contracts."""

import math
from pathlib import Path
from typing import Final
from pydantic import BaseModel, ValidationError
import pytest

from sbdd.config import DockingConfig
from sbdd.domain.errors import OrchestrationError, SubprocessExecutionError
from sbdd.orchestration import (
    CommandSpec,
    DockingPoseRecord,
    DockingPoseSet,
    EngineAdapter,
    EngineRegistry,
    PreparedLigand,
    PreparedReceptor,
    ResourceSpec,
    StageName,
    TaskInputArtifact,
    TaskOutputArtifact,
    TaskResult,
    TaskSpec,
)

VALID_SHA256: Final[str] = "a" * 64
VALID_INCHIKEY: Final[str] = "QNAYBMKLOCPYGJ-UWTATZPHSA-N"
STRONG_AFFINITY: Final[float] = -9.8
WEAK_AFFINITY: Final[float] = -6.2
DEFAULT_EXIT_FAIL: Final[int] = 137
EXPECTED_MPS_SHARDS: Final[int] = 4


class _DummyUniDockAdapter(EngineAdapter):
    """Minimal concrete EngineAdapter used strictly to verify registry & ABC contracts."""

    @property
    def stage(self) -> StageName:
        return "docking"

    @property
    def engine_name(self) -> str:
        return "unidock"

    def config_schema(self) -> type[BaseModel]:
        return DockingConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(cpus=4, mem_gb=16, gpu_shards=4, walltime_minutes=120)

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        return CommandSpec(
            argv=(
                "unidock",
                "--receptor",
                str(staged_inputs["receptor"]),
                "--dir",
                str(work_dir),
            ),
            resources=self.default_resources(),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        return {"poses": work_dir / f"{output_prefix}_poses.sdf"}, {"best_affinity": STRONG_AFFINITY}


# ---------------------------------------------------------------------------
# 1. ResourceSpec & CommandSpec invariants
# ---------------------------------------------------------------------------


def test_resource_spec_supports_gpu_or_mps_shards_and_rejects_both() -> None:
    whole_gpu = ResourceSpec(cpus=8, mem_gb=32, gpus=1, partition="urgent")
    assert whole_gpu.gpus == 1
    assert whole_gpu.gpu_shards == 0

    mps_shard = ResourceSpec(cpus=4, mem_gb=16, gpu_shards=4, partition="main")
    assert mps_shard.gpus == 0
    assert mps_shard.gpu_shards == EXPECTED_MPS_SHARDS

    with pytest.raises(ValidationError, match="simultaneously"):
        ResourceSpec(gpus=1, gpu_shards=4)


@pytest.mark.parametrize(
    "bad_argv",
    [
        (),
        ("",),
        ("gmx", "mdrun", "bad\x00arg"),
    ],
)
def test_command_spec_rejects_empty_or_nul_argv(bad_argv: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError):
        CommandSpec(argv=bad_argv)


# ---------------------------------------------------------------------------
# 2. TaskSpec & TaskInputArtifact security & uniqueness invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_local_name",
    [
        "../escape.pdb",
        "subdir/rec.pdb",
        ".tmp.staged.pdb",
        "",
        "space in name.pdb",
    ],
)
def test_task_input_artifact_rejects_unsafe_local_filenames(bad_local_name: str) -> None:
    with pytest.raises(ValidationError):
        TaskInputArtifact(
            logical_name="receptor",
            artifact_key="receptors/GAT1/7SK2.pdb",
            local_filename=bad_local_name,
        )


def test_task_spec_rejects_traversal_keys_and_duplicate_inputs() -> None:
    valid_cmd = CommandSpec(argv=("unidock", "--version"))
    inp1 = TaskInputArtifact(
        logical_name="receptor",
        artifact_key="receptors/GAT1/7SK2.pdb",
        local_filename="7SK2.pdb",
        expected_sha256=VALID_SHA256,
    )
    inp_dup_logical = TaskInputArtifact(
        logical_name="receptor",
        artifact_key="receptors/GAT1/7SK2_alt.pdb",
        local_filename="7SK2_alt.pdb",
    )
    inp_dup_local = TaskInputArtifact(
        logical_name="ligand",
        artifact_key="substances/ab/lig.sdf",
        local_filename="7SK2.pdb",
    )

    with pytest.raises(ValidationError, match="Duplicate input logical_name"):
        TaskSpec(
            task_id="dock_001",
            stage="docking",
            engine="unidock",
            param_hash=VALID_SHA256,
            inputs=(inp1, inp_dup_logical),
            output_prefix="docking/GAT1/run_01",
            command=valid_cmd,
        )

    with pytest.raises(ValidationError, match="Duplicate input local_filename"):
        TaskSpec(
            task_id="dock_001",
            stage="docking",
            engine="unidock",
            param_hash=VALID_SHA256,
            inputs=(inp1, inp_dup_local),
            output_prefix="docking/GAT1/run_01",
            command=valid_cmd,
        )

    with pytest.raises(ValidationError):
        TaskSpec(
            task_id="dock_001",
            stage="docking",
            engine="unidock",
            param_hash=VALID_SHA256,
            inputs=(inp1,),
            output_prefix="../escape",
            command=valid_cmd,
        )


# ---------------------------------------------------------------------------
# 3. TaskResult JSON receipt roundtrip & status/exit_code fail-fast contracts
# ---------------------------------------------------------------------------


def test_task_result_json_roundtrip_and_status_invariants() -> None:
    out_art = TaskOutputArtifact(
        logical_name="poses",
        artifact_key="docking/GAT1/run_01/poses.sdf",
        sha256=VALID_SHA256,
        size_bytes=2048,
        kind="sdf",
    )
    result = TaskResult(
        task_id="dock_001",
        stage="docking",
        engine="unidock",
        param_hash=VALID_SHA256,
        status="succeeded",
        exit_code=0,
        duration_seconds=12.4,
        outputs=(out_art,),
        metrics={"best_affinity": STRONG_AFFINITY},
    )
    restored = TaskResult.model_validate_json(result.model_dump_json())
    assert restored == result

    with pytest.raises(ValidationError, match="exit_code=0"):
        TaskResult(
            task_id="dock_001",
            stage="docking",
            engine="unidock",
            param_hash=VALID_SHA256,
            status="succeeded",
            exit_code=1,
            duration_seconds=1.0,
        )

    with pytest.raises(ValidationError, match="must provide non-empty error_message"):
        TaskResult(
            task_id="dock_001",
            stage="docking",
            engine="unidock",
            param_hash=VALID_SHA256,
            status="failed",
            exit_code=DEFAULT_EXIT_FAIL,
            duration_seconds=1.0,
        )


# ---------------------------------------------------------------------------
# 4. Canonical Stage DTOs (PreparedReceptor, PreparedLigand, DockingPoseSet)
# ---------------------------------------------------------------------------


def test_canonical_stage_dtos_and_physical_energy_sorting_invariant() -> None:
    rec = PreparedReceptor(
        target_name="GAT1",
        frame_name="GAT1_7SK2_clean",
        artifact_key="receptors/GAT1/7SK2_clean.pdb",
        ph=7.4,
        environment="membrane",
        cofactor_keys=("cofactors/GAT1/na1.pdb", "cofactors/GAT1/cl1.pdb"),
    )
    assert rec.environment == "membrane"

    lig = PreparedLigand(
        inchikey=VALID_INCHIKEY,
        state_hash="a1b2c3d4e5f6",
        isomeric_smiles="C[C@@H](N)C(=O)O",
        formal_charge=0,
        artifact_key="substances/qn/ala.sdf",
        state_penalty=0.0,
    )
    assert lig.formal_charge == 0

    p_strong = DockingPoseRecord(
        mode_index=1,
        vina_affinity=STRONG_AFFINITY,
        insitu_rmsd=0.72,
        artifact_key="docking/GAT1/m1.sdf",
    )
    p_weak = DockingPoseRecord(
        mode_index=2,
        vina_affinity=WEAK_AFFINITY,
        artifact_key="docking/GAT1/m2.sdf",
    )
    pose_set = DockingPoseSet(
        receptor_frame_name="GAT1_7SK2_clean",
        substance_inchikey=VALID_INCHIKEY,
        engine="unidock",
        param_hash=VALID_SHA256,
        poses=(p_strong, p_weak),
    )
    assert pose_set.poses[0].vina_affinity == STRONG_AFFINITY

    # Unsorted physical energies MUST fail-fast
    with pytest.raises(ValidationError, match="strictly sorted by vina_affinity ascending"):
        DockingPoseSet(
            receptor_frame_name="GAT1_7SK2_clean",
            substance_inchikey=VALID_INCHIKEY,
            engine="unidock",
            param_hash=VALID_SHA256,
            poses=(p_weak, p_strong),
        )

    # NaN / Inf affinity MUST fail-fast
    with pytest.raises(ValidationError, match="finite"):
        DockingPoseRecord(
            mode_index=1,
            vina_affinity=math.inf,
            artifact_key="docking/GAT1/nan.sdf",
        )


# ---------------------------------------------------------------------------
# 5. EngineRegistry & SubprocessExecutionError contracts
# ---------------------------------------------------------------------------


def test_engine_registry_lifecycle_and_fail_fast_guards(tmp_path: Path) -> None:
    registry = EngineRegistry()
    adapter = _DummyUniDockAdapter()
    assert isinstance(adapter, EngineAdapter)

    registry.register(adapter)
    assert registry.has("docking", "unidock") is True
    assert registry.get("docking", "unidock") is adapter
    assert registry.list_engines() == [("docking", "unidock")]
    assert registry.list_engines(stage="docking") == [("docking", "unidock")]
    assert registry.list_engines(stage="md_run") == []

    cmd = adapter.build_command(
        {"receptor": tmp_path / "7SK2.pdb"}, tmp_path / "work", DockingConfig()
    )
    assert cmd.argv[0] == "unidock"

    with pytest.raises(OrchestrationError, match="already registered"):
        registry.register(adapter)

    with pytest.raises(OrchestrationError, match="No engine adapter registered"):
        registry.get("docking", "smina")

    err = SubprocessExecutionError(
        "OOM killed",
        argv=("gmx", "mdrun"),
        returncode=DEFAULT_EXIT_FAIL,
        stderr_tail="Killed",
    )
    assert err.returncode == DEFAULT_EXIT_FAIL
    assert err.argv == ("gmx", "mdrun")
    assert err.stderr_tail == "Killed"
