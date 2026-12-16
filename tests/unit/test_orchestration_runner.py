"""Combat-grade unit & integration tests for ProcessRunner and 3-phase NodeRunner."""

from pathlib import Path
import stat
import sys
from typing import Final
import pytest

from sbdd.domain.errors import (
    ArtifactIntegrityError,
    OrchestrationError,
    SubprocessExecutionError,
)
from sbdd.orchestration import (
    CommandSpec,
    NodeRunner,
    ProcessRunner,
    TaskInputArtifact,
    TaskResult,
    TaskSpec,
    resolve_binary,
    resolve_node_scratch_dir,
)
from sbdd.storage import NfsArtifactStore

PARAM_HASH: Final[str] = "b" * 64
FAIL_EXIT_CODE: Final[int] = 42
TIMEOUT_EXIT_CODE: Final[int] = -1
EXPECTED_BEST_SCORE: Final[float] = -9.4


# ---------------------------------------------------------------------------
# 1. Scratch & binary resolution contracts
# ---------------------------------------------------------------------------


def test_resolve_node_scratch_dir_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slurm_dir = tmp_path / "slurm_tmp"
    explicit_dir = tmp_path / "explicit_tmp"

    monkeypatch.setenv("SLURM_TMPDIR", str(slurm_dir))
    assert resolve_node_scratch_dir() == slurm_dir.resolve()
    assert slurm_dir.is_dir()

    assert resolve_node_scratch_dir(explicit_scratch=explicit_dir) == explicit_dir.resolve()
    assert explicit_dir.is_dir()


def test_resolve_binary_from_path_containers_dir_and_fail_fast(tmp_path: Path) -> None:
    found_py = resolve_binary(Path(sys.executable).name)
    assert found_py.exists()

    cbin = tmp_path / "containers_bin"
    cbin.mkdir()
    wrapper = cbin / "fake_unidock_wrapper"
    wrapper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)

    assert resolve_binary("fake_unidock_wrapper", containers_bin_dir=cbin) == wrapper.resolve()

    with pytest.raises(OrchestrationError, match="Required executable"):
        resolve_binary("definitely_nonexistent_sbdd_bin_xyz", containers_bin_dir=cbin)


# ---------------------------------------------------------------------------
# 2. ProcessRunner isolation, error propagation & timeout handling
# ---------------------------------------------------------------------------


def test_process_runner_success_nonzero_timeout_and_missing_binary(tmp_path: Path) -> None:
    runner = ProcessRunner()

    ok_cmd = CommandSpec(
        argv=(
            sys.executable,
            "-c",
            "import os; print(os.environ['SBDD_TEST_VAR'])",
        ),
        env_overrides={"SBDD_TEST_VAR": "HELLO_V2"},
        timeout_seconds=10,
    )
    res = runner.run(ok_cmd, cwd=tmp_path)
    assert res.returncode == 0
    assert res.stdout.strip() == "HELLO_V2"
    assert res.duration_seconds >= 0.0

    fail_cmd = CommandSpec(
        argv=(
            sys.executable,
            "-c",
            f"import sys; sys.stderr.write('BOOM_ERR'); sys.exit({FAIL_EXIT_CODE})",
        ),
        timeout_seconds=10,
    )
    with pytest.raises(SubprocessExecutionError) as exc_info:
        runner.run(fail_cmd, cwd=tmp_path)
    assert exc_info.value.returncode == FAIL_EXIT_CODE
    assert "BOOM_ERR" in exc_info.value.stderr_tail

    slow_cmd = CommandSpec(
        argv=(sys.executable, "-c", "import time; time.sleep(5)"),
        timeout_seconds=1,
    )
    with pytest.raises(SubprocessExecutionError, match="timed out") as timeout_info:
        runner.run(slow_cmd, cwd=tmp_path)
    assert timeout_info.value.returncode == TIMEOUT_EXIT_CODE

    missing_cmd = CommandSpec(argv=("no_such_binary_sbdd_999",), timeout_seconds=5)
    with pytest.raises(SubprocessExecutionError, match="Failed to launch"):
        runner.run(missing_cmd, cwd=tmp_path)


# ---------------------------------------------------------------------------
# 3. NodeRunner 3-phase $SLURM_TMPDIR execution: happy path, failure & bitrot
# ---------------------------------------------------------------------------


def test_node_runner_three_phase_happy_path_and_scratch_cleanup(tmp_path: Path) -> None:
    (tmp_path / "shared_store").mkdir(exist_ok=True)
    store = NfsArtifactStore(tmp_path / "shared_store")
    scratch_root = tmp_path / "node_scratch"
    in_ref = store.put_bytes("substances/ab/lig.sdf", b"MOLECULE_3D_DATA")

    script = (
        "import os; from pathlib import Path; "
        "src = Path(os.environ['SBDD_IN_DIR']) / 'lig.sdf'; "
        "dst = Path(os.environ['SBDD_WORK_DIR']) / 'poses.sdf'; "
        "dst.write_bytes(src.read_bytes() + b'_DOCKED')"
    )
    spec = TaskSpec(
        task_id="dock_gat1_001",
        stage="docking",
        engine="unidock",
        param_hash=PARAM_HASH,
        inputs=(
            TaskInputArtifact(
                logical_name="ligand",
                artifact_key=in_ref.key,
                local_filename="lig.sdf",
                expected_sha256=in_ref.sha256,
            ),
        ),
        output_prefix="docking/GAT1/run_01",
        command=CommandSpec(argv=(sys.executable, "-c", script), timeout_seconds=15),
    )

    def _collect(
        work_dir: Path,
    ) -> tuple[dict[str, tuple[Path, str]], dict[str, float | int | str | bool]]:
        return (
            {"poses": (work_dir / "poses.sdf", "sdf")},
            {"best_affinity": EXPECTED_BEST_SCORE},
        )

    runner = NodeRunner(store, scratch_root=scratch_root)
    result = runner.execute_task(spec, collect_outputs=_collect)

    assert result.status == "succeeded"
    assert result.exit_code == 0
    assert len(result.outputs) == 1
    assert result.outputs[0].artifact_key == "docking/GAT1/run_01/poses.sdf"
    assert result.metrics["best_affinity"] == EXPECTED_BEST_SCORE

    assert store.read_bytes("docking/GAT1/run_01/poses.sdf") == b"MOLECULE_3D_DATA_DOCKED"
    receipt_raw = store.read_bytes("docking/GAT1/run_01/dock_gat1_001_result.json").decode(
        "utf-8"
    )
    assert TaskResult.model_validate_json(receipt_raw) == result
    assert list(scratch_root.iterdir()) == []


def test_node_runner_publishes_failure_receipt_re_raises_and_cleans_scratch(
    tmp_path: Path,
) -> None:
    (tmp_path / "shared_store").mkdir(exist_ok=True)
    store = NfsArtifactStore(tmp_path / "shared_store")
    scratch_root = tmp_path / "node_scratch"

    crash_script = (
        "import os, sys; from pathlib import Path; "
        "(Path(os.environ['SBDD_WORK_DIR']) / 'partial.sdf').write_bytes(b'GARBAGE'); "
        f"sys.stderr.write('CUDA_OOM'); sys.exit({FAIL_EXIT_CODE})"
    )
    spec = TaskSpec(
        task_id="dock_fail_002",
        stage="docking",
        engine="unidock",
        param_hash=PARAM_HASH,
        inputs=(),
        output_prefix="docking/GAT1/run_02",
        command=CommandSpec(argv=(sys.executable, "-c", crash_script), timeout_seconds=15),
    )

    def _collect(
        work_dir: Path,
    ) -> tuple[dict[str, tuple[Path, str]], dict[str, float | int | str | bool]]:
        return ({"poses": (work_dir / "partial.sdf", "sdf")}, {})

    runner = NodeRunner(store, scratch_root=scratch_root)
    with pytest.raises(SubprocessExecutionError) as exc_info:
        runner.execute_task(spec, collect_outputs=_collect)
    assert exc_info.value.returncode == FAIL_EXIT_CODE

    # Partial output MUST NOT be published; failure receipt JSON MUST be recorded
    assert store.exists("docking/GAT1/run_02/partial.sdf") is False
    receipt_raw = store.read_bytes("docking/GAT1/run_02/dock_fail_002_result.json").decode(
        "utf-8"
    )
    failed_res = TaskResult.model_validate_json(receipt_raw)
    assert failed_res.status == "failed"
    assert failed_res.exit_code == FAIL_EXIT_CODE
    assert failed_res.error_message is not None and "CUDA_OOM" in failed_res.error_message
    assert list(scratch_root.iterdir()) == []


def test_node_runner_blocks_bitrot_input_and_collector_path_escape(tmp_path: Path) -> None:
    (tmp_path / "shared_store").mkdir(exist_ok=True)
    store = NfsArtifactStore(tmp_path / "shared_store")
    scratch_root = tmp_path / "node_scratch"
    in_ref = store.put_bytes("receptors/GAT1/7SK2.pdb", b"ORIGINAL_PDB")

    (store.root_dir / in_ref.key).write_bytes(b"CORRUPTED_PDB")

    spec_bitrot = TaskSpec(
        task_id="dock_bitrot_003",
        stage="docking",
        engine="unidock",
        param_hash=PARAM_HASH,
        inputs=(
            TaskInputArtifact(
                logical_name="receptor",
                artifact_key=in_ref.key,
                local_filename="7SK2.pdb",
                expected_sha256=in_ref.sha256,
            ),
        ),
        output_prefix="docking/GAT1/run_03",
        command=CommandSpec(argv=(sys.executable, "-c", "print('should_not_run')")),
    )

    def _empty_collect(
        _work_dir: Path,
    ) -> tuple[dict[str, tuple[Path, str]], dict[str, float | int | str | bool]]:
        return ({}, {})

    runner = NodeRunner(store, scratch_root=scratch_root)
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        runner.execute_task(spec_bitrot, collect_outputs=_empty_collect)
    receipt_bitrot = TaskResult.model_validate_json(
        store.read_bytes("docking/GAT1/run_03/dock_bitrot_003_result.json").decode("utf-8")
    )
    assert receipt_bitrot.status == "failed"
    assert list(scratch_root.iterdir()) == []

    outside_secret = tmp_path / "outside_host_file.txt"
    outside_secret.write_text("SECRET", encoding="utf-8")
    spec_escape = TaskSpec(
        task_id="dock_escape_004",
        stage="docking",
        engine="unidock",
        param_hash=PARAM_HASH,
        inputs=(),
        output_prefix="docking/GAT1/run_04",
        command=CommandSpec(argv=(sys.executable, "-c", "pass")),
    )

    def _malicious_collect(
        _work_dir: Path,
    ) -> tuple[dict[str, tuple[Path, str]], dict[str, float | int | str | bool]]:
        return ({"leaked": (outside_secret, "txt")}, {})

    with pytest.raises(OrchestrationError, match="escapes work_dir"):
        runner.execute_task(spec_escape, collect_outputs=_malicious_collect)
    assert store.exists("docking/GAT1/run_04/outside_host_file.txt") is False
    assert list(scratch_root.iterdir()) == []
