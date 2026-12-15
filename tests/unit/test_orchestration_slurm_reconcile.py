"""Combat-grade tests for SlurmEngine, cache delta planners, and Branch-Isolated reconcile."""

import hashlib
from pathlib import Path
import stat
from typing import Final
import pytest
from sqlalchemy import select

from sbdd.db import (
    Artifact,
    DockingPose,
    MdSystem,
    ReceptorFrame,
    Substance,
    Target,
    TrajectoryChunk,
    init_project_db,
    register_artifact,
    session_scope,
)
from sbdd.domain.errors import OrchestrationError
from sbdd.orchestration import (
    CommandSpec,
    ResourceSpec,
    SlurmEngine,
    TaskOutputArtifact,
    TaskResult,
    TaskSpec,
    build_sbatch_argv,
    compute_docking_delta,
    compute_missing_md_chunks,
    format_slurm_walltime,
    reconcile_receipts,
)
from sbdd.storage import ArtifactRef, NfsArtifactStore

PARAM_HASH: Final[str] = "c" * 64
EXPECTED_DYNAMIC_CHUNK_COUNT: Final[int] = 25
EXPECTED_REMAINING_CHUNKS: Final[int] = 23
FIRST_CHUNK_AFTER_2: Final[int] = 3
EXPECTED_FINAL_NS: Final[float] = 500.0
EXPECTED_CHAIN_LEN: Final[int] = 3


def _make_executable_script(path: Path, body: str) -> Path:
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _make_task_spec(task_id: str, *, resources: ResourceSpec) -> TaskSpec:
    return TaskSpec(
        task_id=task_id,
        stage="md_run",
        engine="gromacs",
        param_hash=PARAM_HASH,
        inputs=(),
        output_prefix=f"md/GAT1/{task_id}",
        command=CommandSpec(argv=("gmx", "mdrun"), resources=resources),
    )


# ---------------------------------------------------------------------------
# 1. Walltime formatting & sbatch argv generation (GPU, MPS shard, afterok)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("minutes", "expected"),
    [
        (45, "00:45:00"),
        (120, "02:00:00"),
        (1500, "1-01:00:00"),
        (10080, "7-00:00:00"),
    ],
)
def test_format_slurm_walltime_cases(minutes: int, expected: str) -> None:
    assert format_slurm_walltime(minutes) == expected


def test_build_sbatch_argv_gpu_mps_shard_requeue_and_afterok(tmp_path: Path) -> None:
    spec_mps = _make_task_spec(
        "chunk_003",
        resources=ResourceSpec(
            cpus=8,
            mem_gb=24,
            gpu_shards=4,
            walltime_minutes=240,
            partition="main",
            requeue=True,
        ),
    )
    argv = build_sbatch_argv(
        spec_mps,
        worker_argv=("python3", "-m", "sbdd.worker"),
        log_dir=tmp_path / "logs",
        afterok_job_ids=("1001", "1002"),
    )
    assert "--parsable" in argv
    assert "--requeue" in argv
    assert "--gres=shard:4" in argv
    assert "--partition=main" in argv
    assert "--dependency=afterok:1001:1002" in argv
    assert argv[-3:] == ("python3", "-m", "sbdd.worker")

    with pytest.raises(OrchestrationError, match="Invalid Slurm dependency"):
        build_sbatch_argv(
            spec_mps,
            worker_argv=("echo", "ok"),
            log_dir=tmp_path,
            afterok_job_ids=("not_a_number",),
        )


# ---------------------------------------------------------------------------
# 2. SlurmEngine submit_chain (--dependency=afterok), squeue & scancel
# ---------------------------------------------------------------------------


def test_slurm_engine_submit_chain_squeue_and_scancel_with_mock_binaries(
    tmp_path: Path,
) -> None:
    counter_file = tmp_path / "job_counter.txt"
    counter_file.write_text("1000\n", encoding="utf-8")
    argv_log = tmp_path / "sbatch_calls.log"
    cancel_log = tmp_path / "scancel_calls.log"

    fake_sbatch = _make_executable_script(
        tmp_path / "fake_sbatch",
        f'echo "$@" >> "{argv_log}"\n'
        f'n=$(cat "{counter_file}")\n'
        f"n=$((n + 1))\n"
        f'echo "$n" > "{counter_file}"\n'
        'echo "${n};labcluster"',
    )
    fake_squeue = _make_executable_script(
        tmp_path / "fake_squeue",
        'printf "1001\\n1003\\n"',
    )
    fake_scancel = _make_executable_script(
        tmp_path / "fake_scancel",
        f'echo "$@" >> "{cancel_log}"',
    )

    engine = SlurmEngine(
        sbatch_bin=str(fake_sbatch),
        squeue_bin=str(fake_squeue),
        scancel_bin=str(fake_scancel),
    )
    specs = [
        _make_task_spec(f"chunk_{i:03d}", resources=ResourceSpec(gpus=1))
        for i in range(1, EXPECTED_CHAIN_LEN + 1)
    ]
    subs = engine.submit_chain(
        specs,
        worker_argv_factory=lambda s: ("python3", "run.py", s.task_id),
        log_dir=tmp_path / "slurm_logs",
    )

    assert len(subs) == EXPECTED_CHAIN_LEN
    assert [s.slurm_job_id for s in subs] == ["1001", "1002", "1003"]
    assert subs[0].dependency_job_ids == ()
    assert subs[1].dependency_job_ids == ("1001",)
    assert subs[2].dependency_job_ids == ("1002",)

    recorded = argv_log.read_text(encoding="utf-8").splitlines()
    assert "--dependency=afterok:1001" in recorded[1]
    assert "--dependency=afterok:1002" in recorded[2]

    active = engine.query_active_job_ids(["1001", "1002", "1003"], cwd=tmp_path)
    assert active == {"1001", "1003"}

    engine.cancel_jobs(["1001", "1003"], cwd=tmp_path)
    assert cancel_log.read_text(encoding="utf-8").strip() == "1001 1003"


# ---------------------------------------------------------------------------
# 3. 3NF Cache Delta Planners (Docking Delta + Unbounded Dynamic MD Chunks)
# ---------------------------------------------------------------------------


def test_docking_delta_and_unbounded_dynamic_md_chunk_planner(tmp_path: Path) -> None:
    engine, factory = init_project_db(tmp_path / "sbdd_state.db", create_if_missing=True)
    try:
        with session_scope(factory) as s:
            for key in ("receptors/f1.pdb", "docking/p1.sdf", "md/c1.xtc", "md/c2.xtc"):
                register_artifact(
                    s,
                    ArtifactRef(
                        key=key,
                        sha256=hashlib.sha256(key.encode("utf-8")).hexdigest(),
                        size_bytes=32,
                    ),
                    kind="file",
                )
            target = Target(name="GAT1")
            s.add(target)
            s.flush()
            frame = ReceptorFrame(
                target_id=target.id, name="f1", artifact_key="receptors/f1.pdb"
            )
            sub1 = Substance(
                inchikey="AAAAAAAAAAAAAAAAAAAAAAAAAA1",
                smiles="C",
                name="Methane",
                res_name="MET",
            )
            sub2 = Substance(
                inchikey="BBBBBBBBBBBBBBBBBBBBBBBBBB2",
                smiles="CC",
                name="Ethane",
                res_name="ETH",
            )
            s.add_all([frame, sub1, sub2])
            s.flush()

            # Only sub1 is cached for PARAM_HASH
            s.add(
                DockingPose(
                    receptor_frame_id=frame.id,
                    substance_id=sub1.id,
                    engine="unidock",
                    param_hash=PARAM_HASH,
                    mode_index=1,
                    vina_affinity=-8.5,
                    artifact_key="docking/p1.sdf",
                )
            )
            md_sys = MdSystem(
                target_id=target.id,
                receptor_frame_id=frame.id,
                name="GAT1_500ns",
                membrane=True,
            )
            s.add(md_sys)
            s.flush()

            # 2 chunks (40 ns) already completed out of 500 ns (25 chunks total -> >20 Nextflow limit!)
            for idx in (1, 2):
                s.add(
                    TrajectoryChunk(
                        md_system_id=md_sys.id,
                        replicate=1,
                        chunk_index=idx,
                        start_ns=(idx - 1) * 20.0,
                        end_ns=idx * 20.0,
                        status="done",
                        xtc_artifact_key=f"md/c{idx}.xtc",
                    )
                )
            s.flush()

            delta = compute_docking_delta(
                s,
                receptor_frame_id=frame.id,
                engine="unidock",
                param_hash=PARAM_HASH,
                requested_substance_ids=[sub1.id, sub2.id],
            )
            assert delta.cached_substance_ids == (sub1.id,)
            assert delta.missing_substance_ids == (sub2.id,)

            chunks_r1 = compute_missing_md_chunks(
                s,
                md_system_id=md_sys.id,
                replicate=1,
                target_total_ns=EXPECTED_FINAL_NS,
                chunk_ns=20.0,
            )
            assert len(chunks_r1) == EXPECTED_REMAINING_CHUNKS
            assert chunks_r1[0].chunk_index == FIRST_CHUNK_AFTER_2
            assert chunks_r1[-1].chunk_index == EXPECTED_DYNAMIC_CHUNK_COUNT
            assert chunks_r1[-1].end_ns == EXPECTED_FINAL_NS

            # Fresh replicate 2 needs all 25 chunks
            chunks_r2 = compute_missing_md_chunks(
                s,
                md_system_id=md_sys.id,
                replicate=2,
                target_total_ns=EXPECTED_FINAL_NS,
                chunk_ns=20.0,
            )
            assert len(chunks_r2) == EXPECTED_DYNAMIC_CHUNK_COUNT
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 4. Single-Writer reconcile_receipts (Branch-Isolated Failure + Idempotency)
# ---------------------------------------------------------------------------


def test_reconcile_receipts_branch_isolated_failure_and_idempotent_commit(
    tmp_path: Path,
) -> None:
    store = NfsArtifactStore(tmp_path / "shared_store")
    pose_ref = store.put_bytes("docking/GAT1/t1/poses.sdf", b"VALID_POSE_SDF")

    res_ok = TaskResult(
        task_id="t1_ok",
        stage="docking",
        engine="unidock",
        param_hash=PARAM_HASH,
        status="succeeded",
        exit_code=0,
        duration_seconds=4.5,
        outputs=(
            TaskOutputArtifact(
                logical_name="poses",
                artifact_key=pose_ref.key,
                sha256=pose_ref.sha256,
                size_bytes=pose_ref.size_bytes,
                kind="sdf",
            ),
        ),
    )
    res_fail = TaskResult(
        task_id="t2_fail",
        stage="docking",
        engine="unidock",
        param_hash=PARAM_HASH,
        status="failed",
        exit_code=137,
        duration_seconds=1.2,
        error_message="CUDA_OOM on bad ligand",
    )
    store.put_bytes(
        "docking/GAT1/t1/t1_ok_result.json", res_ok.model_dump_json().encode("utf-8")
    )
    store.put_bytes(
        "docking/GAT1/t2/t2_fail_result.json", res_fail.model_dump_json().encode("utf-8")
    )

    expected = {
        "t1_ok": "docking/GAT1/t1/t1_ok_result.json",
        "t2_fail": "docking/GAT1/t2/t2_fail_result.json",
        "t3_pending": "docking/GAT1/t3/t3_pending_result.json",
    }

    engine, factory = init_project_db(tmp_path / "sbdd_state.db", create_if_missing=True)
    try:
        with session_scope(factory) as s:
            summary1 = reconcile_receipts(s, store, expected_receipts=expected)
            assert [r.task_id for r in summary1.succeeded_results] == ["t1_ok"]
            assert [r.task_id for r in summary1.failed_results] == ["t2_fail"]
            assert summary1.pending_task_ids == ("t3_pending",)
            assert summary1.registered_artifact_keys == (pose_ref.key,)

            # Re-running reconcile_receipts is 100% idempotent
            summary2 = reconcile_receipts(s, store, expected_receipts=expected)
            assert summary2 == summary1
            arts = s.scalars(select(Artifact)).all()
            assert len(arts) == 1
            assert arts[0].key == pose_ref.key
    finally:
        engine.dispose()
