"""Combat-grade tests for SlurmEngine (stdin #! script), physical cache delta, worker bridge & invariants."""

import hashlib
from io import StringIO
import stat
import sys
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel, ValidationError
from rich.console import Console
from sqlalchemy import select

from sbdd.cli.project_cmds import _print_slurm_failure_logs
from sbdd.config import DockingConfig, MdConfig, PipelineConfig, SlurmClusterConfig, StorageConfig, compute_param_hash
from sbdd.db import (
    Artifact,
    DockingPose,
    MdSystem,
    ReceptorFrame,
    Substance,
    SubstanceState,
    Target,
    TrajectoryChunk,
    init_project_db,
    register_artifact,
    session_scope,
)
from sbdd.domain.errors import OrchestrationError, SubprocessExecutionError
from sbdd.orchestration.contracts import split_csv_tokens
from sbdd.orchestration.registry import require_input_path, require_output_file
from sbdd.orchestration.runner import resolve_node_scratch_dir
from sbdd.orchestration import (
    CommandSpec,
    EngineAdapter,
    EngineRegistry,
    NodeRunner,
    ResourceSpec,
    SlurmEngine,
    SlurmJobSubmission,
    StageName,
    TaskInputArtifact,
    TaskResult,
    TaskSpec,
    build_sbatch_argv,
    build_sbatch_script,
    compute_docking_delta,
    compute_missing_md_chunks,
    format_slurm_walltime,
    reconcile_receipts,
    resolve_slurm_log_dir,
    run_worker_spec_file,
)
from sbdd.storage import ArtifactRef, NfsArtifactStore

PARAM_HASH: Final[str] = "c" * 64
EXPECTED_DYNAMIC_CHUNK_COUNT: Final[int] = 25
EXPECTED_REMAINING_CHUNKS: Final[int] = 23
FIRST_CHUNK_AFTER_2: Final[int] = 3
EXPECTED_FINAL_NS: Final[float] = 500.0
EXPECTED_CHAIN_LEN: Final[int] = 3
EXPECTED_PROTOMER_POSES: Final[int] = 2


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


class _EchoDockAdapter(EngineAdapter):
    """Concrete EngineAdapter verifying real compute-node worker bridge."""

    @property
    def stage(self) -> StageName:
        return "docking"

    @property
    def engine_name(self) -> str:
        return "unidock"

    def config_schema(self) -> type[BaseModel]:
        return DockingConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(cpus=4, mem_gb=16, gpu_shards=4)

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        return CommandSpec(
            argv=(sys.executable, "-c", "pass"),
            resources=self.default_resources(),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        return {"poses": work_dir / "poses.sdf"}, {"best_affinity": -8.9}


# ---------------------------------------------------------------------------
# 1. Scientific physical invariants (4fs HMR guard, Uni-Dock-only, float hash)
# ---------------------------------------------------------------------------


def test_scientific_invariants_4fs_requires_hmr_no_legacy_engines_and_float_hash() -> None:
    # 4.0 fs without HMR MUST fail-fast (LINCS/SHAKE blow-up guard)
    with pytest.raises(ValidationError, match="without HMR enabled"):
        MdConfig(dt_ps=0.004, hmr=False)

    # 2.0 fs without HMR is physically valid
    valid_2fs = MdConfig(dt_ps=0.002, hmr=False)
    assert valid_2fs.hmr is False

    # Legacy glide/gnina MUST be rejected in core DockingConfig
    with pytest.raises(ValidationError):
        DockingConfig.model_validate({"engine": "glide"})

    # Float-noise invariance in compute_param_hash (6-decimal normalization)
    cfg_a = DockingConfig(autobox_add=4.0)
    cfg_b = DockingConfig(autobox_add=4.0000000001)
    assert compute_param_hash(cfg_a) == compute_param_hash(cfg_b)


# ---------------------------------------------------------------------------
# 2. Walltime, real #! batch script, SlurmClusterConfig & sbatch stdin check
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


def test_build_sbatch_argv_script_and_cluster_config(tmp_path: Path) -> None:
    cluster_cfg = SlurmClusterConfig(
        partition="main", default_qos="high_prio", max_concurrent_jobs=2
    )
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
        log_dir=tmp_path / "logs",
        afterok_job_ids=("1001", "1002"),
        cluster_config=cluster_cfg,
    )
    assert "--parsable" in argv
    assert "--requeue" in argv
    assert "--gres=shard:4" in argv
    assert "--qos=high_prio" in argv
    assert "--dependency=afterok:1001:1002" in argv
    assert "--kill-on-invalid-dep=yes" in argv
    assert "--" not in argv

    script = build_sbatch_script(("python3", "-m", "sbdd.worker", "task spec.json"))
    assert script.startswith("#!/usr/bin/env bash\n")
    assert "exec python3 -m sbdd.worker 'task spec.json'" in script


def test_slurm_engine_pipes_real_shebang_script_and_enforces_max_concurrent(
    tmp_path: Path,
) -> None:
    counter_file = tmp_path / "job_counter.txt"
    counter_file.write_text("1000\n", encoding="utf-8")
    argv_log = tmp_path / "sbatch_calls.log"
    stdin_log = tmp_path / "sbatch_stdin.log"
    cancel_log = tmp_path / "scancel_calls.log"

    # Realistic sbatch mock: FAILS if stdin line 1 does not start with #!
    fake_sbatch = _make_executable_script(
        tmp_path / "fake_sbatch",
        'script_in=$(cat)\n'
        'first_line=$(printf "%s\\n" "$script_in" | head -n 1)\n'
        'case "$first_line" in "#!"*) ;; *) echo "Not a batch script" >&2; exit 1 ;; esac\n'
        f'echo "$@" >> "{argv_log}"\n'
        f'printf "%s\\n---\\n" "$script_in" >> "{stdin_log}"\n'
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

    cluster_cfg = SlurmClusterConfig(partition="main", max_concurrent_jobs=2)
    engine = SlurmEngine(
        cluster_config=cluster_cfg,
        sbatch_bin=str(fake_sbatch),
        squeue_bin=str(fake_squeue),
        scancel_bin=str(fake_scancel),
    )
    specs = [
        _make_task_spec(f"chunk_{i:03d}", resources=ResourceSpec(gpus=1))
        for i in range(1, EXPECTED_CHAIN_LEN + 1)
    ]

    # submit_batch enforces max_concurrent_jobs=2
    with pytest.raises(OrchestrationError, match="exceeds cluster max_concurrent_jobs"):
        engine.submit_batch(
            specs,
            worker_argv_factory=lambda s: ("python3", "run.py", s.task_id),
            log_dir=tmp_path / "slurm_logs",
        )

    subs = engine.submit_chain(
        specs,
        worker_argv_factory=lambda s: ("python3", "run.py", s.task_id),
        log_dir=tmp_path / "slurm_logs",
    )
    assert [s.slurm_job_id for s in subs] == ["1001", "1002", "1003"]
    assert subs[1].dependency_job_ids == ("1001",)
    assert subs[2].dependency_job_ids == ("1002",)
    assert "#!/usr/bin/env bash" in stdin_log.read_text(encoding="utf-8")

    assert engine.query_active_job_ids(["1001", "1002", "1003"], cwd=tmp_path) == {
        "1001",
        "1003",
    }
    engine.cancel_jobs(["1001", "1003"], cwd=tmp_path)
    assert cancel_log.read_text(encoding="utf-8").strip() == "1001 1003"


# ---------------------------------------------------------------------------
# 3. Physical-store Docking Delta, Multi-Protomer Cache & Dynamic MD Chunks
# ---------------------------------------------------------------------------


def test_physical_docking_delta_multi_protomer_and_dynamic_md_chunks(
    tmp_path: Path,
) -> None:
    (tmp_path / "shared_store").mkdir(exist_ok=True)
    store = NfsArtifactStore(tmp_path / "shared_store")
    p1_ref = store.put_bytes("docking/p1_state_plus1.sdf", b"PROTOMER_PLUS1")
    p2_ref = store.put_bytes("docking/p1_state_neutral.sdf", b"PROTOMER_NEUTRAL")
    missing_ref = store.put_bytes("docking/p2_will_delete.sdf", b"GHOST_POSE")
    rec_ref = store.put_bytes("receptors/f1.pdb", b"ATOM 1 CA ALA A 1 0 0 0\nEND\n")

    engine, factory = init_project_db(tmp_path / "sbdd_state.db", create_if_missing=True)
    try:
        with session_scope(factory) as s:
            for ref in (p1_ref, p2_ref, missing_ref, rec_ref):
                register_artifact(s, ref, kind="file")
            for key in ("md/c1.xtc", "md/c2.xtc"):
                register_artifact(
                    s,
                    ArtifactRef(
                        key=key,
                        sha256=hashlib.sha256(key.encode("utf-8")).hexdigest(),
                        size_bytes=32,
                    ),
                    kind="xtc",
                )

            target = Target(name="GAT1")
            s.add(target)
            s.flush()
            frame = ReceptorFrame(
                target_id=target.id, name="f1", artifact_key=rec_ref.key
            )
            sub1 = Substance(
                inchikey="AAAAAAAAAAAAAAAAAAAAAAAAAA1",
                smiles="NCCCC(=O)O",
                name="GABA",
                res_name="GAB",
            )
            sub2 = Substance(
                inchikey="BBBBBBBBBBBBBBBBBBBBBBBBBB2",
                smiles="CCO",
                name="Ethanol",
                res_name="EOH",
            )
            s.add_all([frame, sub1, sub2])
            s.flush()

            # Two distinct Epik microstates of the SAME Substance MUST coexist in DockingPose!
            st_plus1 = SubstanceState(
                substance_id=sub1.id,
                state_hash="gaba_plus1_0",
                isomeric_smiles="[NH3+]CCCC(=O)O",
                formal_charge=1,
            )
            st_zwit = SubstanceState(
                substance_id=sub1.id,
                state_hash="gaba_zwit_00",
                isomeric_smiles="[NH3+]CCCC(=O)[O-]",
                formal_charge=0,
            )
            st_sub2 = SubstanceState(
                substance_id=sub2.id,
                state_hash="eoh_neutral0",
                isomeric_smiles="CCO",
                formal_charge=0,
            )
            s.add_all([st_plus1, st_zwit, st_sub2])
            s.flush()

            s.add_all(
                [
                    DockingPose(
                        receptor_frame_id=frame.id,
                        substance_id=sub1.id,
                        substance_state_id=st_plus1.id,
                        engine="unidock",
                        param_hash=PARAM_HASH,
                        mode_index=1,
                        vina_affinity=-8.5,
                        artifact_key=p1_ref.key,
                    ),
                    DockingPose(
                        receptor_frame_id=frame.id,
                        substance_id=sub1.id,
                        substance_state_id=st_zwit.id,
                        engine="unidock",
                        param_hash=PARAM_HASH,
                        mode_index=1,
                        vina_affinity=-9.1,
                        artifact_key=p2_ref.key,
                    ),
                    DockingPose(
                        receptor_frame_id=frame.id,
                        substance_id=sub2.id,
                        substance_state_id=st_sub2.id,
                        engine="unidock",
                        param_hash=PARAM_HASH,
                        mode_index=1,
                        vina_affinity=-6.0,
                        artifact_key=missing_ref.key,
                    ),
                ]
            )
            s.flush()
            assert (
                len(
                    s.scalars(
                        select(DockingPose).where(DockingPose.substance_id == sub1.id)
                    ).all()
                )
                == EXPECTED_PROTOMER_POSES
            )

            # Delete sub2's physical file on NFS -> MUST become a cache miss despite DB row!
            assert store.delete(missing_ref.key) is True
            delta = compute_docking_delta(
                s,
                store,
                receptor_frame_id=frame.id,
                engine="unidock",
                param_hash=PARAM_HASH,
                requested_substance_ids=[sub1.id, sub2.id],
            )
            assert delta.cached_substance_ids == (sub1.id,)
            assert delta.missing_substance_ids == (sub2.id,)

            md_sys = MdSystem(
                target_id=target.id,
                receptor_frame_id=frame.id,
                name="GAT1_500ns",
                membrane=True,
            )
            s.add(md_sys)
            s.flush()
            for idx in (1, 2):
                s.add(
                    TrajectoryChunk(
                        md_system_id=md_sys.id,
                        replicate=1,
                        chunk_index=idx,
                        start_ns=(idx - 1) * 20.0,
                        end_ns=idx * 20.0,
                        status="completed",
                        xtc_artifact_key=f"md/c{idx}.xtc",
                    )
                )
            s.flush()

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
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 4. Worker bridge (TaskSpec JSON -> EngineRegistry -> NodeRunner -> Reconcile)
# ---------------------------------------------------------------------------


def test_worker_bridge_end_to_end_with_branch_isolated_reconcile(tmp_path: Path) -> None:
    (tmp_path / "shared_store").mkdir(exist_ok=True)
    store = NfsArtifactStore(tmp_path / "shared_store")
    scratch_root = tmp_path / "node_scratch"
    lig_ref = store.put_bytes("substances/ab/lig.sdf", b"LIG_3D")

    registry = EngineRegistry()
    registry.register(_EchoDockAdapter())

    script = (
        "import os; from pathlib import Path; "
        "src = Path(os.environ['SBDD_IN_DIR']) / 'lig.sdf'; "
        "(Path(os.environ['SBDD_WORK_DIR']) / 'poses.sdf').write_bytes(src.read_bytes() + b'_OK')"
    )
    spec = TaskSpec(
        task_id="worker_ok_01",
        stage="docking",
        engine="unidock",
        param_hash=PARAM_HASH,
        inputs=(
            TaskInputArtifact(
                logical_name="ligand",
                artifact_key=lig_ref.key,
                local_filename="lig.sdf",
                expected_sha256=lig_ref.sha256,
            ),
        ),
        output_prefix="docking/GAT1/t1",
        command=CommandSpec(argv=(sys.executable, "-c", script), timeout_seconds=15),
    )
    spec_file = tmp_path / "worker_ok_01.spec.json"
    spec_file.write_text(spec.model_dump_json(indent=2), encoding="utf-8")

    # Execute compute-node worker bridge from serialized TaskSpec JSON
    worker_res = run_worker_spec_file(
        spec_file,
        registry=registry,
        store=store,
        scratch_root=scratch_root,
    )
    assert worker_res.status == "succeeded"
    assert list(scratch_root.iterdir()) == []

    # Plant a sibling failed receipt to verify Branch-Isolated Failure in reconcile_receipts
    res_fail = TaskResult(
        task_id="worker_fail_02",
        stage="docking",
        engine="unidock",
        param_hash=PARAM_HASH,
        status="failed",
        exit_code=137,
        duration_seconds=1.1,
        error_message="CUDA_OOM",
    )
    store.put_bytes(
        "docking/GAT1/t2/worker_fail_02_result.json",
        res_fail.model_dump_json().encode("utf-8"),
    )

    expected = {
        "worker_ok_01": "docking/GAT1/t1/worker_ok_01_result.json",
        "worker_fail_02": "docking/GAT1/t2/worker_fail_02_result.json",
        "worker_pending_03": "docking/GAT1/t3/worker_pending_03_result.json",
    }

    engine, factory = init_project_db(tmp_path / "sbdd_state.db", create_if_missing=True)
    try:
        with session_scope(factory) as s:
            summary = reconcile_receipts(s, store, expected_receipts=expected)
            assert [r.task_id for r in summary.succeeded_results] == ["worker_ok_01"]
            assert [r.task_id for r in summary.failed_results] == ["worker_fail_02"]
            assert summary.pending_task_ids == ("worker_pending_03",)
            assert summary.registered_artifact_keys == ("docking/GAT1/t1/poses.sdf",)
            assert len(s.scalars(select(Artifact)).all()) == 1
    finally:
        engine.dispose()


def test_slurm_nodelist_and_exclude_flags_and_fail_fast(tmp_path: Path) -> None:
    """Verifies optional --nodelist/--exclude flags in build_sbatch_argv and fail-fast validation."""
    spec = TaskSpec(
        task_id="node_pin_1",
        stage="docking",
        engine="unidock",
        param_hash="b" * 64,
        inputs=(),
        command=CommandSpec(argv=("echo", "ok")),
        output_prefix="docking/node_pin_1",
    )
    argv_default = build_sbatch_argv(spec, log_dir=tmp_path)
    assert not any(a.startswith("--nodelist=") for a in argv_default)
    assert not any(a.startswith("--exclude=") for a in argv_default)

    argv_pinned = build_sbatch_argv(
        spec,
        log_dir=tmp_path,
        nodelist="bigcomp,RTX4060",
        exclude="andrey-MS-7C96",
    )
    assert "--nodelist=bigcomp,RTX4060" in argv_pinned
    assert "--exclude=andrey-MS-7C96" in argv_pinned

    with pytest.raises(OrchestrationError, match="Invalid Slurm --nodelist"):
        build_sbatch_argv(spec, log_dir=tmp_path, nodelist="bigcomp; rm -rf /")


def test_slurm_zero_nfs_s3_config_worker_log_dir_and_chdir(tmp_path: Path) -> None:
    """Verifies S3-only PipelineConfig (nfs_root=None) resolves worker-local /tmp logs with --chdir."""
    s3_cfg = PipelineConfig(
        cluster_name="remote-s3-cluster",
        storage=StorageConfig(
            backend="s3",
            s3_endpoint="https://rustfs.example.internal",
            s3_bucket="sbdd-artifacts",
        ),
        slurm=SlurmClusterConfig(partition="main"),
    )
    assert s3_cfg.storage.nfs_root is None
    log_dir = resolve_slurm_log_dir(s3_cfg)
    assert log_dir == Path("/tmp")

    spec = _make_task_spec("s3_task_01", resources=ResourceSpec(gpus=1))
    argv = build_sbatch_argv(spec, log_dir=log_dir, cluster_config=s3_cfg.slurm)
    assert "--chdir=/tmp" in argv
    assert "--output=/tmp/s3_task_01_%j.out" in argv
    assert "--error=/tmp/s3_task_01_%j.err" in argv

    with pytest.raises(ValueError, match="worker_log_dir must be an absolute"):
        SlurmClusterConfig(partition="main", worker_log_dir=Path("relative/logs"))


def test_node_runner_publishes_stdout_stderr_to_store_and_cli_reads_without_local_logs(
    tmp_path: Path,
) -> None:
    """Verifies NodeRunner publishes .out/.err into ArtifactStore and CLI prints them without NFS logs."""
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    store = NfsArtifactStore(root_dir=store_dir)
    runner = NodeRunner(store, scratch_root=tmp_path / "scratch")

    fail_spec = _make_task_spec(
        "fail_task_01",
        resources=ResourceSpec(cpus=1),
    ).model_copy(
        update={
            "command": CommandSpec(
                argv=(
                    sys.executable,
                    "-c",
                    "import sys; print('STDOUT_DIAG_LINE'); print('STDERR_FATAL_LINE', file=sys.stderr); sys.exit(2)",
                ),
                timeout_seconds=30,
            )
        }
    )

    with pytest.raises(SubprocessExecutionError):
        runner.execute_task(fail_spec, collect_outputs=lambda _w: ({}, {}))

    receipt_key = f"{fail_spec.output_prefix}/{fail_spec.task_id}_result.json"
    assert store.exists(receipt_key)
    receipt = TaskResult.model_validate_json(store.read_bytes(receipt_key).decode("utf-8"))
    assert receipt.status == "failed"
    assert receipt.stdout_log_key == f"{fail_spec.output_prefix}/{fail_spec.task_id}.out"
    assert receipt.stderr_log_key == f"{fail_spec.output_prefix}/{fail_spec.task_id}.err"
    assert receipt.stdout_log_key is not None
    assert receipt.stderr_log_key is not None
    assert "STDOUT_DIAG_LINE" in store.read_bytes(receipt.stdout_log_key).decode("utf-8")
    assert "STDERR_FATAL_LINE" in store.read_bytes(receipt.stderr_log_key).decode("utf-8")

    # Master CLI has NO local Slurm log files, yet prints full diagnostics strictly from ArtifactStore
    buf = StringIO()
    console = Console(file=buf, force_terminal=False, width=120)
    empty_local_dir = tmp_path / "empty_worker_tmp"
    empty_local_dir.mkdir()
    _print_slurm_failure_logs(
        [
            SlurmJobSubmission(
                task_id=fail_spec.task_id,
                slurm_job_id="99999",
                receipt_key=receipt_key,
            )
        ],
        failed_or_pending_ids={fail_spec.task_id},
        store=store,
        log_dir=empty_local_dir,
        console=console,
    )
    rendered = buf.getvalue()
    assert "STDERR_FATAL_LINE" in rendered
    assert "STDOUT_DIAG_LINE" in rendered
    assert "store://" in rendered


def test_slurm_gres_gpu_and_custom_tmpdir_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies SlurmClusterConfig.gres_gpu and tmpdir_env_var are honored instead of hardcoded."""
    spec = TaskSpec(
        task_id="gpu_job_1",
        stage="docking",
        engine="unidock",
        param_hash="b" * 64,
        command=CommandSpec(
            argv=("echo", "ok"),
            resources=ResourceSpec(cpus=4, mem_gb=8, gpus=2, walltime_minutes=30),
        ),
        inputs=(),
        output_prefix="docking/test",
    )
    cluster = SlurmClusterConfig(
        partition="gpu",
        gres_gpu="gpu:rtx5070:1",
        tmpdir_env_var="CUSTOM_SCRATCH_DIR",
    )
    argv = build_sbatch_argv(spec, log_dir=tmp_path, cluster_config=cluster)
    assert "--gres=gpu:rtx5070:2" in argv

    custom_dir = tmp_path / "custom_scratch"
    custom_dir.mkdir()
    monkeypatch.setenv("CUSTOM_SCRATCH_DIR", str(custom_dir))
    assert resolve_node_scratch_dir(tmpdir_env_var="CUSTOM_SCRATCH_DIR") == custom_dir.resolve()


def test_canonical_split_csv_tokens_and_adapter_io_helpers(tmp_path: Path) -> None:
    """Verifies unified CSV token splitting and adapter input/output fail-fast helpers."""
    assert split_csv_tokens(None) == []
    assert split_csv_tokens("a, b ,a, ,c") == ["a", "b", "c"]
    assert split_csv_tokens(["x,y", "y, z"]) == ["x", "y", "z"]

    good = tmp_path / "ok.txt"
    good.write_text("data", encoding="utf-8")
    assert require_input_path({"in": good}, "in", "demo") == good
    assert require_output_file(tmp_path, "ok.txt", "demo") == good.resolve()

    with pytest.raises(OrchestrationError, match="missing required staged input"):
        require_input_path({}, "missing", "demo")

    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(OrchestrationError, match="failed to produce required non-empty output"):
        require_output_file(tmp_path, "empty.txt", "demo")
