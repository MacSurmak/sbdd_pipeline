"""Combat-grade unit tests for v2 dynamics_service, dynamic chunk chaining, and CLI routing."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Literal

from pydantic import BaseModel
import pytest
from sqlalchemy import select

from sbdd.cli.main import build_parser
from sbdd.config.pipeline import PipelineConfig, SlurmClusterConfig, StorageConfig, ToolRuntimeConfig
from sbdd.db import (
    Artifact,
    MdSystem,
    ReceptorFrame,
    SystemRestraint,
    Target,
    TrajectoryChunk,
    init_project_db,
    session_scope,
)
from sbdd.domain.errors import OrchestrationError, SubprocessExecutionError
from sbdd.engines.gromacs import (
    GROMACS_EQUIL_ENGINE_NAME,
    GROMACS_PROD_ENGINE_NAME,
    GromacsEquilTaskConfig,
    GromacsProdChunkTaskConfig,
)
from sbdd.orchestration.contracts import CommandSpec, ResourceSpec
from sbdd.orchestration.dynamics_service import (
    plan_chunk_windows,
    reconcile_dynamics_manifest,
    run_dynamics,
)
from sbdd.orchestration.import_service import init_project
from sbdd.orchestration.registry import EngineAdapter, EngineRegistry
from sbdd.orchestration.runner import ProcessResult, ProcessRunner
from sbdd.orchestration.slurm import SlurmEngine
from sbdd.storage import NfsArtifactStore


class _FakeSbatchRunner(ProcessRunner):
    """Captures `sbatch` invocations and returns incrementing numeric Slurm job IDs."""

    def __init__(self) -> None:
        self._next_id = 5000
        self.submitted_argvs: list[tuple[str, ...]] = []

    def run(
        self,
        command: CommandSpec,
        *,
        cwd: Path,
        stdin_text: str | None = None,
        base_env: dict[str, str] | None = None,
    ) -> ProcessResult:
        del cwd, stdin_text, base_env
        self._next_id += 1
        self.submitted_argvs.append(command.argv)
        return ProcessResult(
            argv=command.argv,
            returncode=0,
            stdout=f"{self._next_id}\n",
            stderr="",
            duration_seconds=0.01,
        )


class _StubEquilAdapter(EngineAdapter):
    """Local stub equilibration adapter emitting valid `eq_final.{gro,cpt,tpr}`."""

    @property
    def stage(self) -> Literal["md_run"]:
        return "md_run"

    @property
    def engine_name(self) -> str:
        return GROMACS_EQUIL_ENGINE_NAME

    def config_schema(self) -> type[BaseModel]:
        return GromacsEquilTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(cpus=4, gpus=1, mem_gb=8, walltime_minutes=60, requeue=True)

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del staged_inputs, work_dir, config
        script = (
            "from pathlib import Path; "
            "[Path(n).write_text('eq_ok\\n') for n in "
            "('eq_final.gro', 'eq_final.cpt', 'eq_final.tpr', 'grompp_audit.jsonl')]"
        )
        return CommandSpec(
            argv=(sys.executable, "-c", script),
            timeout_seconds=30,
            resources=self.default_resources(),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        return (
            {
                "eq_final_gro": work_dir / "eq_final.gro",
                "eq_final_cpt": work_dir / "eq_final.cpt",
                "eq_final_tpr": work_dir / "eq_final.tpr",
                "grompp_audit": work_dir / "grompp_audit.jsonl",
            },
            {"equilibrated": True},
        )


class _StubProdAdapter(EngineAdapter):
    """Local stub production chunk adapter supporting selective branch failure."""

    def __init__(self, *, fail_sys_name: str | None = None) -> None:
        self._fail_sys_name = fail_sys_name

    @property
    def stage(self) -> Literal["md_run"]:
        return "md_run"

    @property
    def engine_name(self) -> str:
        return GROMACS_PROD_ENGINE_NAME

    def config_schema(self) -> type[BaseModel]:
        return GromacsProdChunkTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(cpus=4, gpus=1, mem_gb=8, walltime_minutes=60, requeue=True)

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del staged_inputs, work_dir
        cfg = GromacsProdChunkTaskConfig.model_validate(config.model_dump())
        if self._fail_sys_name is not None and cfg.sys_name == self._fail_sys_name:
            return CommandSpec(
                argv=(sys.executable, "-c", "import sys; sys.exit(1)"),
                timeout_seconds=30,
                resources=self.default_resources(),
            )
        xtc_name = f"md_{cfg.chunk_idx}.xtc"
        meta = json.dumps(
            {
                "sys_name": cfg.sys_name,
                "chunk_idx": cfg.chunk_idx,
                "chunk_ns": cfg.chunk_ns,
                "xtc_filename": xtc_name,
                "ns_per_day": 210.5,
            }
        )
        script = (
            "from pathlib import Path; "
            f"[Path(n).write_text('ok\\n') for n in ('out.gro', 'out.cpt', 'out.tpr', 'sys_ref.tpr', '{xtc_name}', 'grompp_audit.jsonl')]; "
            f"Path('prod_chunk_meta.json').write_text({meta!r})"
        )
        return CommandSpec(
            argv=(sys.executable, "-c", script),
            timeout_seconds=30,
            resources=self.default_resources(),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        meta_path = work_dir / "prod_chunk_meta.json"
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        return (
            {
                "out_gro": work_dir / "out.gro",
                "out_cpt": work_dir / "out.cpt",
                "out_tpr": work_dir / "out.tpr",
                "sys_ref_tpr": work_dir / "sys_ref.tpr",
                "xtc": work_dir / str(raw["xtc_filename"]),
                "grompp_audit": work_dir / "grompp_audit.jsonl",
                "meta": meta_path,
            },
            {
                "chunk_idx": int(raw["chunk_idx"]),
                "chunk_ns": float(raw["chunk_ns"]),
                "ns_per_day": float(raw["ns_per_day"]),
            },
        )


def _seed_ready_project(
    tmp_path: Path,
    *,
    replicates: int = 2,
    total_time_ns: float = 25.0,
    chunk_size_ns: float = 10.0,
    membrane: bool = True,
) -> tuple[Path, NfsArtifactStore, PipelineConfig]:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    init_project(proj_dir, project_id="dyn_test")
    (proj_dir / "project.yaml").write_text(
        "project_id: dyn_test\n"
        "conditions:\n"
        "  ph: 7.4\n"
        "  salt_conc: 0.15\n"
        "  temperature_k: 310.15\n"
        "  water: opc\n"
        "md:\n"
        f"  total_time_ns: {total_time_ns}\n"
        f"  chunk_size_ns: {chunk_size_ns}\n"
        f"  replicates: {replicates}\n",
        encoding="utf-8",
    )
    store_root = tmp_path / "store"
    store_root.mkdir()
    store = NfsArtifactStore(root_dir=store_root)
    pipeline_cfg = PipelineConfig(
        cluster_name="test-cluster",
        storage=StorageConfig(backend="nfs", nfs_root=store_root),
        slurm=SlurmClusterConfig(partition="main"),
        tools=ToolRuntimeConfig(gromacs_bin="gmx"),
    )

    topo_prefix = "systems/ryr2_lig1/md_topology/abcdef123456"
    src_dir = tmp_path / "seed_files"
    src_dir.mkdir()
    seed_files = {
        f"{topo_prefix}/ryr2_lig1.gro": "gro_body\n",
        f"{topo_prefix}/ryr2_lig1.top": "#include \"posre_1000.itp\"\n",
        f"{topo_prefix}/ryr2_lig1.ndx": "[ System ]\n1\n",
        f"{topo_prefix}/posre_1000.itp": "[ position_restraints ]\n1 1 1000 1000 1000\n",
        f"{topo_prefix}/md_setup_meta.json": json.dumps(
            {
                "system_id": "ryr2_lig1",
                "posre_filenames": ["posre_1000.itp"],
            }
        ),
        "receptors/ryr2/frame1.pdb": "ATOM      1  CA  ALA A   1       0.0   0.0   0.0\nEND\n",
    }
    artifact_rows: list[tuple[str, str, int]] = []
    for key, body in seed_files.items():
        fp = src_dir / Path(key).name
        fp.write_text(body, encoding="utf-8")
        meta = store.put_file(key, fp)
        artifact_rows.append((key, meta.sha256, meta.size_bytes))

    db_engine, factory = init_project_db(proj_dir / "sbdd_state.db", create_if_missing=False)
    try:
        with session_scope(factory) as session:
            for key, sha, size in artifact_rows:
                session.add(Artifact(key=key, sha256=sha, size_bytes=size, kind="md_topology"))
            session.flush()
            tgt = Target(name="ryr2")
            session.add(tgt)
            session.flush()
            frame = ReceptorFrame(
                target_id=tgt.id,
                name="ryr2_f1",
                state="prepared",
                artifact_key="receptors/ryr2/frame1.pdb",
            )
            session.add(frame)
            session.flush()
            sys_obj = MdSystem(
                target_id=tgt.id,
                receptor_frame_id=frame.id,
                name="ryr2_lig1",
                state="ready",
                membrane=membrane,
                gro_artifact_key=f"{topo_prefix}/ryr2_lig1.gro",
                top_artifact_key=f"{topo_prefix}/ryr2_lig1.top",
                ndx_artifact_key=f"{topo_prefix}/ryr2_lig1.ndx",
            )
            session.add(sys_obj)
            session.flush()
            for step_idx, fc in enumerate((1000.0, 200.0), start=1):
                session.add(
                    SystemRestraint(
                        md_system_id=sys_obj.id,
                        step_order=step_idx,
                        force_constant_kj=fc,
                        selection_group="Heavy",
                        duration_ps=200.0,
                    )
                )
    finally:
        db_engine.dispose()

    return proj_dir, store, pipeline_cfg


@pytest.mark.parametrize(
    ("total_ns", "chunk_ns", "expected"),
    [
        (30.0, 10.0, ((1, 0.0, 10.0, 10.0), (2, 10.0, 20.0, 10.0), (3, 20.0, 30.0, 10.0))),
        (25.0, 10.0, ((1, 0.0, 10.0, 10.0), (2, 10.0, 20.0, 10.0), (3, 20.0, 25.0, 5.0))),
        (5.0, 5.0, ((1, 0.0, 5.0, 5.0),)),
    ],
)
def test_plan_chunk_windows_math(
    total_ns: float,
    chunk_ns: float,
    expected: tuple[tuple[int, float, float, float], ...],
) -> None:
    """Verifies exact chunk boundary splitting including non-divisible final chunk remainder."""
    assert plan_chunk_windows(total_ns, chunk_ns) == expected


def test_plan_chunk_windows_fails_fast_on_invalid_duration() -> None:
    """Rejects non-positive MD duration or chunk size."""
    with pytest.raises(OrchestrationError, match="must be positive"):
        plan_chunk_windows(0.0, 10.0)


def test_run_dynamics_slurm_afterok_branch_isolation_and_dry_run(tmp_path: Path) -> None:
    """Verifies dry-run counts and independent Slurm `--dependency=afterok` chains per replicate."""
    proj_dir, store, pipeline_cfg = _seed_ready_project(
        tmp_path, replicates=2, total_time_ns=25.0, chunk_size_ns=10.0, membrane=True
    )

    dry = run_dynamics(proj_dir, store, pipeline_cfg, dry_run=True)
    expected_reps = 2
    expected_chunks = 6
    assert dry.execution_mode == "dry_run"
    assert dry.total_replicates_dispatched == expected_reps
    assert dry.total_equil_tasks == expected_reps
    assert dry.total_chunk_tasks == expected_chunks

    fake_runner = _FakeSbatchRunner()
    slurm = SlurmEngine(process_runner=fake_runner, cluster_config=pipeline_cfg.slurm)
    res = run_dynamics(proj_dir, store, pipeline_cfg, slurm_engine=slurm)

    expected_jobs = 8
    assert res.execution_mode == "slurm"
    assert len(res.submitted_jobs) == expected_jobs
    assert res.manifest_path is not None and res.manifest_path.is_file()

    # Branch 1: jobs 0..3 (5001 -> 5002 -> 5003 -> 5004)
    assert res.submitted_jobs[0].dependency_job_ids == ()
    assert res.submitted_jobs[1].dependency_job_ids == ("5001",)
    assert res.submitted_jobs[2].dependency_job_ids == ("5002",)
    assert res.submitted_jobs[3].dependency_job_ids == ("5003",)
    # Branch 2: jobs 4..7 (5005 independent -> 5006 -> 5007 -> 5008)
    assert res.submitted_jobs[4].dependency_job_ids == ()
    assert res.submitted_jobs[5].dependency_job_ids == ("5005",)
    assert res.submitted_jobs[6].dependency_job_ids == ("5006",)
    assert res.submitted_jobs[7].dependency_job_ids == ("5007",)

    # Verify all 6 pending TrajectoryChunk rows recorded with slurm_job_id
    db_engine, factory = init_project_db(proj_dir / "sbdd_state.db", create_if_missing=False)
    try:
        with session_scope(factory) as session:
            chunks = list(session.scalars(select(TrajectoryChunk)).all())
            assert len(chunks) == expected_chunks
            assert all(c.status == "pending" and c.slurm_job_id is not None for c in chunks)
    finally:
        db_engine.dispose()


def test_run_dynamics_local_e2e_cache_hit_and_extension(tmp_path: Path) -> None:
    """Verifies local execution, 3NF TrajectoryChunk reconcile, cache hit, and seamless extension."""
    proj_dir, store, pipeline_cfg = _seed_ready_project(
        tmp_path, replicates=1, total_time_ns=20.0, chunk_size_ns=10.0, membrane=False
    )
    registry = EngineRegistry()
    registry.register(_StubEquilAdapter())
    registry.register(_StubProdAdapter())

    res = run_dynamics(
        proj_dir,
        store,
        pipeline_cfg,
        local=True,
        registry=registry,
        scratch_root=tmp_path / "scratch",
    )
    expected_initial_chunks = 2
    expected_initial_audits = 3
    assert res.execution_mode == "local"
    assert res.completed_chunks == expected_initial_chunks
    assert len(res.grompp_audit_keys) == expected_initial_audits

    # Second run with identical config -> 100% cache hit
    cached = run_dynamics(
        proj_dir,
        store,
        pipeline_cfg,
        local=True,
        registry=registry,
        scratch_root=tmp_path / "scratch",
    )
    assert cached.execution_mode == "cache_hit"
    assert cached.total_chunk_tasks == 0

    # Extend trajectory from 20 ns -> 35 ns: skips equil & chunks 1..2, runs ONLY chunks 3..4!
    cfg_path = proj_dir / "project.yaml"
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8").replace("total_time_ns: 20.0", "total_time_ns: 35.0"),
        encoding="utf-8",
    )
    ext = run_dynamics(
        proj_dir,
        store,
        pipeline_cfg,
        local=True,
        registry=registry,
        scratch_root=tmp_path / "scratch",
    )
    expected_ext_chunks = 2
    assert ext.execution_mode == "local"
    assert ext.total_equil_tasks == 0
    assert ext.total_chunk_tasks == expected_ext_chunks
    assert ext.completed_chunks == expected_ext_chunks

    db_engine, factory = init_project_db(proj_dir / "sbdd_state.db", create_if_missing=False)
    try:
        with session_scope(factory) as session:
            rows = list(
                session.scalars(
                    select(TrajectoryChunk).order_by(TrajectoryChunk.chunk_index)
                ).all()
            )
            expected_total_chunks = 4
            assert len(rows) == expected_total_chunks
            assert [(r.chunk_index, r.start_ns, r.end_ns, r.status) for r in rows] == [
                (1, 0.0, 10.0, "completed"),
                (2, 10.0, 20.0, "completed"),
                (3, 20.0, 30.0, "completed"),
                (4, 30.0, 35.0, "completed"),
            ]
    finally:
        db_engine.dispose()


def test_run_dynamics_branch_isolated_failure_and_maxwarn_validation(tmp_path: Path) -> None:
    """Verifies fail-fast local execution receipt + branch-isolated reconcile and --maxwarn check."""
    proj_dir, store, pipeline_cfg = _seed_ready_project(
        tmp_path, replicates=2, total_time_ns=20.0, chunk_size_ns=10.0, membrane=False
    )
    with pytest.raises(ValueError, match="nonexistent_sys"):
        run_dynamics(proj_dir, store, pipeline_cfg, maxwarn="nonexistent_sys=1", dry_run=True)

    # rep1 succeeds (equil + 2 chunks), rep2 fails on chunk 1 -> NodeRunner publishes failed receipt & raises
    registry = EngineRegistry()
    registry.register(_StubEquilAdapter())
    registry.register(_StubProdAdapter(fail_sys_name="ryr2_lig1_rep2"))

    with pytest.raises(SubprocessExecutionError):
        run_dynamics(
            proj_dir,
            store,
            pipeline_cfg,
            local=True,
            registry=registry,
            scratch_root=tmp_path / "scratch",
        )

    rec = reconcile_dynamics_manifest(proj_dir, store)
    expected_rep1_chunks = 2
    assert rec.completed_chunks == expected_rep1_chunks
    assert len(rec.failed_tasks) == 1
    assert len(rec.pending_tasks) == 1


def test_cli_dynamics_and_reconcile_stage_parsing() -> None:
    """Verifies `sbdd dynamics` and `sbdd reconcile --stage dynamics` CLI parser registration."""
    parser = build_parser()
    dyn_args = parser.parse_args(
        ["dynamics", "--systems", "ryr2_lig1", "--maxwarn", "ryr2_lig1=1", "--wait", "--urgent"]
    )
    assert dyn_args.subcommand == "dynamics"
    assert dyn_args.systems == ["ryr2_lig1"]
    assert dyn_args.maxwarn == "ryr2_lig1=1"
    assert dyn_args.wait is True
    assert dyn_args.urgent is True

    rec_args = parser.parse_args(["reconcile", "--stage", "dynamics"])
    assert rec_args.subcommand == "reconcile"
    assert rec_args.stage == "dynamics"


def test_md_config_custom_cpus_and_prod_restraints_propagate(tmp_path: Path) -> None:
    """Verifies `md.cpus` and `md.prod_restraints_fc` propagate from project.yaml into specs."""
    proj_dir, store, pipeline_cfg = _seed_ready_project(
        tmp_path, replicates=1, total_time_ns=10.0, chunk_size_ns=10.0, membrane=False
    )
    cfg_path = proj_dir / "project.yaml"
    cfg_text = cfg_path.read_text(encoding="utf-8")
    cfg_path.write_text(
        cfg_text.replace(
            "  replicates: 1\n",
            "  replicates: 1\n  cpus: 16\n  prod_restraints_fc: \"50\"\n",
        ),
        encoding="utf-8",
    )

    fake_runner = _FakeSbatchRunner()
    slurm = SlurmEngine(process_runner=fake_runner, cluster_config=pipeline_cfg.slurm)
    res = run_dynamics(proj_dir, store, pipeline_cfg, slurm_engine=slurm)
    expected_jobs = 2
    assert len(res.submitted_jobs) == expected_jobs
    assert len(fake_runner.submitted_argvs) == expected_jobs
    for argv in fake_runner.submitted_argvs:
        assert "--cpus-per-task=16" in argv
    for sub in res.submitted_jobs:
        spec_key = f"specs/dynamics/{sub.task_id}.json"
        spec_file = tmp_path / f"{sub.task_id}.json"
        store.get_file(spec_key, spec_file)
        spec_data = json.loads(spec_file.read_text(encoding="utf-8"))
        cmd_argv = spec_data["command"]["argv"]
        mdp_json = json.loads(cmd_argv[cmd_argv.index("--mdp_params_json") + 1])
        assert mdp_json["prod_restraints_fc"] == "50"
