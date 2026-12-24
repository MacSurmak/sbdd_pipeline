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
from sbdd.engines.gromacs import equilibrate, prod_chunk
from sbdd.engines.gromacs.adapters import (
    GromacsEquilAdapter,
    GromacsMdpParams,
    GromacsProdChunkAdapter,
)
from sbdd.db import (
    Artifact,
    MdSystem,
    ReceptorFrame,
    SystemRestraint,
    Target,
    TrajectoryChunk,
    init_project_db,
    open_project_db,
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
    expected_equils = 1
    expected_chunks = 6
    assert dry.execution_mode == "dry_run"
    assert dry.total_replicates_dispatched == expected_reps
    assert dry.total_equil_tasks == expected_equils
    assert dry.total_chunk_tasks == expected_chunks

    fake_runner = _FakeSbatchRunner()
    slurm = SlurmEngine(process_runner=fake_runner, cluster_config=pipeline_cfg.slurm)
    res = run_dynamics(proj_dir, store, pipeline_cfg, slurm_engine=slurm)

    expected_jobs = 7
    assert res.execution_mode == "slurm"
    assert len(res.submitted_jobs) == expected_jobs
    assert res.manifest_path is not None and res.manifest_path.is_file()
    assert res.slurm_log_dir == pipeline_cfg.slurm.worker_log_dir

    # Shared equilibration (5001), fanning out to rep 1 (5002->5003->5004) and rep 2 (5005->5006->5007)
    assert res.submitted_jobs[0].dependency_job_ids == ()
    assert res.submitted_jobs[1].dependency_job_ids == ("5001",)
    assert res.submitted_jobs[2].dependency_job_ids == ("5002",)
    assert res.submitted_jobs[3].dependency_job_ids == ("5003",)
    assert res.submitted_jobs[4].dependency_job_ids == ("5001",)
    assert res.submitted_jobs[5].dependency_job_ids == ("5005",)
    assert res.submitted_jobs[6].dependency_job_ids == ("5006",)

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


def test_cli_dynamics_has_no_wait_and_reconcile_subcommand_is_removed() -> None:
    """Verifies `--wait` and manual `reconcile` are removed from CLI (always automatic)."""
    parser = build_parser()
    dyn_args = parser.parse_args(
        ["dynamics", "--systems", "ryr2_lig1", "--maxwarn", "ryr2_lig1=1", "--urgent"]
    )
    assert dyn_args.subcommand == "dynamics"
    assert dyn_args.systems == ["ryr2_lig1"]
    assert dyn_args.maxwarn == "ryr2_lig1=1"
    assert dyn_args.urgent is True

    for forbidden in (
        ["dynamics", "--wait"],
        ["md-setup", "--wait"],
        ["param", "--wait"],
        ["reconcile"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(forbidden)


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
        assert "--gres=shard:3" in argv
    for sub in res.submitted_jobs:
        spec_key = f"specs/dynamics/{sub.task_id}.json"
        spec_file = tmp_path / f"{sub.task_id}.json"
        store.get_file(spec_key, spec_file)
        spec_data = json.loads(spec_file.read_text(encoding="utf-8"))
        cmd_argv = spec_data["command"]["argv"]
        mdp_json = json.loads(cmd_argv[cmd_argv.index("--mdp_params_json") + 1])
        assert mdp_json["prod_restraints_fc"] == "50"


def test_gromacs_adapters_pass_leading_dash_mdrun_flags_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies leading-dash mdrun flags survive argparse in equilibrate and prod_chunk."""
    mdp_params = GromacsMdpParams(
        is_membrane=False,
        temperature=310.15,
        chunk_ns=10.0,
        dt_ps="0.004",
        nstlist=100,
        verlet_buffer_tol="0.005",
        tau_t="1.0",
        compressibility_val="4.5e-5",
        tau_p="5.0",
        disp_corr_val="EnerPres",
        lincs_order=6,
        lincs_iter=2,
        restraint_forces=(1000, 500),
        prod_restraints_fc="0",
    )

    eq_adapter = GromacsEquilAdapter(gromacs_bin="/opt/containers/bin/gmx")
    eq_cfg = GromacsEquilTaskConfig(
        sys_name="26IX_rep1",
        water="opc",
        cpus=8,
        posre_count=1,
        minim_flags="-ntmpi 1",
        eq_flags="-nb gpu -pme gpu -bonded gpu",
        maxwarn=2,
        mdp_params=mdp_params,
    )
    eq_spec = eq_adapter.build_command(
        {
            "input_gro": tmp_path / "in.gro",
            "topol": tmp_path / "topol.top",
            "ndx": tmp_path / "index.ndx",
            "posre_0": tmp_path / "posre_Protein_1000.itp",
        },
        tmp_path,
        eq_cfg,
    )
    assert "--minim_flags=-ntmpi 1" in eq_spec.argv
    assert "--eq_flags=-nb gpu -pme gpu -bonded gpu" in eq_spec.argv

    captured_eq: list[equilibrate.EquilibrationRequest] = []
    monkeypatch.setattr(
        equilibrate,
        "run_equilibration",
        lambda req: captured_eq.append(req) or (tmp_path / "a", tmp_path / "b", tmp_path / "c"),
    )
    monkeypatch.setattr("sys.argv", ["equilibrate", *eq_spec.argv[3:]])
    equilibrate.main()
    assert len(captured_eq) == 1
    assert captured_eq[0].minim_flags == "-ntmpi 1"
    assert captured_eq[0].eq_flags == "-nb gpu -pme gpu -bonded gpu"

    prod_adapter = GromacsProdChunkAdapter(gromacs_bin="/opt/containers/bin/gmx")
    prod_cfg = GromacsProdChunkTaskConfig(
        sys_name="26IX_rep1",
        water="opc",
        chunk_idx=1,
        chunk_ns=10.0,
        cpus=8,
        posre_count=1,
        prod_flags="-nb gpu -pme gpu -bonded gpu",
        maxwarn=2,
        mdp_params=mdp_params,
    )
    prod_spec = prod_adapter.build_command(
        {
            "prev_gro": tmp_path / "eq.gro",
            "prev_cpt": tmp_path / "eq.cpt",
            "prev_tpr": tmp_path / "eq.tpr",
            "topol": tmp_path / "topol.top",
            "ndx": tmp_path / "index.ndx",
            "posre_0": tmp_path / "posre_Protein_1000.itp",
        },
        tmp_path,
        prod_cfg,
    )
    assert "--prod_flags=-nb gpu -pme gpu -bonded gpu" in prod_spec.argv

    captured_prod: list[prod_chunk.ProdChunkRequest] = []
    monkeypatch.setattr(
        prod_chunk,
        "run_prod_chunk",
        lambda req: captured_prod.append(req) or (tmp_path / "meta.json"),
    )
    monkeypatch.setattr("sys.argv", ["prod_chunk", *prod_spec.argv[3:]])
    prod_chunk.main()
    assert len(captured_prod) == 1
    assert captured_prod[0].prod_flags == "-nb gpu -pme gpu -bonded gpu"


def test_run_dynamics_auto_reconciles_interrupted_manifest_without_losing_chunks(
    tmp_path: Path,
) -> None:
    """Verifies re-running dynamics after an interrupted run auto-recovers every completed chunk."""
    proj_dir, store, pipeline_cfg = _seed_ready_project(
        tmp_path, replicates=2, total_time_ns=20.0, chunk_size_ns=10.0, membrane=False
    )
    failing_registry = EngineRegistry()
    failing_registry.register(_StubEquilAdapter())
    failing_registry.register(_StubProdAdapter(fail_sys_name="ryr2_lig1_rep2"))

    # Run 1: rep1 finishes equil + 2 chunks, rep2 finishes equil then crashes on chunk 1
    with pytest.raises(SubprocessExecutionError):
        run_dynamics(
            proj_dir,
            store,
            pipeline_cfg,
            local=True,
            registry=failing_registry,
            scratch_root=tmp_path / "scratch_1",
        )

    # Run 2 (NO manual reconcile!): must auto-ingest rep1 (equil+2 chunks) + rep2 (equil)
    # and compute ONLY rep2's 2 missing chunks.
    clean_registry = EngineRegistry()
    clean_registry.register(_StubEquilAdapter())
    clean_registry.register(_StubProdAdapter())
    res = run_dynamics(
        proj_dir,
        store,
        pipeline_cfg,
        local=True,
        registry=clean_registry,
        scratch_root=tmp_path / "scratch_2",
    )
    assert res.total_replicates_dispatched == 1
    assert res.total_equil_tasks == 0
    expected_remaining_chunks = 2
    assert res.total_chunk_tasks == expected_remaining_chunks
    assert res.completed_chunks == expected_remaining_chunks


def test_upload_spec_to_store_overwrites_stale_spec_after_code_upgrade(
    tmp_path: Path,
) -> None:
    """Verifies re-submitting dynamics overwrites stale spec JSONs in ArtifactStore."""
    proj_dir, store, pipeline_cfg = _seed_ready_project(
        tmp_path, replicates=1, total_time_ns=10.0, chunk_size_ns=10.0, membrane=False
    )
    fake_runner_1 = _FakeSbatchRunner()
    slurm_1 = SlurmEngine(process_runner=fake_runner_1, cluster_config=pipeline_cfg.slurm)
    first = run_dynamics(proj_dir, store, pipeline_cfg, slurm_engine=slurm_1)
    assert first.manifest_path is not None

    # Mutate a spec file on disk in ArtifactStore to simulate a prior pipeline version's argv
    equil_task_id = first.submitted_jobs[0].task_id
    spec_key = f"specs/dynamics/{equil_task_id}.json"
    stale = tmp_path / "stale.json"
    stale.write_text('{"stale": true}', encoding="utf-8")
    store.put_file(spec_key, stale, overwrite=True)

    # Re-running run_dynamics must overwrite the stale spec cleanly without StorageError
    fake_runner_2 = _FakeSbatchRunner()
    slurm_2 = SlurmEngine(process_runner=fake_runner_2, cluster_config=pipeline_cfg.slurm)
    second = run_dynamics(proj_dir, store, pipeline_cfg, slurm_engine=slurm_2)
    assert len(second.submitted_jobs) == len(first.submitted_jobs)


def test_md_gpu_sharding_default_exclusive_and_non_divisor_fail_fast(tmp_path: Path) -> None:
    """Verifies default 4-way MPS sharding (`shard:3`, `cpus=6`), exclusive `jobs_per_gpu=1`, and fail-fast."""
    for sub in ("default_sharded", "exclusive", "bad_divisor"):
        (tmp_path / sub).mkdir()
    proj_dir, store, pipeline_cfg = _seed_ready_project(
        tmp_path / "default_sharded",
        replicates=1,
        total_time_ns=10.0,
        chunk_size_ns=10.0,
        membrane=False,
    )
    fake_runner = _FakeSbatchRunner()
    slurm = SlurmEngine(process_runner=fake_runner, cluster_config=pipeline_cfg.slurm)
    run_dynamics(proj_dir, store, pipeline_cfg, slurm_engine=slurm)
    assert len(fake_runner.submitted_argvs) > 0
    for argv in fake_runner.submitted_argvs:
        assert "--cpus-per-task=6" in argv
        assert "--gres=shard:3" in argv

    # Explicit jobs_per_gpu: 1 -> exclusive physical GPU (--gres=gpu:1)
    proj_excl, store_excl, pipe_excl = _seed_ready_project(
        tmp_path / "exclusive",
        replicates=1,
        total_time_ns=10.0,
        chunk_size_ns=10.0,
        membrane=False,
    )
    cfg_excl = proj_excl / "project.yaml"
    cfg_excl.write_text(
        cfg_excl.read_text(encoding="utf-8").replace(
            "  replicates: 1\n", "  replicates: 1\n  jobs_per_gpu: 1\n"
        ),
        encoding="utf-8",
    )
    fake_excl = _FakeSbatchRunner()
    slurm_excl = SlurmEngine(process_runner=fake_excl, cluster_config=pipe_excl.slurm)
    run_dynamics(proj_excl, store_excl, pipe_excl, slurm_engine=slurm_excl)
    for argv in fake_excl.submitted_argvs:
        assert "--gres=gpu:1" in argv

    # Non-divisor jobs_per_gpu: 5 for slurm.gpu_shards=12 must fail fast
    proj_bad, store_bad, pipe_bad = _seed_ready_project(
        tmp_path / "bad_divisor",
        replicates=1,
        total_time_ns=10.0,
        chunk_size_ns=10.0,
        membrane=False,
    )
    cfg_bad = proj_bad / "project.yaml"
    cfg_bad.write_text(
        cfg_bad.read_text(encoding="utf-8").replace(
            "  replicates: 1\n", "  replicates: 1\n  jobs_per_gpu: 5\n"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must evenly divide"):
        run_dynamics(proj_bad, store_bad, pipe_bad, dry_run=True)


def test_scientific_hashes_ignore_hardware_scheduling_fields(tmp_path: Path) -> None:
    """Changing cpus, jobs_per_gpu (gpu_shards), or maxwarn must NEVER change equil/chunk hashes."""
    for sub in ("run_a", "run_b"):
        (tmp_path / sub).mkdir()
    proj_a, store_a, pipe_a = _seed_ready_project(
        tmp_path / "run_a", replicates=1, total_time_ns=10.0, chunk_size_ns=10.0, membrane=False
    )
    proj_b, store_b, pipe_b = _seed_ready_project(
        tmp_path / "run_b", replicates=1, total_time_ns=10.0, chunk_size_ns=10.0, membrane=False
    )
    cfg_b = proj_b / "project.yaml"
    cfg_b.write_text(
        cfg_b.read_text(encoding="utf-8").replace(
            "  replicates: 1\n",
            "  replicates: 1\n  cpus: 12\n  jobs_per_gpu: 1\n",
        ),
        encoding="utf-8",
    )

    slurm_a = SlurmEngine(process_runner=_FakeSbatchRunner(), cluster_config=pipe_a.slurm)
    slurm_b = SlurmEngine(process_runner=_FakeSbatchRunner(), cluster_config=pipe_b.slurm)
    res_a = run_dynamics(proj_a, store_a, pipe_a, slurm_engine=slurm_a, maxwarn="0")
    res_b = run_dynamics(proj_b, store_b, pipe_b, slurm_engine=slurm_b, maxwarn="1")
    assert [s.task_id for s in res_a.submitted_jobs] == [s.task_id for s in res_b.submitted_jobs]


def test_split_equilibration_guard_and_prior_manifest_reuse(tmp_path: Path) -> None:
    """Reuses completed prior-manifest equilibration and fails fast rather than mixing equilibrations."""
    proj_dir, store, pipeline_cfg = _seed_ready_project(
        tmp_path, replicates=2, total_time_ns=10.0, chunk_size_ns=10.0, membrane=False
    )
    old_prefix = "systems/ryr2_lig1/md/equil/legacyhash01"
    for name in ("eq_final.gro", "eq_final.cpt", "eq_final.tpr"):
        store.put_bytes(f"{old_prefix}/{name}", b"equil-data", overwrite=True)
    receipt_key = f"{old_prefix}/equil_ryr2_lig1_legacy01_result.json"
    dummy_sha = "0" * 64
    receipt = {
        "task_id": "equil_ryr2_lig1_legacy01",
        "stage": "md_run",
        "engine": "gromacs_equil",
        "param_hash": "a" * 64,
        "status": "succeeded",
        "exit_code": 0,
        "duration_seconds": 12.5,
        "outputs": [
            {
                "logical_name": "eq_final_gro",
                "artifact_key": f"{old_prefix}/eq_final.gro",
                "sha256": dummy_sha,
                "size_bytes": 10,
                "kind": "gro",
            },
            {
                "logical_name": "eq_final_cpt",
                "artifact_key": f"{old_prefix}/eq_final.cpt",
                "sha256": dummy_sha,
                "size_bytes": 10,
                "kind": "cpt",
            },
            {
                "logical_name": "eq_final_tpr",
                "artifact_key": f"{old_prefix}/eq_final.tpr",
                "sha256": dummy_sha,
                "size_bytes": 10,
                "kind": "tpr",
            },
        ],
    }
    store.put_bytes(receipt_key, json.dumps(receipt).encode("utf-8"), overwrite=True)
    manifest_data = {
        "equil_tasks": [
            {
                "task_id": "equil_ryr2_lig1_legacy01",
                "md_system_id": 1,
                "system_name": "ryr2_lig1",
                "replicate": None,
                "receipt_key": receipt_key,
            }
        ],
        "chunk_tasks": [],
    }
    manifest_path = proj_dir / "dynamics_manifest.json"
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")

    fake_runner = _FakeSbatchRunner()
    slurm = SlurmEngine(process_runner=fake_runner, cluster_config=pipeline_cfg.slurm)
    res = run_dynamics(proj_dir, store, pipeline_cfg, slurm_engine=slurm)
    assert res.total_equil_tasks == 0
    expected_chunks = 2
    assert res.total_chunk_tasks == expected_chunks

    # Second restart after manifest overwrite still finds the promoted canonical equilibration.
    res_second = run_dynamics(proj_dir, store, pipeline_cfg, dry_run=True)
    assert res_second.total_equil_tasks == 0

    # Separate project with completed chunk in DB but missing equilibration must fail fast.
    guard_root = tmp_path / "guard"
    guard_root.mkdir()
    proj_guard, store_guard, pipe_guard = _seed_ready_project(
        guard_root, replicates=2, total_time_ns=10.0, chunk_size_ns=10.0, membrane=False
    )
    db_engine, factory = open_project_db(proj_guard, create_if_missing=False)
    try:
        with session_scope(factory) as session:
            session.add(
                TrajectoryChunk(
                    md_system_id=1,
                    replicate=1,
                    chunk_index=1,
                    start_ns=0.0,
                    end_ns=10.0,
                    status="completed",
                    tpr_artifact_key=None,
                    xtc_artifact_key=None,
                    cpt_artifact_key=None,
                )
            )
    finally:
        db_engine.dispose()

    with pytest.raises(OrchestrationError, match="Refusing to run a new equilibration"):
        run_dynamics(proj_guard, store_guard, pipe_guard, dry_run=True)


def test_reuses_equilibration_from_3nf_artifacts_without_manifest(tmp_path: Path) -> None:
    """Reuses a completed legacy equilibration recorded in 3NF `artifacts` even without a manifest."""
    proj_dir, store, pipeline_cfg = _seed_ready_project(
        tmp_path, replicates=2, total_time_ns=10.0, chunk_size_ns=10.0, membrane=False
    )
    old_prefix = "systems/ryr2_lig1/md/equil/legacyhash99"
    dummy_sha = "1" * 64
    for name in ("eq_final.gro", "eq_final.cpt", "eq_final.tpr"):
        store.put_bytes(f"{old_prefix}/{name}", b"equil-from-db", overwrite=True)
    db_engine, factory = open_project_db(proj_dir, create_if_missing=False)
    try:
        with session_scope(factory) as session:
            for ext in ("gro", "cpt", "tpr"):
                session.add(
                    Artifact(
                        key=f"{old_prefix}/eq_final.{ext}",
                        sha256=dummy_sha,
                        size_bytes=13,
                        kind=ext,
                    )
                )
            session.add(
                TrajectoryChunk(
                    md_system_id=1,
                    replicate=1,
                    chunk_index=1,
                    start_ns=0.0,
                    end_ns=10.0,
                    status="completed",
                    tpr_artifact_key=None,
                    xtc_artifact_key=None,
                    cpt_artifact_key=None,
                )
            )
    finally:
        db_engine.dispose()

    fake_runner = _FakeSbatchRunner()
    slurm = SlurmEngine(process_runner=fake_runner, cluster_config=pipeline_cfg.slurm)
    res = run_dynamics(proj_dir, store, pipeline_cfg, slurm_engine=slurm)
    assert res.total_equil_tasks == 0
    expected_chunks = 2
    assert res.total_chunk_tasks == expected_chunks
