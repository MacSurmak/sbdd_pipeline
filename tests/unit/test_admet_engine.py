"""Combat-grade tests for CPU-only ADMET-AI 2.0.1 worker, adapter, Slurm batching, and 104-column ingestion."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import math
from pathlib import Path
from typing import Final

import pytest
from sqlalchemy import select

from sbdd.config import PipelineConfig, SlurmClusterConfig, StorageConfig, ToolRuntimeConfig
from sbdd.db import (
    DockingPose,
    DockingRun,
    DockingRunPose,
    Library,
    ReceptorFrame,
    Substance,
    SubstanceAdmet,
    SubstanceAdmetBulkRow,
    Target,
    bulk_upsert_substance_admet,
    init_project_db,
    register_artifact,
    session_scope,
)
from sbdd.domain.chem.descriptors import (
    ADMET_AI_ALL_COLUMNS,
    ADMET_AI_ENGINE_NAME,
    ADMET_AI_MODEL_VERSION,
    compute_admet_ai_param_hash,
)
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.admet import (
    AdmetAiAdapter,
    AdmetAiTaskConfig,
    parse_admet_predictions_csv,
    register_admet_adapters,
)
from sbdd.engines.admet.worker import run_admet_batch
from sbdd.orchestration import (
    EngineRegistry,
    SlurmEngine,
    SlurmJobSubmission,
    TaskOutputArtifact,
    TaskResult,
    TaskSpec,
    format_slurm_job_name,
    init_project,
)
from sbdd.orchestration.docking_service import export_docking_tables
from sbdd.orchestration.import_service import PROJECT_DB_FILENAME
from sbdd.orchestration.profile_service import (
    reconcile_profile_manifest,
    run_profile,
)
from sbdd.orchestration.telemetry import TelemetryDict
from sbdd.storage import NfsArtifactStore

EXPECTED_ENDPOINT_COUNT: Final[int] = 104
EXPECTED_TWO_MOLS: Final[int] = 2
EXPECTED_FIVE_MOLS: Final[int] = 5
EXPECTED_FOUR_CPUS: Final[int] = 4
MAX_SLURM_JOB_NAME_LEN: Final[int] = 32
EXPECTED_TELEMETRY_CHUNKS: Final[int] = 3


class _CaptureTelemetrySink:
    def __init__(self) -> None:
        self.packets: list[TelemetryDict] = []

    def emit(self, payload: TelemetryDict) -> None:
        self.packets.append(payload)


class _FakeSlurmEngine(SlurmEngine):
    def __init__(self, cluster_config: SlurmClusterConfig) -> None:
        super().__init__(cluster_config=cluster_config)
        self.submitted_specs: list[TaskSpec] = []

    def submit_task(
        self,
        spec: TaskSpec,
        *,
        worker_argv: Sequence[str],
        log_dir: Path,
        afterok_job_ids: Sequence[str] = (),
    ) -> SlurmJobSubmission:
        del worker_argv, log_dir, afterok_job_ids
        self.submitted_specs.append(spec)
        jid = str(90000 + len(self.submitted_specs))
        return SlurmJobSubmission(
            task_id=spec.task_id,
            slurm_job_id=jid,
            receipt_key=f"{spec.output_prefix}/{spec.task_id}_result.json",
        )


def _synthetic_prediction_row(offset: float) -> dict[str, float]:
    return {
        csv_col: round(0.01 * (idx + 1) + offset, 6)
        for idx, (csv_col, _) in enumerate(ADMET_AI_ALL_COLUMNS)
    }


def _fake_predict_chunk(smiles_batch: Sequence[str]) -> Sequence[Mapping[str, float]]:
    return [_synthetic_prediction_row(0.001 * len(smi)) for smi in smiles_batch]


def _seed_bench_project(proj_dir: Path, store: NfsArtifactStore) -> None:
    init_project(proj_dir, project_id="admet_proj")
    _, factory = init_project_db(proj_dir / PROJECT_DB_FILENAME, create_if_missing=False)
    with session_scope(factory) as session:
        rec_ref = store.put_bytes("receptors/26IV/ready.pdb", b"ATOM\nEND\n", overwrite=True)
        p1_ref = store.put_bytes("docking/p1.sdf", b"M  END\n$$$$\n", overwrite=True)
        p2_ref = store.put_bytes("docking/p2.sdf", b"M  END\n$$$$\n", overwrite=True)
        register_artifact(session, rec_ref, kind="receptor_pdb")
        register_artifact(session, p1_ref, kind="docked_poses_sdf")
        register_artifact(session, p2_ref, kind="docked_poses_sdf")

        tgt = Target(name="26IV")
        session.add(tgt)
        session.flush()
        frame = ReceptorFrame(
            target_id=tgt.id,
            name="26IV_frame",
            source_type="crystal",
            state="ready",
            artifact_key=rec_ref.key,
        )
        lib = Library(name="bench")
        session.add_all([frame, lib])
        session.flush()

        sub1 = Substance(
            inchikey="BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
            smiles="CC(=O)Oc1ccccc1C(=O)O",
            name="ASPIRIN",
            res_name="ASP",
            state="ready",
        )
        sub2 = Substance(
            inchikey="RYYVLZVUVIJVGH-UHFFFAOYSA-N",
            smiles="Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            name="CAFFEINE",
            res_name="CAF",
            state="ready",
        )
        sub1.libraries.append(lib)
        sub2.libraries.append(lib)
        session.add_all([sub1, sub2])
        session.flush()

        run = DockingRun(name="screen_bench", mode="screening")
        session.add(run)
        session.flush()
        pose1 = DockingPose(
            receptor_frame_id=frame.id,
            substance_id=sub1.id,
            engine="unidock",
            param_hash="a" * 64,
            mode_index=1,
            vina_affinity=-10.4,
            ligand_efficiency=None,
            artifact_key=p1_ref.key,
        )
        pose2 = DockingPose(
            receptor_frame_id=frame.id,
            substance_id=sub2.id,
            engine="unidock",
            param_hash="a" * 64,
            mode_index=1,
            vina_affinity=-8.4,
            ligand_efficiency=None,
            artifact_key=p2_ref.key,
        )
        session.add_all([pose1, pose2])
        session.flush()
        session.add_all(
            [
                DockingRunPose(docking_run_id=run.id, docking_pose_id=pose1.id),
                DockingRunPose(docking_run_id=run.id, docking_pose_id=pose2.id),
            ]
        )


def test_admet_worker_batch_telemetry_and_fail_fast(tmp_path: Path) -> None:
    """Verifies chunked 104-column CSV output, CPU telemetry, and fail-fast on non-finite/missing endpoint."""
    in_csv = tmp_path / "input.csv"
    with in_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["substance_id", "inchikey", "smiles"])
        for idx in range(1, EXPECTED_FIVE_MOLS + 1):
            w.writerow([idx, f"IK{idx:012d}-UHFFFAOYSA-N", "C" * idx])

    out_csv = tmp_path / "admet_predictions.csv"
    out_meta = tmp_path / "admet_meta.json"
    sink = _CaptureTelemetrySink()
    meta = run_admet_batch(
        in_csv,
        out_csv,
        out_meta,
        chunk_size=2,
        num_workers=2,
        predict_fn=_fake_predict_chunk,
        telemetry_sink=sink,
    )
    assert meta["molecule_count"] == EXPECTED_FIVE_MOLS
    assert meta["endpoint_count"] == EXPECTED_ENDPOINT_COUNT
    assert meta["model_version"] == ADMET_AI_MODEL_VERSION
    assert len(sink.packets) == EXPECTED_TELEMETRY_CHUNKS
    assert sink.packets[0]["tool"] == ADMET_AI_ENGINE_NAME
    assert sink.packets[-1]["step"] == EXPECTED_FIVE_MOLS
    assert sink.packets[-1]["total"] == EXPECTED_FIVE_MOLS

    parsed = parse_admet_predictions_csv(out_csv)
    assert len(parsed) == EXPECTED_FIVE_MOLS
    assert len(parsed[0][2]) == EXPECTED_ENDPOINT_COUNT

    # Fail-fast on non-finite prediction
    def _bad_inf_predict(smiles_batch: Sequence[str]) -> Sequence[Mapping[str, float]]:
        row = _synthetic_prediction_row(0.0)
        row["hERG"] = math.inf
        return [row for _ in smiles_batch]

    with pytest.raises(OrchestrationError, match="non-finite"):
        run_admet_batch(
            in_csv,
            tmp_path / "bad.csv",
            tmp_path / "bad.json",
            chunk_size=EXPECTED_FIVE_MOLS,
            predict_fn=_bad_inf_predict,
            telemetry_sink=sink,
        )

    # Fail-fast on missing endpoint
    def _missing_col_predict(smiles_batch: Sequence[str]) -> Sequence[Mapping[str, float]]:
        row = _synthetic_prediction_row(0.0)
        del row["hERG"]
        return [row for _ in smiles_batch]

    with pytest.raises(OrchestrationError, match="missing endpoint 'hERG'"):
        run_admet_batch(
            in_csv,
            tmp_path / "bad2.csv",
            tmp_path / "bad2.json",
            chunk_size=EXPECTED_FIVE_MOLS,
            predict_fn=_missing_col_predict,
            telemetry_sink=sink,
        )


def test_admet_adapter_cpu_only_and_job_name() -> None:
    """Ensures AdmetAiAdapter strictly requests gpus=0 and formats concise Slurm job names."""
    registry = EngineRegistry()
    register_admet_adapters(
        registry, python_bin="/opt/miniforge3/envs/sbdd_cluster_env/bin/python"
    )
    adapter = registry.get("profiling", ADMET_AI_ENGINE_NAME)
    assert isinstance(adapter, AdmetAiAdapter)
    assert adapter.stage == "profiling"
    assert adapter.default_resources().gpus == 0

    cmd = adapter.build_command(
        {"input_csv": Path("../in/input.csv")},
        Path("."),
        AdmetAiTaskConfig(chunk_size=50, num_workers=4, cpus=EXPECTED_FOUR_CPUS, mem_gb=8),
    )
    assert cmd.resources.gpus == 0
    assert cmd.resources.cpus == EXPECTED_FOUR_CPUS
    assert "sbdd.engines.admet.worker" in cmd.argv

    spec = TaskSpec(
        task_id="admet_batch007_abcdef123456",
        stage="profiling",
        engine=ADMET_AI_ENGINE_NAME,
        param_hash=compute_admet_ai_param_hash(),
        command=cmd,
        inputs=(),
        output_prefix="profiling/admet/abcdef123456/admet_batch007_abcdef123456",
    )
    job_name = format_slurm_job_name(spec)
    assert job_name == "admet_batch007"
    assert len(job_name) <= MAX_SLURM_JOB_NAME_LEN


def test_admet_slurm_submit_reconcile_cache_hit_and_csv_export(tmp_path: Path) -> None:
    """End-to-end test: Slurm ADMET-AI submit -> ACID 104-col reconcile -> CSV export -> cache hit."""
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    nfs_root = tmp_path / "nfs_store"
    nfs_root.mkdir()
    store = NfsArtifactStore(root_dir=nfs_root)
    _seed_bench_project(proj_dir, store)

    pipeline_cfg = PipelineConfig(
        cluster_name="lab-cluster",
        storage=StorageConfig(backend="nfs", nfs_root=nfs_root),
        slurm=SlurmClusterConfig(partition="main", max_concurrent_jobs=8),
        tools=ToolRuntimeConfig(),
    )
    fake_slurm = _FakeSlurmEngine(pipeline_cfg.slurm)
    res = run_profile(
        proj_dir,
        library="bench",
        physchem_only=False,
        batch_size=10,
        pipeline_cfg=pipeline_cfg,
        store=store,
        slurm_engine=fake_slurm,
    )
    assert res.admet_execution_mode == "slurm"
    assert len(res.submitted_jobs) == 1
    assert res.manifest_path is not None
    spec = fake_slurm.submitted_specs[0]
    assert spec.command.resources.gpus == 0

    work_dir = tmp_path / "node_work"
    work_dir.mkdir()
    local_in = work_dir / "input.csv"
    store.get_file(spec.inputs[0].artifact_key, local_in)
    local_out = work_dir / "admet_predictions.csv"
    local_meta = work_dir / "admet_meta.json"
    meta = run_admet_batch(
        local_in,
        local_out,
        local_meta,
        chunk_size=1,
        predict_fn=_fake_predict_chunk,
        telemetry_sink=_CaptureTelemetrySink(),
    )
    csv_ref = store.put_file(
        f"{spec.output_prefix}/admet_predictions.csv", local_out, overwrite=True
    )
    receipt = TaskResult(
        task_id=spec.task_id,
        stage=spec.stage,
        engine=spec.engine,
        param_hash=spec.param_hash,
        status="succeeded",
        exit_code=0,
        duration_seconds=0.5,
        outputs=(
            TaskOutputArtifact(
                logical_name="admet_csv",
                artifact_key=csv_ref.key,
                sha256=csv_ref.sha256,
                size_bytes=csv_ref.size_bytes,
                kind="csv",
            ),
        ),
        metrics={"model_version": str(meta["model_version"]), "molecule_count": 2},
    )
    store.put_bytes(
        f"{spec.output_prefix}/{spec.task_id}_result.json",
        receipt.model_dump_json(indent=2).encode("utf-8"),
        overwrite=True,
    )

    rec = reconcile_profile_manifest(proj_dir, store, manifest_path=res.manifest_path)
    assert rec.admet_ingested == EXPECTED_TWO_MOLS
    assert rec.pending_tasks == ()
    assert rec.failed_tasks == ()

    _, factory = init_project_db(proj_dir / PROJECT_DB_FILENAME, create_if_missing=False)
    with session_scope(factory) as session:
        admet_rows = list(session.scalars(select(SubstanceAdmet)).all())
        assert len(admet_rows) == EXPECTED_TWO_MOLS
        assert admet_rows[0].herg is not None
        assert admet_rows[0].herg_drugbank_approved_percentile is not None

        with pytest.raises(ValueError, match="missing required endpoint column"):
            bulk_upsert_substance_admet(
                session,
                [
                    SubstanceAdmetBulkRow(
                        substance_id=admet_rows[0].substance_id,
                        engine=ADMET_AI_ENGINE_NAME,
                        model_version=ADMET_AI_MODEL_VERSION,
                        param_hash="z" * 64,
                        artifact_key=None,
                        values={"herg": 0.5},
                    )
                ],
            )

    out_csv = tmp_path / "screen_full.csv"
    export_docking_tables(proj_dir, run_name="screen_bench", out_path=out_csv)
    with out_csv.open("r", encoding="utf-8") as fh:
        exported = list(csv.DictReader(fh))
    assert len(exported) == EXPECTED_TWO_MOLS
    for csv_col, _ in ADMET_AI_ALL_COLUMNS:
        assert f"admet_{csv_col}" in exported[0]
        assert exported[0][f"admet_{csv_col}"] != ""

    res_cached = run_profile(
        proj_dir,
        library="bench",
        physchem_only=False,
        pipeline_cfg=pipeline_cfg,
        store=store,
        slurm_engine=fake_slurm,
    )
    assert res_cached.admet_execution_mode == "cache_hit"
    assert res_cached.admet_cached == EXPECTED_TWO_MOLS
    assert res_cached.submitted_jobs == ()
