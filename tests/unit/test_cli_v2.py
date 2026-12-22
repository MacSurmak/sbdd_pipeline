"""Combat-grade unit tests for v2 CLI (`sbdd watch`, `sbdd doctor`, `sbdd worker`)."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from unittest.mock import patch
import pytest
from rich.console import Console

from sbdd.cli import (
    MonitorState,
    collect_doctor_checks,
    compute_interpolated_step,
    dispatch,
    format_eta,
    format_steps,
    format_time_ns,
    run_doctor,
)
from sbdd.cli.monitor import TelemetryDict
from sbdd.domain.errors import OrchestrationError
from sbdd.orchestration import SlurmEngine


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "?"),
        (math.nan, "?"),
        (math.inf, "?"),
        (42, "42"),
        (1_500, "1.5K"),
        (250_000, "250K"),
        (2_500_000, "2.50M"),
        (1_250_000_000, "1.25G"),
    ],
)
def test_format_steps_boundary_table(raw: int | float | None, expected: str) -> None:
    assert format_steps(raw) == expected


@pytest.mark.parametrize(
    ("ps", "expected"),
    [
        (None, ""),
        (math.nan, ""),
        (250.0, "250.0 ps"),
        (15_000.0, "15.0 ns"),
        (2_500_000.0, "2.50 us"),
    ],
)
def test_format_time_ns_boundary_table(ps: float | None, expected: str) -> None:
    assert format_time_ns(ps) == expected


def test_format_eta_boundaries_and_invalid_values() -> None:
    fixed_now = datetime(2026, 12, 15, 10, 0, 0)
    assert format_eta(None, now=fixed_now) == "--:--"
    assert format_eta(-5.0, now=fixed_now) == "--:--"
    assert format_eta(45.0, now=fixed_now) == "45s (ETA: 10:00)"
    assert format_eta(125.0, now=fixed_now) == "2m 05s (ETA: 10:02)"
    assert format_eta(3_660.0, now=fixed_now) == "1h 01m (ETA: 11:01)"
    assert format_eta(90_000.0, now=fixed_now) == "1d 01h (ETA: 16.12 11:00)"


def test_monitor_state_ingestion_nesting_interpolation_exit_and_eviction() -> None:
    state = MonitorState()
    t0 = 1_000.0
    expected_interp_step = 2000

    md_payload: TelemetryDict = {
        "task": "RUN_MD_CHUNK_1_GAT1_LIG01 (#1) (rep1)",
        "tool": "mdrun",
        "node": "bigcomp",
        "step": 1000,
        "total": 10000,
        "dt_ps": 0.004,
        "performance": {"instant_ns_day": 86.4},
        "hardware": {
            "gpu": {
                "model": "NVIDIA GeForce RTX 5090",
                "utilization_gpu_pct": 98,
                "power_watts": 420.5,
            }
        },
        "eta": "12m 00s",
    }
    assert state.ingest_payload(md_payload, now=t0) == []
    rec = state.tasks["RUN_MD_CHUNK_1_GAT1_LIG01 (#1) (rep1)"]
    assert rec.display_name == "MD: GAT1_LIG01 (#1)"
    assert rec.gpu == "RTX 5090 (98%)"
    assert rec.power == "420.5 W"
    assert rec.rate_steps_s == pytest.approx(250.0)

    interp_step, step_markup = compute_interpolated_step(rec, now=t0 + 4.0)
    assert interp_step == expected_interp_step
    assert "2.0K/10.0K" in step_markup
    assert "8.0 ps" in step_markup

    sub_payload: TelemetryDict = {
        "task": "sub_mmpbsa_01",
        "parent_task": "RUN_MD_CHUNK_1_GAT1_LIG01 (#1) (rep1)",
        "subtask_label": "PBSA Frame Batch 1",
        "tool": "mmpbsa",
        "step": 5,
        "total": 10,
        "hardware": {"cpu": {"allocated_cores": 8}, "memory": {"ram_used_mb": 4096.0}},
    }
    state.ingest_payload(sub_payload, now=t0 + 1.0)
    sub_rec = state.tasks["sub_mmpbsa_01"]
    assert sub_rec.is_subtask is True
    assert sub_rec.gpu == "CPU (8c)"
    assert sub_rec.power == " 4.0 GB"

    # Evicting stale parent removes child tree too
    evicted = state.evict_stale(now=t0 + 25.0, timeout_s=20.0)
    assert set(evicted) == {"RUN_MD_CHUNK_1_GAT1_LIG01 (#1) (rep1)", "sub_mmpbsa_01"}
    assert state.tasks == {}

    # Explicit exit event removes task immediately
    state.ingest_payload(md_payload, now=t0 + 30.0)
    exited = state.ingest_payload(
        {"task": "RUN_MD_CHUNK_1_GAT1_LIG01 (#1) (rep1)", "event": "exit"},
        now=t0 + 31.0,
    )
    assert exited == ["RUN_MD_CHUNK_1_GAT1_LIG01 (#1) (rep1)"]
    assert state.tasks == {}


def test_doctor_passes_on_healthy_config_and_fails_on_missing_or_readonly_resources(
    tmp_path: Path,
) -> None:
    store_dir = tmp_path / "sbdd_store"
    store_dir.mkdir()
    gmx = tmp_path / "gmx"
    unidock = tmp_path / "unidock"
    orca = tmp_path / "orca"
    schrodinger = tmp_path / "schrodinger"
    sif = tmp_path / "schrodinger.sif"
    for tool_path in (gmx, unidock, orca, schrodinger):
        tool_path.write_text("#!/bin/sh\n", encoding="utf-8")
        tool_path.chmod(0o755)
    sif.write_text("sif-placeholder\n", encoding="utf-8")

    cfg_path = tmp_path / "pipeline.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "schema_version: 2",
                "cluster_name: lab-cluster",
                "storage:",
                "  backend: nfs",
                f"  nfs_root: {store_dir}",
                "slurm:",
                "  partition: main",
                "  gres_gpu: gpu:1",
                "  max_concurrent_jobs: 12",
                "tools:",
                f"  schrodinger_sif: {sif}",
                f"  schrodinger_bin: {schrodinger}",
                f"  gromacs_bin: {gmx}",
                f"  unidock_bin: {unidock}",
                f"  orca_bin: {orca}",
                "  conda_env: sbdd_cluster_env",
            ]
        ),
        encoding="utf-8",
    )

    fake_spec = type("_FakeSpec", (), {"origin": "/opt/miniforge3/envs/sbdd_cluster_env/lib/admet_ai/__init__.py"})()
    with (
        patch("sbdd.cli.doctor.shutil.which", return_value="/usr/bin/slurm_mock"),
        patch("sbdd.cli.doctor.sys.version_info", (3, 14, 0, "final", 0)),
        patch("sbdd.cli.doctor.importlib.util.find_spec", return_value=fake_spec),
    ):
        checks = collect_doctor_checks(config_path=cfg_path)
        assert all(item.passed for item in checks), checks
        by_name = {item.name: item for item in checks}
        assert by_name["pkg:admet_ai"].passed is True
        code = run_doctor(config_path=cfg_path, console=Console(record=True))
        assert code == 0

    with (
        patch("sbdd.cli.doctor.shutil.which", return_value="/usr/bin/slurm_mock"),
        patch("sbdd.cli.doctor.sys.version_info", (3, 14, 0, "final", 0)),
        patch("sbdd.cli.doctor.importlib.util.find_spec", return_value=None),
    ):
        missing_pkg = {item.name: item for item in collect_doctor_checks(config_path=cfg_path)}
        assert missing_pkg["pkg:admet_ai"].passed is False
        assert "NOT IMPORTABLE" in missing_pkg["pkg:admet_ai"].detail

    # Read-only artifact store and non-executable binary MUST fail doctor
    store_dir.chmod(0o555)
    unidock.chmod(0o644)
    try:
        with (
            patch("sbdd.cli.doctor.shutil.which", return_value="/usr/bin/slurm_mock"),
            patch("sbdd.cli.doctor.sys.version_info", (3, 14, 0, "final", 0)),
        ):
            ro_checks = {
                item.name: item for item in collect_doctor_checks(config_path=cfg_path)
            }
            assert ro_checks["artifact_store"].passed is False
            assert "NOT WRITABLE" in ro_checks["artifact_store"].detail
            assert ro_checks["tool:unidock_bin"].passed is False
            assert "NOT EXECUTABLE" in ro_checks["tool:unidock_bin"].detail
            assert run_doctor(config_path=cfg_path, console=Console(record=True)) == 1
    finally:
        store_dir.chmod(0o755)
        unidock.chmod(0o755)

    # Delete store_dir and unidock to verify fail-fast detection
    store_dir.rmdir()
    unidock.unlink()
    with (
        patch("sbdd.cli.doctor.shutil.which", return_value="/usr/bin/slurm_mock"),
        patch("sbdd.cli.doctor.sys.version_info", (3, 14, 0, "final", 0)),
    ):
        failed = {
            item.name: item.passed
            for item in collect_doctor_checks(config_path=cfg_path)
        }
        assert failed["artifact_store"] is False
        assert failed["tool:unidock_bin"] is False
        assert run_doctor(config_path=cfg_path, console=Console(record=True)) == 1

    # Missing config file fails fast cleanly
    assert run_doctor(config_path=tmp_path / "nope.yaml", console=Console(record=True)) == 1


def test_cli_dispatch_watch_doctor_and_worker_fail_fast(tmp_path: Path) -> None:
    with patch("sbdd.cli.main.run_monitor") as mock_watch:
        assert dispatch(["watch", "--port", "9099"]) == 0
        mock_watch.assert_called_once_with(port=9099)

    with patch("sbdd.cli.main.run_doctor", return_value=0) as mock_doc:
        assert dispatch(["doctor"]) == 0
        mock_doc.assert_called_once_with(config_path=None)

    cfg_path = tmp_path / "pipeline.yaml"
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    cfg_path.write_text(
        "\n".join(
            [
                "schema_version: 2",
                "cluster_name: lab-cluster",
                "storage:",
                "  backend: nfs",
                f"  nfs_root: {store_dir}",
                "slurm:",
                "  partition: main",
                "tools:",
                "  gromacs_bin: /opt/containers/bin/gmx",
                "  unidock_bin: /opt/containers/bin/unidock",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(OrchestrationError, match="not found"):
        dispatch(["worker", str(tmp_path / "missing_spec.json"), "--config", str(cfg_path)])


def test_cli_routes_dock_redock_tables_and_worker_store_uri(tmp_path: Path) -> None:
    for subcmd in ("dock", "redock", "tables"):
        with patch("sbdd.cli.main.handle_project_command", return_value=0) as mock_h:
            assert dispatch([subcmd]) == 0
            mock_h.assert_called_once()

    cfg_path = tmp_path / "pipeline.yaml"
    store_dir = tmp_path / "store_uri"
    store_dir.mkdir()
    cfg_path.write_text(
        "\n".join(
            [
                "schema_version: 2",
                "cluster_name: lab-cluster",
                "storage:",
                "  backend: nfs",
                f"  nfs_root: {store_dir}",
                "slurm:",
                "  partition: main",
                "tools:",
                "  gromacs_bin: /opt/containers/bin/gmx",
                "  unidock_bin: /opt/containers/bin/unidock",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(OrchestrationError, match="not found in store"):
        dispatch(["worker", "store://_runs/demo/prep/missing_spec.json", "--config", str(cfg_path)])


def test_slurm_engine_wait_for_jobs_polls_squeue_me_until_clear(tmp_path: Path) -> None:
    counter_file = tmp_path / "calls.txt"
    fake_squeue = tmp_path / "fake_squeue.py"
    fake_squeue.write_text(
        "#!/usr/bin/env python3\n"
        "from pathlib import Path\n"
        "import sys\n"
        f"cf = Path({str(counter_file)!r})\n"
        "n = int(cf.read_text()) + 1 if cf.exists() else 1\n"
        "cf.write_text(str(n))\n"
        "assert '--me' in sys.argv\n"
        "if n == 1:\n"
        "    print('9001')\n"
        "    print('9999')\n"
        "else:\n"
        "    print('9999')\n",
        encoding="utf-8",
    )
    fake_squeue.chmod(0o755)
    eng = SlurmEngine(squeue_bin=str(fake_squeue))
    eng.wait_for_jobs(["9001"], cwd=tmp_path, poll_interval_s=0.01)
    expected_polls = 2
    assert int(counter_file.read_text(encoding="utf-8")) == expected_polls
