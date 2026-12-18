"""Combat unit tests for compact Slurm job ID ranges and live wait status display."""

from __future__ import annotations

from pathlib import Path
from typing import Final
import pytest
from rich.console import Console

from sbdd.cli.project_cmds import _render_slurm_wait_view
from sbdd.config import SlurmClusterConfig
from sbdd.orchestration.contracts import CommandSpec, TaskSpec
from sbdd.orchestration.runner import ProcessResult, ProcessRunner
from sbdd.orchestration.slurm import (
    SlurmActiveJob,
    SlurmEngine,
    SlurmWaitSnapshot,
    format_job_id_ranges,
    format_slurm_job_name,
)

_EXPECTED_POLL_COUNT: Final[int] = 3
_EXPECTED_TOTAL_JOBS: Final[int] = 4


class _SequencedSqueueRunner(ProcessRunner):
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def run(
        self,
        command: CommandSpec,
        *,
        cwd: Path,
        stdin_text: str | None = None,
        base_env: dict[str, str] | None = None,
    ) -> ProcessResult:
        del cwd, stdin_text, base_env
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return ProcessResult(
            argv=command.argv,
            returncode=0,
            stdout=self._responses[idx],
            stderr="",
            duration_seconds=0.01,
        )


@pytest.mark.parametrize(
    ("raw_ids", "expected"),
    [
        ([], ""),
        (["29345"], "29345"),
        ([str(i) for i in range(29346, 29390)], "29346..29389"),
        (["29346", "29347", "29350", "29351", "29352", "29360"], "29346..29347, 29350..29352, 29360"),
        (["29346", "29347", "29348_1", "29348_2"], "29346..29347, 29348_1, 29348_2"),
    ],
)
def test_format_job_id_ranges(raw_ids: list[str], expected: str) -> None:
    assert format_job_id_ranges(raw_ids) == expected


def test_wait_for_jobs_emits_live_node_snapshots(tmp_path: Path) -> None:
    runner = _SequencedSqueueRunner(
        [
            (
                "29346|RUNNING|prep_lig_01|bigcomp|0:12\n"
                "29347|RUNNING|prep_lig_02|bigcomp|0:10\n"
                "29348|RUNNING|prep_lig_03|RTX4060|0:05\n"
                "29349|PENDING|prep_lig_04|(Priority)|0:00\n"
                "99999|RUNNING|unrelated_job|other-node|1:00\n"
            ),
            "29349|RUNNING|prep_lig_04|user-B650MT|0:04\n",
            "",
        ]
    )
    engine = SlurmEngine(
        cluster_config=SlurmClusterConfig(partition="main", max_concurrent_jobs=8),
        process_runner=runner,
    )
    snapshots: list[SlurmWaitSnapshot] = []
    engine.wait_for_jobs(
        ["29346", "29347", "29348", "29349"],
        cwd=tmp_path,
        poll_interval_s=0.0,
        on_poll=snapshots.append,
    )

    assert len(snapshots) == _EXPECTED_POLL_COUNT
    first = snapshots[0]
    assert first.total == _EXPECTED_TOTAL_JOBS
    assert first.done == 0
    assert first.running == _EXPECTED_POLL_COUNT
    assert first.pending == 1
    assert first.nodes_summary == (("bigcomp", 2), ("RTX4060", 1))

    second = snapshots[1]
    assert second.done == _EXPECTED_POLL_COUNT
    assert second.running == 1
    assert second.nodes_summary == (("user-B650MT", 1),)

    final = snapshots[2]
    assert final.done == _EXPECTED_TOTAL_JOBS
    assert final.running == 0
    assert final.pending == 0


def test_render_slurm_wait_view_displays_nodes_and_running_table() -> None:
    snap = SlurmWaitSnapshot(
        total=44,
        done=12,
        running=2,
        pending=30,
        other=0,
        active_jobs=(
            SlurmActiveJob(
                job_id="29346",
                state="RUNNING",
                name="ligprep_[batch_01]",
                node="bigcomp",
                elapsed="01:23",
            ),
            SlurmActiveJob(
                job_id="29347",
                state="RUNNING",
                name="ligprep_batch_02",
                node="RTX4060",
                elapsed="00:45",
            ),
        ),
        nodes_summary=(("RTX4060", 1), ("bigcomp", 1)),
    )
    console = Console(record=True, width=120)
    console.print(_render_slurm_wait_view("phase2_prep", snap))
    rendered = console.export_text()
    assert "Done: 12/44" in rendered
    assert "Running: 2" in rendered
    assert "Pending: 30" in rendered
    assert "RTX4060 (1)" in rendered
    assert "bigcomp (1)" in rendered
    assert "29346" in rendered
    assert "ligprep_[batch_01]" in rendered


def test_format_slurm_job_name_compresses_long_batch_ids() -> None:
    spec = TaskSpec(
        task_id="dock_26IV_central_umotif_ctd_batch001_7bc71cd32c45",
        stage="docking",
        engine="unidock",
        param_hash="a" * 64,
        inputs=(),
        output_prefix="docking/test",
        command=CommandSpec(argv=("unidock",), timeout_seconds=60),
    )
    job_name = format_slurm_job_name(spec)
    max_len = 32
    assert len(job_name) <= max_len
    assert job_name.startswith("ud_")
    assert job_name.endswith("_b001")
    assert "7bc71cd32c45" not in job_name
