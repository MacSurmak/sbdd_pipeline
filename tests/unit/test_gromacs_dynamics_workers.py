"""Combat-grade unit tests for GROMACS equilibration and production chunk workers and adapters."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Literal
from unittest.mock import patch

from pydantic import ValidationError
import pytest

from sbdd.domain.errors import OrchestrationError
from sbdd.engines.gromacs.adapters import (
    GROMACS_EQUIL_ENGINE_NAME,
    GROMACS_PROD_ENGINE_NAME,
    GromacsEquilAdapter,
    GromacsEquilTaskConfig,
    GromacsMdpParams,
    GromacsProdChunkAdapter,
    GromacsProdChunkTaskConfig,
    register_gromacs_adapters,
)
from sbdd.engines.gromacs.equilibrate import (
    EquilibrationRequest,
    run_equilibration,
)
from sbdd.engines.gromacs.grompp import run_grompp_audited
from sbdd.engines.gromacs.mdp import generate_mdp_protocol
from sbdd.engines.gromacs.prod_chunk import (
    ProdChunkRequest,
    parse_ns_per_day_from_log,
    run_prod_chunk,
)
from sbdd.engines.gromacs.runtime import DEFAULT_MDP_TEMPLATES_DIR
from sbdd.orchestration.contracts import CommandSpec
from sbdd.orchestration.registry import EngineRegistry
from sbdd.orchestration.runner import ProcessResult, ProcessRunner
from sbdd.orchestration.telemetry import TelemetryDict


class _RecordingSink:
    """In-memory telemetry sink capturing emitted UDP payloads."""

    def __init__(self) -> None:
        self.events: list[TelemetryDict] = []

    def emit(self, payload: TelemetryDict) -> None:
        self.events.append(payload)


class _FakeProcessRunner(ProcessRunner):
    """Deterministic fake ProcessRunner for testing `gmx convert-tpr` calls."""

    def __init__(self, *, returncode: int = 0, stderr: str = "") -> None:
        self.returncode = returncode
        self.stderr = stderr
        self.calls: list[tuple[tuple[str, ...], Path]] = []

    def run(
        self,
        command: CommandSpec,
        *,
        cwd: Path,
        stdin_text: str | None = None,
        base_env: dict[str, str] | None = None,
    ) -> ProcessResult:
        del stdin_text, base_env
        self.calls.append((command.argv, cwd))
        if self.returncode == 0 and "-o" in command.argv:
            out_idx = command.argv.index("-o") + 1
            (cwd / command.argv[out_idx]).write_text("extended_tpr", encoding="utf-8")
        return ProcessResult(
            argv=command.argv,
            returncode=self.returncode,
            stdout="",
            stderr=self.stderr,
            duration_seconds=0.1,
        )


def _sample_mdp_params(*, is_membrane: bool = False) -> GromacsMdpParams:
    return GromacsMdpParams(
        is_membrane=is_membrane,
        temperature=310.0,
        chunk_ns=10.0,
        dt_ps="0.004",
        nstlist=40,
        verlet_buffer_tol="0.005",
        tau_t="1.0",
        compressibility_val="4.5e-5 4.5e-5" if is_membrane else "4.5e-5",
        tau_p="5.0",
        disp_corr_val="no" if is_membrane else "EnerPres",
        lincs_order=6,
        lincs_iter=2,
        restraint_forces=(1000, 200),
        prod_restraints_fc="0",
    )


@pytest.mark.parametrize(
    ("water", "flags", "should_fail"),
    [
        ("opc", "-nb gpu -pme gpu -bonded gpu -update gpu", True),
        ("opc", "-nb gpu -update   gpu", True),
        ("opc", "-nb gpu -pme gpu -bonded gpu -update cpu", False),
        ("opc3", "-nb gpu -pme gpu -bonded gpu -update gpu", False),
    ],
)
def test_water_gpu_update_guard(
    water: Literal["opc", "opc3"],
    flags: str,
    should_fail: bool,
) -> None:
    """Enforces physical fail-fast guard against `-update gpu` on 4-site OPC virtual sites."""
    mdp = _sample_mdp_params()
    if should_fail:
        with pytest.raises(ValidationError, match="-update gpu"):
            GromacsEquilTaskConfig(
                sys_name="gat1_lig1",
                water=water,
                posre_count=1,
                minim_flags="-nb cpu",
                eq_flags=flags,
                mdp_params=mdp,
            )
        with pytest.raises(ValidationError, match="-update gpu"):
            GromacsProdChunkTaskConfig(
                sys_name="gat1_lig1",
                water=water,
                chunk_ns=10.0,
                chunk_idx=1,
                posre_count=1,
                prod_flags=flags,
                mdp_params=mdp,
            )
    else:
        eq_cfg = GromacsEquilTaskConfig(
            sys_name="gat1_lig1",
            water=water,
            posre_count=1,
            minim_flags="-nb cpu",
            eq_flags=flags,
            mdp_params=mdp,
        )
        prod_cfg = GromacsProdChunkTaskConfig(
            sys_name="gat1_lig1",
            water=water,
            chunk_ns=10.0,
            chunk_idx=1,
            posre_count=1,
            prod_flags=flags,
            mdp_params=mdp,
        )
        assert eq_cfg.water == water
        assert prod_cfg.water == water


def test_gromacs_adapters_registration_and_command_specs(tmp_path: Path) -> None:
    """Verifies EngineRegistry registration, GPU ResourceSpec, argv, and collect_outputs."""
    registry = EngineRegistry()
    register_gromacs_adapters(
        registry,
        gromacs_bin="/opt/containers/bin/gmx",
        python_bin="/opt/miniforge3/envs/sbdd_cluster_env/bin/python",
    )

    equil_adapter = registry.get("md_run", GROMACS_EQUIL_ENGINE_NAME)
    prod_adapter = registry.get("md_run", GROMACS_PROD_ENGINE_NAME)
    assert isinstance(equil_adapter, GromacsEquilAdapter)
    assert isinstance(prod_adapter, GromacsProdChunkAdapter)
    expected_default_shards = 3
    expected_default_cpus = 6
    assert equil_adapter.default_resources().gpus == 0
    assert equil_adapter.default_resources().gpu_shards == expected_default_shards
    assert equil_adapter.default_resources().cpus == expected_default_cpus
    assert equil_adapter.default_resources().requeue is True
    assert prod_adapter.default_resources().gpus == 0
    assert prod_adapter.default_resources().gpu_shards == expected_default_shards
    assert prod_adapter.default_resources().cpus == expected_default_cpus
    assert prod_adapter.default_resources().requeue is True

    mdp = _sample_mdp_params(is_membrane=True)
    eq_cfg = GromacsEquilTaskConfig(
        sys_name="ryr2_c1",
        water="opc",
        cpus=12,
        posre_count=2,
        minim_flags="-nb cpu",
        eq_flags="-nb gpu -pme gpu -bonded gpu -update cpu",
        maxwarn=1,
        mdp_params=mdp,
    )
    staged_eq = {
        "input_gro": tmp_path / "sys.gro",
        "topol": tmp_path / "topol.top",
        "ndx": tmp_path / "index.ndx",
        "posre_0": tmp_path / "posre_prot.itp",
        "posre_1": tmp_path / "posre_lig.itp",
    }
    eq_spec = equil_adapter.build_command(staged_eq, tmp_path, eq_cfg)
    assert eq_spec.resources is not None
    expected_eq_cpus = 12
    assert eq_spec.resources.cpus == expected_eq_cpus
    assert (eq_spec.resources.gpus, eq_spec.resources.gpu_shards) == (0, expected_default_shards)
    eq_spec_excl = equil_adapter.build_command(
        staged_eq, tmp_path, eq_cfg.model_copy(update={"gpu_shards": 0})
    )
    assert eq_spec_excl.resources is not None
    assert (eq_spec_excl.resources.gpus, eq_spec_excl.resources.gpu_shards) == (1, 0)
    assert "--gmx_bin" in eq_spec.argv
    assert "/opt/containers/bin/gmx" in eq_spec.argv
    assert str(tmp_path / "posre_prot.itp") in eq_spec.argv
    assert str(tmp_path / "posre_lig.itp") in eq_spec.argv

    # Missing staged input must fail fast
    with pytest.raises(OrchestrationError, match="missing required staged input 'topol'"):
        equil_adapter.build_command({"input_gro": tmp_path / "sys.gro"}, tmp_path, eq_cfg)

    # collect_outputs for equilibration
    eq_work = tmp_path / "eq_work"
    eq_work.mkdir()
    for name in ("eq_final.gro", "eq_final.cpt", "eq_final.tpr", "grompp_audit.jsonl"):
        (eq_work / name).write_text("data\n", encoding="utf-8")
    eq_outputs, eq_metrics = equil_adapter.collect_outputs(eq_work, "ryr2_c1")
    assert set(eq_outputs) == {"eq_final_gro", "eq_final_cpt", "eq_final_tpr", "grompp_audit"}
    assert eq_metrics == {"equilibrated": True}

    # build_command & collect_outputs for production chunk
    prod_cfg = GromacsProdChunkTaskConfig(
        sys_name="ryr2_c1",
        water="opc3",
        chunk_ns=25.0,
        chunk_idx=3,
        cpus=16,
        posre_count=1,
        prod_flags="-nb gpu -pme gpu -bonded gpu -update gpu",
        mdp_params=mdp,
    )
    staged_prod = {
        "prev_gro": tmp_path / "prev.gro",
        "prev_cpt": tmp_path / "prev.cpt",
        "prev_tpr": tmp_path / "prev.tpr",
        "topol": tmp_path / "topol.top",
        "ndx": tmp_path / "index.ndx",
        "posre_0": tmp_path / "posre_prot.itp",
    }
    prod_spec = prod_adapter.build_command(staged_prod, tmp_path, prod_cfg)
    assert "--chunk_idx" in prod_spec.argv
    assert "3" in prod_spec.argv
    assert prod_spec.resources is not None
    expected_prod_cpus = 16
    assert prod_spec.resources.cpus == expected_prod_cpus

    prod_work = tmp_path / "prod_work"
    prod_work.mkdir()
    for name in (
        "out.gro",
        "out.cpt",
        "out.tpr",
        "sys_ref.tpr",
        "md_3.xtc",
        "grompp_audit.jsonl",
    ):
        (prod_work / name).write_text("payload\n", encoding="utf-8")
    (prod_work / "prod_chunk_meta.json").write_text(
        json.dumps(
            {
                "sys_name": "ryr2_c1",
                "chunk_idx": 3,
                "chunk_ns": 25.0,
                "xtc_filename": "md_3.xtc",
                "ns_per_day": 182.45,
            }
        ),
        encoding="utf-8",
    )
    prod_outputs, prod_metrics = prod_adapter.collect_outputs(prod_work, "ryr2_c1")
    assert set(prod_outputs) == {
        "out_gro",
        "out_cpt",
        "out_tpr",
        "sys_ref_tpr",
        "xtc",
        "grompp_audit",
        "meta",
    }
    expected_chunk_idx = 3
    assert prod_metrics["chunk_idx"] == expected_chunk_idx
    assert prod_metrics["chunk_ns"] == pytest.approx(25.0)
    assert prod_metrics["ns_per_day"] == pytest.approx(182.45)


def test_run_equilibration_preserves_anchor_restraints_and_symlinks(tmp_path: Path) -> None:
    """Verifies MDP generation, posre symlink deref, minim vs nvt/npt -r/-t semantics, and telemetry."""
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    input_gro = work_dir / "sys.gro"
    input_gro.write_text("initial_coords\n", encoding="utf-8")
    topol = work_dir / "topol.top"
    topol.write_text("#include \"posre.itp\"\n", encoding="utf-8")
    ndx = work_dir / "index.ndx"
    ndx.write_text("[ System ]\n1\n", encoding="utf-8")

    real_posre = tmp_path / "real_posre.itp"
    real_posre.write_text("[ position_restraints ]\n1 1 1000 1000 1000\n", encoding="utf-8")
    link_posre = work_dir / "posre.itp"
    link_posre.symlink_to(real_posre)

    grompp_calls: list[list[str]] = []
    mdrun_calls: list[list[str]] = []

    def _fake_grompp(
        cmd_without_maxwarn: list[str],
        sys_name: str,
        stage: str,
        maxwarn: int,
        audit_jsonl_path: Path,
        timeout_s: int,
        *,
        cwd: Path | None = None,
    ) -> None:
        del sys_name, maxwarn, timeout_s
        assert cwd == work_dir
        grompp_calls.append(list(cmd_without_maxwarn))
        (work_dir / f"{stage}.tpr").write_text(f"tpr_{stage}", encoding="utf-8")
        with audit_jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"stage": stage, "returncode": 0}) + "\n")

    def _fake_mdrun(cmd: list[str], *, cwd: Path) -> None:
        mdrun_calls.append(list(cmd))
        stage = cmd[cmd.index("-deffnm") + 1]
        (cwd / f"{stage}.gro").write_text(f"gro_{stage}", encoding="utf-8")
        (cwd / f"{stage}.cpt").write_text(f"cpt_{stage}", encoding="utf-8")

    sink = _RecordingSink()
    req = EquilibrationRequest(
        input_gro=input_gro,
        topol=topol,
        ndx=ndx,
        cpus=8,
        posre_files=(link_posre,),
        sys_name="gat1_test",
        minim_flags="-nb cpu",
        eq_flags="-nb gpu -pme gpu -update cpu",
        maxwarn=0,
        gmx_bin="gmx",
        mdp_params_json=_sample_mdp_params(is_membrane=False).model_dump_json(),
    )

    with (
        patch("sbdd.engines.gromacs.equilibrate.resolve_binary", return_value=Path("/usr/bin/gmx")),
        patch("sbdd.engines.gromacs.equilibrate.run_grompp_audited", side_effect=_fake_grompp),
        patch("sbdd.engines.gromacs.equilibrate.run_mdrun_live", side_effect=_fake_mdrun),
    ):
        final_gro, final_cpt, final_tpr = run_equilibration(
            req, work_dir=work_dir, telemetry_sink=sink
        )

    assert not link_posre.is_symlink()
    assert link_posre.read_text(encoding="utf-8") == real_posre.read_text(encoding="utf-8")
    assert final_gro == work_dir / "eq_final.gro"
    assert final_cpt == work_dir / "eq_final.cpt"
    assert final_tpr == work_dir / "eq_final.tpr"
    assert final_gro.is_file() and final_cpt.is_file() and final_tpr.is_file()

    # 8 stages: em_steep, em_lincs (minim), nvt_heat, nvt_therm, npt_posres_1000, npt_posres_200, npt_free_2fs, npt_equil
    expected_stage_count = 8
    assert len(grompp_calls) == expected_stage_count
    # Stage 1 (em_steep minim): -r input_gro, no -t, minim_flags
    assert "-t" not in grompp_calls[0]
    assert grompp_calls[0][grompp_calls[0].index("-r") + 1] == str(input_gro)
    assert "-nb" in mdrun_calls[0] and "cpu" in mdrun_calls[0]
    # Stage 2 (em_lincs minim): -r em_steep.gro, no -t, minim_flags
    assert "-t" not in grompp_calls[1]
    assert grompp_calls[1][grompp_calls[1].index("-r") + 1] == str(work_dir / "em_steep.gro")
    # Stage 3..8 (eq): -r locks onto post-minim anchor em_lincs.gro, passes -t prev_cpt, uses eq_flags
    anchor_gro = str(work_dir / "em_lincs.gro")
    for eq_idx in range(2, expected_stage_count):
        assert grompp_calls[eq_idx][grompp_calls[eq_idx].index("-r") + 1] == anchor_gro
        assert "-t" in grompp_calls[eq_idx]
        assert "gpu" in mdrun_calls[eq_idx]
    assert grompp_calls[2][grompp_calls[2].index("-t") + 1] == str(work_dir / "em_lincs.cpt")
    # Telemetry: 8 stage updates + 1 exit
    assert [ev["event"] for ev in sink.events] == ["update"] * expected_stage_count + ["exit"]


def test_run_equilibration_fails_fast_on_missing_protocol(tmp_path: Path) -> None:
    """Verifies fail-fast FileNotFoundError when neither protocol.txt nor mdp_params_json is provided."""
    req = EquilibrationRequest(
        input_gro=tmp_path / "sys.gro",
        topol=tmp_path / "topol.top",
        ndx=tmp_path / "index.ndx",
        cpus=4,
        posre_files=(),
        sys_name="broken_sys",
        minim_flags="-nb cpu",
        eq_flags="-nb gpu -update cpu",
        maxwarn=0,
    )
    with pytest.raises(FileNotFoundError, match=r"protocol\.txt"):
        run_equilibration(req, work_dir=tmp_path, telemetry_sink=_RecordingSink())


def test_run_prod_chunk_first_chunk_computes_exact_nsteps_and_meta(tmp_path: Path) -> None:
    """Verifies chunk 1 grompp nsteps math (10 ns / 0.004 ps = 2,500,000 steps) and metadata."""
    work_dir = tmp_path / "chunk1"
    work_dir.mkdir()
    prev_gro = work_dir / "eq_final.gro"
    prev_cpt = work_dir / "eq_final.cpt"
    prev_tpr = work_dir / "eq_final.tpr"
    topol = work_dir / "topol.top"
    ndx = work_dir / "index.ndx"
    for fp in (prev_gro, prev_cpt, prev_tpr, topol, ndx):
        fp.write_text("stub\n", encoding="utf-8")

    grompp_stages: list[str] = []

    def _fake_grompp(
        cmd_without_maxwarn: list[str],
        sys_name: str,
        stage: str,
        maxwarn: int,
        audit_jsonl_path: Path,
        timeout_s: int,
        *,
        cwd: Path | None = None,
    ) -> None:
        del cmd_without_maxwarn, sys_name, maxwarn, timeout_s
        assert cwd == work_dir
        grompp_stages.append(stage)
        (work_dir / "out.tpr").write_text("tpr_chunk_1", encoding="utf-8")
        audit_jsonl_path.write_text(json.dumps({"stage": stage}) + "\n", encoding="utf-8")

    def _fake_mdrun(cmd: list[str], *, cwd: Path) -> None:
        assert "-cpi" not in cmd
        (cwd / "md_1.gro").write_text("gro_1", encoding="utf-8")
        (cwd / "md_1.cpt").write_text("cpt_1", encoding="utf-8")
        (cwd / "md_1.xtc").write_text("xtc_1", encoding="utf-8")
        (cwd / "md_1.log").write_text(
            "Core t (s)   Wall t (s)        (%)\n"
            "Performance:      312.500        0.077\n",
            encoding="utf-8",
        )

    sink = _RecordingSink()
    req = ProdChunkRequest(
        prev_gro=prev_gro,
        prev_cpt=prev_cpt,
        prev_tpr=prev_tpr,
        topol=topol,
        ndx=ndx,
        chunk_ns=10.0,
        chunk_idx=1,
        cpus=8,
        posre_files=(),
        sys_name="gat1_c1",
        prod_flags="-nb gpu -pme gpu -update cpu",
        maxwarn=0,
        mdp_params_json=_sample_mdp_params(is_membrane=False).model_dump_json(),
    )
    with (
        patch("sbdd.engines.gromacs.prod_chunk.resolve_binary", return_value=Path("/usr/bin/gmx")),
        patch("sbdd.engines.gromacs.prod_chunk.run_grompp_audited", side_effect=_fake_grompp),
        patch("sbdd.engines.gromacs.prod_chunk.run_mdrun_live", side_effect=_fake_mdrun),
    ):
        meta_path = run_prod_chunk(req, work_dir=work_dir, telemetry_sink=sink)

    assert grompp_stages == ["prod_chunk_1"]
    assert "nsteps = 2500000" in (work_dir / "md_run.mdp").read_text(encoding="utf-8")
    assert (work_dir / "sys_ref.tpr").read_text(encoding="utf-8") == "tpr_chunk_1"
    assert (work_dir / "out.gro").read_text(encoding="utf-8") == "gro_1"
    assert (work_dir / "out.cpt").read_text(encoding="utf-8") == "cpt_1"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["chunk_idx"] == 1
    assert meta["xtc_filename"] == "md_1.xtc"
    assert meta["ns_per_day"] == pytest.approx(312.5)
    assert [ev["event"] for ev in sink.events] == ["update", "exit"]
    assert sink.events[-1]["ns_per_day"] == pytest.approx(312.5)


def test_run_prod_chunk_extension_normalizes_part_files(tmp_path: Path) -> None:
    """Verifies chunk >= 2 uses `gmx convert-tpr -extend`, `-cpi -noappend`, and `.partXXXX` rename."""
    work_dir = tmp_path / "chunk2"
    work_dir.mkdir()
    (work_dir / "prod.mdp").write_text("dt = 0.004\nnsteps = 2500000\n", encoding="utf-8")
    prev_gro = work_dir / "prev.gro"
    prev_cpt = work_dir / "prev.cpt"
    prev_tpr = work_dir / "prev.tpr"
    topol = work_dir / "topol.top"
    ndx = work_dir / "index.ndx"
    for fp in (prev_gro, prev_cpt, prev_tpr, topol, ndx):
        fp.write_text("stub\n", encoding="utf-8")

    fake_runner = _FakeProcessRunner(returncode=0)

    def _fake_mdrun(cmd: list[str], *, cwd: Path) -> None:
        assert "-cpi" in cmd
        assert "-noappend" in cmd
        (cwd / "md_2.part0002.gro").write_text("gro_2", encoding="utf-8")
        (cwd / "md_2.part0002.cpt").write_text("cpt_2", encoding="utf-8")
        (cwd / "md_2.part0002.xtc").write_text("xtc_2", encoding="utf-8")
        (cwd / "md_2.part0002.log").write_text(
            "Performance:      245.123        0.098\n",
            encoding="utf-8",
        )

    req = ProdChunkRequest(
        prev_gro=prev_gro,
        prev_cpt=prev_cpt,
        prev_tpr=prev_tpr,
        topol=topol,
        ndx=ndx,
        chunk_ns=25.0,
        chunk_idx=2,
        cpus=8,
        posre_files=(),
        sys_name="gat1_c1",
        prod_flags="-nb gpu -pme gpu -update cpu",
        maxwarn=0,
    )
    with (
        patch("sbdd.engines.gromacs.prod_chunk.resolve_binary", return_value=Path("/usr/bin/gmx")),
        patch("sbdd.engines.gromacs.prod_chunk.run_mdrun_live", side_effect=_fake_mdrun),
    ):
        meta_path = run_prod_chunk(
            req,
            work_dir=work_dir,
            runner=fake_runner,
            telemetry_sink=_RecordingSink(),
        )

    assert len(fake_runner.calls) == 1
    conv_argv = fake_runner.calls[0][0]
    assert "convert-tpr" in conv_argv
    assert conv_argv[conv_argv.index("-extend") + 1] == "25000"
    assert (work_dir / "md_2.xtc").is_file()
    assert not (work_dir / "md_2.part0002.xtc").exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["ns_per_day"] == pytest.approx(245.123)


def test_run_prod_chunk_fails_fast_on_convert_tpr_error(tmp_path: Path) -> None:
    """Verifies fail-fast OrchestrationError when `gmx convert-tpr` exits non-zero."""
    work_dir = tmp_path / "chunk2_fail"
    work_dir.mkdir()
    (work_dir / "prod.mdp").write_text("dt = 0.004\nnsteps = 1000\n", encoding="utf-8")
    req = ProdChunkRequest(
        prev_gro=work_dir / "prev.gro",
        prev_cpt=work_dir / "prev.cpt",
        prev_tpr=work_dir / "prev.tpr",
        topol=work_dir / "topol.top",
        ndx=work_dir / "index.ndx",
        chunk_ns=5.0,
        chunk_idx=2,
        cpus=4,
        posre_files=(),
        sys_name="gat1_fail",
        prod_flags="-nb gpu -update cpu",
        maxwarn=0,
    )
    with (
        patch("sbdd.engines.gromacs.prod_chunk.resolve_binary", return_value=Path("/usr/bin/gmx")),
        pytest.raises(OrchestrationError, match="gmx convert-tpr"),
    ):
        run_prod_chunk(
            req,
            work_dir=work_dir,
            runner=_FakeProcessRunner(returncode=1, stderr="corrupted tpr"),
            telemetry_sink=_RecordingSink(),
        )


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (None, None),
        ("No performance metrics here\n", None),
        ("Performance: 120.5 0.199\nPerformance: 198.75 0.121\n", 198.75),
    ],
)
def test_parse_ns_per_day_from_log(
    tmp_path: Path,
    content: str | None,
    expected: float | None,
) -> None:
    """Verifies ns/day log parser across missing, empty, and multi-entry GROMACS logs."""
    log_path = tmp_path / "md.log"
    if content is not None:
        log_path.write_text(content, encoding="utf-8")
    result = parse_ns_per_day_from_log(log_path)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


def test_run_grompp_audited_executes_in_explicit_cwd(tmp_path: Path) -> None:
    """Verifies `run_grompp_audited(..., cwd=...)` runs the child process inside `cwd`."""
    custom_dir = tmp_path / "isolated_work"
    custom_dir.mkdir()
    audit_file = custom_dir / "grompp_audit.jsonl"
    res = run_grompp_audited(
        cmd_without_maxwarn=[
            sys.executable,
            "-c",
            "import os; print(os.getcwd())",
        ],
        sys_name="cwd_test",
        stage="em_steep",
        maxwarn=0,
        audit_jsonl_path=audit_file,
        timeout_s=30,
        cwd=custom_dir,
    )
    assert res.returncode == 0
    assert Path(res.stdout.strip()).resolve() == custom_dir.resolve()
    assert audit_file.is_file()


def test_prod_chunk_collect_outputs_grompp_audit_contract(tmp_path: Path) -> None:
    """Chunk 1 requires non-empty grompp_audit.jsonl; extended chunks (chunk_idx > 1) do not."""
    adapter = GromacsProdChunkAdapter(gromacs_bin="/opt/containers/bin/gmx")

    # Extended chunk (chunk_idx == 2): convert-tpr runs without grompp, so grompp_audit.jsonl is empty.
    work_c2 = tmp_path / "chunk2"
    work_c2.mkdir()
    for name in ("out.gro", "out.cpt", "out.tpr", "sys_ref.tpr", "md_2.xtc"):
        (work_c2 / name).write_text("payload\n", encoding="utf-8")
    (work_c2 / "grompp_audit.jsonl").write_text("", encoding="utf-8")
    (work_c2 / "prod_chunk_meta.json").write_text(
        json.dumps(
            {
                "sys_name": "ryr2_c1",
                "chunk_idx": 2,
                "chunk_ns": 10.0,
                "xtc_filename": "md_2.xtc",
                "ns_per_day": 150.0,
            }
        ),
        encoding="utf-8",
    )
    outputs_c2, metrics_c2 = adapter.collect_outputs(work_c2, "ryr2_c1")
    assert "grompp_audit" not in outputs_c2
    assert set(outputs_c2) == {"out_gro", "out_cpt", "out_tpr", "sys_ref_tpr", "xtc", "meta"}
    expected_c2 = 2
    assert metrics_c2["chunk_idx"] == expected_c2

    # Initial chunk (chunk_idx == 1): grompp ran, so empty grompp_audit.jsonl must fail fast.
    work_c1 = tmp_path / "chunk1"
    work_c1.mkdir()
    for name in ("out.gro", "out.cpt", "out.tpr", "sys_ref.tpr", "md_1.xtc"):
        (work_c1 / name).write_text("payload\n", encoding="utf-8")
    (work_c1 / "grompp_audit.jsonl").write_text("", encoding="utf-8")
    (work_c1 / "prod_chunk_meta.json").write_text(
        json.dumps(
            {
                "sys_name": "ryr2_c1",
                "chunk_idx": 1,
                "chunk_ns": 10.0,
                "xtc_filename": "md_1.xtc",
                "ns_per_day": 150.0,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(OrchestrationError, match="grompp_audit.jsonl"):
        adapter.collect_outputs(work_c1, "ryr2_c1")


def test_mdp_protocol_wires_custom_pressure_bar(tmp_path: Path) -> None:
    """Verifies `pressure_bar` flows into `ref_p` for both soluble and membrane MDP suites."""
    templates_dir = DEFAULT_MDP_TEMPLATES_DIR
    out_sol = tmp_path / "sol"
    generate_mdp_protocol(
        templates_dir=templates_dir,
        outdir=out_sol,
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
        restraint_forces=[1000, 100],
        prod_restraints_fc="0",
        pressure_bar=2.5,
    )
    assert "ref-p                    = 2.5" in (out_sol / "prod.mdp").read_text(encoding="utf-8")
    assert "ref-p                    = 2.5" in (out_sol / "npt_equil.mdp").read_text(encoding="utf-8")

    out_mem = tmp_path / "mem"
    generate_mdp_protocol(
        templates_dir=templates_dir,
        outdir=out_mem,
        is_membrane=True,
        temperature=310.15,
        chunk_ns=10.0,
        dt_ps="0.004",
        nstlist=100,
        verlet_buffer_tol="0.005",
        tau_t="1.0",
        compressibility_val="4.5e-5",
        tau_p="5.0",
        disp_corr_val="no",
        lincs_order=6,
        lincs_iter=2,
        restraint_forces=[1000, 100],
        prod_restraints_fc="0",
        pressure_bar=1.0,
    )
    assert "ref-p                    = 1.0 1.0" in (out_mem / "prod.mdp").read_text(encoding="utf-8")
    assert "ref-p                    = 1.0 1.0" in (out_mem / "npt_equil.mdp").read_text(encoding="utf-8")


def test_prod_chunk_collect_outputs_rejects_missing_meta_fields(tmp_path: Path) -> None:
    """Corrupted or incomplete `prod_chunk_meta.json` must fail fast with OrchestrationError."""
    adapter = GromacsProdChunkAdapter(gromacs_bin="/opt/containers/bin/gmx")
    work = tmp_path / "bad_meta"
    work.mkdir()
    (work / "prod_chunk_meta.json").write_text(
        json.dumps({"sys_name": "ryr2_c1", "chunk_idx": 0}),
        encoding="utf-8",
    )
    with pytest.raises(OrchestrationError, match="Invalid prod_chunk_meta.json"):
        adapter.collect_outputs(work, "ryr2_c1")
