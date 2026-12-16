"""Combat-grade unit tests for Schrödinger prep adapters and NodeRunner integration."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import pytest

from sbdd.domain.errors import OrchestrationError, SubprocessExecutionError
from sbdd.engines.prep.adapters import (
    EpikStatesAdapter,
    EpikStatesTaskConfig,
    LigPrepAdapter,
    LigPrepTaskConfig,
    PrepWizardAdapter,
    PrepWizardTaskConfig,
    register_prep_adapters,
)
from sbdd.orchestration import (
    CommandSpec,
    EngineRegistry,
    ProcessRunner,
    TaskInputArtifact,
    TaskSpec,
    execute_registered_task,
)
from sbdd.storage import NfsArtifactStore


def test_register_prep_adapters_and_prepwizard_command_and_outputs(tmp_path: Path) -> None:
    registry = EngineRegistry()
    register_prep_adapters(registry, schrodinger_bin="/opt/containers/bin/schrodinger")

    pw = registry.get("prep", "prepwizard")
    lp = registry.get("prep", "ligprep")
    ep = registry.get("prep", "epik_states")
    assert isinstance(pw, PrepWizardAdapter)
    assert isinstance(lp, LigPrepAdapter)
    assert isinstance(ep, EpikStatesAdapter)

    staged = {
        "input_structure": tmp_path / "raw.pdb",
        "raw_protein": tmp_path / "raw_prot.pdb",
        "oriented_protein": tmp_path / "ppm_prot.pdb",
        "complex_mae": tmp_path / "complex.mae",
        "poses_spec_json": tmp_path / "poses.json",
        "membrane_info": tmp_path / "mem.info",
    }

    for subcmd in (
        "extract_complex",
        "orient_complex",
        "extract_heterogens",
        "prepwizard",
        "apply_membrane",
        "split_prepared",
    ):
        cfg = PrepWizardTaskConfig(
            subcommand=subcmd,
            target_ph=7.4,
            min_rmsd=0.3,
            cap_termini=True,
            out_pure_protein="pure.pdb",
        )
        cmd = pw.build_command(staged, tmp_path, cfg)
        assert cmd.argv[:3] == ("/opt/containers/bin/schrodinger", "run", "python3")
        assert cmd.argv[3].endswith("sbdd/engines/prep/scripts/prepwizard.py")
        assert cmd.argv[4] == subcmd

    # Missing required staged input fails fast
    with pytest.raises(OrchestrationError, match="poses_spec_json"):
        pw.build_command(
            {"complex_mae": tmp_path / "complex.mae"},
            tmp_path,
            PrepWizardTaskConfig(subcommand="prepwizard"),
        )

    # Single-file output collection (prepared.mae)
    (tmp_path / "prepared.mae").write_text("MAE_DATA\n", encoding="utf-8")
    single_out, single_metrics = pw.collect_outputs(tmp_path, "prep/gat1")
    assert "prepared_mae" in single_out
    assert single_metrics["output_files"] == 1

    # Split prepared outputs collected deterministically via extracted_poses.json (zero globbing)
    (tmp_path / "receptor.mae").write_text("MAE\n", encoding="utf-8")
    (tmp_path / "receptor.pdb").write_text("ATOM\n", encoding="utf-8")
    (tmp_path / "prep_poses_receipt.tsv").write_text("ATP_A\tOK\n", encoding="utf-8")
    (tmp_path / "pose_ATP_A_501.sdf").write_text("MOL1\n$$$$\n", encoding="utf-8")
    (tmp_path / "pose_ATP_B_502.sdf").write_text("MOL2\n$$$$\n", encoding="utf-8")
    (tmp_path / "extracted_poses.json").write_text(
        json.dumps(
            [
                {"pose_name": "ATP_A_501", "sdf": "pose_ATP_A_501.sdf"},
                {"pose_name": "ATP_B_502", "sdf": "pose_ATP_B_502.sdf"},
            ]
        ),
        encoding="utf-8",
    )
    outputs, metrics = pw.collect_outputs(tmp_path, "prep/gat1")
    expected_pose_files = 2
    assert metrics["extracted_pose_files"] == expected_pose_files
    assert "receptor_mae" in outputs and "receptor_pdb" in outputs
    assert "pose_ATP_A_501_sdf" in outputs and "pose_ATP_B_502_sdf" in outputs

    # Deleting a manifest-referenced pose fails fast
    (tmp_path / "pose_ATP_B_502.sdf").unlink()
    with pytest.raises(OrchestrationError, match="pose_ATP_B_502.sdf"):
        pw.collect_outputs(tmp_path, "prep/gat1")


def test_ligprep_and_epik_adapters_command_receipt_collection_and_fail_fast(
    tmp_path: Path,
) -> None:
    lp = LigPrepAdapter(schrodinger_bin="/opt/containers/bin/schrodinger")
    staged_lp = {
        "spec_json": tmp_path / "batch.json",
        "lig_1": tmp_path / "lig1.sdf",
        "lig_2": tmp_path / "lig2.sdf",
    }
    cmd_lp = lp.build_command(staged_lp, tmp_path, LigPrepTaskConfig(max_states=8))
    assert cmd_lp.argv[3].endswith("sbdd/engines/prep/scripts/ligprep.py")
    assert str(tmp_path / "lig1.sdf") in cmd_lp.argv
    assert str(tmp_path / "lig2.sdf") in cmd_lp.argv

    # Missing ligand SDF fails fast
    with pytest.raises(OrchestrationError, match="at least one staged ligand SDF"):
        lp.build_command({"spec_json": tmp_path / "batch.json"}, tmp_path, LigPrepTaskConfig())

    out_dir = tmp_path / "prepared_sdfs"
    out_dir.mkdir()
    (out_dir / "lig1_conformers.maegz").write_text("MAEGZ1\n", encoding="utf-8")
    (out_dir / "lig1_conformers.sdf").write_text("MOL1\n$$$$\n", encoding="utf-8")
    (tmp_path / "batch_prep_receipt.tsv").write_text(
        "lig1\tprepared_sdfs/lig1_conformers.maegz\tprepared_sdfs/lig1_conformers.sdf\n",
        encoding="utf-8",
    )
    lp_out, lp_metrics = lp.collect_outputs(tmp_path, "prep/lp01")
    expected_lp_files = 2
    assert lp_metrics["prepared_states"] == expected_lp_files
    assert "receipt" in lp_out
    assert "state_0000_lig1_conformers_maegz" in lp_out
    assert "state_0000_lig1_conformers_sdf" in lp_out

    ep = EpikStatesAdapter(schrodinger_bin="/opt/containers/bin/schrodinger")
    cmd_ep = ep.build_command(
        {"spec_json": tmp_path / "atp.json"}, tmp_path, EpikStatesTaskConfig(max_states=16)
    )
    assert cmd_ep.argv[3].endswith("sbdd/engines/prep/scripts/epik_states.py")
    with pytest.raises(OrchestrationError, match="epik_states_receipt.tsv"):
        ep.collect_outputs(tmp_path, "prep/ep01")


def test_prep_adapter_end_to_end_via_worker_bridge_and_node_runner(tmp_path: Path) -> None:
    (tmp_path / "store").mkdir(exist_ok=True)
    store = NfsArtifactStore(root_dir=tmp_path / "store")
    scratch_root = tmp_path / "slurm_tmp"
    scratch_root.mkdir()

    src_spec = tmp_path / "atp.json"
    src_spec.write_text('{"inchikey": "ZKHQWZAMYRWXGA-KQYNXXCUSA-N"}\n', encoding="utf-8")
    meta = store.put_file("inputs/atp.json", src_spec)

    mock_wrapper = tmp_path / "mock_schrodinger.py"
    mock_wrapper.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "from pathlib import Path",
                "Path('epik_sdfs').mkdir(exist_ok=True)",
                "Path('epik_sdfs/atp_state1.sdf').write_text('ATP3D\\n$$$$\\n', encoding='utf-8')",
                "Path('epik_states_receipt.tsv').write_text('atp\\tepik_sdfs/atp_state1.sdf\\t0.0\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    mock_wrapper.chmod(0o755)

    registry = EngineRegistry()
    register_prep_adapters(registry, schrodinger_bin=str(mock_wrapper))
    adapter = registry.get("prep", "epik_states")
    cmd = adapter.build_command(
        {"spec_json": Path("in/atp.json")},
        tmp_path,
        EpikStatesTaskConfig(max_states=8),
    )

    spec = TaskSpec(
        task_id="ep_node_run",
        stage="prep",
        engine="epik_states",
        param_hash="a" * 64,
        inputs=(
            TaskInputArtifact(
                logical_name="spec_json",
                artifact_key="inputs/atp.json",
                local_filename="atp.json",
                expected_sha256=meta.sha256,
            ),
        ),
        command=cmd,
        output_prefix="prep/ep_node_run",
    )
    result = execute_registered_task(
        spec,
        registry=registry,
        store=store,
        scratch_root=scratch_root,
    )
    assert result.status == "succeeded"
    assert result.metrics["enumerated_states"] == 1
    assert store.exists("prep/ep_node_run/ep_node_run_result.json")


def test_schrodinger_scripts_import_without_host_only_packages() -> None:
    """Simulates schrodinger.sif where pydantic/meeko/gemmi/sqlalchemy/rich/yaml are absent."""
    repo_root = Path(__file__).resolve().parents[2]
    probe = (
        "import sys, types\n"
        "for mod in ('pydantic', 'meeko', 'gemmi', 'sqlalchemy', 'rich', 'yaml'):\n"
        "    sys.modules[mod] = None\n"
        "sch = types.ModuleType('schrodinger')\n"
        "sch.structure = types.ModuleType('schrodinger.structure')\n"
        "sch.structure.Structure = type('Structure', (), {})\n"
        "sch.structure._Residue = type('_Residue', (), {})\n"
        "su = types.ModuleType('schrodinger.structutils')\n"
        "for sub in ('analyze', 'assignbondorders', 'build', 'rmsd', 'transform'):\n"
        "    m = types.ModuleType(f'schrodinger.structutils.{sub}')\n"
        "    setattr(su, sub, m)\n"
        "    sys.modules[f'schrodinger.structutils.{sub}'] = m\n"
        "sys.modules['schrodinger'] = sch\n"
        "sys.modules['schrodinger.structure'] = sch.structure\n"
        "sys.modules['schrodinger.structutils'] = su\n"
        "import sbdd.domain.chem.constants\n"
        "import sbdd.domain.chem.sdf\n"
        "import sbdd.domain.chem.identity\n"
        "import sbdd.engines.prep.scripts.common\n"
        "import sbdd.engines.prep.scripts.epik_states\n"
        "import sbdd.engines.prep.scripts.ligprep\n"
        "import sbdd.engines.prep.scripts.prepwizard\n"
        "import sbdd.engines.prep.scripts.prime_mmgbsa\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Container isolation failed:\n{proc.stderr}"


def test_process_runner_includes_stderr_and_stdout_tail_in_exception_message(
    tmp_path: Path,
) -> None:
    """Verifies SubprocessExecutionError string contains stderr (or stdout fallback) tail."""
    runner = ProcessRunner()
    cmd_err = CommandSpec(
        argv=(
            sys.executable,
            "-c",
            "import sys; sys.stderr.write('BOOM_STDERR_LINE\n'); sys.exit(1)",
        ),
        timeout_seconds=15,
    )
    with pytest.raises(SubprocessExecutionError) as exc_err:
        runner.run(cmd_err, cwd=tmp_path)
    assert "BOOM_STDERR_LINE" in str(exc_err.value)
    assert "BOOM_STDERR_LINE" in exc_err.value.stderr_tail

    cmd_out = CommandSpec(
        argv=(
            sys.executable,
            "-c",
            "import sys; sys.stdout.write('BOOM_STDOUT_ONLY\n'); sys.exit(2)",
        ),
        timeout_seconds=15,
    )
    with pytest.raises(SubprocessExecutionError) as exc_out:
        runner.run(cmd_out, cwd=tmp_path)
    assert "BOOM_STDOUT_ONLY" in str(exc_out.value)
    assert "BOOM_STDOUT_ONLY" in exc_out.value.stderr_tail
