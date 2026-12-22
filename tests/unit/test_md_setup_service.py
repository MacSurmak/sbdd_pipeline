"""Unit tests for MD system setup worker, adapter, orchestration service, and CLI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom
from sqlalchemy import select

from sbdd.cli.main import dispatch
from sbdd.config import (
    PipelineConfig,
    SlurmClusterConfig,
    StorageConfig,
    ToolRuntimeConfig,
)
from sbdd.config.project import EQUIL_RESTRAINT_LADDER_KJ
from sbdd.db import (
    MdSystem,
    ReceptorFrame,
    StructuralPose,
    Substance,
    SubstanceState,
    SystemRestraint,
    Target,
    init_project_db,
    register_artifact,
    session_scope,
)
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.md_setup import (
    MD_SETUP_ENGINE_NAME,
    MdSetupAdapter,
    MdSetupTaskConfig,
    MdSetupWorkerRequest,
    resources_for_md_setup_config,
    run_md_setup_pipeline,
)
from sbdd.orchestration import (
    PROJECT_DB_FILENAME,
    CommandSpec,
    ProcessResult,
    ProcessRunner,
    SlurmEngine,
    SlurmJobSubmission,
    TaskOutputArtifact,
    TaskResult,
    TaskSpec,
    init_project,
)
from sbdd.orchestration.md_setup_service import (
    reconcile_md_setup_manifest,
    run_md_setup,
)
from sbdd.storage import NfsArtifactStore

_EXPECTED_SOLUBLE_CPUS: Final[int] = 4
_EXPECTED_MEMBRANE_CPUS: Final[int] = 8
_EXPECTED_POSRE_COUNT: Final[int] = 2


def _make_methane_sdf_bytes() -> bytes:
    mol = Chem.AddHs(Chem.MolFromSmiles("C"))
    rdDistGeom.EmbedMolecule(mol, randomSeed=42)
    return Chem.MolToMolBlock(mol).encode("utf-8")


def _make_pipeline_cfg(store_root: Path) -> PipelineConfig:
    return PipelineConfig(
        cluster_name="test-cluster",
        storage=StorageConfig(backend="nfs", nfs_root=store_root),
        slurm=SlurmClusterConfig(partition="main"),
        tools=ToolRuntimeConfig(gromacs_bin="gmx"),
    )


def _seed_md_project(
    tmp_path: Path,
    *,
    parametrized: bool = True,
    membrane: bool = False,
    membrane_preset: str | None = "er_membrane",
) -> tuple[Path, NfsArtifactStore, PipelineConfig]:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir(parents=True, exist_ok=True)
    store_root = tmp_path / "store"
    store_root.mkdir(parents=True, exist_ok=True)
    init_project(proj_dir, project_id="md_test")
    store = NfsArtifactStore(root_dir=store_root)
    pipeline_cfg = _make_pipeline_cfg(store_root)

    rec_ref = store.put_bytes(
        "prep/rec/frame1.pdb",
        b"ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n",
    )
    sdf_bytes = _make_methane_sdf_bytes()
    state_sdf_ref = store.put_bytes("prep/lig/state_h1.sdf", sdf_bytes)
    pose_sdf_ref = store.put_bytes("prep/lig/pose_h1.sdf", sdf_bytes)
    ion_sdf_ref = store.put_bytes("prep/ion/ca.sdf", b"CA\n")

    mol2_ref = (
        store.put_bytes("param/h1/ligand.mol2", b"@<TRIPOS>MOLECULE\nLIG\n")
        if parametrized
        else None
    )
    frcmod_ref = (
        store.put_bytes("param/h1/ligand.frcmod", b"MASS\n") if parametrized else None
    )

    db_engine, factory = init_project_db(
        proj_dir / PROJECT_DB_FILENAME, create_if_missing=False
    )
    try:
        with session_scope(factory) as session:
            register_artifact(session, rec_ref, kind="pdb")
            register_artifact(session, state_sdf_ref, kind="sdf")
            register_artifact(session, pose_sdf_ref, kind="sdf")
            register_artifact(session, ion_sdf_ref, kind="sdf")
            if mol2_ref is not None and frcmod_ref is not None:
                register_artifact(session, mol2_ref, kind="mol2")
                register_artifact(session, frcmod_ref, kind="frcmod")

            target = Target(name="T1")
            session.add(target)
            session.flush()

            frame = ReceptorFrame(
                target_id=target.id,
                name="T1_frame0",
                state="ready",
                artifact_key=rec_ref.key,
                membrane_preset=membrane_preset if membrane else None,
            )
            session.add(frame)
            session.flush()

            lig_sub = Substance(
                inchikey="VNWKTOKETHGBQD-UHFFFAOYSA-N",
                smiles="C",
                name="Methane",
                res_name="LIG",
                substance_type="ligand",
                state="ready",
            )
            ion_sub = Substance(
                inchikey="BHPQYMQRTOBJDZ-UHFFFAOYSA-N",
                smiles="[Ca+2]",
                name="Calcium",
                res_name="CA",
                substance_type="ion",
                state="ready",
            )
            session.add_all([lig_sub, ion_sub])
            session.flush()

            lig_state = SubstanceState(
                substance_id=lig_sub.id,
                state_hash="h1_meth",
                isomeric_smiles="C",
                formal_charge=0,
                state="ready",
                sdf_artifact_key=state_sdf_ref.key,
                mol2_artifact_key=mol2_ref.key if mol2_ref else None,
                frcmod_artifact_key=frcmod_ref.key if frcmod_ref else None,
                forcefield="openff-2.3.0" if parametrized else None,
                charge_method="resp" if parametrized else None,
            )
            ion_state = SubstanceState(
                substance_id=ion_sub.id,
                state_hash="h1_ca",
                isomeric_smiles="[Ca+2]",
                formal_charge=2,
                state="ready",
                sdf_artifact_key=ion_sdf_ref.key,
            )
            session.add_all([lig_state, ion_state])
            session.flush()

            lig_pose = StructuralPose(
                substance_state_id=lig_state.id,
                receptor_frame_id=frame.id,
                name="T1_frame0_LIG",
                role="ligand",
                res_name="LIG",
                state="ready",
                artifact_key=pose_sdf_ref.key,
            )
            ion_pose = StructuralPose(
                substance_state_id=ion_state.id,
                receptor_frame_id=frame.id,
                name="T1_frame0_CA",
                role="ion",
                res_name="CA",
                state="ready",
                artifact_key=ion_sdf_ref.key,
            )
            session.add_all([lig_pose, ion_pose])
            session.flush()

            sys_row = MdSystem(
                target_id=target.id,
                receptor_frame_id=frame.id,
                ligand_state_id=lig_state.id,
                name="sys_T1",
                state="raw",
                membrane=membrane,
            )
            sys_row.cofactors = [ion_pose]
            session.add(sys_row)
    finally:
        db_engine.dispose()

    return proj_dir, store, pipeline_cfg


def test_md_setup_task_config_validation_and_resources() -> None:
    """Validates MdSetupTaskConfig invariants and CPU-only soluble/membrane resources."""
    sol = MdSetupTaskConfig(system_id="sys_sol", mol2_count=1, frcmod_count=1)
    assert resources_for_md_setup_config(sol).gpus == 0
    assert resources_for_md_setup_config(sol).cpus == _EXPECTED_SOLUBLE_CPUS

    mem = MdSetupTaskConfig(
        system_id="sys_mem",
        membrane=True,
        upper_lipids="POPC:POPE",
        upper_ratio="3:1",
        lower_lipids="POPC:POPE",
        lower_ratio="3:1",
    )
    assert resources_for_md_setup_config(mem).gpus == 0
    assert resources_for_md_setup_config(mem).cpus == _EXPECTED_MEMBRANE_CPUS

    with pytest.raises(ValueError, match="mol2_count"):
        MdSetupTaskConfig(system_id="bad", mol2_count=2, frcmod_count=1)

    with pytest.raises(ValueError, match="upper_lipids"):
        MdSetupTaskConfig(system_id="bad_mem", membrane=True)


def test_md_setup_adapter_build_command_and_collect_outputs(tmp_path: Path) -> None:
    """Verifies MdSetupAdapter argv generation and full posre_*.itp output collection."""
    adapter = MdSetupAdapter(
        gromacs_bin="/opt/containers/bin/gmx", python_bin="/usr/bin/python3"
    )
    assert adapter.stage == "md_setup"
    assert adapter.engine_name == MD_SETUP_ENGINE_NAME

    cfg = MdSetupTaskConfig(
        system_id="sys1",
        has_ligand=True,
        has_ligand_template=True,
        lig_resname="LIG",
        ion_resnames=("CA",),
        mol2_count=1,
        frcmod_count=1,
        membrane=True,
        upper_lipids="POPC",
        upper_ratio="1",
        lower_lipids="POPC",
        lower_ratio="1",
    )
    staged = {
        "receptor_pdb": tmp_path / "rec.pdb",
        "ligand_sdf": tmp_path / "lig.sdf",
        "ligand_template_sdf": tmp_path / "lig_t.sdf",
        "ion_sdf_0": tmp_path / "ca.sdf",
        "mol2_0": tmp_path / "lig.mol2",
        "frcmod_0": tmp_path / "lig.frcmod",
    }
    cmd = adapter.build_command(staged, tmp_path, cfg)
    assert cmd.argv[:3] == ("/usr/bin/python3", "-m", "sbdd.engines.md_setup.worker")
    assert "--membrane" in cmd.argv
    assert "--hmr" in cmd.argv
    assert "--lig_resname" in cmd.argv
    assert "--ion_resnames" in cmd.argv

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    for fname in (
        "sys1_step3.gro",
        "sys1_topol.top",
        "sys1_index.ndx",
        "sys1_complex_dry.prmtop",
        "sys1_complex_dry.top",
        "sys1_spectral_hmr_report.json",
        "posre_1000_protein.itp",
        "posre_500_protein.itp",
    ):
        (work_dir / fname).write_text("DATA\n", encoding="utf-8")
    (work_dir / "md_setup_meta.json").write_text(
        json.dumps(
            {
                "system_id": "sys1",
                "membrane": True,
                "hmr_enabled": True,
                "gro_filename": "sys1_step3.gro",
                "top_filename": "sys1_topol.top",
                "ndx_filename": "sys1_index.ndx",
                "dry_prmtop_filename": "sys1_complex_dry.prmtop",
                "dry_top_filename": "sys1_complex_dry.top",
                "hmr_report_filename": "sys1_spectral_hmr_report.json",
                "posre_filenames": ["posre_1000_protein.itp", "posre_500_protein.itp"],
            }
        ),
        encoding="utf-8",
    )
    outputs, metrics = adapter.collect_outputs(work_dir, "md_setup/sys1")
    assert set(outputs.keys()) >= {
        "gro",
        "top",
        "ndx",
        "dry_prmtop",
        "dry_top",
        "hmr_report",
        "meta",
        "posre__posre_1000_protein",
        "posre__posre_500_protein",
    }
    assert metrics["posre_count"] == _EXPECTED_POSRE_COUNT


class _FakeMdSetupRunner(ProcessRunner):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, ...]] = []

    def run(
        self,
        command: CommandSpec,
        *,
        cwd: Path,
        stdin_text: str | None = None,
        base_env: Mapping[str, str] | None = None,
    ) -> ProcessResult:
        del stdin_text, base_env
        self.calls.append(command.argv)
        mod = command.argv[2]
        if mod == "sbdd.engines.amber.complex_assembler":
            (cwd / "complex_dry.pdb").write_text("ATOM\nEND\n", encoding="utf-8")
        elif mod == "sbdd.engines.amber.tleap" and command.argv[3] == "tleap_dry":
            (cwd / "complex_dry.prmtop").write_text("%VERSION\n", encoding="utf-8")
            (cwd / "complex_dry.inpcrd").write_text("CRD\n", encoding="utf-8")
        elif mod == "sbdd.engines.membrane.packmol":
            out_id = command.argv[command.argv.index("--out_id") + 1]
            (cwd / f"{out_id}_mem_complex.pdb").write_text("MEM\n", encoding="utf-8")
        elif mod == "sbdd.engines.amber.tleap" and command.argv[3] == "tleap":
            (cwd / "complex.prmtop").write_text("%VERSION\n", encoding="utf-8")
            (cwd / "complex.inpcrd").write_text("CRD\n", encoding="utf-8")
        elif mod == "sbdd.engines.amber.parmed_gmx" and "--out_top" in command.argv:
            out_top = command.argv[command.argv.index("--out_top") + 1]
            (cwd / out_top).write_text("[ system ]\ndry\n", encoding="utf-8")
        elif mod == "sbdd.engines.amber.parmed_gmx":
            (cwd / "topol.top").write_text("[ system ]\nfull\n", encoding="utf-8")
            (cwd / "step3_input.gro").write_text("GRO\n", encoding="utf-8")
            (cwd / "spectral_hmr_report.json").write_text("{}\n", encoding="utf-8")
        elif mod == "sbdd.domain.declash.pbc_declash":
            out_gro = command.argv[command.argv.index("-o") + 1]
            (cwd / out_gro).write_text("DECLASHED\n", encoding="utf-8")
        elif mod == "sbdd.engines.gromacs.ndx_posre":
            (cwd / "index.ndx").write_text("[ PROT_LIG ]\n1\n", encoding="utf-8")
            (cwd / "posre_1000_protein.itp").write_text(
                "[ position_restraints ]\n", encoding="utf-8"
            )
        return ProcessResult(
            argv=command.argv,
            returncode=0,
            stdout="ok",
            stderr="",
            duration_seconds=0.01,
        )


def test_run_md_setup_pipeline_membrane_dag_order(tmp_path: Path) -> None:
    """Verifies exact 8-stage membrane DAG order, declash flags, and dry topology publish."""
    runner = _FakeMdSetupRunner()
    req = MdSetupWorkerRequest(
        system_id="mem1",
        rec_pdb=tmp_path / "rec.pdb",
        lig_sdf=tmp_path / "lig.sdf",
        lig_template_sdf=tmp_path / "lig_t.sdf",
        lig_resname="LIG",
        ion_sdfs=(),
        ion_resnames=(),
        cofactor_sdfs=(),
        cofactor_template_sdfs=(),
        cofactor_resnames=(),
        mol2_paths=(tmp_path / "lig.mol2",),
        frcmod_paths=(tmp_path / "lig.frcmod",),
        water_leaprc="leaprc.water.opc",
        water_box="OPCBOX",
        box_type="oct",
        box_padding=10.0,
        ss_cutoff=3.0,
        salt_conc=0.15,
        protein_ff="leaprc.protein.ff19SB",
        gaff_ff="leaprc.gaff2",
        lipid_ff="leaprc.lipid21",
        membrane=True,
        upper_lipids="POPC:POPE",
        upper_ratio="3:1",
        lower_lipids="POPC:POPE",
        lower_ratio="3:1",
        lipid_padding=10.0,
        mem_box_padding=15.0,
        packmol_nloop=30,
        packmol_nloop_all=100,
        hmr=True,
        hmr_mode="spectral",
        hmr_mass=3.0,
        hmr_min_h_mass=1.40,
        hmr_heavy_mass_floor=6.00,
        hmr_rayleigh_c_tail=7.0,
        hmr_lincs_theta_crit_deg=20.0,
        hmr_resonance_margin=0.015,
        hmr_alpha_max=1.40,
        hmr_alpha_ceiling=1.60,
        dt_ps=0.004,
        temperature_k=310.15,
        declash_cutoff=0.10,
        declash_niter=300,
        declash_damping=0.8,
        declash_max_move=0.05,
        declash_jitter=0.02,
        declash_tol=1e-6,
        restraints_fc="1000 500",
        prod_restraints_fc=0.0,
        prod_restraints_group="C-alpha",
        gromacs_bin="gmx",
        out_meta="md_setup_meta.json",
    )
    meta_path = run_md_setup_pipeline(req, work_dir=tmp_path / "run", runner=runner)
    assert meta_path.is_file()
    modules = [call[2] for call in runner.calls]
    assert modules == [
        "sbdd.engines.amber.complex_assembler",
        "sbdd.engines.amber.tleap",
        "sbdd.engines.membrane.packmol",
        "sbdd.engines.amber.tleap",
        "sbdd.engines.amber.parmed_gmx",
        "sbdd.domain.declash.pbc_declash",
        "sbdd.engines.gromacs.ndx_posre",
        "sbdd.engines.amber.parmed_gmx",
    ]
    declash_call = runner.calls[5]
    assert "--dry-top" in declash_call
    assert "--no-heavy-only" in declash_call
    assert "system1" in declash_call
    assert "LIG" in declash_call
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["dry_top_filename"] == "mem1_complex_dry.top"
    assert meta["posre_filenames"] == ["posre_1000_protein.itp"]


class _FakeSlurmEngine(SlurmEngine):
    def __init__(self, cfg: SlurmClusterConfig) -> None:
        super().__init__(cluster_config=cfg)
        self.submitted_specs: list[TaskSpec] = []

    def submit_task(
        self,
        spec: TaskSpec,
        *,
        worker_argv: Sequence[str],
        log_dir: Path,
        afterok_job_ids: Sequence[str] = (),
        job_name_override: str | None = None,
    ) -> SlurmJobSubmission:
        del worker_argv, log_dir, afterok_job_ids, job_name_override
        self.submitted_specs.append(spec)
        jid = str(500 + len(self.submitted_specs))
        return SlurmJobSubmission(
            task_id=spec.task_id,
            slurm_job_id=jid,
            receipt_key=f"{spec.output_prefix}/{spec.task_id}_result.json",
        )


def test_run_md_setup_param_pending_slurm_reconcile_and_membrane_preset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests lazy param_pending, Slurm submit, membrane preset load, and 3NF reconcile."""
    proj_dir, store, pipeline_cfg = _seed_md_project(
        tmp_path, parametrized=False, membrane=True, membrane_preset="er_membrane"
    )
    fake_slurm = _FakeSlurmEngine(pipeline_cfg.slurm)

    dry = run_md_setup(
        proj_dir, store, pipeline_cfg, dry_run=True, slurm_engine=fake_slurm
    )
    assert dry.execution_mode == "dry_run"
    assert dry.total_systems == 1
    assert dry.missing_param_states == 1

    # Slurm mode with missing param -> param_pending
    pending = run_md_setup(
        proj_dir, store, pipeline_cfg, local=False, slurm_engine=fake_slurm
    )
    assert pending.execution_mode == "param_pending"
    assert pending.param_result is not None
    assert len(pending.param_result.submitted_jobs) == 1

    # Seed parametrized project, submit md-setup Slurm job, and reconcile
    proj2, store2, cfg2 = _seed_md_project(
        tmp_path / "p2", parametrized=True, membrane=True, membrane_preset="er_membrane"
    )
    fake_slurm2 = _FakeSlurmEngine(cfg2.slurm)
    sub_res = run_md_setup(proj2, store2, cfg2, local=False, slurm_engine=fake_slurm2)
    assert sub_res.execution_mode == "slurm"
    assert sub_res.manifest_path is not None
    assert len(fake_slurm2.submitted_specs) == 1
    spec = fake_slurm2.submitted_specs[0]
    assert "--membrane" in spec.command.argv
    assert "--upper_lipids" in spec.command.argv

    # Publish simulated TaskResult receipt into store2 and reconcile
    gro_ref = store2.put_bytes(f"{spec.output_prefix}/sys_T1_step3.gro", b"GRO\n")
    top_ref = store2.put_bytes(f"{spec.output_prefix}/sys_T1_topol.top", b"TOP\n")
    ndx_ref = store2.put_bytes(f"{spec.output_prefix}/sys_T1_index.ndx", b"NDX\n")
    prm_ref = store2.put_bytes(
        f"{spec.output_prefix}/sys_T1_complex_dry.prmtop", b"PRM\n"
    )
    result = TaskResult(
        task_id=spec.task_id,
        stage="md_setup",
        engine=MD_SETUP_ENGINE_NAME,
        param_hash=spec.param_hash,
        status="succeeded",
        exit_code=0,
        duration_seconds=1.2,
        outputs=(
            TaskOutputArtifact(
                logical_name="gro",
                artifact_key=gro_ref.key,
                kind="gro",
                sha256=gro_ref.sha256,
                size_bytes=gro_ref.size_bytes,
            ),
            TaskOutputArtifact(
                logical_name="top",
                artifact_key=top_ref.key,
                kind="top",
                sha256=top_ref.sha256,
                size_bytes=top_ref.size_bytes,
            ),
            TaskOutputArtifact(
                logical_name="ndx",
                artifact_key=ndx_ref.key,
                kind="ndx",
                sha256=ndx_ref.sha256,
                size_bytes=ndx_ref.size_bytes,
            ),
            TaskOutputArtifact(
                logical_name="dry_prmtop",
                artifact_key=prm_ref.key,
                kind="prmtop",
                sha256=prm_ref.sha256,
                size_bytes=prm_ref.size_bytes,
            ),
        ),
    )
    receipt_key = f"{spec.output_prefix}/{spec.task_id}_result.json"
    store2.put_bytes(receipt_key, result.model_dump_json().encode("utf-8"))

    rec = reconcile_md_setup_manifest(
        proj2, store2, manifest_path=sub_res.manifest_path
    )
    assert rec.ready_systems == 1
    assert not rec.failed_tasks
    assert not rec.pending_tasks

    db_eng, factory = init_project_db(
        proj2 / PROJECT_DB_FILENAME, create_if_missing=False
    )
    try:
        with session_scope(factory) as session:
            sys_obj = session.scalar(select(MdSystem).where(MdSystem.name == "sys_T1"))
            assert sys_obj is not None
            assert sys_obj.state == "ready"
            assert sys_obj.gro_artifact_key == gro_ref.key
            assert sys_obj.top_artifact_key == top_ref.key
            assert sys_obj.ndx_artifact_key == ndx_ref.key
            assert sys_obj.prmtop_artifact_key == prm_ref.key
            restraints = list(
                session.scalars(
                    select(SystemRestraint)
                    .where(SystemRestraint.md_system_id == sys_obj.id)
                    .order_by(SystemRestraint.step_order)
                ).all()
            )
            assert tuple(r.force_constant_kj for r in restraints) == EQUIL_RESTRAINT_LADDER_KJ
    finally:
        db_eng.dispose()

    # Cache hit after ready
    hit = run_md_setup(proj2, store2, cfg2, slurm_engine=fake_slurm2)
    assert hit.execution_mode == "cache_hit"

    # CLI routing check
    cfg_file = tmp_path / "pipeline.yaml"
    cfg_file.write_text(
        f"schema_version: 2\ncluster_name: test\nstorage:\n  backend: nfs\n  nfs_root: {tmp_path / 'p2' / 'store'}\n"
        "slurm:\n  partition: main\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(proj2)
    assert dispatch(["md-setup", "--dry-run", "--config", str(cfg_file)]) == 0


def test_run_md_setup_membrane_missing_preset_fails_fast(tmp_path: Path) -> None:
    """Verifies fail-fast OrchestrationError when membrane=True lacks frame.membrane_preset."""
    proj_dir, store, cfg = _seed_md_project(
        tmp_path, parametrized=True, membrane=True, membrane_preset=None
    )
    with pytest.raises(OrchestrationError, match="no membrane_preset"):
        run_md_setup(
            proj_dir, store, cfg, local=False, slurm_engine=_FakeSlurmEngine(cfg.slurm)
        )


@pytest.mark.parametrize(
    "module_name",
    [
        "sbdd.engines.param.worker",
        "sbdd.engines.md_setup.worker",
        "sbdd.engines.gromacs.equilibrate",
        "sbdd.engines.gromacs.prod_chunk",
    ],
)
def test_engine_worker_modules_launch_without_circular_imports(module_name: str) -> None:
    """Verifies every engine CLI worker starts cleanly via `python -m` with zero circular imports."""
    res = subprocess.run(
        [sys.executable, "-m", module_name, "--help"],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, f"{module_name} failed: {res.stderr}"
    assert "usage:" in res.stdout.lower()
