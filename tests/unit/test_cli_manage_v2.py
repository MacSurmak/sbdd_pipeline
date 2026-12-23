"""Combat-grade unit tests for v2 CLI parity: `sbdd init .`, `sbdd rm`, `sbdd clean`, `sbdd status`."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import insert, select

from sbdd.cli import dispatch
from sbdd.db import (
    Artifact,
    ConfigOverride,
    DockingPose,
    DockingRun,
    DockingRunPose,
    EpikRun,
    EpikRunState,
    Library,
    MdSystem,
    ReceptorFrame,
    StructuralPose,
    Substance,
    SubstanceState,
    Target,
    init_project_db,
    library_substances,
    session_scope,
)
from sbdd.orchestration import (
    PREP_MANIFEST_FILENAME,
    PROJECT_CONFIG_FILENAME,
    PROJECT_DB_FILENAME,
    SlurmQueueStatus,
    init_project,
    query_slurm_queue,
)
from sbdd.orchestration.docking_service import DOCKING_MANIFEST_FILENAME
from sbdd.storage import NfsArtifactStore


def _seed_project_for_rm(proj_dir: Path) -> None:
    init_project(proj_dir, project_id="rm_demo")
    _, factory = init_project_db(proj_dir / PROJECT_DB_FILENAME, create_if_missing=False)
    with session_scope(factory) as s:
        rec_art = Artifact(key="receptors/t1.pdb", sha256="1" * 64, size_bytes=100, kind="pdb")
        pose_art = Artifact(key="poses/p1.sdf", sha256="2" * 64, size_bytes=50, kind="sdf")
        dock_art = Artifact(key="docking/cache/d1.sdf", sha256="3" * 64, size_bytes=60, kind="sdf")
        mol2_art = Artifact(key="prep/param/p.mol2", sha256="4" * 64, size_bytes=70, kind="mol2")
        frc_art = Artifact(key="prep/param/p.frcmod", sha256="5" * 64, size_bytes=40, kind="frcmod")
        s.add_all([rec_art, pose_art, dock_art, mol2_art, frc_art])
        s.flush()

        target = Target(name="GAT1")
        s.add(target)
        s.flush()
        s.add(
            ConfigOverride(
                scope_type="target",
                scope_id=target.id,
                dotted_key="conditions.water",
                value_json='"opc3"',
            )
        )

        frame = ReceptorFrame(
            target_id=target.id,
            name="GAT1_f1",
            source_type="crystal",
            state="ready",
            artifact_key=rec_art.key,
        )
        s.add(frame)
        s.flush()

        # Crystal bound ligand (protected from --libraries)
        crys_sub = Substance(
            inchikey="CRYSTALKEY00000000000000001",
            smiles="CCO",
            name="Tiagabine",
            res_name="TIA",
            substance_type="ligand",
            state="ready",
        )
        s.add(crys_sub)
        s.flush()
        crys_state = SubstanceState(
            substance_id=crys_sub.id,
            state_hash="st_crys_01",
            isomeric_smiles="CCO",
            formal_charge=0,
            state="ready",
        )
        s.add(crys_state)
        s.flush()
        s.add(
            StructuralPose(
                substance_state_id=crys_state.id,
                receptor_frame_id=frame.id,
                name="TIA_A_501",
                role="ligand",
                res_name="TIA",
                origin="crystal",
                state="ready",
                artifact_key=pose_art.key,
            )
        )
        s.add(
            MdSystem(
                target_id=target.id,
                receptor_frame_id=frame.id,
                ligand_state_id=crys_state.id,
                name="GAT1_f1_TIA",
                state="ready",
                membrane=False,
            )
        )

        # Parameterized screening ligand (protected by mol2+frcmod from --libraries)
        param_sub = Substance(
            inchikey="PARAMKEY0000000000000000001",
            smiles="CCN",
            name="ParamHit",
            res_name="LIG",
            substance_type="ligand",
            state="ready",
        )
        s.add(param_sub)
        s.flush()
        s.add(
            SubstanceState(
                substance_id=param_sub.id,
                state_hash="st_param_01",
                isomeric_smiles="CCN",
                formal_charge=0,
                state="ready",
                forcefield="openff-2.3.0",
                charge_method="resp",
                mol2_artifact_key=mol2_art.key,
                frcmod_artifact_key=frc_art.key,
            )
        )

        # Plain screening library substance (should be removed by --libraries)
        lib = Library(name="enamine_test")
        s.add(lib)
        s.flush()
        scr_sub = Substance(
            inchikey="SCREENKEY000000000000000001",
            smiles="CCC",
            name="ScrHit_01",
            res_name="LIG",
            substance_type="ligand",
            state="ready",
        )
        s.add(scr_sub)
        s.flush()
        s.execute(
            insert(library_substances),
            [
                {"library_id": lib.id, "substance_id": scr_sub.id},
                {"library_id": lib.id, "substance_id": param_sub.id},
            ],
        )

        dp = DockingPose(
            receptor_frame_id=frame.id,
            substance_id=scr_sub.id,
            engine="unidock",
            param_hash="9" * 64,
            mode_index=1,
            vina_affinity=-8.5,
            artifact_key=dock_art.key,
        )
        s.add(dp)
        s.flush()
        d_run = DockingRun(name="screen_run_1", mode="screening")
        s.add(d_run)
        s.flush()
        s.add(DockingRunPose(docking_run_id=d_run.id, docking_pose_id=dp.id))


def test_sbdd_init_defaults_to_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = tmp_path / "default_cwd_proj"
    proj.mkdir()
    monkeypatch.chdir(proj)

    assert dispatch(["init"]) == 0
    assert (proj / PROJECT_CONFIG_FILENAME).is_file()
    assert (proj / PROJECT_DB_FILENAME).is_file()
    assert (proj / "presets" / "membranes" / "er_membrane.yaml").is_file()


def test_sbdd_rm_entities_and_libraries_purge_preserve_protected_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    proj = tmp_path / "rm_proj"
    proj.mkdir()
    _seed_project_for_rm(proj)
    monkeypatch.chdir(proj)

    # 1. Missing entity returns exit code 1
    assert dispatch(["rm", "NONEXISTENT_ENTITY"]) == 1
    assert "not found" in capsys.readouterr().out

    # 2. Deleting DockingRun preserves cached DockingPose
    assert dispatch(["rm", "screen_run_1"]) == 0
    _, factory = init_project_db(proj / PROJECT_DB_FILENAME, create_if_missing=False)
    with session_scope(factory) as s:
        assert s.scalar(select(DockingRun).where(DockingRun.name == "screen_run_1")) is None
        assert s.scalar(select(DockingPose)) is not None

    # 3. --libraries purges Library and plain screening substance, preserves crystal + parameterized
    assert dispatch(["rm", "--libraries"]) == 0
    with session_scope(factory) as s:
        assert s.scalars(select(Library)).all() == []
        remaining_names = {sub.name for sub in s.scalars(select(Substance)).all()}
        assert remaining_names == {"Tiagabine", "ParamHit"}
        assert s.scalar(select(MdSystem).where(MdSystem.name == "GAT1_f1_TIA")) is not None

    # 4. Deleting Target cascades frames, systems, and ConfigOverrides
    assert dispatch(["rm", "GAT1"]) == 0
    with session_scope(factory) as s:
        assert s.scalars(select(Target)).all() == []
        assert s.scalars(select(ReceptorFrame)).all() == []
        assert s.scalars(select(MdSystem)).all() == []
        assert s.scalars(select(ConfigOverride)).all() == []


def test_sbdd_rm_substance_state_cascades_orphaned_frame_and_empty_epik_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = tmp_path / "rm_state_proj"
    proj.mkdir()
    _seed_project_for_rm(proj)
    monkeypatch.chdir(proj)

    _, factory = init_project_db(proj / PROJECT_DB_FILENAME, create_if_missing=False)
    with session_scope(factory) as s:
        crys_sub = s.scalar(select(Substance).where(Substance.name == "Tiagabine"))
        crys_st = s.scalar(select(SubstanceState).where(SubstanceState.state_hash == "st_crys_01"))
        assert crys_sub is not None and crys_st is not None
        er = EpikRun(substance_id=crys_sub.id, target_ph=7.4, ph_tolerance=1.0, max_states=16)
        s.add(er)
        s.flush()
        s.add(
            EpikRunState(
                epik_run_id=er.id,
                substance_state_id=crys_st.id,
                state_penalty=0.2,
                population_pct=90.0,
            )
        )

    assert dispatch(["rm", "st_crys_01"]) == 0
    with session_scope(factory) as s:
        assert s.scalar(select(SubstanceState).where(SubstanceState.state_hash == "st_crys_01")) is None
        assert s.scalars(select(MdSystem)).all() == []
        assert s.scalars(select(ReceptorFrame)).all() == []
        assert s.scalars(select(EpikRun)).all() == []


def test_sbdd_clean_removes_local_scratch_and_store_runs_preserving_canonical_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = tmp_path / "clean_proj"
    proj.mkdir()
    init_project(proj, project_id="clean_demo")
    monkeypatch.chdir(proj)

    # Create transient local files & Slurm log dir
    (proj / PREP_MANIFEST_FILENAME).write_text("{}", encoding="utf-8")
    (proj / DOCKING_MANIFEST_FILENAME).write_text("{}", encoding="utf-8")
    logs = proj / "slurm_logs"
    logs.mkdir()
    (logs / "task_1.err").write_text("err", encoding="utf-8")
    (proj / "scratch.tmp").write_text("tmp", encoding="utf-8")

    # Seed NFS store with both _runs/ (ephemeral) and receptors/ (canonical)
    store_root = tmp_path / "nfs_store"
    store_root.mkdir()
    store = NfsArtifactStore(root_dir=store_root)
    store.put_bytes("_runs/clean_demo/docking/spec.json", b"{}")
    store.put_bytes("_runs/clean_demo/prep/receipt.json", b"{}")
    store.put_bytes("receptors/GAT1/f1.pdb", b"ATOM\n")

    cfg_path = tmp_path / "pipeline.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "schema_version: 2",
                "cluster_name: lab-cluster",
                "storage:",
                "  backend: nfs",
                f"  nfs_root: {store_root}",
                "slurm:",
                "  partition: main",
                "tools:",
                "  gromacs_bin: /usr/bin/true",
                "  unidock_bin: /usr/bin/true",
            ]
        ),
        encoding="utf-8",
    )

    assert dispatch(["clean", "--config", str(cfg_path)]) == 0
    assert not (proj / PREP_MANIFEST_FILENAME).exists()
    assert not (proj / DOCKING_MANIFEST_FILENAME).exists()
    assert not logs.exists()
    assert not (proj / "scratch.tmp").exists()
    assert store.list_keys(prefix="_runs/clean_demo/") == []
    assert store.exists("receptors/GAT1/f1.pdb")


def test_sbdd_status_displays_entity_counts_and_live_squeue_and_handles_missing_binary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Real executable mock squeue binary
    fake_squeue = tmp_path / "fake_squeue.py"
    fake_squeue.write_text(
        "#!/usr/bin/env python3\n"
        "print('     JOBID  PARTITION                       NAME       USER ST       TIME  NODES NODELIST')\n"
        "print('      1234       main             unidock_b00001  macsurmak  R       1:20      1 bigcomp')\n",
        encoding="utf-8",
    )
    fake_squeue.chmod(0o755)
    q_ok = query_slurm_queue(squeue_bin=str(fake_squeue))
    assert q_ok.available is True
    assert "unidock_b00001" in q_ok.output

    # 2. Missing binary fails gracefully without raising
    q_missing = query_slurm_queue(squeue_bin=str(tmp_path / "does_not_exist_squeue"))
    assert q_missing.available is False
    assert q_missing.error is not None

    # 3. Full `sbdd status` CLI integration
    proj = tmp_path / "status_proj"
    proj.mkdir()
    init_project(proj, project_id="status_demo")
    monkeypatch.chdir(proj)

    with patch(
        "sbdd.cli.project_cmds.query_slurm_queue",
        return_value=SlurmQueueStatus(available=True, output=q_ok.output),
    ):
        assert dispatch(["status"]) == 0
    out = capsys.readouterr().out
    assert "SBDD v2 Status" in out
    assert "Cluster & Slurm Status" in out
    assert "unidock_b00001" in out
