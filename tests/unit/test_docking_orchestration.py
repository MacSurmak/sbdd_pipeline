"""Combat-grade unit & end-to-end tests for Commit 3.5 (Uni-Dock screening, redock, cache, reconcile, tables)."""

from __future__ import annotations

import csv
from pathlib import Path
import stat
import sys
import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import rdDistGeom
from sqlalchemy import select
from sqlalchemy.orm import joinedload, selectinload

from sbdd.config import (
    ConfigRepository,
    DockingConfig,
    PipelineConfig,
    SlurmClusterConfig,
    StorageConfig,
    ToolRuntimeConfig,
    set_config_override,
)
from rdkit.Chem import AllChem
from sqlalchemy import text
from sbdd.db.session import SQLITE_CACHE_SIZE_KIB, SQLITE_MMAP_SIZE_BYTES
from sbdd.engines.docking import build_docking_pose_set_with_order
from sbdd.orchestration.docking_service import _resolve_pose_state_ids_from_mols
from sbdd.db import (
    DockingRunPose,
    Substance,
    DockingPose,
    DockingRun,
    ReceptorFrame,
    StructuralPose,
    SubstanceState,
    init_project_db,
    register_artifact,
    session_scope,
    upsert_substance_state,
)
from sbdd.domain.chem.identity import get_microstate_identity
from sbdd.domain.chem.sdf import extract_mol_title, read_all_sdf_mols, write_v2000_sdf
from sbdd.engines.docking import register_docking_adapters
from sbdd.orchestration import (
    PROJECT_CONFIG_FILENAME,
    PROJECT_DB_FILENAME,
    EngineRegistry,
    SlurmEngine,
    import_ligands,
    import_receptor,
    init_project,
)
from sbdd.orchestration.docking_service import (
    compute_docking_snapshot_hash,
    _stream_split_batch_sdf,
    query_docking_table_rows,
    compute_docking_pair_param_hash,
    export_docking_tables,
    reconcile_docking_manifest,
    run_dock,
    run_redock,
)
from sbdd.orchestration.contracts import TaskSpec
from sbdd.orchestration.worker import run_worker_spec_key
from sbdd.storage import NfsArtifactStore

_EPIK_PENALTY_VAL: float = 1.25
_MOCK_RAW_VINA_1: float = -8.5
_MOCK_RAW_VINA_2: float = -7.2
_EXPECTED_TOTAL_VINA_1: float = -7.25
_EXPECTED_MODE_COUNT: int = 2
_RMSD_EXACT_TOL: float = 0.05
_EXPECTED_BATCH_PAIRS: int = 5
_EXPECTED_BATCH_JOBS: int = 3
_CUSTOM_DOCK_CPUS: int = 6
_CUSTOM_DOCK_MEM_GB: int = 16
_FORCE_RAW_VINA: float = -11.0
_EXPECTED_FORCE_TOTAL_VINA: float = -9.75


def _write_3d_sdf(
    path: Path, smiles: str, title: str, *, epik_penalty: float | None = None
) -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = 42
    rdDistGeom.EmbedMolecule(mol, params)
    mol.SetProp("_Name", title)
    if epik_penalty is not None:
        mol.SetProp("r_epik_State_Penalty", f"{epik_penalty:.4f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_v2000_sdf(path, [mol])


def _write_holo_pdb(path: Path) -> None:
    lines = [
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N",
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C",
        "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C",
        "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O",
        "HETATM    5  C1  LIG A 301       5.000   1.000   0.000  1.00 20.00           C",
        "HETATM    6  NA  NA  A 501       8.000   0.000   0.000  1.00 20.00          NA",
        "END",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_mock_unidock_binary(path: Path, *, raw_vina_1: float = _MOCK_RAW_VINA_1) -> Path:
    """Writes a mock `unidock` executable that echoes staged ligand PDBQTs with two Vina modes."""
    script = f"""#!{sys.executable}
from pathlib import Path
import sys

argv = sys.argv[1:]
def _flag(name: str) -> str:
    return argv[argv.index(name) + 1]

lig_index = Path(_flag("--ligand_index"))
out_dir = Path(_flag("--dir"))
out_dir.mkdir(parents=True, exist_ok=True)
for line in lig_index.read_text(encoding="utf-8").splitlines():
    src = Path(line.strip())
    if not src.is_file():
        continue
    body = src.read_text(encoding="utf-8").strip()
    out_file = out_dir / f"{{src.stem}}_out.pdbqt"
    out_file.write_text(
        f"MODEL 1\\nREMARK VINA RESULT:   {raw_vina_1:.3f}      0.000      0.000\\n{{body}}\\nENDMDL\\n"
        f"MODEL 2\\nREMARK VINA RESULT:   {_MOCK_RAW_VINA_2:.3f}      1.100      1.500\\n{{body}}\\nENDMDL\\n",
        encoding="utf-8",
    )
print("Mock Uni-Dock completed successfully.")
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _prepare_ready_holo_project(
    tmp_path: Path,
    *,
    epik_penalty: float = _EPIK_PENALTY_VAL,
) -> tuple[Path, NfsArtifactStore]:
    """Creates a project with one prepared holo ReceptorFrame ('rec1') and one prepared ligand ('lig1')."""
    proj_dir = tmp_path / "proj"
    (tmp_path / "store").mkdir(exist_ok=True)
    store = NfsArtifactStore(root_dir=tmp_path / "store")
    proj_dir.mkdir(exist_ok=True)
    init_project(proj_dir, project_id="dock_e2e")

    pdb_path = tmp_path / "rec1.pdb"
    _write_holo_pdb(pdb_path)
    native_sdf = tmp_path / "native_lig.sdf"
    _write_3d_sdf(native_sdf, "CC(=O)O", "LIG", epik_penalty=epik_penalty)

    def _fake_extract(_rec: Path, spec_token: str, out_sdf: Path) -> None:
        if spec_token.endswith(":LIG"):
            out_sdf.write_bytes(native_sdf.read_bytes())
        else:
            _write_3d_sdf(out_sdf, "[Na+]", "NA")

    import_receptor(
        proj_dir,
        store,
        pdb_path=pdb_path,
        target_name="T1",
        frame_name="rec1",
        ligand_resname="LIG",
        ion_resnames=["NA"],
        heterogen_extractor=_fake_extract,
    )

    prep_lig_sdf = tmp_path / "lig1_prep.sdf"
    _write_3d_sdf(prep_lig_sdf, "CC(=O)O", "LIG", epik_penalty=epik_penalty)
    prep_ref = store.put_file("substances/prep/lig1_conformers.sdf", prep_lig_sdf)
    rec_ref = store.put_file("prep/receptors/T1/rec1/receptor.pdb", pdb_path)

    _, factory = init_project_db(proj_dir / "sbdd_state.db", create_if_missing=False)
    with session_scope(factory) as session:
        register_artifact(session, prep_ref, kind="ligand_prepared_sdf")
        register_artifact(session, rec_ref, kind="receptor_prepared_pdb")
        frame = session.scalar(select(ReceptorFrame).where(ReceptorFrame.name == "rec1"))
        assert frame is not None
        frame.state = "ready"
        frame.artifact_key = rec_ref.key

        lig_pose = session.scalar(
            select(StructuralPose)
            .options(
                joinedload(StructuralPose.substance_state).joinedload(
                    SubstanceState.substance
                )
            )
            .where(StructuralPose.role == "ligand")
        )
        assert lig_pose is not None
        sub = lig_pose.substance_state.substance
        sub.state = "ready"
        sub.artifact_key = prep_ref.key
        sub.sdf_sha256 = prep_ref.sha256
        _, _, _, st_hash, iso_smi, fq = get_microstate_identity(prep_lig_sdf)
        upsert_substance_state(
            session,
            substance_id=sub.id,
            state_hash=st_hash,
            isomeric_smiles=iso_smi,
            formal_charge=fq,
            state="ready",
            sdf_artifact_key=prep_ref.key,
        )
    return proj_dir, store


def test_physical_param_hash_sensitivity() -> None:
    """Proves every physical docking input (receptor, cofactors, pocket, ligand, config) alters param_hash."""
    base_cfg = DockingConfig()
    h_base = compute_docking_pair_param_hash(
        base_cfg,
        receptor_sha256="a" * 64,
        cofactor_fingerprints=("ion:NA:A:501:st1:" + "b" * 64,),
        ref_ligand_sha256="c" * 64,
        ligand_sdf_sha256="d" * 64,
    )
    variants = [
        compute_docking_pair_param_hash(
            base_cfg,
            receptor_sha256="e" * 64,
            cofactor_fingerprints=("ion:NA:A:501:st1:" + "b" * 64,),
            ref_ligand_sha256="c" * 64,
            ligand_sdf_sha256="d" * 64,
        ),
        compute_docking_pair_param_hash(
            base_cfg,
            receptor_sha256="a" * 64,
            cofactor_fingerprints=(),
            ref_ligand_sha256="c" * 64,
            ligand_sdf_sha256="d" * 64,
        ),
        compute_docking_pair_param_hash(
            base_cfg,
            receptor_sha256="a" * 64,
            cofactor_fingerprints=("ion:NA:A:501:st1:" + "b" * 64,),
            ref_ligand_sha256="f" * 64,
            ligand_sdf_sha256="d" * 64,
        ),
        compute_docking_pair_param_hash(
            base_cfg,
            receptor_sha256="a" * 64,
            cofactor_fingerprints=("ion:NA:A:501:st1:" + "b" * 64,),
            ref_ligand_sha256="c" * 64,
            ligand_sdf_sha256="9" * 64,
        ),
        compute_docking_pair_param_hash(
            base_cfg.model_copy(update={"seed": 99}),
            receptor_sha256="a" * 64,
            cofactor_fingerprints=("ion:NA:A:501:st1:" + "b" * 64,),
            ref_ligand_sha256="c" * 64,
            ligand_sdf_sha256="d" * 64,
        ),
        compute_docking_pair_param_hash(
            base_cfg.model_copy(update={"box_dims_angstrom": (20.0, 20.0, 20.0)}),
            receptor_sha256="a" * 64,
            cofactor_fingerprints=("ion:NA:A:501:st1:" + "b" * 64,),
            ref_ligand_sha256="c" * 64,
            ligand_sdf_sha256="d" * 64,
        ),
        compute_docking_pair_param_hash(
            base_cfg.model_copy(update={"epik_penalties": False}),
            receptor_sha256="a" * 64,
            cofactor_fingerprints=("ion:NA:A:501:st1:" + "b" * 64,),
            ref_ligand_sha256="c" * 64,
            ligand_sdf_sha256="d" * 64,
        ),
    ]
    for vh in variants:
        assert vh != h_base


def test_run_dock_fail_fast_on_raw_receptor_or_raw_ligand(tmp_path: Path) -> None:
    """Proves `sbdd dock` refuses to dock unprepared raw receptors or raw ligands."""
    proj_dir = tmp_path / "proj_raw"
    (tmp_path / "store_raw").mkdir(exist_ok=True)
    store = NfsArtifactStore(root_dir=tmp_path / "store_raw")
    proj_dir.mkdir(exist_ok=True)
    init_project(proj_dir, project_id="raw_guard")

    pdb_path = tmp_path / "rec.pdb"
    _write_holo_pdb(pdb_path)
    import_receptor(
        proj_dir,
        store,
        pdb_path=pdb_path,
        target_name="T1",
        frame_name="rec",
        ligand_resname="LIG",
        heterogen_extractor=lambda _r, _t, out: _write_3d_sdf(out, "CC(=O)O", "LIG"),
    )
    smi_path = tmp_path / "raw.smi"
    smi_path.write_text("CCO ethanol\n", encoding="utf-8")
    import_ligands(proj_dir, store, input_path=smi_path, library_name="lib_raw")

    pipeline_cfg = PipelineConfig(
        cluster_name="test",
        storage=StorageConfig(backend="nfs", nfs_root=tmp_path / "store_raw"),
        slurm=SlurmClusterConfig(partition="main"),
    )
    with pytest.raises(ValueError, match="No prepared ReceptorFrame"):
        run_dock(proj_dir, pipeline_cfg, store, local=True)

    # Mark receptor ready, leave ligand raw -> must still fail fast!
    _, factory = init_project_db(proj_dir / "sbdd_state.db", create_if_missing=False)
    with session_scope(factory) as session:
        fr = session.scalar(select(ReceptorFrame).where(ReceptorFrame.name == "rec"))
        assert fr is not None
        fr.state = "ready"
    with pytest.raises(ValueError, match="Refusing to dock unprepared"):
        run_dock(proj_dir, pipeline_cfg, store, library="lib_raw", local=True)


def test_run_dock_local_real_unidock_worker_epik_penalty_cache_hit_and_csv_tsv_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end screening with real unidock.py, Epik penalty, 100% cache hit, and CSV/TSV export."""
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2]))
    proj_dir, store = _prepare_ready_holo_project(tmp_path)
    mock_ud = _write_mock_unidock_binary(tmp_path / "mock_unidock.py")

    pipeline_cfg = PipelineConfig(
        cluster_name="test",
        storage=StorageConfig(backend="nfs", nfs_root=tmp_path / "store"),
        slurm=SlurmClusterConfig(partition="main"),
        tools=ToolRuntimeConfig(unidock_bin=str(mock_ud)),
    )
    registry = EngineRegistry()
    register_docking_adapters(registry, python_bin=sys.executable, unidock_bin=str(mock_ud))

    res1 = run_dock(
        proj_dir,
        pipeline_cfg,
        store,
        run_name="screen_v1",
        local=True,
        registry=registry,
        scratch_root=tmp_path / "scratch",
    )
    assert res1.execution_mode == "local"
    assert res1.delta_count == 1
    assert res1.cache_hits == 0
    assert len(res1.rows) == 1
    assert res1.rows[0].best_vina_affinity == pytest.approx(_EXPECTED_TOTAL_VINA_1, abs=1e-3)
    assert res1.rows[0].n_modes == _EXPECTED_MODE_COUNT
    assert store.exists("docking/boxes/rec1_box.py")

    _, factory = init_project_db(proj_dir / "sbdd_state.db", create_if_missing=False)
    with session_scope(factory) as session:
        poses = list(session.scalars(select(DockingPose)).all())
        assert len(poses) == _EXPECTED_MODE_COUNT
        assert all(p.substance_state_id is not None for p in poses)
        run_row = session.scalar(
            select(DockingRun)
            .options(selectinload(DockingRun.run_poses))
            .where(DockingRun.name == "screen_v1")
        )
        assert run_row is not None and len(run_row.run_poses) == _EXPECTED_MODE_COUNT

    # Second run with identical parameters -> 100% SQLite param_hash cache hit!
    res2 = run_dock(
        proj_dir,
        pipeline_cfg,
        store,
        run_name="screen_v2",
        local=True,
        registry=registry,
        scratch_root=tmp_path / "scratch",
    )
    assert res2.execution_mode == "cache_hit"
    assert res2.cache_hits == 1
    assert res2.delta_count == 0
    assert len(res2.rows) == 1

    # CSV and TSV exports
    csv_out = tmp_path / "exports" / "hits.csv"
    tsv_out = tmp_path / "exports" / "hits.tsv"
    rows_csv = export_docking_tables(proj_dir, run_name="screen_v1", out_path=csv_out, fmt="csv")
    rows_tsv = export_docking_tables(proj_dir, run_name="screen_v1", out_path=tsv_out, fmt="tsv")
    assert len(rows_csv) == 1 and len(rows_tsv) == 1
    parsed_csv = list(csv.DictReader(csv_out.read_text(encoding="utf-8").splitlines()))
    parsed_tsv = list(csv.DictReader(tsv_out.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
    assert float(parsed_csv[0]["vina_affinity_kcal_mol"]) == pytest.approx(_EXPECTED_TOTAL_VINA_1, abs=1e-3)
    assert parsed_tsv[0]["frame"] == "rec1"


def test_run_redock_local_insitu_rmsd_and_slurm_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies cognate redocking computes exact in-situ RMSD and Slurm + reconcile works end-to-end."""
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2]))
    proj_dir, store = _prepare_ready_holo_project(tmp_path)
    mock_ud = _write_mock_unidock_binary(tmp_path / "mock_unidock.py")

    pipeline_cfg = PipelineConfig(
        cluster_name="test",
        storage=StorageConfig(backend="nfs", nfs_root=tmp_path / "store"),
        slurm=SlurmClusterConfig(partition="main"),
        tools=ToolRuntimeConfig(unidock_bin=str(mock_ud)),
    )
    registry = EngineRegistry()
    register_docking_adapters(registry, python_bin=sys.executable, unidock_bin=str(mock_ud))

    # 1. Local redock computes exact in-situ RMSD (~0.0 A since mock echoes native coordinates)
    res_local = run_redock(
        proj_dir,
        pipeline_cfg,
        store,
        run_name="redock_local",
        local=True,
        registry=registry,
        scratch_root=tmp_path / "scratch",
    )
    assert res_local.execution_mode == "local"
    assert len(res_local.rows) == 1
    assert res_local.rows[0].insitu_rmsd is not None
    assert res_local.rows[0].insitu_rmsd < _RMSD_EXACT_TOL

    # 2. Slurm redock with overridden box_dims -> cache miss -> sbatch -> worker -> reconcile
    sbatch_log = tmp_path / "sbatch.jsonl"
    fake_sbatch = tmp_path / "fake_sbatch.py"
    fake_sbatch.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"with open({str(sbatch_log)!r}, 'a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps({'argv': sys.argv[1:]}) + '\\n')\n"
        "print('4201;cluster')\n",
        encoding="utf-8",
    )
    fake_sbatch.chmod(fake_sbatch.stat().st_mode | stat.S_IEXEC)
    slurm_eng = SlurmEngine(cluster_config=pipeline_cfg.slurm, sbatch_bin=str(fake_sbatch))

    res_slurm = run_redock(
        proj_dir,
        pipeline_cfg,
        store,
        run_name="redock_slurm",
        box_dims="18,18,18",
        local=False,
        registry=registry,
        slurm_engine=slurm_eng,
    )
    assert res_slurm.execution_mode == "slurm"
    assert len(res_slurm.submitted_jobs) == 1
    assert not (proj_dir / ".sbdd_specs").exists()
    assert not (proj_dir / ".sbdd_logs").exists()
    assert res_slurm.slurm_log_dir == pipeline_cfg.slurm.worker_log_dir

    task_id = res_slurm.submitted_jobs[0].task_id
    spec_key = f"_runs/dock_e2e/docking/{task_id}_spec.json"
    assert store.exists(spec_key)
    spec_obj = TaskSpec.model_validate_json(store.read_bytes(spec_key).decode("utf-8"))
    assert "--box_dims" in spec_obj.command.argv
    assert "18.0,18.0,18.0" in spec_obj.command.argv

    # Before worker completes -> reconcile reports pending
    rec_pending = reconcile_docking_manifest(proj_dir, store)
    assert len(rec_pending.pending_tasks) == 1
    assert rec_pending.reconciled_pairs == 0

    # Execute worker spec strictly from ArtifactStore (zero local project_dir access)
    run_worker_spec_key(
        spec_key, store=store, registry=registry, scratch_root=tmp_path / "scratch"
    )
    rec_done = reconcile_docking_manifest(proj_dir, store)
    assert rec_done.reconciled_pairs == 1
    assert not rec_done.pending_tasks
    assert not rec_done.failed_tasks
    assert len(rec_done.rows) == 1
    assert rec_done.rows[0].insitu_rmsd is not None
    assert rec_done.rows[0].insitu_rmsd < _RMSD_EXACT_TOL


def test_redocking_selects_min_rmsd_mode_while_screening_selects_min_vina(
    tmp_path: Path,
) -> None:
    """Verifies 100% v1-legacy parity: redocking picks best In-Situ RMSD mode; screening picks best Vina."""
    proj_dir = tmp_path / "proj_sel"
    store_dir = tmp_path / "store_sel"
    proj_dir.mkdir(exist_ok=True)
    store_dir.mkdir(exist_ok=True)
    store = NfsArtifactStore(root_dir=store_dir)
    init_project(proj_dir, project_id="sel_test")
    pdb_path = tmp_path / "rec.pdb"
    _write_holo_pdb(pdb_path)
    import_receptor(
        proj_dir,
        store,
        pdb_path=pdb_path,
        target_name="T1",
        frame_name="F1",
        ligand_resname="LIG",
        heterogen_extractor=lambda _r, _t, out: _write_3d_sdf(out, "CC(=O)O", "LIG"),
    )
    art = store.put_bytes("docking/T1/F1/poses.sdf", b"dummy\n", overwrite=True)
    _, factory = init_project_db(proj_dir / "sbdd_state.db", create_if_missing=False)
    with session_scope(factory) as session:
        register_artifact(session, art, kind="docking_poses_sdf")
        frame = session.scalar(select(ReceptorFrame))
        sub = session.scalar(select(Substance))
        assert frame is not None and sub is not None
        p1 = DockingPose(
            receptor_frame_id=frame.id,
            substance_id=sub.id,
            engine="unidock",
            param_hash="a" * 64,
            mode_index=1,
            vina_affinity=-9.5,
            insitu_rmsd=4.20,
            artifact_key=art.key,
        )
        p2 = DockingPose(
            receptor_frame_id=frame.id,
            substance_id=sub.id,
            engine="unidock",
            param_hash="a" * 64,
            mode_index=2,
            vina_affinity=-8.8,
            insitu_rmsd=2.10,
            artifact_key=art.key,
        )
        p3 = DockingPose(
            receptor_frame_id=frame.id,
            substance_id=sub.id,
            engine="unidock",
            param_hash="a" * 64,
            mode_index=3,
            vina_affinity=-7.8,
            insitu_rmsd=0.65,
            artifact_key=art.key,
        )
        session.add_all([p1, p2, p3])
        session.flush()
        run_rd = DockingRun(name="rd_run", mode="redocking")
        run_sc = DockingRun(name="sc_run", mode="screening")
        session.add_all([run_rd, run_sc])
        session.flush()
        for pose in (p1, p2, p3):
            session.add(DockingRunPose(docking_run_id=run_rd.id, docking_pose_id=pose.id))
            session.add(DockingRunPose(docking_run_id=run_sc.id, docking_pose_id=pose.id))
        session.flush()

        rd_rows = query_docking_table_rows(session, run_name="rd_run")
        sc_rows = query_docking_table_rows(session, run_name="sc_run")
        assert len(rd_rows) == 1
        expected_best_mode = 3
        assert rd_rows[0].best_mode_index == expected_best_mode
        assert rd_rows[0].insitu_rmsd == pytest.approx(0.65)
        assert rd_rows[0].best_vina_affinity == pytest.approx(-7.8)
        assert len(sc_rows) == 1
        assert sc_rows[0].best_mode_index == 1
        assert sc_rows[0].best_vina_affinity == pytest.approx(-9.5)
        assert sc_rows[0].insitu_rmsd == pytest.approx(4.20)


def _seed_multi_library_ligands(
    proj_dir: Path, store: NfsArtifactStore, tmp_path: Path
) -> None:
    proj_yaml = proj_dir / "project.yaml"
    raw_cfg = yaml.safe_load(proj_yaml.read_text(encoding="utf-8"))
    raw_cfg["docking"]["batch_size"] = 2
    raw_cfg["docking"]["cpus"] = _CUSTOM_DOCK_CPUS
    raw_cfg["docking"]["mem_gb"] = _CUSTOM_DOCK_MEM_GB
    raw_cfg["docking"]["gpus"] = 1
    proj_yaml.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")

    alpha_specs = [("lig_a1", "CCO"), ("lig_a2", "CCCO"), ("lig_a3", "CCCCO")]
    beta_specs = [("lig_b1", "c1ccccc1"), ("lig_b2", "Cc1ccccc1")]
    for lib_name, specs in (("lib_alpha", alpha_specs), ("lib_beta", beta_specs)):
        smi_file = tmp_path / f"{lib_name}.smi"
        smi_file.write_text(
            "".join(f"{smi} {name}\n" for name, smi in specs), encoding="utf-8"
        )
        import_ligands(proj_dir, store, input_path=smi_file, library_name=lib_name)

    _, factory = init_project_db(proj_dir / "sbdd_state.db", create_if_missing=False)
    with session_scope(factory) as session:
        for name, smi in dict(alpha_specs + beta_specs).items():
            sub = session.scalar(select(Substance).where(Substance.name == name))
            assert sub is not None
            prep_sdf = tmp_path / f"prep_{name}.sdf"
            _write_3d_sdf(prep_sdf, smi, name, epik_penalty=_EPIK_PENALTY_VAL)
            ref = store.put_file(
                f"prep/ligands/{sub.inchikey}/prepared.sdf", prep_sdf, overwrite=True
            )
            register_artifact(session, ref, kind="prepared_ligand_sdf")
            sub.artifact_key = ref.key
            sub.state = "ready"
            mol = read_all_sdf_mols(prep_sdf, sanitize=False)[0]
            _, _, _, st_hash, p_smi, charge = get_microstate_identity(mol)
            upsert_substance_state(
                session,
                substance_id=sub.id,
                state_hash=st_hash,
                isomeric_smiles=p_smi,
                formal_charge=charge,
            )


def test_run_dock_gpu_batching_multi_library_resources_and_cache_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies GPU multi-ligand batching, configurable resources, per-substance 3NF cache split, and multi-library selection."""
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2]))
    proj_dir, store = _prepare_ready_holo_project(tmp_path)
    _seed_multi_library_ligands(proj_dir, store, tmp_path)

    mock_ud = _write_mock_unidock_binary(tmp_path / "mock_unidock_batch.py")
    pipeline_cfg = PipelineConfig(
        cluster_name="test",
        storage=StorageConfig(backend="nfs", nfs_root=tmp_path / "store"),
        slurm=SlurmClusterConfig(partition="main"),
        tools=ToolRuntimeConfig(unidock_bin=str(mock_ud)),
    )
    registry = EngineRegistry()
    register_docking_adapters(registry, python_bin=sys.executable, unidock_bin=str(mock_ud))

    # Fake sbatch recording job submissions
    fake_sbatch = tmp_path / "fake_sbatch_batch.py"
    fake_sbatch.write_text(
        f"#!{sys.executable}\nprint('9001')\n",
        encoding="utf-8",
    )
    fake_sbatch.chmod(fake_sbatch.stat().st_mode | stat.S_IEXEC)
    slurm_eng = SlurmEngine(cluster_config=pipeline_cfg.slurm, sbatch_bin=str(fake_sbatch))

    res = run_dock(
        proj_dir,
        pipeline_cfg,
        store,
        run_name="batched_multi_lib",
        library="lib_alpha,lib_beta",
        local=False,
        registry=registry,
        slurm_engine=slurm_eng,
    )
    assert res.execution_mode == "slurm"
    assert res.delta_count == _EXPECTED_BATCH_PAIRS
    assert len(res.submitted_jobs) == _EXPECTED_BATCH_JOBS

    # Verify custom resources on every TaskSpec and execute each batched worker
    for sub_job in res.submitted_jobs:
        spec_key = f"_runs/dock_e2e/docking/{sub_job.task_id}_spec.json"
        spec = TaskSpec.model_validate_json(store.read_bytes(spec_key).decode("utf-8"))
        assert spec.command.resources.cpus == _CUSTOM_DOCK_CPUS
        assert spec.command.resources.mem_gb == _CUSTOM_DOCK_MEM_GB
        assert spec.command.resources.gpus == 1
        run_worker_spec_key(
            spec_key,
            store=store,
            registry=registry,
            scratch_root=tmp_path / "scratch_batch",
        )

    rec = reconcile_docking_manifest(proj_dir, store, manifest_path=res.manifest_path)
    assert rec.reconciled_pairs == _EXPECTED_BATCH_PAIRS
    assert rec.pending_tasks == ()
    assert rec.failed_tasks == ()
    assert len(rec.rows) == _EXPECTED_BATCH_PAIRS

    # Verify every ligand landed in its own 3NF cache SDF with original substance name restored
    for row in rec.rows:
        assert f"/{row.inchikey[:2]}/{row.inchikey}/docked_poses.sdf" in row.artifact_key
        local_check = tmp_path / f"check_{row.substance_name}.sdf"
        store.get_file(row.artifact_key, local_check)
        mols = read_all_sdf_mols(local_check, sanitize=False)
        assert len(mols) == _EXPECTED_MODE_COUNT
        assert all(extract_mol_title(m) == row.substance_name for m in mols)

    # Follow-up run with comma-separated ligands and multi-library must be 100% cache hit
    res_hit = run_dock(
        proj_dir,
        pipeline_cfg,
        store,
        run_name="batched_cache_hit",
        library="lib_alpha,lib_beta",
        local=True,
        registry=registry,
        scratch_root=tmp_path / "scratch_hit",
    )
    assert res_hit.execution_mode == "cache_hit"
    assert res_hit.cache_hits == _EXPECTED_BATCH_PAIRS
    assert res_hit.delta_count == 0

    res_subset = run_dock(
        proj_dir,
        pipeline_cfg,
        store,
        run_name="csv_ligand_subset",
        library="lib_alpha",
        ligands=["lig_a1,lig_a2"],
        local=True,
        registry=registry,
        scratch_root=tmp_path / "scratch_sub",
    )
    assert res_subset.execution_mode == "cache_hit"
    assert res_subset.cache_hits == _EXPECTED_MODE_COUNT

    with pytest.raises(ValueError, match="Library 'missing_lib' not found"):
        run_dock(
            proj_dir,
            pipeline_cfg,
            store,
            library="lib_alpha,missing_lib",
            local=True,
            registry=registry,
        )


def test_run_dock_force_bypasses_cache_and_overwrites_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies --force bypasses 3NF cache and overwrites DockingPose scores in SQLite."""
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2]))
    proj_dir, store = _prepare_ready_holo_project(tmp_path)
    mock_ud_1 = _write_mock_unidock_binary(tmp_path / "mock_ud_1.py", raw_vina_1=_MOCK_RAW_VINA_1)
    mock_ud_2 = _write_mock_unidock_binary(tmp_path / "mock_ud_2.py", raw_vina_1=_FORCE_RAW_VINA)

    pipeline_cfg = PipelineConfig(
        cluster_name="test",
        storage=StorageConfig(backend="nfs", nfs_root=tmp_path / "store"),
        slurm=SlurmClusterConfig(partition="main"),
        tools=ToolRuntimeConfig(unidock_bin=str(mock_ud_1)),
    )
    reg1 = EngineRegistry()
    register_docking_adapters(reg1, python_bin=sys.executable, unidock_bin=str(mock_ud_1))
    res1 = run_dock(
        proj_dir,
        pipeline_cfg,
        store,
        run_name="force_initial",
        local=True,
        registry=reg1,
        scratch_root=tmp_path / "scratch_f1",
    )
    assert res1.rows[0].best_vina_affinity == pytest.approx(_EXPECTED_TOTAL_VINA_1)

    reg2 = EngineRegistry()
    register_docking_adapters(reg2, python_bin=sys.executable, unidock_bin=str(mock_ud_2))
    res2 = run_dock(
        proj_dir,
        pipeline_cfg,
        store,
        run_name="force_rerun",
        force=True,
        local=True,
        registry=reg2,
        scratch_root=tmp_path / "scratch_f2",
    )
    assert res2.execution_mode == "local"
    assert res2.cache_hits == 0
    assert res2.delta_count == 1
    assert res2.rows[0].best_vina_affinity == pytest.approx(_EXPECTED_FORCE_TOTAL_VINA)


_OVERRIDE_AUTOBOX_ADD: str = "7.5"
_OVERRIDE_NUM_MODES: str = "8"
_ZERO_POSE_SURVIVORS: int = 2


def test_run_dock_honors_frame_config_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies run_dock resolves 3NF ConfigOverride values for target/frame docking parameters."""
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2]))
    proj_dir, store = _prepare_ready_holo_project(tmp_path)
    mock_ud = _write_mock_unidock_binary(tmp_path / "mock_ud_ovr.py")

    base_cfg = ConfigRepository.load_project_config(proj_dir / PROJECT_CONFIG_FILENAME)
    _, factory = init_project_db(proj_dir / PROJECT_DB_FILENAME, create_if_missing=False)
    with session_scope(factory) as s:
        frame = s.scalar(select(ReceptorFrame))
        assert frame is not None
        set_config_override(
            s,
            base_cfg,
            scope_type="frame",
            scope_name=frame.name,
            assignments={
                "docking.autobox_add": _OVERRIDE_AUTOBOX_ADD,
                "docking.num_modes": _OVERRIDE_NUM_MODES,
            },
        )

    pipeline_cfg = PipelineConfig(
        cluster_name="test",
        storage=StorageConfig(backend="nfs", nfs_root=tmp_path / "store"),
        slurm=SlurmClusterConfig(partition="main"),
        tools=ToolRuntimeConfig(unidock_bin=str(mock_ud)),
    )
    registry = EngineRegistry()
    register_docking_adapters(registry, python_bin=sys.executable, unidock_bin=str(mock_ud))

    fake_sbatch = tmp_path / "fake_sbatch_ovr.py"
    fake_sbatch.write_text(f"#!{sys.executable}\nprint('9101')\n", encoding="utf-8")
    fake_sbatch.chmod(fake_sbatch.stat().st_mode | stat.S_IEXEC)
    slurm_eng = SlurmEngine(cluster_config=pipeline_cfg.slurm, sbatch_bin=str(fake_sbatch))

    res = run_dock(
        proj_dir,
        pipeline_cfg,
        store,
        run_name="override_dock",
        local=False,
        registry=registry,
        slurm_engine=slurm_eng,
    )
    assert res.execution_mode == "slurm"
    assert len(res.submitted_jobs) == 1
    spec_keys = [k for k in store.list_keys(prefix="_runs/") if k.endswith("spec.json")]
    assert len(spec_keys) == 1
    spec_key = spec_keys[0]
    spec = TaskSpec.model_validate_json(store.read_bytes(spec_key).decode("utf-8"))
    argv_list = list(spec.command.argv)
    assert argv_list[argv_list.index("--autobox_add") + 1] == _OVERRIDE_AUTOBOX_ADD
    assert argv_list[argv_list.index("--num_modes") + 1] == _OVERRIDE_NUM_MODES


def test_batched_docking_skips_zero_pose_ligand_without_failing_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies a single zero-pose ligand in a Uni-Dock batch is skipped while valid ligands reconcile."""
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2]))
    proj_dir, store = _prepare_ready_holo_project(tmp_path)

    mock_ud = tmp_path / "mock_ud_drop_first.py"
    mock_ud.write_text(
        f"""#!{sys.executable}
import sys
from pathlib import Path

args = sys.argv[1:]
idx_path = Path(args[args.index("--ligand_index") + 1])
out_dir = Path(args[args.index("--dir") + 1])
out_dir.mkdir(parents=True, exist_ok=True)
lig_paths = [Path(ln.strip()) for ln in idx_path.read_text().splitlines() if ln.strip()]
for pos, lp in enumerate(lig_paths):
    if pos == 0:
        continue
    raw = lp.read_text()
    out_pdbqt = out_dir / f"{{lp.stem}}_out.pdbqt"
    out_pdbqt.write_text(
        "MODEL 1\\nREMARK VINA RESULT:   -8.100      0.000      0.000\\n" + raw + "\\nENDMDL\\n"
    )
print("Mock Uni-Dock batch done.")
""",
        encoding="utf-8",
    )
    mock_ud.chmod(mock_ud.stat().st_mode | stat.S_IEXEC)

    for smi, name in [("CC(=O)O", "drop_lig_1"), ("CCN", "keep_lig_2"), ("CCC", "keep_lig_3")]:
        sdf_file = tmp_path / f"{name}.sdf"
        _write_3d_sdf(sdf_file, smi, name, epik_penalty=0.5)
        import_ligands(proj_dir, store, input_path=sdf_file, library_name="lib_partial")

    _, factory = init_project_db(proj_dir / PROJECT_DB_FILENAME, create_if_missing=False)
    with session_scope(factory) as s:
        for sub in s.scalars(select(Substance)).all():
            sub.state = "ready"

    pipeline_cfg = PipelineConfig(
        cluster_name="test",
        storage=StorageConfig(backend="nfs", nfs_root=tmp_path / "store"),
        slurm=SlurmClusterConfig(partition="main"),
        tools=ToolRuntimeConfig(unidock_bin=str(mock_ud)),
    )
    registry = EngineRegistry()
    register_docking_adapters(registry, python_bin=sys.executable, unidock_bin=str(mock_ud))

    res = run_dock(
        proj_dir,
        pipeline_cfg,
        store,
        run_name="partial_batch_run",
        library="lib_partial",
        local=True,
        registry=registry,
        scratch_root=tmp_path / "scratch_partial",
    )
    assert res.execution_mode == "local"
    assert len(res.rows) == _ZERO_POSE_SURVIVORS


def test_stream_split_batch_sdf_splits_and_restamps_titles(tmp_path: Path) -> None:
    batch_sdf = tmp_path / "batch.sdf"
    batch_sdf.write_text(
        "IK_ALPHA\n"
        "  RDKit\n\n"
        "  1  0  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "M  END\n"
        ">  <ENERGY>\n"
        "-8.5000\n\n"
        "$$$$\n"
        "IK_UNKNOWN\n"
        "  RDKit\n\n"
        "  1  0  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "M  END\n"
        "$$$$\n"
        "IK_ALPHA\n"
        "  RDKit\n\n"
        "  1  0  0  0  0  0  0  0  0  0999 V2000\n"
        "    1.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "M  END\n"
        ">  <ENERGY>\n"
        "-7.9000\n\n"
        "$$$$\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "split"
    out_dir.mkdir()
    result = _stream_split_batch_sdf(
        batch_sdf, out_dir, {"IK_ALPHA": "lig_alpha", "IK_MISSING": "lig_missing"}
    )
    assert set(result.keys()) == {"IK_ALPHA"}
    split_txt = result["IK_ALPHA"].read_text(encoding="utf-8")
    expected_records = 2
    assert split_txt.count("$$$$") == expected_records
    assert split_txt.startswith("lig_alpha\n")
    assert "IK_ALPHA" not in split_txt
    assert "-8.5000" in split_txt and "-7.9000" in split_txt


def test_sqlite_session_applies_large_cache_and_mmap_pragmas(tmp_path: Path) -> None:
    """Verifies SQLite WAL sessions enable 256 MiB page cache and 2 GiB mmap window."""
    engine, _ = init_project_db(tmp_path / "sbdd_state.db", create_if_missing=True)
    try:
        with engine.connect() as conn:
            cache_size = int(conn.execute(text("PRAGMA cache_size")).scalar_one())
            mmap_size = int(conn.execute(text("PRAGMA mmap_size")).scalar_one())
            journal_mode = str(conn.execute(text("PRAGMA journal_mode")).scalar_one()).lower()
        assert cache_size == SQLITE_CACHE_SIZE_KIB
        assert mmap_size == SQLITE_MMAP_SIZE_BYTES
        assert journal_mode == "wal"
    finally:
        engine.dispose()


def test_build_pose_set_with_order_aligns_state_ids_after_energy_sort(tmp_path: Path) -> None:
    """Ensures microstate IDs align with energy-sorted mode_index even on unsorted SDF input."""
    unsorted_sdf = tmp_path / "unsorted.sdf"
    mol_weak = Chem.AddHs(Chem.MolFromSmiles("CC(=O)O"))
    embed_fn = getattr(AllChem, "EmbedMolecule")
    embed_fn(mol_weak, randomSeed=1)
    mol_weak.SetProp("unidock_vina_score", "-5.2")
    mol_strong = Chem.AddHs(Chem.MolFromSmiles("CC(=O)[O-]"))
    embed_fn(mol_strong, randomSeed=2)
    mol_strong.SetProp("unidock_vina_score", "-9.8")

    writer = Chem.SDWriter(str(unsorted_sdf))
    writer.SetForceV3000(False)
    writer.write(mol_weak)
    writer.write(mol_strong)
    writer.close()

    pose_mols = read_all_sdf_mols(unsorted_sdf, sanitize=False)
    pose_set, sorted_indices = build_docking_pose_set_with_order(
        unsorted_sdf,
        receptor_frame_name="frame_a",
        substance_inchikey="QTBSBXVTEAMEQO-UHFFFAOYSA-N",
        param_hash="a" * 64,
        artifact_key="docking/cache/frame_a/unidock_aaaaaaaaaaaa/QT/docked_poses.sdf",
        pose_mols=pose_mols,
    )
    assert sorted_indices == (1, 0)
    assert [p.vina_affinity for p in pose_set.poses] == [-9.8, -5.2]

    _, _, _, hash_weak, _, _ = get_microstate_identity(pose_mols[0])
    _, _, _, hash_strong, _, _ = get_microstate_identity(pose_mols[1])
    states_map = {hash_weak: 101, hash_strong: 202}
    resolved = _resolve_pose_state_ids_from_mols(states_map, pose_mols, sorted_indices)
    assert resolved == {1: 202, 2: 101}


def test_reconcile_docking_manifest_reports_progress_and_supports_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies progress_callback ticks and parallel worker ingestion yield exact results."""
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2]))
    proj_dir, store = _prepare_ready_holo_project(tmp_path)
    _seed_multi_library_ligands(proj_dir, store, tmp_path)
    mock_ud = _write_mock_unidock_binary(tmp_path / "mock_ud_prog.py", raw_vina_1=_MOCK_RAW_VINA_1)
    pipeline_cfg = PipelineConfig(
        cluster_name="test",
        storage=StorageConfig(backend="nfs", nfs_root=tmp_path / "store"),
        slurm=SlurmClusterConfig(partition="main"),
        tools=ToolRuntimeConfig(unidock_bin=str(mock_ud)),
    )
    registry = EngineRegistry()
    register_docking_adapters(registry, python_bin=sys.executable, unidock_bin=str(mock_ud))

    fake_sbatch = tmp_path / "fake_sbatch_prog.py"
    fake_sbatch.write_text(f"#!{sys.executable}\nprint('9002')\n", encoding="utf-8")
    fake_sbatch.chmod(fake_sbatch.stat().st_mode | stat.S_IEXEC)
    slurm_eng = SlurmEngine(cluster_config=pipeline_cfg.slurm, sbatch_bin=str(fake_sbatch))

    res = run_dock(
        proj_dir,
        pipeline_cfg,
        store,
        run_name="progress_check",
        library="lib_alpha,lib_beta",
        local=False,
        registry=registry,
        slurm_engine=slurm_eng,
    )
    for sub_job in res.submitted_jobs:
        spec_key = f"_runs/dock_e2e/docking/{sub_job.task_id}_spec.json"
        run_worker_spec_key(
            spec_key,
            store=store,
            registry=registry,
            scratch_root=tmp_path / "scratch_w",
        )

    ticks: list[tuple[int, int, str]] = []
    rec = reconcile_docking_manifest(
        proj_dir,
        store,
        manifest_path=res.manifest_path,
        reconcile_workers=2,
        progress_callback=lambda done, total, tid: ticks.append((done, total, tid)),
    )
    assert len(ticks) == len(res.submitted_jobs)
    assert ticks[-1][0] == len(res.submitted_jobs)
    assert ticks[-1][1] == len(res.submitted_jobs)
    assert rec.reconciled_pairs == _EXPECTED_BATCH_PAIRS
    assert len(rec.rows) == _EXPECTED_BATCH_PAIRS


def test_docking_snapshot_hash_ignores_hardware_fields() -> None:
    """Changing batch_size/cpus/mem_gb/gpus must not alter ConfigSnapshot param_hash."""
    cfg_a = DockingConfig(batch_size=500, cpus=4, mem_gb=8, gpus=1)
    cfg_b = DockingConfig(batch_size=1000, cpus=8, mem_gb=16, gpus=2)
    cfg_c = DockingConfig(search_mode="fast")
    assert compute_docking_snapshot_hash(cfg_a) == compute_docking_snapshot_hash(cfg_b)
    assert compute_docking_snapshot_hash(cfg_a) != compute_docking_snapshot_hash(cfg_c)
