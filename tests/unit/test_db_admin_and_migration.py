"""Unit tests for PostgreSQL/SQLite db_url config, open_project_db, and `sbdd db` admin/migrate."""

from __future__ import annotations

from pathlib import Path

import pytest

from sbdd.cli.main import dispatch
from sbdd.config.project import ProjectConfig
from sqlalchemy import select

from sbdd.db import (
    DB_URL_ENV_VAR,
    FRAMEWORK_DIR,
    Artifact,
    ClusteringRun,
    DockingPose,
    DockingRun,
    DockingRunPose,
    Library,
    MdSystem,
    ReceptorFrame,
    StructuralPose,
    SubstanceState,
    Target,
    TrajectoryCluster,
    init_db_url,
    inspect_database_status,
    migrate_database,
    open_project_db,
    optimize_database,
    project_session,
    redact_db_url,
    resolve_project_db_url,
    session_scope,
    upsert_config_override,
    upsert_substance_with_library,
)


@pytest.mark.parametrize(
    "valid_url",
    [
        "sqlite:////tmp/project/sbdd_state.db",
        "postgresql://sbdd:secret@10.0.10.4:5432/sbdd_prod",
        "postgresql+psycopg://sbdd:secret@10.0.10.4:5432/sbdd_prod",
    ],
)
def test_project_config_accepts_valid_db_urls(valid_url: str) -> None:
    cfg = ProjectConfig(project_id="ryanozole", db_url=valid_url)
    assert cfg.db_url == valid_url
    dumped = cfg.to_concise_yaml_dict()
    assert dumped["db_url"] == valid_url


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "mysql://user:pass@host/db",
        "http://example.com/db",
    ],
)
def test_project_config_rejects_invalid_db_urls(bad_url: str) -> None:
    with pytest.raises(ValueError, match="db_url"):
        ProjectConfig(project_id="ryanozole", db_url=bad_url)


def test_project_config_omits_db_url_from_concise_yaml_when_none() -> None:
    cfg = ProjectConfig(project_id="ryanozole")
    assert cfg.db_url is None
    assert "db_url" not in cfg.to_concise_yaml_dict()


def test_redact_db_url_masks_password() -> None:
    redacted = redact_db_url("postgresql+psycopg://sbdd_user:SuperSecret123@10.0.10.4:5432/sbdd")
    assert "SuperSecret123" not in redacted
    assert "sbdd_user:***@10.0.10.4:5432/sbdd" in redacted
    assert redact_db_url("sqlite:////tmp/test.db") == "sqlite:////tmp/test.db"


def test_resolve_project_db_url_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(DB_URL_ENV_VAR, raising=False)
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()

    # 4. Default SQLite fallback
    default_url = resolve_project_db_url(proj_dir)
    assert default_url == f"sqlite:///{proj_dir.resolve() / 'sbdd_state.db'}"

    # 3. project.yaml db_url
    yaml_url = f"sqlite:///{(tmp_path / 'from_yaml.db').resolve()}"
    (proj_dir / "project.yaml").write_text(
        f"project_id: test_proj\ndb_url: {yaml_url}\n",
        encoding="utf-8",
    )
    assert resolve_project_db_url(proj_dir) == yaml_url

    # 2. Environment variable overrides project.yaml
    env_url = f"sqlite:///{(tmp_path / 'from_env.db').resolve()}"
    monkeypatch.setenv(DB_URL_ENV_VAR, env_url)
    assert resolve_project_db_url(proj_dir) == env_url

    # 1. Explicit argument overrides env
    explicit_url = f"sqlite:///{(tmp_path / 'explicit.db').resolve()}"
    assert resolve_project_db_url(proj_dir, explicit_db_url=explicit_url) == explicit_url


def test_open_project_db_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DB_URL_ENV_VAR, raising=False)
    with pytest.raises(FileNotFoundError, match="not found"):
        open_project_db(tmp_path, create_if_missing=False)

    with pytest.raises(PermissionError, match="pipeline codebase"):
        init_db_url(f"sqlite:///{FRAMEWORK_DIR / 'forbidden_test.db'}", create_if_missing=True)


def _seed_sample_3nf_db(proj_dir: Path) -> str:
    engine, factory = open_project_db(proj_dir, create_if_missing=True)
    url = engine.url.render_as_string(hide_password=False)
    try:
        with session_scope(factory) as session:
            for a_key, a_kind in (
                ("receptors/26IV/26IV_cryo.pdb", "receptor_prepared_pdb"),
                ("receptors/26IV/26IV_c0.pdb", "receptor_prepared_pdb"),
                ("substances/BS/aspirin/state.sdf", "state_sdf"),
                ("substances/BS/aspirin/pose.sdf", "pose_sdf"),
                ("docking/cache/pose.sdf", "docked_pose_sdf"),
                ("clustering/labels.npy", "clustering_labels"),
                ("clustering/time_map.json", "clustering_time_map"),
            ):
                session.add(
                    Artifact(key=a_key, sha256="0" * 64, size_bytes=128, kind=a_kind)
                )
            session.flush()

            target = Target(name="26IV")
            session.add(target)
            session.flush()

            frame = ReceptorFrame(
                target_id=target.id,
                name="26IV_cryo",
                source_type="crystal",
                state="ready",
                artifact_key="receptors/26IV/26IV_cryo.pdb",
            )
            session.add(frame)
            session.flush()

            lib = Library(name="comb_test")
            session.add(lib)
            session.flush()

            sub = upsert_substance_with_library(
                session,
                inchikey="BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                name="aspirin",
                smiles="CC(=O)Oc1ccccc1C(=O)O",
                res_name="LIG",
                library_name=lib.name,
            )
            st = SubstanceState(
                substance_id=sub.id,
                state_hash="hash_aspirin_0",
                isomeric_smiles="CC(=O)Oc1ccccc1C(=O)O",
                formal_charge=0,
                state="ready",
                sdf_artifact_key="substances/BS/aspirin/state.sdf",
            )
            session.add(st)
            session.flush()

            pose = StructuralPose(
                substance_state_id=st.id,
                receptor_frame_id=frame.id,
                name="26IV_cryo_LIG_native",
                role="ligand",
                res_name="LIG",
                origin="native",
                state="ready",
                artifact_key="substances/BS/aspirin/pose.sdf",
            )
            session.add(pose)
            session.flush()

            run = DockingRun(name="screen_test", mode="screening")
            session.add(run)
            session.flush()

            dp = DockingPose(
                receptor_frame_id=frame.id,
                substance_id=sub.id,
                substance_state_id=st.id,
                engine="unidock",
                param_hash="abcd1234",
                mode_index=1,
                vina_affinity=-9.4,
                ligand_efficiency=0.72,
                artifact_key="docking/cache/pose.sdf",
            )
            session.add(dp)
            session.flush()

            session.add(DockingRunPose(docking_run_id=run.id, docking_pose_id=dp.id))
            md_sys = MdSystem(
                target_id=target.id,
                receptor_frame_id=frame.id,
                ligand_state_id=st.id,
                ligand_pose_id=pose.id,
                name="26IV_cryo_aspirin",
                state="raw",
                membrane=False,
            )
            session.add(md_sys)
            session.flush()

            c_run = ClusteringRun(
                md_system_id=md_sys.id,
                name="pca_k3",
                feature_group="pocket_ca",
                align_group="protein_ca",
                algorithm="kmeans",
                dim_reduction="pca",
                labels_artifact_key="clustering/labels.npy",
                time_map_artifact_key="clustering/time_map.json",
            )
            session.add(c_run)
            session.flush()

            t_cluster = TrajectoryCluster(
                clustering_run_id=c_run.id,
                cluster_index=0,
                cluster_rank=1,
                population_fraction=0.65,
                frame_count=650,
                medoid_replicate=1,
                medoid_frame=120,
                medoid_time_ns=12.0,
                compactness_spread=0.85,
            )
            session.add(t_cluster)
            session.flush()

            child_frame = ReceptorFrame(
                target_id=target.id,
                name="26IV_c0_medoid",
                source_type="md_medoid",
                parent_frame_id=frame.id,
                source_cluster_id=t_cluster.id,
                state="ready",
                artifact_key="receptors/26IV/26IV_c0.pdb",
            )
            session.add(child_frame)
            upsert_config_override(
                session,
                scope_type="target",
                scope_id=target.id,
                dotted_key="docking.num_modes",
                value_json="20",
            )
    finally:
        engine.dispose()
    return url


def test_status_optimize_and_migrate_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(DB_URL_ENV_VAR, raising=False)
    src_dir = tmp_path / "src_proj"
    src_dir.mkdir()
    src_url = _seed_sample_3nf_db(src_dir)

    src_engine, _ = open_project_db(src_dir, create_if_missing=False)
    try:
        status = inspect_database_status(src_engine)
        assert status.dialect == "sqlite"
        assert status.journal_mode == "wal"
        assert status.foreign_keys_enabled is True
        assert status.schema_drift == ()
        assert status.size_bytes is not None and status.size_bytes > 0
        counts_map = {r.table_name: r.row_count for r in status.table_counts}
        assert counts_map["targets"] == 1
        expected_frames = 2
        assert counts_map["receptor_frames"] == expected_frames
        assert counts_map["clustering_runs"] == 1
        assert counts_map["trajectory_clusters"] == 1
        assert counts_map["substances"] == 1
        assert counts_map["docking_poses"] == 1
        assert counts_map["md_systems"] == 1
        assert counts_map["config_overrides"] == 1

        opt = optimize_database(src_engine, vacuum=True)
        assert opt.dialect == "sqlite"
        assert "PRAGMA wal_checkpoint(TRUNCATE)" in opt.operations
        assert "PRAGMA optimize" in opt.operations
        assert "ANALYZE" in opt.operations
        assert "VACUUM" in opt.operations
    finally:
        src_engine.dispose()

    dst_url = f"sqlite:///{(tmp_path / 'migrated.db').resolve()}"
    mig = migrate_database(src_url, dst_url, batch_size=2)
    assert mig.tables_migrated == len(status.table_counts)
    assert mig.rows_copied == status.total_rows
    assert mig.rows_copied > 0

    dst_engine, dst_factory = init_db_url(dst_url, create_if_missing=False)
    try:
        dst_status = inspect_database_status(dst_engine)
        assert dst_status.schema_drift == ()
        assert dst_status.total_rows == status.total_rows
        assert {r.table_name: r.row_count for r in dst_status.table_counts} == counts_map
        with session_scope(dst_factory) as dst_session:
            migrated_frames = {
                rf.name: rf
                for rf in dst_session.scalars(select(ReceptorFrame)).all()
            }
            parent = migrated_frames["26IV_cryo"]
            child = migrated_frames["26IV_c0_medoid"]
            cluster = dst_session.scalar(select(TrajectoryCluster))
            assert cluster is not None
            assert child.parent_frame_id == parent.id
            assert child.source_cluster_id == cluster.id
    finally:
        dst_engine.dispose()

    # Refuses to overwrite non-empty target DB
    with pytest.raises(RuntimeError, match="non-empty target"):
        migrate_database(src_url, dst_url)

    # Refuses migrating to identical URL
    with pytest.raises(ValueError, match="must be different"):
        migrate_database(src_url, src_url)


def test_cli_db_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DB_URL_ENV_VAR, raising=False)
    proj_dir = tmp_path / "cli_proj"
    proj_dir.mkdir()
    _seed_sample_3nf_db(proj_dir)

    assert dispatch(["db", "status", "--project-dir", str(proj_dir)]) == 0
    assert dispatch(["db", "optimize", "--project-dir", str(proj_dir), "--vacuum"]) == 0

    dst_url = f"sqlite:///{(tmp_path / 'cli_migrated.db').resolve()}"
    assert (
        dispatch(["db", "migrate", "--project-dir", str(proj_dir), "--to", dst_url]) == 0
    )
    assert (tmp_path / "cli_migrated.db").is_file()


@pytest.mark.parametrize(
    "bad_url",
    [
        "mysql://user:pass@localhost/sbdd",
        "http://example.com/db",
    ],
)
def test_resolve_project_db_url_rejects_unsupported_scheme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_url: str
) -> None:
    monkeypatch.setenv(DB_URL_ENV_VAR, bad_url)
    with pytest.raises(ValueError, match="Unsupported database URL"):
        resolve_project_db_url(tmp_path)

    monkeypatch.delenv(DB_URL_ENV_VAR, raising=False)
    with pytest.raises(ValueError, match="Unsupported database URL"):
        resolve_project_db_url(tmp_path, explicit_db_url=bad_url)


def test_project_session_commits_rolls_back_and_disposes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(DB_URL_ENV_VAR, raising=False)
    proj_dir = tmp_path / "sess_proj"
    proj_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="not found"):
        with project_session(proj_dir, create_if_missing=False):
            pytest.fail("Expected FileNotFoundError")

    with project_session(proj_dir, create_if_missing=True) as session:
        session.add(Target(name="GAT1"))

    with pytest.raises(RuntimeError, match="boom"):
        with project_session(proj_dir, create_if_missing=False) as session:
            session.add(Target(name="SHOULD_ROLLBACK"))
            raise RuntimeError("boom")

    with project_session(proj_dir, create_if_missing=False) as session:
        names = list(session.scalars(select(Target.name)).all())
        assert names == ["GAT1"]
