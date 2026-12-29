"""Comprehensive 3NF relational, FK, rollback, cascade, scratch-guard, and repository tests for sbdd.db."""

import hashlib
from pathlib import Path
from typing import Final
import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError, InvalidRequestError
from sqlalchemy.orm import Session

from sbdd.db import (
    FRAMEWORK_DIR,
    Artifact,
    ClusteringRun,
    DockingPose,
    DockingRun,
    DockingRunPose,
    EpikRun,
    EpikRunState,
    MdSystem,
    MmpbsaReplicate,
    ReceptorFrame,
    StructuralPose,
    Substance,
    SubstanceState,
    SystemRestraint,
    Target,
    TrajectoryChunk,
    TrajectoryCluster,
    create_docking_run,
    get_next_chunk_index,
    detect_schema_drift,
    init_project_db,
    run_migrations,
    library_substances,
    query_cached_docking_substance_ids,
    query_docking_run_ranking,
    register_artifact,
    session_scope,
    upsert_config_snapshot,
    upsert_substance_with_library,
)
from sbdd.domain.errors import DatabaseError
from sbdd.storage import ArtifactRef

DYNAMIC_CHUNK_COUNT: Final[int] = 25
EXPECTED_NEXT_CHUNK_AFTER_25: Final[int] = 26
EXPECTED_LIBRARY_COUNT: Final[int] = 2
EXPECTED_RANKING_COUNT: Final[int] = 2
STRONG_VINA_AFFINITY: Final[float] = -9.8
WEAK_VINA_AFFINITY: Final[float] = -6.4
EXPECTED_RESTRAINT_STEPS: Final[int] = 4
EXPECTED_GAT1_COFACTOR_COUNT: Final[int] = 3
EXPECTED_EPIK_POPULATION: Final[float] = 98.5
EXPECTED_CLUSTER_FRAMES: Final[int] = 420


def _reg_art(session: Session, key: str, *, kind: str = "file") -> Artifact:
    """Helper registering a deterministic Artifact row for strict FK compliance."""
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return register_artifact(
        session, ArtifactRef(key=key, sha256=digest, size_bytes=64), kind=kind
    )


# ---------------------------------------------------------------------------
# 1. Session guards, WAL/FK PRAGMAs & transaction rollback on exception
# ---------------------------------------------------------------------------


def test_session_guards_and_sqlite_wal_pragmas(tmp_path: Path) -> None:
    with pytest.raises(PermissionError, match="pipeline codebase"):
        init_project_db(FRAMEWORK_DIR / "sbdd_state.db", create_if_missing=True)

    missing_db = tmp_path / "uninitialized" / "sbdd_state.db"
    with pytest.raises(FileNotFoundError, match="not found"):
        init_project_db(missing_db, create_if_missing=False)

    db_path = tmp_path / "proj" / "sbdd_state.db"
    engine, factory = init_project_db(db_path, create_if_missing=True)
    try:
        with session_scope(factory) as s:
            fk = s.execute(text("PRAGMA foreign_keys")).scalar_one()
            jm = s.execute(text("PRAGMA journal_mode")).scalar_one()
            assert int(fk) == 1
            assert str(jm).lower() == "wal"
    finally:
        engine.dispose()


def test_session_scope_rolls_back_partial_writes_on_exception(tmp_path: Path) -> None:
    engine, factory = init_project_db(tmp_path / "sbdd_state.db", create_if_missing=True)
    try:
        with pytest.raises(RuntimeError, match="simulated crash"):
            with session_scope(factory) as s:
                s.add(Target(name="ROLLED_BACK_TARGET"))
                s.flush()
                raise RuntimeError("simulated crash")

        with session_scope(factory) as s:
            assert s.scalars(select(Target)).all() == []
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 2. Zero Scratch Leakage Barrier & Strict Artifact Foreign Key enforcement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_path",
    [
        "/tmp/run_123/lig.sdf",
        "/var/tmp/pose.sdf",
        "/scratch/slurm_tmp_99/out.xtc",
        "$SLURM_TMPDIR/work/em.gro",
        "/shared/proj/work/ab/cd/file.sdf",
        "/shared/proj/.nextflow/cache/x",
        "substances/../../etc/passwd",
    ],
)
def test_orm_scratch_barrier_blocks_ephemeral_and_traversal_paths(
    bad_path: str,
) -> None:
    with pytest.raises(DatabaseError, match="Scratch or traversal path rejected"):
        Artifact(key=bad_path, sha256="a" * 64, size_bytes=10, kind="sdf")

    with pytest.raises(DatabaseError, match="Scratch or traversal path rejected"):
        ReceptorFrame(target_id=1, name="f1", artifact_key=bad_path)

    with pytest.raises(DatabaseError, match="Scratch or traversal path rejected"):
        TrajectoryChunk(
            md_system_id=1,
            replicate=1,
            chunk_index=1,
            start_ns=0.0,
            end_ns=25.0,
            xtc_artifact_key=bad_path,
        )


def test_strict_artifact_foreign_key_rejects_unregistered_key_and_restricts_delete(
    tmp_path: Path,
) -> None:
    engine, factory = init_project_db(tmp_path / "sbdd_state.db", create_if_missing=True)
    try:
        # Unregistered artifact_key MUST fail FK check at DB level
        with pytest.raises(IntegrityError):
            with session_scope(factory) as s:
                t = Target(name="GAT1")
                s.add(t)
                s.flush()
                s.add(
                    ReceptorFrame(
                        target_id=t.id,
                        name="orphan_frame",
                        artifact_key="receptors/unregistered.pdb",
                    )
                )

        # Registered artifact referenced by ReceptorFrame MUST block deletion (RESTRICT)
        with session_scope(factory) as s:
            art = _reg_art(s, "receptors/registered.pdb", kind="pdb")
            t = Target(name="GAT1")
            s.add(t)
            s.flush()
            s.add(
                ReceptorFrame(
                    target_id=t.id,
                    name="valid_frame",
                    artifact_key=art.key,
                )
            )

        with pytest.raises(IntegrityError):
            with session_scope(factory) as s:
                art_row = s.scalar(
                    select(Artifact).where(Artifact.key == "receptors/registered.pdb")
                )
                assert art_row is not None
                s.delete(art_row)
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 3. Artifact registry & ConfigSnapshot idempotency + digest conflict guard
# ---------------------------------------------------------------------------


def test_artifact_and_config_snapshot_idempotency_and_conflict(tmp_path: Path) -> None:
    engine, factory = init_project_db(tmp_path / "sbdd_state.db", create_if_missing=True)
    try:
        with session_scope(factory) as s:
            snap1 = upsert_config_snapshot(
                s,
                stage="docking",
                engine="unidock",
                param_hash="a" * 64,
                canonical_json='{"exhaustiveness":128}',
            )
            snap2 = upsert_config_snapshot(
                s,
                stage="docking",
                engine="unidock",
                param_hash="a" * 64,
                canonical_json='{"exhaustiveness":128}',
            )
            assert snap1.id == snap2.id

            ref_v1 = ArtifactRef(key="substances/ab/lig.sdf", sha256="b" * 64, size_bytes=128)
            art1 = register_artifact(s, ref_v1, kind="sdf")
            art2 = register_artifact(s, ref_v1, kind="sdf")
            assert art1.id == art2.id

            ref_conflict = ArtifactRef(
                key="substances/ab/lig.sdf", sha256="c" * 64, size_bytes=128
            )
            with pytest.raises(DatabaseError, match="different digest"):
                register_artifact(s, ref_conflict, kind="sdf")
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 4. M2M Library <-> Substance deduplication, Docking cache & Run-delete safety
# ---------------------------------------------------------------------------


def test_m2m_library_dedup_docking_cache_ranking_and_run_delete_safety(
    tmp_path: Path,
) -> None:
    engine, factory = init_project_db(tmp_path / "sbdd_state.db", create_if_missing=True)
    try:
        with session_scope(factory) as s:
            _reg_art(s, "receptors/GAT1/7SK2.pdb", kind="pdb")
            _reg_art(s, "substances/qn/ala.sdf", kind="sdf")
            _reg_art(s, "docking/GAT1/eoh_m1.sdf", kind="sdf")
            _reg_art(s, "docking/GAT1/ala_m1.sdf", kind="sdf")

            target = Target(name="GAT1")
            s.add(target)
            s.flush()
            frame = ReceptorFrame(
                target_id=target.id,
                name="GAT1_7SK2_clean",
                artifact_key="receptors/GAT1/7SK2.pdb",
            )
            s.add(frame)
            s.flush()

            sub1_a = upsert_substance_with_library(
                s,
                inchikey="QNAYBMKLOCPYGJ-UWTATZPHSA-N",
                smiles="C[C@@H](N)C(=O)O",
                name="L-Ala",
                res_name="ALA",
                library_name="enamine_hit",
                artifact_key="substances/qn/ala.sdf",
            )
            sub1_b = upsert_substance_with_library(
                s,
                inchikey="QNAYBMKLOCPYGJ-UWTATZPHSA-N",
                smiles="C[C@@H](N)C(=O)O",
                name="L-Ala",
                res_name="ALA",
                library_name="fda_approved",
            )
            sub2 = upsert_substance_with_library(
                s,
                inchikey="LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
                smiles="CCO",
                name="Ethanol",
                res_name="EOH",
                library_name="fda_approved",
            )
            assert sub1_a.id == sub1_b.id
            lib_cnt = int(
                s.scalar(
                    select(func.count(library_substances.c.library_id)).where(
                        library_substances.c.substance_id == sub1_a.id
                    )
                )
                or 0
            )
            assert lib_cnt == EXPECTED_LIBRARY_COUNT

            param_hash = "d" * 64
            pose_weak = DockingPose(
                receptor_frame_id=frame.id,
                substance_id=sub2.id,
                engine="unidock",
                param_hash=param_hash,
                mode_index=1,
                vina_affinity=WEAK_VINA_AFFINITY,
                artifact_key="docking/GAT1/eoh_m1.sdf",
            )
            pose_strong = DockingPose(
                receptor_frame_id=frame.id,
                substance_id=sub1_a.id,
                engine="unidock",
                param_hash=param_hash,
                mode_index=1,
                vina_affinity=STRONG_VINA_AFFINITY,
                insitu_rmsd=0.85,
                artifact_key="docking/GAT1/ala_m1.sdf",
            )
            s.add_all([pose_weak, pose_strong])
            s.flush()

            cached_ids = query_cached_docking_substance_ids(
                s, receptor_frame_id=frame.id, engine="unidock", param_hash=param_hash
            )
            assert cached_ids == {sub1_a.id, sub2.id}

            run = create_docking_run(s, name="screen_v1", mode="matrix")
            s.add_all(
                [
                    DockingRunPose(docking_run_id=run.id, docking_pose_id=pose_weak.id),
                    DockingRunPose(docking_run_id=run.id, docking_pose_id=pose_strong.id),
                ]
            )
            s.flush()

            ranking = query_docking_run_ranking(s, run.id)
            assert len(ranking) == EXPECTED_RANKING_COUNT
            assert ranking[0].vina_affinity == STRONG_VINA_AFFINITY
            assert ranking[0].substance_name == "L-Ala"
            assert ranking[1].vina_affinity == WEAK_VINA_AFFINITY

            s.delete(run)
            s.flush()
            assert len(s.scalars(select(DockingPose)).all()) == EXPECTED_RANKING_COUNT
            assert s.scalar(select(DockingRun)) is None
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 5. Dynamic MD Chunks (>20), Restraints, MM-PBSA & Cascade Delete
# ---------------------------------------------------------------------------


def test_dynamic_md_chunks_restraints_mmpbsa_and_cascade_delete(tmp_path: Path) -> None:
    engine, factory = init_project_db(tmp_path / "sbdd_state.db", create_if_missing=True)
    try:
        with session_scope(factory) as s:
            _reg_art(s, "receptors/f1.pdb", kind="pdb")
            _reg_art(s, "md/sys1/solv.gro", kind="gro")
            _reg_art(s, "mmpbsa/sys1/r1.csv", kind="csv")

            target = Target(name="GAT1")
            s.add(target)
            s.flush()
            frame = ReceptorFrame(
                target_id=target.id, name="f1", artifact_key="receptors/f1.pdb"
            )
            sub = Substance(
                inchikey="XLYOFNOQVPJJNP-UHFFFAOYSA-N",
                smiles="O",
                name="Water",
                res_name="WAT",
            )
            s.add_all([frame, sub])
            s.flush()
            state = SubstanceState(
                substance_id=sub.id,
                state_hash="e" * 12,
                isomeric_smiles="O",
                formal_charge=0,
            )
            snap = upsert_config_snapshot(
                s,
                stage="mmpbsa",
                engine="amber",
                param_hash="f" * 64,
                canonical_json='{"igb":5}',
            )
            s.add(state)
            s.flush()

            md_sys = MdSystem(
                target_id=target.id,
                receptor_frame_id=frame.id,
                ligand_state_id=state.id,
                name="GAT1_POPC_sys1",
                membrane=True,
                gro_artifact_key="md/sys1/solv.gro",
            )
            s.add(md_sys)
            s.flush()

            for idx, force_kj in enumerate((1000.0, 500.0, 100.0, 10.0), start=1):
                s.add(
                    SystemRestraint(
                        md_system_id=md_sys.id,
                        step_order=idx,
                        force_constant_kj=force_kj,
                        selection_group="Protein_Heavy",
                        duration_ps=500.0,
                    )
                )

            for chunk_i in range(1, DYNAMIC_CHUNK_COUNT + 1):
                xtc_key = f"md/sys1/r1_c{chunk_i:03d}.xtc"
                _reg_art(s, xtc_key, kind="xtc")
                s.add(
                    TrajectoryChunk(
                        md_system_id=md_sys.id,
                        replicate=1,
                        chunk_index=chunk_i,
                        start_ns=(chunk_i - 1) * 20.0,
                        end_ns=chunk_i * 20.0,
                        status="completed",
                        xtc_artifact_key=xtc_key,
                    )
                )
            s.add(
                MmpbsaReplicate(
                    md_system_id=md_sys.id,
                    replicate=1,
                    config_snapshot_id=snap.id,
                    delta_g_mean=-38.4,
                    delta_g_sem=1.2,
                    csv_artifact_key="mmpbsa/sys1/r1.csv",
                )
            )
            s.flush()

            restraint_cnt = int(
                s.scalar(
                    select(func.count(SystemRestraint.id)).where(
                        SystemRestraint.md_system_id == md_sys.id
                    )
                )
                or 0
            )
            assert restraint_cnt == EXPECTED_RESTRAINT_STEPS
            assert (
                get_next_chunk_index(s, md_system_id=md_sys.id, replicate=1)
                == EXPECTED_NEXT_CHUNK_AFTER_25
            )
            assert get_next_chunk_index(s, md_system_id=md_sys.id, replicate=2) == 1
            md_sys_id = md_sys.id

        with pytest.raises(IntegrityError):
            with session_scope(factory) as s:
                s.add(
                    TrajectoryChunk(
                        md_system_id=md_sys_id,
                        replicate=1,
                        chunk_index=1,
                        start_ns=0.0,
                        end_ns=20.0,
                    )
                )

        with session_scope(factory) as s:
            t_del = s.scalar(select(Target).where(Target.name == "GAT1"))
            assert t_del is not None
            s.delete(t_del)
            s.flush()
            assert s.scalars(select(MdSystem)).all() == []
            assert s.scalars(select(TrajectoryChunk)).all() == []
            assert s.scalars(select(SystemRestraint)).all() == []
            assert s.scalars(select(MmpbsaReplicate)).all() == []
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 6. Cofactors (GAT-1 2x Na+ + Cl-), EpikRun/State & Clustering/Medoids
# ---------------------------------------------------------------------------


def test_gat1_cofactors_epik_runs_and_clustering_medoid_lineage(tmp_path: Path) -> None:
    engine, factory = init_project_db(tmp_path / "sbdd_state.db", create_if_missing=True)
    try:
        with session_scope(factory) as s:
            for key in (
                "receptors/GAT1/7SK2.pdb",
                "receptors/GAT1/medoid_c0.pdb",
                "cofactors/GAT1/na1.pdb",
                "cofactors/GAT1/na2.pdb",
                "cofactors/GAT1/cl1.pdb",
                "clustering/GAT1/labels.npy",
                "clustering/GAT1/time_map.json",
            ):
                _reg_art(s, key)

            target = Target(name="GAT1")
            s.add(target)
            s.flush()
            frame = ReceptorFrame(
                target_id=target.id,
                name="GAT1_7SK2",
                artifact_key="receptors/GAT1/7SK2.pdb",
            )
            na_sub = Substance(
                inchikey="FKNQFGJONOIPTF-UHFFFAOYSA-N",
                smiles="[Na+]",
                name="Sodium",
                res_name="NA",
                substance_type="ion",
            )
            cl_sub = Substance(
                inchikey="VEXZGXHMUGYJMC-UHFFFAOYSA-N",
                smiles="[Cl-]",
                name="Chloride",
                res_name="CL",
                substance_type="ion",
            )
            s.add_all([frame, na_sub, cl_sub])
            s.flush()

            na_state = SubstanceState(
                substance_id=na_sub.id,
                state_hash="na_plus_0001",
                isomeric_smiles="[Na+]",
                formal_charge=1,
            )
            cl_state = SubstanceState(
                substance_id=cl_sub.id,
                state_hash="cl_minus_001",
                isomeric_smiles="[Cl-]",
                formal_charge=-1,
            )
            s.add_all([na_state, cl_state])
            s.flush()

            # Epik pH enumeration cache + state penalty
            epik = EpikRun(
                substance_id=na_sub.id,
                target_ph=7.4,
                ph_tolerance=2.0,
                max_states=8,
            )
            s.add(epik)
            s.flush()
            epik_state = EpikRunState(
                epik_run_id=epik.id,
                substance_state_id=na_state.id,
                state_penalty=0.0,
                population_pct=EXPECTED_EPIK_POPULATION,
            )
            s.add(epik_state)
            s.flush()
            ers_rows = s.scalars(
                select(EpikRunState).where(EpikRunState.epik_run_id == epik.id)
            ).all()
            assert len(ers_rows) == 1
            assert ers_rows[0].population_pct == EXPECTED_EPIK_POPULATION

            # GAT-1 structural cofactors: 2 distinct Na+ sites + 1 Cl- site
            na1 = StructuralPose(
                substance_state_id=na_state.id,
                receptor_frame_id=frame.id,
                name="GAT1_NA1",
                role="ion",
                res_name="NA",
                artifact_key="cofactors/GAT1/na1.pdb",
            )
            na2 = StructuralPose(
                substance_state_id=na_state.id,
                receptor_frame_id=frame.id,
                name="GAT1_NA2",
                role="ion",
                res_name="NA",
                artifact_key="cofactors/GAT1/na2.pdb",
            )
            cl1 = StructuralPose(
                substance_state_id=cl_state.id,
                receptor_frame_id=frame.id,
                name="GAT1_CL1",
                role="ion",
                res_name="CL",
                artifact_key="cofactors/GAT1/cl1.pdb",
            )
            s.add_all([na1, na2, cl1])
            s.flush()

            md_sys = MdSystem(
                target_id=target.id,
                receptor_frame_id=frame.id,
                name="GAT1_holo_2Na_1Cl",
                membrane=True,
                cofactors=[na1, na2, cl1],
            )
            s.add(md_sys)
            s.flush()
            assert len(md_sys.cofactors) == EXPECTED_GAT1_COFACTOR_COUNT

            # ClusteringRun -> TrajectoryCluster -> derived medoid ReceptorFrame
            crun = ClusteringRun(
                md_system_id=md_sys.id,
                name="tica_hdbscan_v1",
                feature_group="Pocket_CA",
                align_group="TM_Helices",
                algorithm="hdbscan",
                dim_reduction="tica",
                labels_artifact_key="clustering/GAT1/labels.npy",
                time_map_artifact_key="clustering/GAT1/time_map.json",
            )
            s.add(crun)
            s.flush()
            cluster = TrajectoryCluster(
                clustering_run_id=crun.id,
                cluster_index=0,
                cluster_rank=1,
                population_fraction=0.62,
                frame_count=EXPECTED_CLUSTER_FRAMES,
                medoid_replicate=1,
                medoid_frame=184,
                medoid_time_ns=92.0,
                compactness_spread=0.14,
            )
            s.add(cluster)
            s.flush()

            medoid_frame = ReceptorFrame(
                target_id=target.id,
                name="GAT1_medoid_c0",
                source_type="md_medoid",
                parent_frame_id=frame.id,
                source_cluster_id=cluster.id,
                artifact_key="receptors/GAT1/medoid_c0.pdb",
            )
            s.add(medoid_frame)
            s.flush()
            assert medoid_frame.source_cluster_id == cluster.id

            # Deleting ClusteringRun wipes TrajectoryCluster but keeps medoid ReceptorFrame (SET NULL)
            s.delete(crun)
            s.flush()
            s.refresh(medoid_frame)
            assert s.scalars(select(TrajectoryCluster)).all() == []
            assert medoid_frame.source_cluster_id is None
    finally:
        engine.dispose()


def test_lazy_raise_forbids_implicit_relationship_loading(tmp_path: Path) -> None:
    """Accessing an unloaded ORM relationship must fail fast with InvalidRequestError."""
    db_path = tmp_path / "lazy_raise.db"
    engine, factory = init_project_db(db_path, create_if_missing=True)
    try:
        with session_scope(factory) as s:
            art = Artifact(
                key="receptors/t_lazy/f_lazy.pdb",
                sha256="f" * 64,
                size_bytes=16,
                kind="receptor_pdb",
            )
            t = Target(name="T_LAZY")
            s.add_all([art, t])
            s.flush()
            s.add(
                ReceptorFrame(
                    target_id=t.id,
                    name="f_lazy",
                    source_type="pdb",
                    artifact_key=art.key,
                )
            )

        with session_scope(factory) as s:
            t_loaded = s.scalar(select(Target).where(Target.name == "T_LAZY"))
            assert t_loaded is not None
            with pytest.raises(InvalidRequestError, match="lazy='raise'"):
                _ = t_loaded.frames
    finally:
        engine.dispose()


def test_run_migrations_creates_missing_hot_path_indexes_on_legacy_db(tmp_path: Path) -> None:
    """run_migrations must detect and idempotently recreate missing hot-path ORM indexes."""
    db_path = tmp_path / "legacy_idx.db"
    engine, _ = init_project_db(db_path, create_if_missing=True)
    try:
        with engine.begin() as conn:
            conn.execute(text("DROP INDEX ix_docking_pose_sub"))
            conn.execute(text("DROP INDEX ix_docking_pose_state"))
            conn.execute(text("DROP INDEX ix_substance_state_sub"))
            conn.execute(text("DROP INDEX ix_receptor_frame_target"))
            conn.execute(text("DROP INDEX ix_md_system_cofactor_pose"))
            conn.execute(text("DROP INDEX ix_md_system_lig_state"))
            conn.execute(text("DROP INDEX ix_md_system_lig_pose"))
            conn.execute(text("DROP INDEX ix_traj_cluster_run"))

        drift_before = detect_schema_drift(engine)
        expected_missing = (
            "missing_index:docking_poses.ix_docking_pose_sub",
            "missing_index:docking_poses.ix_docking_pose_state",
            "missing_index:substance_states.ix_substance_state_sub",
            "missing_index:receptor_frames.ix_receptor_frame_target",
            "missing_index:md_system_cofactors.ix_md_system_cofactor_pose",
            "missing_index:md_systems.ix_md_system_lig_state",
            "missing_index:md_systems.ix_md_system_lig_pose",
            "missing_index:trajectory_clusters.ix_traj_cluster_run",
        )
        for item in expected_missing:
            assert item in drift_before

        applied = run_migrations(engine)
        assert "add_idx:docking_poses.ix_docking_pose_sub" in applied
        assert "add_idx:docking_poses.ix_docking_pose_state" in applied
        assert "add_idx:substance_states.ix_substance_state_sub" in applied
        assert "add_idx:receptor_frames.ix_receptor_frame_target" in applied
        assert "add_idx:md_system_cofactors.ix_md_system_cofactor_pose" in applied
        assert "add_idx:md_systems.ix_md_system_lig_state" in applied
        assert "add_idx:md_systems.ix_md_system_lig_pose" in applied
        assert "add_idx:trajectory_clusters.ix_traj_cluster_run" in applied
        assert detect_schema_drift(engine) == ()

        # Second run must be a strict no-op
        assert run_migrations(engine) == ()
    finally:
        engine.dispose()


def test_sqlite_pragmas_include_analysis_limit_cache_and_wal(tmp_path: Path) -> None:
    """SQLite engine must enforce WAL, 256 MiB cache, and PRAGMA analysis_limit=1000."""
    expected_cache_kib = -262144
    expected_analysis_limit = 1000
    db_path = tmp_path / "pragmas_db1.db"
    engine, _ = init_project_db(db_path, create_if_missing=True)
    try:
        with engine.connect() as conn:
            jmode = str(conn.execute(text("PRAGMA journal_mode")).scalar_one()).lower()
            cache_size = int(conn.execute(text("PRAGMA cache_size")).scalar_one())
            analysis_limit = int(conn.execute(text("PRAGMA analysis_limit")).scalar_one())
        assert jmode == "wal"
        assert cache_size == expected_cache_kib
        assert analysis_limit == expected_analysis_limit
    finally:
        engine.dispose()
