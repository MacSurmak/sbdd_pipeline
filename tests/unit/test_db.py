"""Comprehensive 3NF relational, cascade, scratch-guard, and repository tests for sbdd.db."""

from pathlib import Path
from typing import Final
import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError

from sbdd.db import (
    FRAMEWORK_DIR,
    Artifact,
    DockingPose,
    DockingRun,
    DockingRunPose,
    MdSystem,
    MmpbsaReplicate,
    ReceptorFrame,
    Substance,
    SubstanceState,
    SystemRestraint,
    Target,
    TrajectoryChunk,
    create_docking_run,
    get_next_chunk_index,
    init_project_db,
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


# ---------------------------------------------------------------------------
# 1. Session guards (Codebase Immutability, No Ghost DBs, WAL & FK PRAGMAs)
# ---------------------------------------------------------------------------


def test_session_guards_and_sqlite_wal_pragmas(tmp_path: Path) -> None:
    # Codebase Immutability Guard: never allow DB inside repository directory
    with pytest.raises(PermissionError, match="pipeline codebase"):
        init_project_db(FRAMEWORK_DIR / "sbdd_state.db", create_if_missing=True)

    # No Ghost DB Guard: fail-fast when DB is absent and create_if_missing=False
    missing_db = tmp_path / "uninitialized" / "sbdd_state.db"
    with pytest.raises(FileNotFoundError, match="not found"):
        init_project_db(missing_db, create_if_missing=False)

    # Create fresh DB and verify SQLite WAL + foreign_keys=ON PRAGMAs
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


# ---------------------------------------------------------------------------
# 2. Zero Scratch Leakage Barrier on all artifact_key columns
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

            # Same InChIKey added to 2 libraries -> single Substance row, 2 Library links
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
            assert len(sub1_a.libraries) == EXPECTED_LIBRARY_COUNT

            # Cache poses & attach to DockingRun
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

            # Physical energy ranking: -9.8 MUST come before -6.4
            ranking = query_docking_run_ranking(s, run.id)
            assert len(ranking) == EXPECTED_RANKING_COUNT
            assert ranking[0].vina_affinity == STRONG_VINA_AFFINITY
            assert ranking[0].substance_name == "L-Ala"
            assert ranking[1].vina_affinity == WEAK_VINA_AFFINITY

            # Deleting DockingRun must NOT destroy cached DockingPose rows!
            s.delete(run)
            s.flush()
            remaining_poses = s.scalars(select(DockingPose)).all()
            assert len(remaining_poses) == EXPECTED_RANKING_COUNT
            assert s.scalar(select(DockingRun)) is None
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 5. Dynamic MD Chunks (>20, no Nextflow ceiling), Restraints & Cascade FKs
# ---------------------------------------------------------------------------


def test_dynamic_md_chunks_restraints_mmpbsa_and_cascade_delete(tmp_path: Path) -> None:
    engine, factory = init_project_db(tmp_path / "sbdd_state.db", create_if_missing=True)
    try:
        with session_scope(factory) as s:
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

            # Dynamic restraint ladder (4 arbitrary steps)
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

            # Dynamic chunks 1..25 (proving >20 Nextflow ceiling is completely gone)
            for chunk_i in range(1, DYNAMIC_CHUNK_COUNT + 1):
                s.add(
                    TrajectoryChunk(
                        md_system_id=md_sys.id,
                        replicate=1,
                        chunk_index=chunk_i,
                        start_ns=(chunk_i - 1) * 20.0,
                        end_ns=chunk_i * 20.0,
                        status="done",
                        xtc_artifact_key=f"md/sys1/r1_c{chunk_i:03d}.xtc",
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

            assert len(md_sys.restraints) == EXPECTED_RESTRAINT_STEPS
            assert (
                get_next_chunk_index(s, md_system_id=md_sys.id, replicate=1)
                == EXPECTED_NEXT_CHUNK_AFTER_25
            )
            assert get_next_chunk_index(s, md_system_id=md_sys.id, replicate=2) == 1

            md_sys_id = md_sys.id

        # Duplicate (md_system_id, replicate, chunk_index) must fail 3NF unique constraint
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

        # Verify CASCADE delete from Target wipes frames, md_systems, restraints, chunks, mmpbsa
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
