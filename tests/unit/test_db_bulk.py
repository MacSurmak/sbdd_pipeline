"""Combat-grade unit tests for `sbdd.db.bulk` (1,000+ row batching past SQLite 999-param limit)."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import func, select

from sbdd.db import (
    Artifact,
    DockedPoseBulkRow,
    DockingPose,
    DockingRun,
    DockingRunPose,
    ReceptorFrame,
    Substance,
    SubstanceBulkRow,
    SubstanceState,
    SubstanceStateReadyRow,
    Target,
    bulk_fetch_cached_docking_artifacts,
    bulk_link_docking_run_poses,
    bulk_mark_substances_ready,
    bulk_register_artifacts,
    bulk_replace_docked_poses,
    bulk_upsert_library_substances,
    init_project_db,
    session_scope,
)
from sbdd.domain.errors import DatabaseError
from sbdd.orchestration import PROJECT_DB_FILENAME, init_project
from sbdd.storage import ArtifactRef

_LARGE_BATCH_COUNT: int = 1050
_SECOND_LIB_COUNT: int = 20
_OVERWRITTEN_SIZE: int = 110
_DOCK_POSE_COUNT: int = 5


def test_bulk_register_artifacts_and_upsert_library_substances_over_sqlite_999_limit(
    tmp_path: Path,
) -> None:
    """Verifies chunked Core bulk writes handle 1,050+ rows cleanly (exceeding SQLite's 999 IN limit)."""
    proj = tmp_path / "bulk_proj"
    proj.mkdir()
    init_project(proj, project_id="bulk_demo")
    _, factory = init_project_db(proj / PROJECT_DB_FILENAME, create_if_missing=False)

    refs = [
        ArtifactRef(
            key=f"substances/aa/IK{i:025d}/raw.sdf",
            sha256=f"{i:064x}",
            size_bytes=128 + (i % 17),
        )
        for i in range(_LARGE_BATCH_COUNT)
    ]
    rows = [
        SubstanceBulkRow(
            inchikey=f"IK{i:025d}",
            smiles="CCO",
            name=f"Cmpd_{i:04d}",
            res_name="LIG",
            substance_type="ligand",
            artifact_key=refs[i].key,
            sdf_sha256=refs[i].sha256,
        )
        for i in range(_LARGE_BATCH_COUNT)
    ]

    with session_scope(factory) as s:
        inserted_arts = bulk_register_artifacts(s, refs, kind="ligand_raw_sdf")
        assert inserted_arts == _LARGE_BATCH_COUNT
        stats1 = bulk_upsert_library_substances(s, "ryanozole_1k", rows)
        assert stats1.imported_new == _LARGE_BATCH_COUNT
        assert stats1.linked_existing == 0
        assert stats1.already_in_library == 0

    # Re-importing into same library is 100% idempotent
    with session_scope(factory) as s:
        assert bulk_register_artifacts(s, refs, kind="ligand_raw_sdf") == 0
        stats2 = bulk_upsert_library_substances(s, "ryanozole_1k", rows)
        assert stats2.imported_new == 0
        assert stats2.already_in_library == _LARGE_BATCH_COUNT

    # Linking same substances into a second library links existing without duplicating Substance rows
    with session_scope(factory) as s:
        stats3 = bulk_upsert_library_substances(s, "ryanozole_lib2", rows[:_SECOND_LIB_COUNT])
        assert stats3.imported_new == 0
        assert stats3.linked_existing == _SECOND_LIB_COUNT
        assert s.scalar(select(func.count(Substance.id))) == _LARGE_BATCH_COUNT


def test_bulk_register_artifacts_immutability_force_overwrite_and_scratch_barrier(
    tmp_path: Path,
) -> None:
    proj = tmp_path / "bulk_guard"
    proj.mkdir()
    init_project(proj, project_id="guard_demo")
    _, factory = init_project_db(proj / PROJECT_DB_FILENAME, create_if_missing=False)

    ref_v1 = ArtifactRef(key="substances/aa/IK1/raw.sdf", sha256="a" * 64, size_bytes=100)
    ref_v2 = ArtifactRef(key="substances/aa/IK1/raw.sdf", sha256="b" * 64, size_bytes=_OVERWRITTEN_SIZE)
    bad_ref = ArtifactRef(key="/tmp/scratch/evil.sdf", sha256="c" * 64, size_bytes=50)

    with session_scope(factory) as s:
        with pytest.raises(DatabaseError, match="Scratch or traversal path rejected"):
            bulk_register_artifacts(s, [bad_ref], kind="ligand_raw_sdf")

        assert bulk_register_artifacts(s, [ref_v1], kind="ligand_raw_sdf") == 1
        with pytest.raises(DatabaseError, match="different digest"):
            bulk_register_artifacts(s, [ref_v2], kind="ligand_raw_sdf", overwrite=False)

        assert bulk_register_artifacts(s, [ref_v2], kind="ligand_raw_sdf", overwrite=True) == 0
        art = s.scalar(select(Artifact).where(Artifact.key == ref_v1.key))
        assert art is not None
        assert art.sha256 == "b" * 64
        assert art.size_bytes == _OVERWRITTEN_SIZE


def test_bulk_fetch_cached_docking_artifacts_and_bulk_link_run_poses(
    tmp_path: Path,
) -> None:
    proj = tmp_path / "bulk_dock"
    proj.mkdir()
    init_project(proj, project_id="bulk_dock_demo")
    _, factory = init_project_db(proj / PROJECT_DB_FILENAME, create_if_missing=False)

    with session_scope(factory) as s:
        rec_art = Artifact(key="receptors/r1.pdb", sha256="1" * 64, size_bytes=10, kind="pdb")
        dock_art = Artifact(key="docking/cache/d.sdf", sha256="2" * 64, size_bytes=20, kind="sdf")
        s.add_all([rec_art, dock_art])
        s.flush()

        target = Target(name="T1")
        s.add(target)
        s.flush()
        frame = ReceptorFrame(
            target_id=target.id,
            name="T1_f1",
            source_type="crystal",
            state="ready",
            artifact_key=rec_art.key,
        )
        s.add(frame)
        s.flush()

        d_run = DockingRun(name="bulk_run", mode="screening")
        s.add(d_run)
        s.flush()

        sub_ids: list[int] = []
        pose_ids: list[int] = []
        for idx in range(_DOCK_POSE_COUNT):
            sub = Substance(
                inchikey=f"DOCKKEY0000000000000000000{idx}",
                smiles="CCO",
                name=f"Lig_{idx}",
                res_name="LIG",
                substance_type="ligand",
                state="ready",
            )
            s.add(sub)
            s.flush()
            sub_ids.append(sub.id)
            dp = DockingPose(
                receptor_frame_id=frame.id,
                substance_id=sub.id,
                engine="unidock",
                param_hash="p" * 64,
                mode_index=1,
                vina_affinity=-7.5 - idx * 0.2,
                artifact_key=dock_art.key,
            )
            s.add(dp)
            s.flush()
            pose_ids.append(dp.id)

        cached = bulk_fetch_cached_docking_artifacts(
            s,
            receptor_frame_id=frame.id,
            engine="unidock",
            substance_ids=sub_ids,
        )
        assert len(cached) == _DOCK_POSE_COUNT
        assert cached[(sub_ids[0], "p" * 64)] == [(pose_ids[0], dock_art.key)]

        added1 = bulk_link_docking_run_poses(s, docking_run_id=d_run.id, pose_ids=pose_ids)
        added2 = bulk_link_docking_run_poses(s, docking_run_id=d_run.id, pose_ids=pose_ids)
        assert added1 == _DOCK_POSE_COUNT
        assert added2 == 0
        assert s.scalar(select(func.count(DockingRunPose.docking_pose_id))) == _DOCK_POSE_COUNT


_REPLACE_SUB_COUNT: int = 4
_MODES_PER_SUB: int = 2
_NEW_AFFINITY_DELTA: float = -1.5


def test_bulk_replace_docked_poses_and_bulk_mark_substances_ready(tmp_path: Path) -> None:
    """Verifies bulk_replace_docked_poses (including force overwrite + FK links) and bulk_mark_substances_ready."""
    proj = tmp_path / "bulk_replace_proj"
    proj.mkdir()
    init_project(proj, project_id="bulk_replace_demo")
    _, factory = init_project_db(proj / PROJECT_DB_FILENAME, create_if_missing=False)

    with session_scope(factory) as s:
        rec_art = Artifact(key="receptors/r1.pdb", sha256="1" * 64, size_bytes=10, kind="pdb")
        dock_art = Artifact(key="docking/cache/b.sdf", sha256="2" * 64, size_bytes=20, kind="sdf")
        mae_art = Artifact(key="prep/ligprep/l.mae", sha256="3" * 64, size_bytes=30, kind="mae")
        sdf_art = Artifact(key="prep/ligprep/l.sdf", sha256="4" * 64, size_bytes=40, kind="sdf")
        s.add_all([rec_art, dock_art, mae_art, sdf_art])
        s.flush()

        target = Target(name="T1")
        s.add(target)
        s.flush()
        frame = ReceptorFrame(
            target_id=target.id,
            name="T1_f1",
            source_type="crystal",
            state="ready",
            artifact_key=rec_art.key,
        )
        d_run = DockingRun(name="bulk_replace_run", mode="screening")
        s.add_all([frame, d_run])
        s.flush()

        sub_ids: list[int] = []
        ready_rows: list[SubstanceStateReadyRow] = []
        for idx in range(_REPLACE_SUB_COUNT):
            sub = Substance(
                inchikey=f"REPLKEY0000000000000000000{idx}",
                smiles="CCO",
                name=f"RepLig_{idx}",
                res_name="LIG",
                substance_type="ligand",
                state="raw",
            )
            s.add(sub)
            s.flush()
            sub_ids.append(sub.id)
            ready_rows.append(
                SubstanceStateReadyRow(
                    substance_id=sub.id,
                    state_hash=f"sthash_{idx:04d}",
                    isomeric_smiles="CCO",
                    formal_charge=0,
                    sdf_artifact_key=sdf_art.key,
                    mae_artifact_key=mae_art.key,
                    sdf_sha256=sdf_art.sha256,
                )
            )

        marked = bulk_mark_substances_ready(s, ready_rows)
        assert marked == _REPLACE_SUB_COUNT
        ready_subs = s.scalars(select(Substance).where(Substance.state == "ready")).all()
        assert len(ready_subs) == _REPLACE_SUB_COUNT
        ready_states = s.scalars(select(SubstanceState).where(SubstanceState.state == "ready")).all()
        assert len(ready_states) == _REPLACE_SUB_COUNT

        initial_rows: list[DockedPoseBulkRow] = []
        for idx, sub_id in enumerate(sub_ids):
            for mode in range(1, _MODES_PER_SUB + 1):
                initial_rows.append(
                    DockedPoseBulkRow(
                        substance_id=sub_id,
                        substance_state_id=ready_states[idx].id,
                        param_hash="h" * 64,
                        mode_index=mode,
                        vina_affinity=-6.0 - mode * 0.5,
                        insitu_rmsd=None,
                        artifact_key=dock_art.key,
                    )
                )

        ids_1 = bulk_replace_docked_poses(
            s,
            receptor_frame_id=frame.id,
            engine="unidock",
            rows=initial_rows,
            docking_run_id=d_run.id,
            force=False,
        )
        assert len(ids_1) == _REPLACE_SUB_COUNT * _MODES_PER_SUB
        assert s.scalar(select(func.count(DockingRunPose.docking_pose_id))) == len(ids_1)

        # Force overwrite must replace old poses and re-link DockingRunPose cleanly
        updated_rows = [
            DockedPoseBulkRow(
                substance_id=r.substance_id,
                substance_state_id=r.substance_state_id,
                param_hash=r.param_hash,
                mode_index=r.mode_index,
                vina_affinity=r.vina_affinity + _NEW_AFFINITY_DELTA,
                insitu_rmsd=None,
                artifact_key=r.artifact_key,
            )
            for r in initial_rows
        ]
        ids_2 = bulk_replace_docked_poses(
            s,
            receptor_frame_id=frame.id,
            engine="unidock",
            rows=updated_rows,
            docking_run_id=d_run.id,
            force=True,
        )
        assert len(ids_2) == _REPLACE_SUB_COUNT * _MODES_PER_SUB
        min_aff = s.scalar(select(func.min(DockingPose.vina_affinity)))
        assert min_aff == pytest.approx(-6.0 - _MODES_PER_SUB * 0.5 + _NEW_AFFINITY_DELTA)
        assert s.scalar(select(func.count(DockingPose.id))) == len(ids_2)
        assert s.scalar(select(func.count(DockingRunPose.docking_pose_id))) == len(ids_2)

        with pytest.raises(DatabaseError, match="Scratch or traversal path"):
            bulk_replace_docked_poses(
                s,
                receptor_frame_id=frame.id,
                engine="unidock",
                rows=[
                    DockedPoseBulkRow(
                        substance_id=sub_ids[0],
                        substance_state_id=None,
                        param_hash="z" * 64,
                        mode_index=1,
                        vina_affinity=-7.0,
                        insitu_rmsd=None,
                        artifact_key="/tmp/bad/docked.sdf",
                    )
                ],
                force=False,
            )
