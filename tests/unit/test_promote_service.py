"""Combat-grade unit tests for v2 promote_service and `sbdd promote` CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom
from sqlalchemy import select
from sqlalchemy.orm import joinedload, selectinload

from sbdd.cli.main import build_parser
from sbdd.db import (
    Artifact,
    DockingPose,
    DockingRun,
    DockingRunPose,
    MdSystem,
    ReceptorFrame,
    StructuralPose,
    Substance,
    SubstanceState,
    Target,
    init_project_db,
    session_scope,
)
from sbdd.domain.chem.sdf import write_v2000_sdf
from sbdd.domain.errors import OrchestrationError
from sbdd.orchestration.import_service import init_project
from sbdd.orchestration.md_setup_service import _resolve_active_ligand_pose
from sbdd.orchestration.promote_service import parse_promote_csv, run_promote
from sbdd.storage import NfsArtifactStore


def _make_3d_mol(smiles: str, name: str) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    rdDistGeom.EmbedMolecule(mol, randomSeed=42)
    mol.SetProp("_Name", name)
    return mol


def _seed_store_files(
    tmp_path: Path, store: NfsArtifactStore
) -> tuple[str, str, str, list[tuple[str, str, int, str]]]:
    m1 = _make_3d_mol("CCO", "ligA_m1")
    m2 = _make_3d_mol("CCO", "ligA_m2")
    conf = m2.GetConformer()
    for idx in range(m2.GetNumAtoms()):
        pos = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(idx, (pos.x + 5.0, pos.y, pos.z))

    tmp_files = tmp_path / "seed"
    tmp_files.mkdir()
    pose_sdf = tmp_files / "docked_modes.sdf"
    write_v2000_sdf(pose_sdf, [m1, m2])
    pose_ref = store.put_file("docking/ryr2_f1/ligA/modes.sdf", pose_sdf)

    rec_pdb = tmp_files / "frame1.pdb"
    rec_pdb.write_text("ATOM      1  CA  ALA A   1       0.0   0.0   0.0\nEND\n", encoding="utf-8")
    rec_ref = store.put_file("receptors/ryr2/frame1.pdb", rec_pdb)

    cof_sdf = tmp_files / "atp.sdf"
    write_v2000_sdf(cof_sdf, [_make_3d_mol("C", "ATP")])
    cof_ref = store.put_file("receptors/ryr2/cofactors/atp.sdf", cof_sdf)
    rows = [
        (pose_ref.key, pose_ref.sha256, pose_ref.size_bytes, "docking_sdf"),
        (rec_ref.key, rec_ref.sha256, rec_ref.size_bytes, "receptor_pdb"),
        (cof_ref.key, cof_ref.sha256, cof_ref.size_bytes, "cofactor_sdf"),
    ]
    return pose_ref.key, rec_ref.key, cof_ref.key, rows


def _seed_docking_project(
    tmp_path: Path,
    *,
    add_second_hash: bool = False,
    frame_state: str = "ready",
    membrane_preset: str | None = "er_membrane",
) -> tuple[Path, NfsArtifactStore]:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    init_project(proj_dir, project_id="promote_test")
    store_root = tmp_path / "store"
    store_root.mkdir()
    store = NfsArtifactStore(root_dir=store_root)

    pose_key, rec_key, cof_key, art_rows = _seed_store_files(tmp_path, store)

    db_engine, factory = init_project_db(proj_dir / "sbdd_state.db", create_if_missing=False)
    try:
        with session_scope(factory) as session:
            for key, sha, size, kind in art_rows:
                session.add(Artifact(key=key, sha256=sha, size_bytes=size, kind=kind))
            session.flush()

            tgt = Target(name="ryr2")
            session.add(tgt)
            session.flush()

            frame = ReceptorFrame(
                target_id=tgt.id,
                name="ryr2_f1",
                state=frame_state,
                artifact_key=rec_key,
                membrane_preset=membrane_preset,
            )
            session.add(frame)
            session.flush()

            sub_lig = Substance(
                inchikey="LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
                smiles="CCO",
                name="ligA",
                res_name="LIG",
            )
            sub_cof = Substance(
                inchikey="VNWKTOKETHGBQD-UHFFFAOYSA-N",
                smiles="C",
                name="ATP_cof",
                res_name="ATP",
                substance_type="cofactor",
            )
            session.add_all([sub_lig, sub_cof])
            session.flush()

            cof_state = SubstanceState(
                substance_id=sub_cof.id,
                state_hash="cofhash00001",
                isomeric_smiles="[H]C([H])([H])[H]",
                formal_charge=0,
                state="raw",
                sdf_artifact_key=cof_key,
            )
            session.add(cof_state)
            session.flush()

            cof_pose = StructuralPose(
                substance_state_id=cof_state.id,
                receptor_frame_id=frame.id,
                name="ryr2_f1_ATP_A_501",
                role="cofactor",
                res_name="ATP",
                origin="crystal",
                state="ready",
                artifact_key=cof_key,
            )
            session.add(cof_pose)
            session.flush()

            run1 = DockingRun(name="screen_v1", mode="screening")
            session.add(run1)
            session.flush()

            dp1 = DockingPose(
                receptor_frame_id=frame.id,
                substance_id=sub_lig.id,
                engine="unidock",
                param_hash="hash_aaa",
                mode_index=1,
                vina_affinity=-8.5,
                artifact_key=pose_key,
            )
            dp2 = DockingPose(
                receptor_frame_id=frame.id,
                substance_id=sub_lig.id,
                engine="unidock",
                param_hash="hash_aaa",
                mode_index=2,
                vina_affinity=-7.9,
                artifact_key=pose_key,
            )
            session.add_all([dp1, dp2])
            session.flush()
            session.add_all(
                [
                    DockingRunPose(docking_run_id=run1.id, docking_pose_id=dp1.id),
                    DockingRunPose(docking_run_id=run1.id, docking_pose_id=dp2.id),
                ]
            )

            if add_second_hash:
                run2 = DockingRun(name="screen_v2", mode="screening")
                session.add(run2)
                session.flush()
                dp_alt = DockingPose(
                    receptor_frame_id=frame.id,
                    substance_id=sub_lig.id,
                    engine="unidock",
                    param_hash="hash_bbb",
                    mode_index=1,
                    vina_affinity=-9.1,
                    artifact_key=pose_key,
                )
                session.add(dp_alt)
                session.flush()
                session.add(DockingRunPose(docking_run_id=run2.id, docking_pose_id=dp_alt.id))
    finally:
        db_engine.dispose()

    return proj_dir, store


def test_parse_promote_csv_and_tsv_validation(tmp_path: Path) -> None:
    """Verifies CSV/TSV manifest parsing and fail-fast validation on malformed manifests."""
    tsv = tmp_path / "hits.tsv"
    tsv.write_text(
        "substance\tframe\tmode\tname\n"
        "ligA\tryr2_f1\t2\tcustom_sys\n",
        encoding="utf-8",
    )
    specs = parse_promote_csv(tsv)
    assert len(specs) == 1
    expected_mode = 2
    assert specs[0].mode == expected_mode
    assert specs[0].system_name == "custom_sys"

    bad_mode = tmp_path / "bad.csv"
    bad_mode.write_text("substance,frame,mode\nligA,ryr2_f1,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mode must be >= 1"):
        parse_promote_csv(bad_mode)

    missing_col = tmp_path / "missing.csv"
    missing_col.write_text("substance,frame\nligA,ryr2_f1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required column"):
        parse_promote_csv(missing_col)


def test_run_promote_single_pose_inherits_membrane_and_cofactors(tmp_path: Path) -> None:
    """Verifies promotion creates SubstanceState, docked StructuralPose, and raw MdSystem."""
    proj_dir, store = _seed_docking_project(tmp_path, membrane_preset="er_membrane")

    res = run_promote(
        proj_dir,
        store,
        substance="LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
        frame="ryr2_f1",
        mode=2,
        name="ryr2_ligA_m2",
    )
    assert len(res.promoted) == 1
    rec = res.promoted[0]
    assert rec.system_name == "ryr2_ligA_m2"
    assert rec.membrane is True
    assert rec.cofactor_count == 1
    assert rec.vina_affinity == pytest.approx(-7.9)

    db_engine, factory = init_project_db(proj_dir / "sbdd_state.db", create_if_missing=False)
    try:
        with session_scope(factory) as session:
            sys_obj = session.scalar(
                select(MdSystem)
                .options(selectinload(MdSystem.cofactors))
                .where(MdSystem.name == "ryr2_ligA_m2")
            )
            assert sys_obj is not None
            assert sys_obj.state == "raw"
            assert sys_obj.membrane is True
            assert sys_obj.ligand_state_id is not None
            assert len(sys_obj.cofactors) == 1
            assert sys_obj.cofactors[0].res_name == "ATP"

            pose = session.scalar(
                select(StructuralPose).where(
                    StructuralPose.name == "ryr2_f1_ligA_m2_docked"
                )
            )
            assert pose is not None
            assert pose.role == "ligand"
            assert pose.origin == "docked"
            assert store.exists(pose.artifact_key)
    finally:
        db_engine.dispose()

    # Duplicate promotion without --force must fail fast; with --force must succeed
    with pytest.raises(OrchestrationError, match="already exists"):
        run_promote(
            proj_dir,
            store,
            substance="ligA",
            frame="ryr2_f1",
            mode=2,
            name="ryr2_ligA_m2",
        )

    replaced = run_promote(
        proj_dir,
        store,
        substance="ligA",
        frame="ryr2_f1",
        mode=1,
        name="ryr2_ligA_m2",
        force=True,
    )
    assert replaced.promoted[0].vina_affinity == pytest.approx(-8.5)


def test_run_promote_disambiguates_multiple_param_hashes_with_run_and_csv(tmp_path: Path) -> None:
    """Fails fast when multiple param_hashes match without --run, and succeeds with --run + CSV."""
    proj_dir, store = _seed_docking_project(tmp_path, add_second_hash=True, membrane_preset=None)

    with pytest.raises(OrchestrationError, match="Multiple cached param_hashes"):
        run_promote(proj_dir, store, substance="ligA", frame="ryr2_f1", mode=1)

    manifest = tmp_path / "batch.csv"
    manifest.write_text("substance,frame,mode,name\nligA,ryr2_f1,1,hit_v2\n", encoding="utf-8")
    res = run_promote(proj_dir, store, manifest_file=manifest, run_name="screen_v2")
    assert len(res.promoted) == 1
    assert res.promoted[0].system_name == "hit_v2"
    assert res.promoted[0].vina_affinity == pytest.approx(-9.1)
    assert res.promoted[0].membrane is False


def test_run_promote_fail_fast_guards(tmp_path: Path) -> None:
    """Verifies fail-fast errors on raw frame and mutually exclusive CLI arguments."""
    proj_dir, store = _seed_docking_project(tmp_path, frame_state="raw")

    with pytest.raises(OrchestrationError, match="expected 'ready'"):
        run_promote(proj_dir, store, substance="ligA", frame="ryr2_f1", mode=1)

    with pytest.raises(ValueError, match="not both"):
        run_promote(
            proj_dir,
            store,
            manifest_file=tmp_path / "x.csv",
            substance="ligA",
            frame="ryr2_f1",
            mode=1,
        )


def test_cli_promote_parser() -> None:
    """Verifies `sbdd promote` CLI subcommand flags."""
    parser = build_parser()
    args = parser.parse_args(
        [
            "promote",
            "--substance",
            "ligA",
            "--frame",
            "ryr2_f1",
            "--mode",
            "2",
            "--run",
            "screen_v1",
            "--name",
            "sys1",
            "--force",
        ]
    )
    assert args.subcommand == "promote"
    assert args.substance == "ligA"
    assert args.frame == "ryr2_f1"
    expected_mode = 2
    assert args.mode == expected_mode
    assert args.run == "screen_v1"
    assert args.name == "sys1"
    assert args.force is True


def test_promote_two_modes_pins_distinct_ligand_pose_ids_for_md_setup(tmp_path: Path) -> None:
    """Verifies promoting mode 1 and mode 2 of the same ligand pins distinct poses in md_setup."""
    proj_dir, store = _seed_docking_project(tmp_path, membrane_preset=None)

    run_promote(proj_dir, store, substance="ligA", frame="ryr2_f1", mode=1, name="sys_m1")
    run_promote(proj_dir, store, substance="ligA", frame="ryr2_f1", mode=2, name="sys_m2")

    db_engine, factory = init_project_db(proj_dir / "sbdd_state.db", create_if_missing=False)
    try:
        with session_scope(factory) as session:
            sys_m1 = session.scalar(
                select(MdSystem)
                .options(joinedload(MdSystem.receptor_frame))
                .where(MdSystem.name == "sys_m1")
            )
            sys_m2 = session.scalar(
                select(MdSystem)
                .options(joinedload(MdSystem.receptor_frame))
                .where(MdSystem.name == "sys_m2")
            )
            assert sys_m1 is not None and sys_m2 is not None
            assert sys_m1.ligand_pose_id is not None
            assert sys_m2.ligand_pose_id is not None
            assert sys_m1.ligand_pose_id != sys_m2.ligand_pose_id
            assert sys_m1.ligand_state_id == sys_m2.ligand_state_id

            assert sys_m1.ligand_state_id is not None
            lig_state = session.get(SubstanceState, sys_m1.ligand_state_id)
            assert lig_state is not None

            key1, res1 = _resolve_active_ligand_pose(
                session, store, sys_obj=sys_m1, frame=sys_m1.receptor_frame, lig_state=lig_state
            )
            key2, res2 = _resolve_active_ligand_pose(
                session, store, sys_obj=sys_m2, frame=sys_m2.receptor_frame, lig_state=lig_state
            )
            assert res1 == "LIG" and res2 == "LIG"
            assert key1 != key2
            assert "m1_docked" in key1
            assert "m2_docked" in key2
    finally:
        db_engine.dispose()
