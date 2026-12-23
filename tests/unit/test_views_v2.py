"""Combat-grade unit tests for v2 `sbdd tree`, split `sbdd tables`, and smart `prep` tables."""

from __future__ import annotations

from pathlib import Path
import pytest
from rich.console import Console
import sqlite3
from sqlalchemy import event, insert
from sqlalchemy.engine import Connection, ExecutionContext
from sqlalchemy.orm import Session

from sbdd.cli import dispatch
from sbdd.cli.views import (
    render_docking_table,
    render_prep_summary_table,
    render_project_tree,
    render_substance_lineage,
)
from sbdd.db import (
    Artifact,
    ClusteringRun,
    ConfigSnapshot,
    DockingPose,
    DockingRun,
    DockingRunPose,
    EpikRun,
    EpikRunState,
    Library,
    MdSystem,
    MmpbsaReplicate,
    ReceptorFrame,
    StructuralPose,
    Substance,
    SubstanceState,
    Target,
    TrajectoryChunk,
    TrajectoryCluster,
    init_project_db,
    library_substances,
    query_project_tree_snapshot,
    query_substance_lineage,
    session_scope,
)
from sbdd.orchestration import PROJECT_DB_FILENAME, init_project
from sbdd.orchestration.docking_service import DockingTableRow
from sbdd.orchestration.prep_service import PrepSummaryRow


def _seed_rich_3nf_project(proj_dir: Path) -> None:
    init_project(proj_dir, project_id="views_demo")
    _, factory = init_project_db(proj_dir / PROJECT_DB_FILENAME, create_if_missing=False)
    with session_scope(factory) as s:
        rec_art = Artifact(key="receptors/gat1_f1.pdb", sha256="a" * 64, size_bytes=120, kind="pdb")
        pose_art = Artifact(key="poses/lig_pose.sdf", sha256="b" * 64, size_bytes=80, kind="sdf")
        dock_art = Artifact(key="docking/cache/d1.sdf", sha256="c" * 64, size_bytes=90, kind="sdf")
        lbl_art = Artifact(key="analysis/labels.npy", sha256="d" * 64, size_bytes=40, kind="npy")
        tmap_art = Artifact(key="analysis/tmap.json", sha256="e" * 64, size_bytes=40, kind="json")
        csv_art = Artifact(key="analysis/mmpbsa.csv", sha256="f" * 64, size_bytes=40, kind="csv")
        s.add_all([rec_art, pose_art, dock_art, lbl_art, tmap_art, csv_art])
        s.flush()

        cfg_snap = ConfigSnapshot(
            stage="mmpbsa", engine="amber", param_hash="1" * 64, canonical_json="{}"
        )
        s.add(cfg_snap)
        s.flush()

        target = Target(
            name="GAT1",
            reference_sequence="MKTAYIAK",
            membrane_preset="er_membrane",
            membrane_chains="A,B",
            membrane_topo="in",
        )
        s.add(target)
        s.flush()

        frame = ReceptorFrame(
            target_id=target.id,
            name="GAT1_holo",
            source_type="crystal",
            state="ready",
            artifact_key=rec_art.key,
            membrane_preset="er_membrane",
            membrane_chains="A,B",
            membrane_topo="in",
        )
        s.add(frame)
        s.flush()

        bound_sub = Substance(
            inchikey="TIAGABINEKEYAAAAAAAAAAAAAA1",
            smiles="CC1=CC=CS1",
            name="Tiagabine",
            res_name="TIA",
            substance_type="ligand",
            state="ready",
        )
        s.add(bound_sub)
        s.flush()

        bound_state = SubstanceState(
            substance_id=bound_sub.id,
            state_hash="st_tia_01",
            isomeric_smiles="CC1=CC=CS1",
            formal_charge=-1,
            state="ready",
        )
        s.add(bound_state)
        s.flush()

        epik_run = EpikRun(
            substance_id=bound_sub.id, target_ph=7.4, ph_tolerance=1.0, max_states=16
        )
        s.add(epik_run)
        s.flush()
        s.add(
            EpikRunState(
                epik_run_id=epik_run.id,
                substance_state_id=bound_state.id,
                state_penalty=0.45,
                population_pct=82.3,
            )
        )

        cof_sub = Substance(
            inchikey="SODIUMIONKEYAAAAAAAAAAAAAA1",
            smiles="[Na+]",
            name="NA_ion",
            res_name="NA",
            substance_type="ion",
            state="ready",
        )
        s.add(cof_sub)
        s.flush()
        cof_state = SubstanceState(
            substance_id=cof_sub.id,
            state_hash="st_na_01",
            isomeric_smiles="[Na+]",
            formal_charge=1,
            state="ready",
        )
        s.add(cof_state)
        s.flush()
        cof_pose = StructuralPose(
            substance_state_id=cof_state.id,
            receptor_frame_id=frame.id,
            name="NA_A_601",
            role="ion",
            res_name="NA",
            chain_id="A",
            resnum=601,
            origin="crystal",
            state="ready",
            artifact_key=pose_art.key,
        )
        s.add(cof_pose)
        s.flush()

        md_sys = MdSystem(
            target_id=target.id,
            receptor_frame_id=frame.id,
            ligand_state_id=bound_state.id,
            name="GAT1_holo_Tiagabine",
            state="ready",
            membrane=True,
            epik_state_penalty=0.45,
            prime_mmgbsa_dg=-62.40,
            prime_lig_strain=3.10,
            prime_total_dg=-61.95,
        )
        md_sys.cofactors.append(cof_pose)
        s.add(md_sys)
        s.flush()

        s.add(
            TrajectoryChunk(
                md_system_id=md_sys.id,
                replicate=1,
                chunk_index=1,
                start_ns=0.0,
                end_ns=50.0,
                status="completed",
            )
        )
        s.add(
            MmpbsaReplicate(
                md_system_id=md_sys.id,
                replicate=1,
                config_snapshot_id=cfg_snap.id,
                delta_g_mean=-41.25,
                delta_g_sem=0.85,
                csv_artifact_key=csv_art.key,
            )
        )
        c_run = ClusteringRun(
            md_system_id=md_sys.id,
            name="pocket_tica_hdbscan",
            feature_group="pocket",
            align_group="backbone",
            algorithm="hdbscan",
            dim_reduction="tica",
            labels_artifact_key=lbl_art.key,
            time_map_artifact_key=tmap_art.key,
        )
        s.add(c_run)
        s.flush()
        s.add(
            TrajectoryCluster(
                clustering_run_id=c_run.id,
                cluster_index=0,
                cluster_rank=1,
                population_fraction=0.74,
                frame_count=3700,
                medoid_replicate=1,
                medoid_frame=1240,
                medoid_time_ns=24.8,
                compactness_spread=1.15,
            )
        )

        _seed_big_library_and_docking(s, frame_id=frame.id, dock_art_key=dock_art.key)


def _seed_big_library_and_docking(s: Session, *, frame_id: int, dock_art_key: str) -> None:
    if frame_id > 0:
        big_lib = Library(name="enamine_6")
        s.add(big_lib)
        s.flush()
        dock_run = DockingRun(name="screen_v1", mode="screening")
        s.add(dock_run)
        s.flush()

        for idx in range(1, 7):
            sub = Substance(
                inchikey=f"BIGLIBKEY00000000000000000{idx}",
                smiles="CCO",
                name=f"Hit_{idx:02d}",
                res_name="LIG",
                substance_type="ligand",
                state="ready",
            )
            s.add(sub)
            s.flush()
            s.execute(insert(library_substances).values(library_id=big_lib.id, substance_id=sub.id))
            if idx == 1:
                dp = DockingPose(
                    receptor_frame_id=frame_id,
                    substance_id=sub.id,
                    engine="unidock",
                    param_hash="9" * 64,
                    mode_index=1,
                    vina_affinity=-9.42,
                    insitu_rmsd=None,
                    artifact_key=dock_art_key,
                )
                s.add(dp)
                s.flush()
                s.add(DockingRunPose(docking_run_id=dock_run.id, docking_pose_id=dp.id))


def test_tree_renders_physical_systems_prime_mmgbsa_membrane_and_library_collapse(
    tmp_path: Path,
) -> None:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    _seed_rich_3nf_project(proj_dir)

    _, factory = init_project_db(proj_dir / PROJECT_DB_FILENAME, create_if_missing=False)
    with session_scope(factory) as s:
        snap = query_project_tree_snapshot(s)
        snap_expanded = query_project_tree_snapshot(s, library_filter="enamine_6")
        lineage = query_substance_lineage(s, "Hit_01")
        lineage_by_ik = query_substance_lineage(s, "BIGLIBKEY000000000000000001")
        missing = query_substance_lineage(s, "NO_SUCH_MOLECULE")

    # 1. Default tree: shows Physical Systems, Prime MM-GBSA, membrane badge, and collapses >5 library
    con_default = Console(record=True, width=240)
    render_project_tree(snap, project_name="views_demo", console=con_default)
    out_default = con_default.export_text()

    assert "membrane: er_membrane | chains: A,B | topo: in" in out_default
    assert "Physical Systems (MD & Analysis)" in out_default
    assert "GAT1_holo_Tiagabine" in out_default
    assert "Prime dG=-62.40, Epik=+0.45, Total=-61.95, Strain=3.10 kcal/mol" in out_default
    assert "Trajectories" in out_default
    assert "50.0 ns (1 chunk(s))" in out_default
    assert "MM-PBSA Replicates" in out_default
    assert "dG=-41.25 +- 0.85 kcal/mol" in out_default
    assert "Conformational Clusterings" in out_default
    assert "Basin #1 (74.0%, 3700 frames, medoid: rep1@24.8ns)" in out_default
    assert "Run 'sbdd tree --library enamine_6' to inspect all 6 substances" in out_default
    assert "Hit_01" not in out_default

    # 2. Expanded --library view shows all 6 substances
    con_lib = Console(record=True, width=240)
    render_project_tree(
        snap_expanded,
        project_name="views_demo",
        console=con_lib,
        library_filter="enamine_6",
    )
    out_lib = con_lib.export_text()
    assert "Hit_01" in out_lib
    assert "Hit_06" in out_lib
    assert "Docking Evaluation:" in out_lib
    assert "screen_v1" in out_lib

    # 3. Targeted --substance lineage (by name and by InChIKey)
    assert lineage is not None
    assert lineage_by_ik is not None
    assert missing is None
    assert lineage.substance.inchikey == lineage_by_ik.substance.inchikey
    con_sub = Console(record=True, width=240)
    render_substance_lineage(lineage, console=con_sub)
    out_sub = con_sub.export_text()
    assert "Substance Lineage Inspection: Hit_01" in out_sub
    assert "Libraries: enamine_6" in out_sub
    assert "Cached Docking Evaluations (3NF)" in out_sub
    assert "Best Vina: -9.42 kcal/mol" in out_sub


def test_cli_tree_flags_dispatch_library_and_substance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    proj_dir = tmp_path / "cli_proj"
    proj_dir.mkdir()
    _seed_rich_3nf_project(proj_dir)
    monkeypatch.chdir(proj_dir)

    assert dispatch(["tree", "--library", "enamine_6"]) == 0
    assert "Hit_06" in capsys.readouterr().out

    assert dispatch(["tree", "--substance", "Hit_01"]) == 0
    assert "Substance Lineage Inspection: Hit_01" in capsys.readouterr().out

    assert dispatch(["tree", "--substance", "NONEXISTENT"]) == 1
    assert "not found" in capsys.readouterr().out


def test_split_docking_tables_separate_redocking_and_screening() -> None:
    redock_rows = [
        DockingTableRow(
            run_name="redock_01",
            mode="redocking",
            target_name="GAT1",
            frame_name="GAT1_f1",
            substance_name="Tiagabine",
            inchikey="IK_TIA",
            engine="unidock",
            param_hash="a" * 64,
            best_vina_affinity=-9.80,
            insitu_rmsd=1.24,
            best_mode_index=1,
            n_modes=16,
            artifact_key="k1",
        ),
        DockingTableRow(
            run_name="redock_01",
            mode="redocking",
            target_name="GAT1",
            frame_name="GAT1_f2",
            substance_name="Tiagabine",
            inchikey="IK_TIA",
            engine="unidock",
            param_hash="a" * 64,
            best_vina_affinity=-8.10,
            insitu_rmsd=3.45,
            best_mode_index=2,
            n_modes=16,
            artifact_key="k2",
        ),
    ]
    screen_rows = [
        DockingTableRow(
            run_name="screen_01",
            mode="screening",
            target_name="GAT1",
            frame_name="GAT1_f1",
            substance_name="Hit_A",
            inchikey="IK_A",
            engine="unidock",
            param_hash="b" * 64,
            best_vina_affinity=-10.20,
            insitu_rmsd=None,
            best_mode_index=1,
            n_modes=16,
            artifact_key="k3",
        ),
        DockingTableRow(
            run_name="screen_01",
            mode="screening",
            target_name="GAT1",
            frame_name="GAT1_f2",
            substance_name="Hit_A",
            inchikey="IK_A",
            engine="unidock",
            param_hash="b" * 64,
            best_vina_affinity=-8.50,
            insitu_rmsd=None,
            best_mode_index=1,
            n_modes=16,
            artifact_key="k4",
        ),
        DockingTableRow(
            run_name="screen_01",
            mode="screening",
            target_name="GAT1",
            frame_name="GAT1_f1",
            substance_name="Hit_B",
            inchikey="IK_B",
            engine="unidock",
            param_hash="b" * 64,
            best_vina_affinity=-9.00,
            insitu_rmsd=None,
            best_mode_index=1,
            n_modes=16,
            artifact_key="k5",
        ),
    ]

    # Screening-only output: NO RMSD / Best Mode / Verdict columns, HAS overview + deduplicated Top-K
    con_scr = Console(record=True, width=240)
    render_docking_table(screen_rows, console=con_scr)
    out_scr = con_scr.export_text()
    assert "Virtual Screening Campaign Overview" in out_scr
    assert "Top-2 Unique Substances in Best Frame" in out_scr
    assert "Ref RMSD" not in out_scr
    assert "In-Situ RMSD" not in out_scr
    assert "Best Mode" not in out_scr
    assert "Verdict" not in out_scr
    assert "-10.20" in out_scr

    # Redocking-only output: HAS Best Mode, Ref RMSD, SUCCESS & DRIFT
    con_red = Console(record=True, width=240)
    render_docking_table(redock_rows, console=con_red)
    out_red = con_red.export_text()
    assert "Redocking Validation Summary" in out_red
    assert "Best Mode" in out_red
    assert "Ref RMSD (A)" in out_red
    assert "SUCCESS" in out_red
    assert "DRIFT" in out_red
    assert "Virtual Screening Campaign Overview" not in out_red

    # Mixed rows render both tables cleanly separated
    con_mix = Console(record=True, width=240)
    render_docking_table(redock_rows + screen_rows, console=con_mix)
    out_mix = con_mix.export_text()
    assert "Redocking Validation Summary" in out_mix
    assert "Virtual Screening Campaign Overview" in out_mix


def test_prep_summary_table_strictly_suppresses_empty_optional_columns() -> None:
    apo_rows = [
        PrepSummaryRow(
            target="GAT1",
            system="GAT1_apo",
            ligand_desc="Apo",
            cofactors_desc="-",
            epik_penalty=None,
            epik_pop_pct=None,
            prime_dg=None,
            prime_strain=None,
            prime_total_dg=None,
        )
    ]
    con_apo = Console(record=True, width=240)
    render_prep_summary_table(apo_rows, console=con_apo)
    out_apo = con_apo.export_text()
    assert "Target" in out_apo
    assert "System" in out_apo
    assert "Ligand" in out_apo
    for hidden_col in ("Cofactors", "Epik Pen", "Pop %", "Prime dG", "Strain", "Total dG"):
        assert hidden_col not in out_apo

    holo_rows = [
        PrepSummaryRow(
            target="GAT1",
            system="GAT1_holo",
            ligand_desc="Tiagabine (q=-1)",
            cofactors_desc="NA, CL",
            epik_penalty=0.35,
            epik_pop_pct=88.5,
            prime_dg=-60.12,
            prime_strain=2.40,
            prime_total_dg=-59.77,
        )
    ]
    con_holo = Console(record=True, width=240)
    render_prep_summary_table(holo_rows, console=con_holo)
    out_holo = con_holo.export_text()
    for shown_col in ("Cofactors", "Epik Pen", "Pop %", "Prime dG", "Strain", "Total dG"):
        assert shown_col in out_holo
    assert "-60.12" in out_holo


def _seed_perf_tree_data(
    s: Session,
    *,
    n_substances: int,
    modes_per_sub: int,
    expected_ready: int,
    n_systems: int,
) -> None:
    art_rec = Artifact(
        key="receptors/t1/f1.pdb",
        sha256="a" * 64,
        size_bytes=100,
        kind="receptor_pdb",
    )
    art_pose = Artifact(
        key="docking/cache/f1/poses.sdf",
        sha256="b" * 64,
        size_bytes=200,
        kind="docked_poses_sdf",
    )
    s.add_all([art_rec, art_pose])
    s.flush()

    target = Target(name="T1")
    s.add(target)
    s.flush()

    frame = ReceptorFrame(
        target_id=target.id,
        name="T1_f1",
        source_type="crystal",
        state="ready",
        artifact_key=art_rec.key,
    )
    lib = Library(name="big_lib")
    run = DockingRun(name="big_screen", mode="screening")
    s.add_all([frame, lib, run])
    s.flush()

    for i in range(n_substances):
        sub = Substance(
            inchikey=f"SUB{i:011d}-UHFFFAOYSA-N",
            smiles="C",
            name=f"mol_{i:03d}",
            res_name="LIG",
            state="ready" if i < expected_ready else "raw",
            artifact_key=art_pose.key,
            sdf_sha256="c" * 64,
        )
        s.add(sub)
        s.flush()
        s.execute(insert(library_substances).values(library_id=lib.id, substance_id=sub.id))
        st = SubstanceState(
            substance_id=sub.id,
            state_hash=f"statehash{i:055d}",
            isomeric_smiles="C",
            formal_charge=0,
            state="ready" if i < expected_ready else "raw",
            sdf_artifact_key=art_pose.key,
        )
        s.add(st)
        s.flush()
        if i < n_systems:
            s.add(
                MdSystem(
                    target_id=target.id,
                    receptor_frame_id=frame.id,
                    ligand_state_id=st.id,
                    name=f"sys_{i:02d}",
                    state="raw",
                )
            )
        for m_idx in range(1, modes_per_sub + 1):
            dp = DockingPose(
                receptor_frame_id=frame.id,
                substance_id=sub.id,
                engine="unidock",
                param_hash="d" * 64,
                mode_index=m_idx,
                vina_affinity=-8.0 + 0.1 * m_idx,
                artifact_key=art_pose.key,
            )
            s.add(dp)
            s.flush()
            s.add(DockingRunPose(docking_run_id=run.id, docking_pose_id=dp.id))


def test_project_tree_snapshot_avoids_n_plus_one_on_large_runs_and_libraries(
    tmp_path: Path,
) -> None:
    """Verifies `query_project_tree_snapshot` uses O(1) SQL queries for both collapsed and expanded trees."""
    db_path = tmp_path / "perf_tree.db"
    engine, factory = init_project_db(db_path, create_if_missing=True)
    n_substances = 25
    modes_per_sub = 4
    expected_ready = 20
    expected_raw = n_substances - expected_ready
    n_systems = 5
    max_allowed_queries = 30

    try:
        with session_scope(factory) as s:
            _seed_perf_tree_data(
                s,
                n_substances=n_substances,
                modes_per_sub=modes_per_sub,
                expected_ready=expected_ready,
                n_systems=n_systems,
            )

        executed_stmts: list[str] = []

        def _count_sql(
            _conn: Connection,
            _cursor: sqlite3.Cursor,
            stmt: str,
            _params: tuple[str | int | float | None, ...] | dict[str, str | int | float | None],
            _ctx: ExecutionContext | None,
            _executemany: bool,
        ) -> None:
            executed_stmts.append(stmt)

        event.listen(engine, "before_cursor_execute", _count_sql)
        try:
            with session_scope(factory) as s:
                snap = query_project_tree_snapshot(s)
            collapsed_queries = len(executed_stmts)
            executed_stmts.clear()
            with session_scope(factory) as s:
                expanded_snap = query_project_tree_snapshot(s, library_filter="big_lib")
            expanded_queries = len(executed_stmts)
        finally:
            event.remove(engine, "before_cursor_execute", _count_sql)

        assert collapsed_queries <= max_allowed_queries
        assert expanded_queries <= max_allowed_queries
        assert len(snap.docking_runs) == 1
        assert snap.docking_runs[0].pose_count == n_substances * modes_per_sub
        assert snap.docking_runs[0].substance_count == n_substances
        assert snap.docking_runs[0].frame_count == 1
        assert snap.docking_runs[0].frame_stats[0].mode_count == n_substances * modes_per_sub
        assert len(snap.libraries) == 1
        assert snap.libraries[0].substance_count == n_substances
        assert snap.libraries[0].ready_count == expected_ready
        assert snap.libraries[0].raw_count == expected_raw
        assert snap.libraries[0].substances == ()
        assert snap.libraries[0].docking_evals[0].mode_count == n_substances * modes_per_sub
        assert len(expanded_snap.libraries[0].substances) == n_substances
        assert len(expanded_snap.targets[0].md_systems) == n_systems
    finally:
        engine.dispose()
