"""Combat-grade tests for RDKit descriptors, 3NF physchem/ADMET schema, LE, and CSV export."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Final

import pytest
from sqlalchemy import inspect

from sbdd.db import (
    Artifact,
    DockingPose,
    DockingRun,
    DockingRunPose,
    ReceptorFrame,
    Substance,
    SubstanceAdmet,
    SubstancePhyschem,
    Target,
    create_db_engine,
    get_or_create_library,
    init_project_db,
    run_migrations,
    session_scope,
)
from sbdd.domain.chem.descriptors import (
    ADMET_AI_ALL_COLUMNS,
    ADMET_AI_BASE_ENDPOINTS,
    ADMET_AI_EXPORT_COLUMNS,
    PHYSCHEM_EXPORT_COLUMNS,
    compute_heavy_atom_count,
    compute_ligand_efficiency,
    compute_physchem_param_hash,
    compute_physchem_profile,
)
from sbdd.orchestration.docking_service import export_docking_tables
from sbdd.orchestration.import_service import PROJECT_DB_FILENAME
from sbdd.cli.main import build_parser, dispatch
from sbdd.cli.project_cmds import PROJECT_SUBCOMMANDS
from sbdd.orchestration.profile_service import run_profile

ASPIRIN_SMILES: Final[str] = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE_SMILES: Final[str] = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
PAINS_QUINONE_SMILES: Final[str] = "O=C1C=CC(=O)C=C1"
LIPINSKI_VIOLATOR_SMILES: Final[str] = "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC(=O)O"
EXPECTED_BASE_ENDPOINTS: Final[int] = 52
EXPECTED_ALL_ADMET_COLS: Final[int] = 104
SA_SCORE_MAX: Final[float] = 10.0
SHA256_HEX_LEN: Final[int] = 64
EXPECTED_TWO_SUBSTANCES: Final[int] = 2


def test_admet_ai_catalog_matches_orm_columns_1_to_1() -> None:
    """Every ADMET-AI 2.0.1 endpoint (52 raw + 52 DrugBank percentiles) is an explicit SQL Float column."""
    assert len(ADMET_AI_BASE_ENDPOINTS) == EXPECTED_BASE_ENDPOINTS
    assert len(ADMET_AI_ALL_COLUMNS) == EXPECTED_ALL_ADMET_COLS
    assert len(ADMET_AI_EXPORT_COLUMNS) == EXPECTED_ALL_ADMET_COLS

    table_cols = set(SubstanceAdmet.__table__.columns.keys())
    for _, sql_col in ADMET_AI_ALL_COLUMNS:
        assert sql_col in table_cols, f"Missing SQL column on SubstanceAdmet: {sql_col}"
        col_type = str(SubstanceAdmet.__table__.columns[sql_col].type)
        assert "FLOAT" in col_type.upper()

    assert "metrics_json" not in table_cols
    phy_cols = set(SubstancePhyschem.__table__.columns.keys())
    for col in PHYSCHEM_EXPORT_COLUMNS:
        assert col in phy_cols, f"Missing SQL column on SubstancePhyschem: {col}"


@pytest.mark.parametrize(
    ("smiles", "expected_heavy", "expected_lipinski_ok", "expected_pains_ok"),
    [
        (ASPIRIN_SMILES, 13, True, True),
        (CAFFEINE_SMILES, 14, True, True),
        (PAINS_QUINONE_SMILES, 8, True, False),
        (LIPINSKI_VIOLATOR_SMILES, 44, False, True),
    ],
)
def test_compute_physchem_profile_invariants(
    smiles: str,
    expected_heavy: int,
    expected_lipinski_ok: bool,
    expected_pains_ok: bool,
) -> None:
    """Verifies exact heavy-atom counts, QED/SA ranges, Lipinski, and PAINS alerts."""
    prof = compute_physchem_profile(smiles)
    assert prof.heavy_atoms == expected_heavy
    assert compute_heavy_atom_count(smiles) == expected_heavy
    assert 0.0 <= prof.qed <= 1.0
    assert 1.0 <= prof.sa_score <= SA_SCORE_MAX
    assert prof.lipinski_passed is expected_lipinski_ok
    assert prof.pains_passed is expected_pains_ok
    if not expected_pains_ok:
        assert prof.pains_count >= 1
        assert prof.pains_alerts is not None
    col_map = prof.to_column_dict()
    assert tuple(col_map.keys()) == PHYSCHEM_EXPORT_COLUMNS


def test_descriptor_fail_fast_errors() -> None:
    """Rejects empty/invalid SMILES and non-positive heavy atom counts loudly."""
    with pytest.raises(ValueError, match="empty SMILES"):
        compute_physchem_profile("   ")
    with pytest.raises(ValueError, match="failed to parse SMILES"):
        compute_physchem_profile("NOT_A_SMILES_###")
    with pytest.raises(ValueError, match="heavy_atoms must be > 0"):
        compute_ligand_efficiency(-10.0, 0)
    assert compute_ligand_efficiency(-10.0, 20) == pytest.approx(0.5)
    assert len(compute_physchem_param_hash()) == SHA256_HEX_LEN


def _seed_docked_project(project_dir: Path) -> tuple[int, int]:
    db_path = project_dir / PROJECT_DB_FILENAME
    _, factory = init_project_db(db_path, create_if_missing=True)
    with session_scope(factory) as session:
        rec_art = Artifact(
            key="receptors/T1/F1.pdb", sha256="a" * 64, size_bytes=100, kind="receptor_pdb"
        )
        p1_art = Artifact(
            key="docking/cache/F1/unidock_111/AA/AAAAAAAAAAAAAAAAAAAAAAAAAA/docked_poses.sdf",
            sha256="b" * 64,
            size_bytes=120,
            kind="docked_poses_sdf",
        )
        p2_art = Artifact(
            key="docking/cache/F1/unidock_111/BB/BBBBBBBBBBBBBBBBBBBBBBBBBB/docked_poses.sdf",
            sha256="c" * 64,
            size_bytes=120,
            kind="docked_poses_sdf",
        )
        session.add_all([rec_art, p1_art, p2_art])
        session.flush()

        tgt = Target(name="T1")
        session.add(tgt)
        session.flush()
        frame = ReceptorFrame(
            target_id=tgt.id, name="F1", state="ready", artifact_key=rec_art.key
        )
        session.add(frame)
        session.flush()

        lib = get_or_create_library(session, "comb")
        sub1 = Substance(
            inchikey="BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
            smiles=ASPIRIN_SMILES,
            name="ASPIRIN",
            res_name="ASP",
            state="ready",
        )
        sub2 = Substance(
            inchikey="RYYVLZVUVIJVGH-UHFFFAOYSA-N",
            smiles=CAFFEINE_SMILES,
            name="CAFFEINE",
            res_name="CAF",
            state="ready",
        )
        sub1.libraries.append(lib)
        sub2.libraries.append(lib)
        session.add_all([sub1, sub2])
        session.flush()

        run = DockingRun(name="screen_test", mode="screening")
        session.add(run)
        session.flush()

        pose1 = DockingPose(
            receptor_frame_id=frame.id,
            substance_id=sub1.id,
            engine="unidock",
            param_hash="1" * 64,
            mode_index=1,
            vina_affinity=-10.4,
            ligand_efficiency=None,
            insitu_rmsd=None,
            artifact_key=p1_art.key,
        )
        pose2 = DockingPose(
            receptor_frame_id=frame.id,
            substance_id=sub2.id,
            engine="unidock",
            param_hash="1" * 64,
            mode_index=1,
            vina_affinity=-8.4,
            ligand_efficiency=None,
            insitu_rmsd=None,
            artifact_key=p2_art.key,
        )
        session.add_all([pose1, pose2])
        session.flush()
        session.add_all(
            [
                DockingRunPose(docking_run_id=run.id, docking_pose_id=pose1.id),
                DockingRunPose(docking_run_id=run.id, docking_pose_id=pose2.id),
            ]
        )
        return sub1.id, sub2.id


def test_profile_and_export_tables_conditional_columns(tmp_path: Path) -> None:
    """Verifies zero empty columns before profiling, LE backfill, RDKit export, and 104-col ADMET export."""
    sub1_id, _ = _seed_docked_project(tmp_path)

    # 1. Before profiling: no LE, no physchem, no ADMET columns in CSV.
    csv_raw = tmp_path / "raw.csv"
    export_docking_tables(tmp_path, run_name="screen_test", out_path=csv_raw)
    with csv_raw.open("r", encoding="utf-8") as fh:
        raw_header = next(csv.reader(fh))
    assert "ligand_efficiency" not in raw_header
    assert "qed" not in raw_header
    assert "admet_hERG" not in raw_header

    # 2. Run RDKit profile on top-1 hit only -> caches 1, backfills LE for 1.
    res_top1 = run_profile(tmp_path, run_name="screen_test", top_k=1, physchem_only=True)
    assert res_top1.total_substances == 1
    assert res_top1.physchem_computed == 1
    assert res_top1.physchem_cached == 0
    assert res_top1.le_backfilled == 1

    # 3. Re-run on entire library -> sub1 cached, sub2 computed, sub2 LE backfilled.
    res_lib = run_profile(tmp_path, library="comb", physchem_only=True)
    assert res_lib.total_substances == EXPECTED_TWO_SUBSTANCES
    assert res_lib.physchem_computed == 1
    assert res_lib.physchem_cached == 1
    assert res_lib.le_backfilled == 1

    csv_phy = tmp_path / "phy.csv"
    export_docking_tables(tmp_path, run_name="screen_test", out_path=csv_phy)
    with csv_phy.open("r", encoding="utf-8") as fh:
        phy_rows = list(csv.DictReader(fh))
    assert len(phy_rows) == EXPECTED_TWO_SUBSTANCES
    assert "ligand_efficiency" in phy_rows[0]
    assert "sa_score" in phy_rows[0]
    assert "admet_hERG" not in phy_rows[0]
    # Aspirin: -10.4 / 13 = 0.8000
    assert float(phy_rows[0]["ligand_efficiency"]) == pytest.approx(0.8, abs=1e-4)
    assert phy_rows[0]["pains_passed"] == "true"

    # 4. Insert a typed SubstanceAdmet row and verify all 104 ADMET columns appear in CSV.
    _, factory = init_project_db(tmp_path / PROJECT_DB_FILENAME, create_if_missing=False)
    with session_scope(factory) as session:
        session.add(
            SubstanceAdmet(
                substance_id=sub1_id,
                engine="admet_ai",
                model_version="2.0.1",
                param_hash="2" * 64,
                herg=0.1234,
                herg_drugbank_approved_percentile=18.5,
                ames=0.0512,
                bbb_martins=0.8123,
            )
        )

    csv_full = tmp_path / "full.csv"
    export_docking_tables(tmp_path, run_name="screen_test", out_path=csv_full)
    with csv_full.open("r", encoding="utf-8") as fh:
        full_rows = list(csv.DictReader(fh))
    assert "admet_hERG" in full_rows[0]
    assert "admet_hERG_drugbank_approved_percentile" in full_rows[0]
    assert float(full_rows[0]["admet_hERG"]) == pytest.approx(0.1234, abs=1e-4)
    assert float(full_rows[0]["admet_hERG_drugbank_approved_percentile"]) == pytest.approx(
        18.5, abs=1e-4
    )
    assert full_rows[1]["admet_hERG"] == ""


def test_profile_validation_errors_and_migration_check(tmp_path: Path) -> None:
    """Verifies fail-fast CLI validation errors and zero schema drift after migrations."""
    _seed_docked_project(tmp_path)
    with pytest.raises(ValueError, match="--top requires --run"):
        run_profile(tmp_path, top_k=10)
    with pytest.raises(ValueError, match="positive integer"):
        run_profile(tmp_path, run_name="screen_test", top_k=0)
    with pytest.raises(ValueError, match="DockingRun 'missing' not found"):
        run_profile(tmp_path, run_name="missing")

    engine = create_db_engine(f"sqlite:///{tmp_path / PROJECT_DB_FILENAME}")
    applied = run_migrations(engine)
    assert applied == ()
    insp = inspect(engine)
    assert "substance_physchem" in insp.get_table_names()
    assert "substance_admet" in insp.get_table_names()
    pose_cols = {c["name"] for c in insp.get_columns("docking_poses")}
    assert "ligand_efficiency" in pose_cols


def test_cli_dispatch_profile_and_subcommand_ssot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensures `profile` is in PROJECT_SUBCOMMANDS and `sbdd profile` dispatches end-to-end."""
    assert "profile" in PROJECT_SUBCOMMANDS
    parser = build_parser()
    parsed = parser.parse_args(["profile", "--library", "comb", "--physchem-only"])
    assert parsed.subcommand == "profile"
    assert parsed.library == "comb"
    assert parsed.physchem_only is True

    _seed_docked_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    rc = dispatch(["profile", "--library", "comb", "--physchem-only"])
    assert rc == 0
