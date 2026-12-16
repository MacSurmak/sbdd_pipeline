"""End-to-end Phase 1 cross-layer integration test (domain.chem + config + storage + db)."""

import json
from pathlib import Path
from typing import Final
from rdkit import Chem
from rdkit.Chem import rdDistGeom
from sqlalchemy.orm import Session

from sbdd.config import ConfigRepository, compute_param_hash
from sbdd.db import (
    DockingPose,
    DockingRunPose,
    MdSystem,
    ReceptorFrame,
    StructuralPose,
    SubstanceState,
    Target,
    create_docking_run,
    init_project_db,
    query_cached_docking_substance_ids,
    query_docking_run_ranking,
    register_artifact,
    session_scope,
    upsert_config_snapshot,
    upsert_substance_with_library,
)
from sbdd.domain.chem.constants import format_pdb_resname
from sbdd.domain.chem.identity import get_microstate_identity
from sbdd.domain.chem.sdf import read_first_sdf_mol, write_v2000_sdf
from sbdd.storage import ArtifactRef, NfsArtifactStore

GABA_SMILES: Final[str] = "NCCCC(=O)O"
GABA_VINA_AFFINITY: Final[float] = -7.85
EXPECTED_RANKING_LEN: Final[int] = 1
EXPECTED_COFACTOR_LEN: Final[int] = 1
EMBED_SEED: Final[int] = 42


def _build_3d_sdf(smiles: str, name: str, out_path: Path) -> None:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    mol_h = Chem.AddHs(mol)
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = EMBED_SEED
    rc = rdDistGeom.EmbedMolecule(mol_h, params)
    assert rc == 0
    mol_h.SetProp("_Name", name)
    write_v2000_sdf(out_path, [mol_h])


def _seed_raw_files(raw_dir: Path) -> tuple[Path, Path, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    lig_sdf = raw_dir / "gaba.sdf"
    _build_3d_sdf(GABA_SMILES, "GABA", lig_sdf)

    rec_pdb = raw_dir / "7SK2.pdb"
    rec_pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000\nEND\n",
        encoding="utf-8",
    )
    na_pdb = raw_dir / "na1.pdb"
    na_pdb.write_text(
        "HETATM    1 NA    NA B   1       1.000   1.000   1.000\nEND\n",
        encoding="utf-8",
    )
    return lig_sdf, rec_pdb, na_pdb


def _persist_and_verify_db(
    session: Session,
    *,
    dock_hash: str,
    dock_json: str,
    membrane: bool,
    rec_ref: ArtifactRef,
    lig_ref: ArtifactRef,
    na_ref: ArtifactRef,
    chem_identity: tuple[str, str, str, str, str, int],
) -> tuple[str, str]:
    inchikey, canon_smiles, mol_name, state_hash, iso_smiles, charge = chem_identity
    snap = upsert_config_snapshot(
        session,
        stage="docking",
        engine="unidock",
        param_hash=dock_hash,
        canonical_json=dock_json,
    )
    rec_art = register_artifact(session, rec_ref, kind="pdb")
    lig_art = register_artifact(session, lig_ref, kind="sdf")
    na_art = register_artifact(session, na_ref, kind="pdb")

    target = Target(name="GAT1")
    session.add(target)
    session.flush()
    frame = ReceptorFrame(
        target_id=target.id, name="GAT1_7SK2_clean", artifact_key=rec_art.key
    )
    session.add(frame)
    session.flush()

    sub = upsert_substance_with_library(
        session,
        inchikey=inchikey,
        smiles=canon_smiles,
        name=mol_name,
        res_name=format_pdb_resname("GAB"),
        library_name="endogenous",
        artifact_key=lig_art.key,
        sdf_sha256=lig_art.sha256,
    )
    sub_state = SubstanceState(
        substance_id=sub.id,
        state_hash=state_hash,
        isomeric_smiles=iso_smiles,
        formal_charge=charge,
        sdf_artifact_key=lig_art.key,
    )
    session.add(sub_state)
    session.flush()

    pose = DockingPose(
        receptor_frame_id=frame.id,
        substance_id=sub.id,
        substance_state_id=sub_state.id,
        engine="unidock",
        param_hash=dock_hash,
        mode_index=1,
        vina_affinity=GABA_VINA_AFFINITY,
        artifact_key=lig_art.key,
    )
    session.add(pose)
    session.flush()

    run = create_docking_run(
        session, name="gat1_screen", mode="matrix", config_snapshot_id=snap.id
    )
    session.add(DockingRunPose(docking_run_id=run.id, docking_pose_id=pose.id))
    session.flush()

    assert query_cached_docking_substance_ids(
        session, receptor_frame_id=frame.id, engine="unidock", param_hash=dock_hash
    ) == {sub.id}
    ranking = query_docking_run_ranking(session, run.id)
    assert len(ranking) == EXPECTED_RANKING_LEN
    assert ranking[0].inchikey == inchikey
    assert ranking[0].vina_affinity == GABA_VINA_AFFINITY

    cofactor = StructuralPose(
        substance_state_id=sub_state.id,
        receptor_frame_id=frame.id,
        name="GAT1_NA1",
        role="ion",
        res_name="NA",
        artifact_key=na_art.key,
    )
    session.add(cofactor)
    session.flush()
    md_sys = MdSystem(
        target_id=target.id,
        receptor_frame_id=frame.id,
        ligand_state_id=sub_state.id,
        name="GAT1_GABA_POPC",
        membrane=membrane,
        cofactors=[cofactor],
    )
    session.add(md_sys)
    session.flush()
    assert len(md_sys.cofactors) == EXPECTED_COFACTOR_LEN
    return lig_art.key, lig_art.sha256


def test_phase1_cross_layer_workflow_end_to_end(tmp_path: Path) -> None:
    project_yaml = tmp_path / "project.yaml"
    project_yaml.write_text(
        "schema_version: 2\n"
        "project_id: gat1_campaign\n"
        "docking:\n"
        "  engine: unidock\n"
        "  search_mode: balance\n"
        "md:\n"
        "  engine: gromacs\n"
        "  membrane: false\n"
        "targets:\n"
        "  - target_id: GAT1\n"
        "    receptor_path: /data/receptors/7SK2.pdb\n"
        "    overrides:\n"
        "      md:\n"
        "        membrane: true\n"
        "        membrane_lipid: POPC\n",
        encoding="utf-8",
    )
    proj_cfg = ConfigRepository.load_project_config(project_yaml)
    gat1_cfg = proj_cfg.resolve_target("GAT1")
    assert gat1_cfg.md is not None
    assert gat1_cfg.docking is not None
    assert gat1_cfg.md.membrane is True
    dock_hash = compute_param_hash(gat1_cfg.docking)
    dock_json = json.dumps(gat1_cfg.docking.model_dump(mode="json"), sort_keys=True)

    lig_sdf, rec_pdb, na_pdb = _seed_raw_files(tmp_path / "user_downloads")
    mol = read_first_sdf_mol(lig_sdf, sanitize=True)
    chem_identity = get_microstate_identity(mol)
    inchikey = chem_identity[0]

    (tmp_path / "shared_store").mkdir(exist_ok=True)
    store = NfsArtifactStore(tmp_path / "shared_store")
    rec_ref = store.put_file("receptors/GAT1/7SK2.pdb", rec_pdb)
    lig_ref = store.put_file(f"substances/{inchikey[:2].lower()}/gaba.sdf", lig_sdf)
    na_ref = store.put_file("cofactors/GAT1/na1.pdb", na_pdb)

    engine, factory = init_project_db(tmp_path / "sbdd_state.db", create_if_missing=True)
    try:
        with session_scope(factory) as s:
            expected_key, expected_sha = _persist_and_verify_db(
                s,
                dock_hash=dock_hash,
                dock_json=dock_json,
                membrane=gat1_cfg.md.membrane,
                rec_ref=rec_ref,
                lig_ref=lig_ref,
                na_ref=na_ref,
                chem_identity=chem_identity,
            )

        staged_lig = tmp_path / "slurm_tmpdir" / "in" / "gaba.sdf"
        staged_ref = store.get_file(expected_key, staged_lig, expected_sha256=expected_sha)
        assert staged_ref.sha256 == expected_sha
        assert staged_lig.read_bytes() == lig_sdf.read_bytes()
    finally:
        engine.dispose()
