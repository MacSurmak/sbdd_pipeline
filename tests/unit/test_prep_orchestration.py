"""Combat-grade tests for Commit 3.4: full multi-step sbdd prep DAG, adapters, and 3NF reconcile."""

from __future__ import annotations

import stat
import sys
from pathlib import Path
from typing import Final

import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom
from sqlalchemy import select
from sqlalchemy.orm import joinedload, selectinload

from sbdd.cli.main import dispatch
from sbdd.config import (
    ConfigRepository,
    PipelineConfig,
    SlurmClusterConfig,
    StorageConfig,
    ToolRuntimeConfig,
)
from sbdd.db import (
    EpikRun,
    EpikRunState,
    MdSystem,
    ReceptorFrame,
    StructuralPose,
    Substance,
    SubstanceState,
    init_project_db,
    register_artifact,
    session_scope,
)
from sbdd.domain.chem.sdf import write_v2000_sdf
from sbdd.engines.prep.adapters import (
    EpikStatesAdapter,
    EpikStatesTaskConfig,
    LigPrepAdapter,
    LigPrepTaskConfig,
    PpmImmersAdapter,
    PpmImmersTaskConfig,
    PrepWizardAdapter,
    PrepWizardTaskConfig,
    PrimeMmgbsaAdapter,
    PrimeMmgbsaTaskConfig,
    TransferHeterogensAdapter,
    TransferHeterogensTaskConfig,
    register_prep_adapters,
)
from sbdd.orchestration import (
    EngineRegistry,
    EpikStateEntry,
    SlurmEngine,
    filter_states_by_population,
    format_branch_tag,
    import_ligands,
    import_receptor,
    init_project,
    parse_prime_prep_csv,
    reconcile_prep_manifest,
    run_prep,
)
from sbdd.storage import NfsArtifactStore

_EXPECTED_BRANCH_COUNT: Final[int] = 2
_EXPECTED_PRIME_DG: Final[float] = -42.5
_EXPECTED_EPIK_PENALTY_QM1: Final[float] = 0.65
_EXPECTED_TOTAL_DG_QM1: Final[float] = -41.85
_EXPECTED_MEMBRANE_DAG_JOBS: Final[int] = 9
_EXPECTED_MIXED_RECORDS: Final[int] = 2


def _write_3d_sdf(path: Path, smiles: str, title: str) -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    rdDistGeom.EmbedMolecule(mol, rdDistGeom.ETKDGv3())
    mol.SetProp("_Name", title)
    write_v2000_sdf(path, [mol])


def _write_holo_pdb(path: Path) -> None:
    lines = [
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C",
        "ATOM      2  CA  GLY A   2       3.800   0.000   0.000  1.00 20.00           C",
        "HETATM    3  C1  LIG A 301       5.000   1.000   0.000  1.00 20.00           C",
        "HETATM    4  NA  NA  A 501       8.000   0.000   0.000  1.00 20.00          NA",
        "END",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_fake_schrodinger_script(path: Path, *, drift_pose: bool = False) -> Path:
    """Writes an executable fake Schrödinger runner exercising real file/JSON/TSV contracts."""
    script = f"""#!{sys.executable}
import json
from pathlib import Path
import sys
sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
from rdkit import Chem
from rdkit.Chem import rdDistGeom
from sbdd.domain.chem.identity import get_microstate_identity
from sbdd.domain.chem.sdf import write_v2000_sdf

def _mk_sdf(dest: Path, smiles: str, title: str, penalty: float = 0.0) -> tuple[str, int, str]:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = 42
    rdDistGeom.EmbedMolecule(mol, params)
    mol.SetProp("_Name", title)
    mol.SetProp("r_epik_State_Penalty", f"{{penalty:.4f}}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_v2000_sdf(dest, [mol])
    _, _, _, shash, iso_smi, fq = get_microstate_identity(dest)
    return shash, fq, iso_smi

argv = sys.argv[1:]
if argv[:2] == ["run", "python3"]:
    argv = argv[2:]
script_name = Path(argv[0]).name
rest = argv[1:]

def _flag(name: str, default: str = "") -> str:
    if name in rest:
        return rest[rest.index(name) + 1]
    return default

if script_name == "epik_states.py":
    spec = json.loads(Path(_flag("--spec_json")).read_text(encoding="utf-8"))
    ik = spec["inchikey"]
    res = spec["res_name"]
    outdir = Path(_flag("--outdir")).resolve()
    lines = []
    for smi, pen, pop in (("CC(=O)O", 0.0, 75.0), ("CC(=O)[O-]", 0.65, 25.0)):
        tmp = Path(f"_tmp_{{pop}}.sdf")
        shash, fq, iso_smi = _mk_sdf(tmp, smi, res, pen)
        rel = Path("substances") / ik / "states" / shash / f"{{res}}_state.sdf"
        rel.parent.mkdir(parents=True, exist_ok=True)
        rel.write_bytes(tmp.read_bytes())
        tmp.unlink()
        lines.append(f"{{ik}}\\t{{shash}}\\t{{fq}}\\t{{pen:.4f}}\\t{{pop:.2f}}\\t{{iso_smi}}\\t{{outdir / rel}}")
    Path(_flag("--out_receipt", "epik_states_receipt.tsv")).write_text("\\n".join(lines) + "\\n", encoding="utf-8")

elif script_name == "prepwizard.py":
    sub = rest[0]
    if sub == "extract_complex":
        Path(_flag("--out_complex_mae")).write_text("COMPLEX_MAE\\n", encoding="utf-8")
        pp = _flag("--out_pure_protein")
        if pp:
            Path(pp).write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\\nEND\\n", encoding="utf-8")
    elif sub == "orient_complex":
        Path(_flag("--out_complex_mae")).write_text("ORIENTED_COMPLEX_MAE\\n", encoding="utf-8")
    elif sub == "extract_heterogens":
        poses = json.loads(Path(_flag("--poses_spec_json")).read_text(encoding="utf-8"))
        out_dir = Path(_flag("--out_dir"))
        out_dir.mkdir(parents=True, exist_ok=True)
        for idx, item in enumerate(poses):
            if not item["is_ion"]:
                _mk_sdf(out_dir / f"raw_het_{{idx}}.sdf", "CC(=O)O", item["res_name"])
    elif sub == "prepwizard":
        poses = json.loads(Path(_flag("--poses_spec_json")).read_text(encoding="utf-8"))
        mapped_dir = Path(_flag("--mapped_dir"))
        records = []
        for idx, item in enumerate(poses):
            if not item["is_ion"]:
                mf = mapped_dir / f"mapped_het_{{idx}}.sdf"
                assert mf.is_file(), f"Missing mapped_het_{{idx}}.sdf in {{mapped_dir}}"
                records.append({{"idx": idx, "sdf_text": mf.read_text(encoding="utf-8")}})
        Path(_flag("--out_mae")).write_text(json.dumps(records), encoding="utf-8")
    elif sub == "apply_membrane":
        Path(_flag("--output")).write_text(Path(_flag("--input")).read_text(encoding="utf-8"), encoding="utf-8")
    elif sub == "split_prepared":
        poses = json.loads(Path(_flag("--poses_spec_json")).read_text(encoding="utf-8"))
        mapped_payload = json.loads(Path(_flag("--complex_mae")).read_text(encoding="utf-8"))
        by_idx = {{r["idx"]: r["sdf_text"] for r in mapped_payload}}
        Path(_flag("--out_receptor_mae")).write_text("PREP_REC_MAE\\n", encoding="utf-8")
        Path(_flag("--out_receptor_pdb")).write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\\nEND\\n", encoding="utf-8")
        holo_pv = _flag("--out_holo_pv")
        if holo_pv:
            Path(holo_pv).write_text("HOLO_PV_MAEGZ\\n", encoding="utf-8")
        manifest = []
        receipt_lines = []
        for idx, item in enumerate(poses):
            p_dir = Path("substances") / item["inchikey"] / "poses" / item["pose_name"]
            p_dir.mkdir(parents=True, exist_ok=True)
            out_sdf = p_dir / f"{{item['res_name']}}_pose.sdf"
            out_mae = p_dir / f"{{item['res_name']}}_pose.mae"
            if item["is_ion"]:
                _mk_sdf(out_sdf, "[Na+]", item["res_name"])
                q_val = 1
            elif {drift_pose!r}:
                _mk_sdf(out_sdf, "CCO", item["res_name"])
                q_val = 0
            else:
                out_sdf.write_text(by_idx[idx], encoding="utf-8")
                _, _, _, _, _, q_val = get_microstate_identity(out_sdf)
            out_mae.write_text("POSE_MAE\\n", encoding="utf-8")
            manifest.append({{
                "pose_name": item["pose_name"],
                "res_name": item["res_name"],
                "inchikey": item["inchikey"],
                "charge": q_val,
                "sdf": str(out_sdf),
                "mae": str(out_mae),
                "is_ligand": item["is_ligand"],
                "is_ion": item["is_ion"],
            }})
            receipt_lines.append(f"{{item['pose_name']}}\\t{{item['inchikey']}}\\t{{item['res_name']}}\\t{{q_val}}\\t{{out_sdf}}\\t{{out_mae}}")
        Path(_flag("--out_manifest")).write_text(json.dumps(manifest), encoding="utf-8")
        Path(_flag("--out_receipt")).write_text("\\n".join(receipt_lines) + "\\n", encoding="utf-8")

elif script_name == "prime_mmgbsa.py":
    jid = _flag("--job_id")
    Path(f"{{jid}}_mmgbsa-out.csv").write_text(
        "title,r_psp_MMGBSA_dG_Bind,r_psp_Lig_Strain_Energy\\npose,-42.50,1.25\\n",
        encoding="utf-8",
    )
    Path(f"{{jid}}_mmgbsa-out.maegz").write_text("PRIME_MAEGZ\\n", encoding="utf-8")

elif script_name == "ligprep.py":
    items = json.loads(Path(_flag("--spec_json")).read_text(encoding="utf-8"))
    outdir = Path(_flag("--outdir")).resolve()
    lines = []
    for item in items:
        ik = item["inchikey"]
        name = item["name"]
        rel_dir = Path("substances") / ik[:2] / ik
        rel_dir.mkdir(parents=True, exist_ok=True)
        out_mae = rel_dir / f"{{name}}_conformers.maegz"
        out_sdf = rel_dir / f"{{name}}_conformers.sdf"
        out_mae.write_text("LP_MAEGZ\\n", encoding="utf-8")
        _mk_sdf(out_sdf, "CC(=O)Oc1ccccc1C(=O)O", name, 0.0)
        lines.append(f"{{name}}\\t{{outdir / out_mae}}\\t{{outdir / out_sdf}}")
    Path(_flag("--out_receipt", "batch_prep_receipt.tsv")).write_text("\\n".join(lines) + "\\n", encoding="utf-8")
else:
    raise SystemExit(f"Unsupported fake script: {{script_name}}")
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_prep_adapters_match_real_worker_argparse_contracts(tmp_path: Path) -> None:
    """Verifies all 6 prep adapters emit exact CLI flags, outdir='.', and ../in mapped_dir."""
    assert LigPrepTaskConfig().outdir == "."
    assert EpikStatesTaskConfig().outdir == "."

    pw = PrepWizardAdapter(schrodinger_bin="/opt/containers/bin/schrodinger")
    staged_pw = {
        "complex_mae": Path("../in/complex.mae"),
        "poses_spec_json": Path("../in/poses_spec.json"),
        "mapped_het_0": Path("../in/mapped_het_0.sdf"),
    }
    cmd_pw = pw.build_command(
        staged_pw,
        tmp_path,
        PrepWizardTaskConfig(subcommand="prepwizard", cap_termini=True),
    )
    assert "--mapped_dir" in cmd_pw.argv
    assert cmd_pw.argv[cmd_pw.argv.index("--mapped_dir") + 1] == "../in"
    assert "--cap_termini" in cmd_pw.argv

    cmd_split = pw.build_command(
        {"complex_mae": Path("../in/final.mae"), "poses_spec_json": Path("../in/poses_spec.json")},
        tmp_path,
        PrepWizardTaskConfig(subcommand="split_prepared", out_holo_pv="holo_pv.maegz"),
    )
    assert "--out_holo_pv" in cmd_split.argv

    xfer = TransferHeterogensAdapter(python_bin=sys.executable)
    cmd_xfer = xfer.build_command(
        {
            "poses_spec_json": Path("../in/poses_spec.json"),
            "state_sdf_000": Path("../in/state_000.sdf"),
        },
        tmp_path,
        TransferHeterogensTaskConfig(),
    )
    assert "--raw_dir" in cmd_xfer.argv
    assert cmd_xfer.argv[cmd_xfer.argv.index("--raw_dir") + 1] == "../in"
    assert "--state_sdfs" in cmd_xfer.argv

    ppm = PpmImmersAdapter(immers_bin="/opt/containers/bin/immers", python_bin=sys.executable)
    cmd_ppm = ppm.build_command(
        {"pure_protein_pdb": Path("../in/pure_protein.pdb")},
        tmp_path,
        PpmImmersTaskConfig(membrane_chains="A,B"),
    )
    assert "--immers_bin" in cmd_ppm.argv
    assert "/opt/containers/bin/immers" in cmd_ppm.argv

    prm = PrimeMmgbsaAdapter(schrodinger_bin="/opt/containers/bin/schrodinger")
    cmd_prm = prm.build_command(
        {"holo_pv": Path("../in/holo_pv.maegz")},
        tmp_path,
        PrimeMmgbsaTaskConfig(membrane=True),
    )
    assert "prime_mmgbsa" in cmd_prm.argv
    assert "--membrane" in cmd_prm.argv

    lp = LigPrepAdapter(schrodinger_bin="/opt/containers/bin/schrodinger")
    cmd_lp = lp.build_command(
        {"spec_json": Path("../in/ligprep_spec.json"), "in_0000": Path("../in/a.sdf")},
        tmp_path,
        LigPrepTaskConfig(),
    )
    assert cmd_lp.argv[cmd_lp.argv.index("--outdir") + 1] == "."

    ep = EpikStatesAdapter(schrodinger_bin="/opt/containers/bin/schrodinger")
    cmd_ep = ep.build_command(
        {"spec_json": Path("../in/epik_spec.json")},
        tmp_path,
        EpikStatesTaskConfig(),
    )
    assert cmd_ep.argv[cmd_ep.argv.index("--outdir") + 1] == "."


def test_filter_states_by_population_and_format_branch_tag() -> None:
    """Verifies population filtering retains top state and branch tags disambiguate same-charge tautomers."""
    s1 = EpikStateEntry(1, "aaaa1111", 0, "k1", 0.0, 3.0, "L1")
    s2 = EpikStateEntry(2, "bbbb2222", 0, "k2", 0.5, 1.0, "L1")
    s3 = EpikStateEntry(3, "cccc3333", 1, "k3", 0.1, 80.0, "L2")
    s4 = EpikStateEntry(4, "dddd4444", -2, "k4", 2.0, 2.0, "L2")

    filtered = filter_states_by_population({10: [s1, s2], 20: [s3, s4]}, min_population_pct=5.0)
    assert [e.state_id for e in filtered[10]] == [1]
    assert [e.state_id for e in filtered[20]] == [3]

    assert format_branch_tag([("LIG", s1, [s1, s2])]) == "LIG_q0_aaaa"
    assert format_branch_tag([("LIG", s3, [s3, s4]), ("COF", s4, [s3, s4])]) == "LIG_qp1_COF_qm2"


def test_parse_prime_prep_csv_valid_and_fail_fast(tmp_path: Path) -> None:
    """Verifies Prime MM-GBSA CSV parser on finite values, NaN strain, and fail-fast errors."""
    ok_csv = tmp_path / "ok.csv"
    ok_csv.write_text(
        "title,r_psp_MMGBSA_dG_Bind,r_psp_Lig_Strain_Energy\nlig,-35.1234,NaN\n",
        encoding="utf-8",
    )
    assert parse_prime_prep_csv(ok_csv) == (-35.123, None)

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("title,r_psp_MMGBSA_dG_Bind\nlig,NaN\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="finite dG_Bind"):
        parse_prime_prep_csv(bad_csv)

    multi_csv = tmp_path / "multi.csv"
    multi_csv.write_text(
        "title,r_psp_MMGBSA_dG_Bind\na,-10.0\nb,-11.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Expected exactly 1"):
        parse_prime_prep_csv(multi_csv)


def test_run_prep_local_two_phase_branching_prime_and_ligprep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full end-to-end Phase 1 Epik + Phase 2 branched PrepWizard/real transfer_heterogens/Prime + LigPrep."""
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2]))
    proj_dir = tmp_path / "proj"
    (tmp_path / "store").mkdir(exist_ok=True)
    store = NfsArtifactStore(root_dir=tmp_path / "store")
    proj_dir.mkdir(exist_ok=True)
    init_project(proj_dir, project_id="prep_e2e")

    pdb_path = tmp_path / "rec.pdb"
    _write_holo_pdb(pdb_path)

    def _fake_extract(_rec: Path, spec_token: str, out_sdf: Path) -> None:
        if spec_token.endswith(":LIG"):
            _write_3d_sdf(out_sdf, "CC(=O)O", "LIG")
        else:
            _write_3d_sdf(out_sdf, "[Na+]", "NA")

    import_receptor(
        proj_dir,
        store,
        pdb_path=pdb_path,
        target_name="T1",
        frame_name="rec",
        ligand_resname="LIG",
        ion_resnames=["NA"],
        heterogen_extractor=_fake_extract,
    )

    smi_path = tmp_path / "screen.smi"
    smi_path.write_text("CC(=O)Oc1ccccc1C(=O)O aspirin\n", encoding="utf-8")
    import_ligands(proj_dir, store, input_path=smi_path, library_name="lib1")

    fake_schrod = _write_fake_schrodinger_script(tmp_path / "fake_schrod.py")
    pipeline_cfg = PipelineConfig(
        cluster_name="test",
        storage=StorageConfig(backend="nfs", nfs_root=tmp_path / "store"),
        slurm=SlurmClusterConfig(partition="main"),
        tools=ToolRuntimeConfig(schrodinger_bin=str(fake_schrod)),
    )
    registry = EngineRegistry()
    register_prep_adapters(
        registry,
        schrodinger_bin=str(fake_schrod),
        python_bin=sys.executable,
    )

    res = run_prep(
        proj_dir,
        pipeline_cfg,
        store,
        local=True,
        registry=registry,
        scratch_root=tmp_path / "scratch",
    )
    assert res.phase == "phase2_prep"
    assert res.mode == "local"
    assert res.reconciled_branches == _EXPECTED_BRANCH_COUNT
    assert res.reconciled_substances == _EXPECTED_BRANCH_COUNT
    assert len(res.summary_rows) == _EXPECTED_BRANCH_COUNT

    _, factory = init_project_db(proj_dir / "sbdd_state.db", create_if_missing=False)
    with session_scope(factory) as session:
        epik_runs = list(
            session.scalars(
                select(EpikRun).options(selectinload(EpikRun.run_states))
            ).all()
        )
        assert len(epik_runs) == 1
        assert len(epik_runs[0].run_states) == _EXPECTED_BRANCH_COUNT

        frames = sorted(session.scalars(select(ReceptorFrame)).all(), key=lambda f: f.name)
        assert [f.name for f in frames] == ["rec_LIG_q0", "rec_LIG_qm1"]
        assert all(f.state == "ready" and f.mae_artifact_key is not None for f in frames)

        systems = sorted(session.scalars(select(MdSystem)).all(), key=lambda s: s.name)
        assert len(systems) == _EXPECTED_BRANCH_COUNT
        by_name = {s.name: s for s in systems}
        assert by_name["rec_LIG_LIG_q0"].prime_mmgbsa_dg == _EXPECTED_PRIME_DG
        assert by_name["rec_LIG_LIG_q0"].epik_state_penalty == 0.0
        assert by_name["rec_LIG_LIG_q0"].prime_total_dg == _EXPECTED_PRIME_DG
        assert by_name["rec_LIG_LIG_qm1"].epik_state_penalty == _EXPECTED_EPIK_PENALTY_QM1
        assert by_name["rec_LIG_LIG_qm1"].prime_total_dg == _EXPECTED_TOTAL_DG_QM1

        aspirin = session.scalar(select(Substance).where(Substance.name == "aspirin"))
        assert aspirin is not None and aspirin.state == "ready"
        asp_states = list(
            session.scalars(
                select(SubstanceState).where(SubstanceState.substance_id == aspirin.id)
            ).all()
        )
        assert asp_states
        assert asp_states[0].mae_artifact_key is not None
        assert asp_states[0].mae_artifact_key.endswith(".maegz")
        assert asp_states[0].sdf_artifact_key is not None
        assert asp_states[0].sdf_artifact_key.endswith(".sdf")
        assert asp_states[0].mae_artifact_key != asp_states[0].sdf_artifact_key
        assert any(st.state == "ready" and st.mae_artifact_key is not None for st in asp_states)

    res2 = run_prep(
        proj_dir,
        pipeline_cfg,
        store,
        local=True,
        registry=registry,
        scratch_root=tmp_path / "scratch",
    )
    assert res2.phase == "up_to_date"


def test_reconcile_fails_fast_on_protonation_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies FATAL PROTONATION DRIFT if PrepWizard mutates a heterogen microstate."""
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2]))
    proj_dir = tmp_path / "proj_drift"
    (tmp_path / "store_drift").mkdir(exist_ok=True)
    store = NfsArtifactStore(root_dir=tmp_path / "store_drift")
    proj_dir.mkdir(exist_ok=True)
    init_project(proj_dir, project_id="drift_chk")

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

    fake_schrod = _write_fake_schrodinger_script(tmp_path / "fake_drift.py", drift_pose=True)
    pipeline_cfg = PipelineConfig(
        cluster_name="test",
        storage=StorageConfig(backend="nfs", nfs_root=tmp_path / "store_drift"),
        slurm=SlurmClusterConfig(partition="main"),
        tools=ToolRuntimeConfig(schrodinger_bin=str(fake_schrod)),
    )
    registry = EngineRegistry()
    register_prep_adapters(registry, schrodinger_bin=str(fake_schrod), python_bin=sys.executable)

    with pytest.raises(ValueError, match="FATAL PROTONATION DRIFT"):
        run_prep(
            proj_dir,
            pipeline_cfg,
            store,
            local=True,
            registry=registry,
            scratch_root=tmp_path / "scratch",
        )


def test_run_prep_slurm_membrane_dag_has_ppm_orient_and_apply_membrane_dependencies(
    tmp_path: Path,
) -> None:
    """Verifies membrane target submits full 9-step Slurm DAG with exact --dependency=afterok."""
    proj_dir = tmp_path / "proj_mem"
    (tmp_path / "store_mem").mkdir(exist_ok=True)
    store = NfsArtifactStore(root_dir=tmp_path / "store_mem")
    proj_dir.mkdir(exist_ok=True)
    init_project(proj_dir, project_id="mem_dag")

    pdb_path = tmp_path / "gat1.pdb"
    _write_holo_pdb(pdb_path)
    import_receptor(
        proj_dir,
        store,
        pdb_path=pdb_path,
        target_name="GAT1",
        frame_name="gat1_f1",
        membrane_preset="plasma_mammalian",
        membrane_chains="A",
        membrane_topo="in",
        ligand_resname="LIG",
        heterogen_extractor=lambda _r, _t, out: _write_3d_sdf(out, "CC(=O)O", "LIG"),
    )

    _, factory = init_project_db(proj_dir / "sbdd_state.db", create_if_missing=False)
    st_sdf = tmp_path / "epik_lig.sdf"
    _write_3d_sdf(st_sdf, "CC(=O)O", "LIG")
    st_ref = store.put_file("prep/epik/cached/lig_state.sdf", st_sdf)
    with session_scope(factory) as session:
        pose = session.scalar(
            select(StructuralPose)
            .options(
                joinedload(StructuralPose.substance_state).joinedload(
                    SubstanceState.substance
                )
            )
            .where(StructuralPose.role == "ligand")
        )
        assert pose is not None
        sub = pose.substance_state.substance
        sub.state = "ready"
        st = pose.substance_state
        st.state = "ready"
        st.sdf_artifact_key = st_ref.key
        register_artifact(session, st_ref, kind="epik_state_sdf")
        er = EpikRun(substance_id=sub.id, target_ph=7.4, ph_tolerance=1.0, max_states=16)
        session.add(er)
        session.flush()
        session.add(
            EpikRunState(
                epik_run_id=er.id,
                substance_state_id=st.id,
                state_penalty=0.0,
                population_pct=100.0,
            )
        )

    sbatch_log = tmp_path / "sbatch_calls.jsonl"
    fake_sbatch = tmp_path / "fake_sbatch.py"
    fake_sbatch.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"log_p = {str(sbatch_log)!r}\n"
        "lines = open(log_p).read().splitlines() if __import__('pathlib').Path(log_p).exists() else []\n"
        "jid = 1000 + len(lines) + 1\n"
        "with open(log_p, 'a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps({'jid': str(jid), 'argv': sys.argv[1:]}) + '\\n')\n"
        "print(f'{jid};cluster')\n",
        encoding="utf-8",
    )
    fake_sbatch.chmod(fake_sbatch.stat().st_mode | stat.S_IEXEC)

    pipeline_cfg = PipelineConfig(
        cluster_name="test",
        storage=StorageConfig(backend="nfs", nfs_root=tmp_path / "store_mem"),
        slurm=SlurmClusterConfig(partition="main"),
    )
    slurm_eng = SlurmEngine(cluster_config=pipeline_cfg.slurm, sbatch_bin=str(fake_sbatch))

    res = run_prep(
        proj_dir,
        pipeline_cfg,
        store,
        local=False,
        slurm_engine=slurm_eng,
    )
    assert res.phase == "phase2_prep"
    assert res.mode == "slurm"
    assert pipeline_cfg.storage.nfs_root is not None
    assert res.slurm_log_dir == pipeline_cfg.storage.nfs_root / "_runs" / "mem_dag" / "prep" / "logs"
    assert len(res.submitted_jobs) == _EXPECTED_MEMBRANE_DAG_JOBS
    assert [s.task_id for s in res.submitted_jobs] == [
        "ext_gat1_f1",
        "ppm_gat1_f1",
        "ori_gat1_f1",
        "het_gat1_f1",
        "xfer_gat1_f1",
        "pw_gat1_f1",
        "mem_gat1_f1",
        "spl_gat1_f1",
        "prm_gat1_f1",
    ]
    assert res.submitted_jobs[2].dependency_job_ids == ("1001", "1002")
    assert res.submitted_jobs[6].dependency_job_ids == ("1006",)

    rec_pending = reconcile_prep_manifest(proj_dir, store)
    assert "spl_gat1_f1" in rec_pending.pending_tasks


def test_commit33_audit_fixes_source_type_and_bad_valence_sdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies --source-type CLI flag and resilient SDF bad-valence counting."""
    proj_dir = tmp_path / "proj_fix"
    store_dir = tmp_path / "store_fix"
    store_dir.mkdir(exist_ok=True)
    pipe_cfg = tmp_path / "pipeline.yaml"
    pipe_cfg.write_text(
        f"schema_version: 2\ncluster_name: test\nstorage:\n  backend: nfs\n  nfs_root: {store_dir}\nslurm:\n  partition: main\n",
        encoding="utf-8",
    )
    proj_dir.mkdir(exist_ok=True)
    assert dispatch(["init", str(proj_dir)]) == 0
    monkeypatch.chdir(proj_dir)
    pdb_p = tmp_path / "af3_model.pdb"
    pdb_p.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
        "ATOM      2  CA  GLY A   2       3.800   0.000   0.000  1.00 20.00           C\nEND\n",
        encoding="utf-8",
    )
    assert (
        dispatch(
            [
                "add",
                "receptor",
                str(pdb_p),
                "--target",
                "RYR2",
                "--source-type",
                "af3",
                "--membrane",
                "none",
                "--config",
                str(pipe_cfg),
            ]
        )
        == 0
    )
    _, factory = init_project_db(proj_dir / "sbdd_state.db", create_if_missing=False)
    with session_scope(factory) as session:
        fr = session.scalar(select(ReceptorFrame))
        assert fr is not None and fr.source_type == "af3"

    good_sdf = tmp_path / "good.sdf"
    _write_3d_sdf(good_sdf, "CCO", "ethanol")
    bad_block = (
        "bad_carbon\n"
        "  RDKit          2D\n\n"
        "  6  5  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    1.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "   -1.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    0.0000    1.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    0.0000   -1.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    0.5000    0.5000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0\n"
        "  1  3  1  0\n"
        "  1  4  1  0\n"
        "  1  5  1  0\n"
        "  1  6  1  0\n"
        "M  END\n$$$$\n"
    )
    mixed_sdf = tmp_path / "mixed.sdf"
    mixed_sdf.write_text(good_sdf.read_text(encoding="utf-8") + bad_block, encoding="utf-8")

    store = NfsArtifactStore(root_dir=store_dir)
    lib_res = import_ligands(proj_dir, store, input_path=mixed_sdf, library_name="mixed_lib")
    assert lib_res.total_records == _EXPECTED_MIXED_RECORDS
    assert lib_res.unique_substances == 1
    assert lib_res.failed_records == 1
    assert ConfigRepository.load_pipeline_config(path=pipe_cfg).tools.schrodinger_bin.endswith("schrodinger")
