"""Combat-grade unit tests for gaff2, openff_param, param worker/adapter, param_service, and doctor."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Final

from pydantic import BaseModel, ValidationError
import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom

from sbdd.cli.doctor import collect_doctor_checks
from sbdd.cli.main import build_parser
from sbdd.config import PipelineConfig, SlurmClusterConfig, StorageConfig, ToolRuntimeConfig
from sbdd.db import (
    MdSystem,
    ReceptorFrame,
    StructuralPose,
    Substance,
    SubstanceState,
    Target,
    init_project_db,
    register_artifact,
    session_scope,
)
from sbdd.domain.chem.constants import AMBER_RESERVED_TYPES_LOWER
from sbdd.domain.chem.sdf import write_v2000_sdf
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.param import (
    LIGAND_PARAM_ENGINE_NAME,
    LigandParamAdapter,
    LigandParamTaskConfig,
    register_param_adapters,
    validate_param_combination,
)
from sbdd.engines.param.adapters import resources_for_param_config
from sbdd.engines.param.gaff2 import _sync_mol2_atom_names_to_pdb
from sbdd.engines.param.openff_param import (
    allocate_atom_types,
    load_external_crg_charges,
)
from sbdd.engines.param import worker as param_worker
from sbdd.orchestration.runner import resolve_binary
from sbdd.orchestration.contracts import CommandSpec, ResourceSpec, StageName
from sbdd.orchestration.import_service import init_project
from sbdd.orchestration.param_service import (
    compute_param_scientific_hash,
    COFACTOR_ATOM_TYPE_PREFIXES,
    PRIMARY_LIGAND_PREFIX,
    assign_atom_type_prefix,
    resolve_cofactor_state_order,
    run_param,
)
from sbdd.orchestration.registry import EngineAdapter, EngineRegistry
from sbdd.orchestration.runner import ProcessResult, ProcessRunner
from sbdd.storage import NfsArtifactStore

_PRIMARY_ALLOC_COUNT: Final[int] = 120
_COFACTOR_ALLOC_COUNT: Final[int] = 40
_OVERFLOW_ATOM_COUNT: Final[int] = 999
_RESP_NPROCS: Final[int] = 8
_RESP_MAXCORE_MB: Final[int] = 2000
_EXPECTED_RESP_MEM_GB: Final[int] = 19
_FAST_CPUS: Final[int] = 4
_FAST_MEM_GB: Final[int] = 8
_CRG_COUNT: Final[int] = 3
_EXPECTED_TWO_STATES: Final[int] = 2


def _build_3d_mol(smiles: str) -> Chem.Mol:
    base = Chem.MolFromSmiles(smiles)
    if base is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol = Chem.AddHs(base)
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = 42
    rc = rdDistGeom.EmbedMolecule(mol, params)
    if rc != 0:
        raise RuntimeError(f"ETKDGv3 failed for {smiles}")
    return mol


@pytest.mark.parametrize(
    ("prefix", "n_atoms"),
    [
        ("1", _PRIMARY_ALLOC_COUNT),
        ("6", _COFACTOR_ALLOC_COUNT),
        ("8", _COFACTOR_ALLOC_COUNT),
        ("0", _COFACTOR_ALLOC_COUNT),
        ("Q", _COFACTOR_ALLOC_COUNT),
        ("U", _COFACTOR_ALLOC_COUNT),
        ("Y", _COFACTOR_ALLOC_COUNT),
    ],
)
def test_allocate_atom_types_collision_free(prefix: str, n_atoms: int) -> None:
    """Allocated 2-char types are unique, uppercase-initial, and disjoint from AMBER reserved types."""
    types = allocate_atom_types(n_atoms, prefix)
    assert len(types) == n_atoms
    assert len(set(types)) == n_atoms
    for tok in types:
        assert tok.lower() not in AMBER_RESERVED_TYPES_LOWER
        assert not tok[0].islower()


def test_allocate_atom_types_rejects_invalid_prefix_and_overflow() -> None:
    """Fails fast on unsafe prefix or capacity overflow."""
    with pytest.raises(ValueError, match="Invalid starting prefix"):
        allocate_atom_types(5, "a")
    with pytest.raises(OverflowError, match="exceeds collision-free slot capacity"):
        allocate_atom_types(_OVERFLOW_ATOM_COUNT, "Y")


def test_load_external_crg_charges_roundtrip_and_errors(tmp_path: Path) -> None:
    """Loads float vector cleanly and rejects missing/mismatched charge files."""
    crg = tmp_path / "lig.crg"
    crg.write_text("  -0.500000\n   0.250000\n   0.250000\n", encoding="utf-8")
    vals = load_external_crg_charges(crg, _CRG_COUNT)
    assert vals == pytest.approx([-0.5, 0.25, 0.25])

    with pytest.raises(ValueError, match="Charge count mismatch"):
        load_external_crg_charges(crg, _CRG_COUNT + 1)
    with pytest.raises(FileNotFoundError, match="not found or empty"):
        load_external_crg_charges(tmp_path / "missing.crg", _CRG_COUNT)


def test_sync_mol2_atom_names_to_pdb_and_fail_fast(tmp_path: Path) -> None:
    """Synchronizes halogen casing (CL1 -> Cl1) and rejects element/count mismatches."""
    mol = _build_3d_mol("ClC")
    mol2 = tmp_path / "lig.mol2"
    mol2.write_text(
        "@<TRIPOS>MOLECULE\nLIG\n5 4 1 0 0\nSMALL\nUSER_CHARGES\n\n"
        "@<TRIPOS>ATOM\n"
        "      1 Cl1          0.0000     0.0000     0.0000 cl       1 LIG   -0.100000\n"
        "      2 C1           1.7000     0.0000     0.0000 c3       1 LIG    0.100000\n"
        "      3 H1           2.1000     0.9000     0.0000 h1       1 LIG    0.000000\n"
        "      4 H2           2.1000    -0.9000     0.0000 h1       1 LIG    0.000000\n"
        "      5 H3           2.1000     0.0000     0.9000 h1       1 LIG    0.000000\n"
        "@<TRIPOS>BOND\n",
        encoding="utf-8",
    )
    _sync_mol2_atom_names_to_pdb(mol2, mol)
    synced_text = mol2.read_text(encoding="utf-8")
    assert "CL1" in synced_text
    assert "Cl1" not in synced_text

    bad_elem = tmp_path / "bad_elem.mol2"
    bad_elem.write_text(
        "@<TRIPOS>ATOM\n"
        "      1 N1           0.0000     0.0000     0.0000 n3       1 LIG   -0.100000\n"
        "      2 C1           1.7000     0.0000     0.0000 c3       1 LIG    0.100000\n"
        "      3 H1           2.1000     0.9000     0.0000 h1       1 LIG    0.000000\n"
        "      4 H2           2.1000    -0.9000     0.0000 h1       1 LIG    0.000000\n"
        "      5 H3           2.1000     0.0000     0.9000 h1       1 LIG    0.000000\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Element mismatch"):
        _sync_mol2_atom_names_to_pdb(bad_elem, mol)


@pytest.mark.parametrize(
    ("ff", "method", "valid"),
    [
        ("openff-2.3.0", "resp", True),
        ("openff-2.3.0", "ashgc", True),
        ("openff-2.3.0", "bcc", True),
        ("openff-2.2.1", "resp", True),
        ("gaff2", "resp", True),
        ("gaff2", "bcc", True),
        ("gaff", "bcc", True),
        ("gaff2", "ashgc", False),
        ("gaff", "ashgc", False),
        ("charmm36", "resp", False),
        ("openff-2.3.0", "mmff94", False),
    ],
)
def test_validate_param_combination(ff: str, method: str, valid: bool) -> None:
    """Enforces exact legacy forcefield/charge_method compatibility matrix."""
    if valid:
        assert validate_param_combination(ff, method) == (ff, method)
    else:
        with pytest.raises(ValueError, match="Unsupported"):
            validate_param_combination(ff, method)


def test_ligand_param_adapter_resources_command_and_outputs(tmp_path: Path) -> None:
    """Verifies CPU-only resources, command construction, and output collection."""
    adapter = LigandParamAdapter(
        orca_bin="/opt/containers/bin/orca", python_bin="/usr/bin/python3"
    )
    resp_cfg = LigandParamTaskConfig(
        state_hash="abcd1234",
        mol_id="RYZ_abcd1234",
        res_name="RYZ",
        formal_charge=0,
        forcefield="openff-2.3.0",
        charge_method="resp",
        atom_type_prefix="1",
        orca_nprocs=_RESP_NPROCS,
        orca_maxcore_mb=_RESP_MAXCORE_MB,
    )
    resp_res = resources_for_param_config(resp_cfg)
    assert resp_res.gpus == 0
    assert resp_res.cpus == _RESP_NPROCS
    assert resp_res.mem_gb == _EXPECTED_RESP_MEM_GB

    fast_cfg = LigandParamTaskConfig(
        state_hash="abcd1234",
        mol_id="RYZ_abcd1234",
        res_name="RYZ",
        formal_charge=0,
        forcefield="openff-2.3.0",
        charge_method="ashgc",
    )
    fast_res = resources_for_param_config(fast_cfg)
    assert fast_res.gpus == 0
    assert fast_res.cpus == _FAST_CPUS
    assert fast_res.mem_gb == _FAST_MEM_GB

    cmd = adapter.build_command(
        {"ligand_sdf": tmp_path / "in.sdf"},
        tmp_path,
        resp_cfg,
    )
    assert cmd.argv[0] == "/usr/bin/python3"
    assert "sbdd.engines.param.worker" in cmd.argv
    assert "--orca_bin" in cmd.argv
    assert cmd.resources.gpus == 0
    assert cmd.resources.cpus == _RESP_NPROCS

    with pytest.raises(ValidationError):
        LigandParamTaskConfig(
            state_hash="abcd1234",
            mol_id="RYZ_abcd1234",
            res_name="RYZ",
            formal_charge=0,
            forcefield="gaff2",
            charge_method="ashgc",
        )

    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(OrchestrationError, match="failed to produce"):
        adapter.collect_outputs(work, "prefix")

    (work / "ligand.mol2").write_text("@<TRIPOS>MOLECULE\nRYZ\n", encoding="utf-8")
    (work / "ligand.frcmod").write_text("Remark: test\nMASS\n", encoding="utf-8")
    (work / "param_meta.json").write_text(
        json.dumps(
            {
                "state_hash": "abcd1234",
                "forcefield": "openff-2.3.0",
                "charge_method": "resp",
                "atom_type_prefix": "1",
                "formal_charge": 0,
                "elapsed_s": 1.25,
            }
        ),
        encoding="utf-8",
    )
    outputs, metrics = adapter.collect_outputs(work, "prefix")
    assert set(outputs.keys()) == {"mol2", "frcmod", "param_meta"}
    assert metrics["state_hash"] == "abcd1234"


def test_assign_atom_type_prefix_and_overflow() -> None:
    """Assigns '1' to active ligands and deterministic disjoint slots to organic cofactors."""
    cof_order = (10, 20, 30, 40, 50, 60, 70)
    assert assign_atom_type_prefix(999, cof_order) == PRIMARY_LIGAND_PREFIX
    for idx, expected in enumerate(COFACTOR_ATOM_TYPE_PREFIXES):
        assert assign_atom_type_prefix(cof_order[idx], cof_order) == expected
    with pytest.raises(OverflowError, match="maximum concurrent cofactors"):
        assign_atom_type_prefix(70, cof_order)


class _FakeParamAdapter(EngineAdapter):
    """Deterministic in-sandbox EngineAdapter writing valid mol2/frcmod/meta without ORCA."""

    @property
    def stage(self) -> StageName:
        return "param"

    @property
    def engine_name(self) -> str:
        return LIGAND_PARAM_ENGINE_NAME

    def config_schema(self) -> type[BaseModel]:
        return LigandParamTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(cpus=2, gpus=0, mem_gb=4, walltime_minutes=30)

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del staged_inputs, work_dir
        cfg = LigandParamTaskConfig.model_validate(config.model_dump())
        meta_json = json.dumps(
            {
                "state_hash": cfg.state_hash,
                "forcefield": cfg.forcefield,
                "charge_method": cfg.charge_method,
                "atom_type_prefix": cfg.atom_type_prefix,
                "formal_charge": cfg.formal_charge,
                "elapsed_s": 0.1,
            }
        )
        script = (
            "from pathlib import Path; "
            f"Path({cfg.out_mol2!r}).write_text('@<TRIPOS>MOLECULE\\nLIG\\n', encoding='utf-8'); "
            f"Path({cfg.out_frcmod!r}).write_text('Remark: fake\\nMASS\\n', encoding='utf-8'); "
            f"Path({cfg.out_meta!r}).write_text({meta_json!r}, encoding='utf-8')"
        )
        return CommandSpec(
            argv=(sys.executable, "-c", script),
            timeout_seconds=60,
            resources=self.default_resources(),
        )

    def collect_outputs(
        self, work_dir: Path, output_prefix: str
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        return LigandParamAdapter().collect_outputs(work_dir, output_prefix)


def _seed_param_project(tmp_path: Path) -> tuple[Path, NfsArtifactStore, PipelineConfig]:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    init_project(proj_dir, project_id="test_param")
    store_root = tmp_path / "store"
    store_root.mkdir()
    store = NfsArtifactStore(root_dir=store_root)
    pipeline_cfg = PipelineConfig(
        cluster_name="test",
        storage=StorageConfig(backend="nfs", nfs_root=store_root),
        slurm=SlurmClusterConfig(partition="main"),
        tools=ToolRuntimeConfig(),
    )

    lig_sdf = tmp_path / "lig.sdf"
    write_v2000_sdf(lig_sdf, [_build_3d_mol("CCO")])
    lig_ref = store.put_file("substances/IK_LIG/states/st_lig01/lig.sdf", lig_sdf)
    cof_ref = store.put_file("substances/IK_COF/states/st_cof01/cof.sdf", lig_sdf)

    engine, factory = init_project_db(proj_dir / "sbdd_state.db", create_if_missing=False)
    try:
        with session_scope(factory) as session:
            register_artifact(session, lig_ref, kind="sdf")
            register_artifact(session, cof_ref, kind="sdf")
            tgt = Target(name="T1")
            session.add(tgt)
            session.flush()
            frame = ReceptorFrame(target_id=tgt.id, name="T1_f1", source_type="crystal", artifact_key=lig_ref.key)
            session.add(frame)
            session.flush()

            sub_lig = Substance(
                inchikey="IK_LIG",
                smiles="CCO",
                name="RYZ",
                res_name="RYZ",
                substance_type="ligand",
            )
            sub_cof = Substance(
                inchikey="IK_COF",
                smiles="CCO",
                name="ATP",
                res_name="ATP",
                substance_type="cofactor",
            )
            session.add_all([sub_lig, sub_cof])
            session.flush()

            st_lig = SubstanceState(
                substance_id=sub_lig.id,
                state_hash="st_lig01",
                isomeric_smiles="CCO",
                formal_charge=0,
                sdf_artifact_key=lig_ref.key,
            )
            st_cof = SubstanceState(
                substance_id=sub_cof.id,
                state_hash="st_cof01",
                isomeric_smiles="CCO",
                formal_charge=-4,
                sdf_artifact_key=cof_ref.key,
            )
            session.add_all([st_lig, st_cof])
            session.flush()

            cof_pose = StructuralPose(
                substance_state_id=st_cof.id,
                receptor_frame_id=frame.id,
                name="T1_f1_ATP",
                role="cofactor",
                res_name="ATP",
                chain_id="A",
                resnum=501,
                artifact_key=cof_ref.key,
            )
            session.add(cof_pose)
            session.flush()

            md_sys = MdSystem(
                target_id=tgt.id,
                receptor_frame_id=frame.id,
                ligand_state_id=st_lig.id,
                name="T1_f1_RYZ",
            )
            md_sys.cofactors.append(cof_pose)
            session.add(md_sys)
            session.flush()

            assert resolve_cofactor_state_order(session) == (st_cof.id,)
    finally:
        engine.dispose()
    return proj_dir, store, pipeline_cfg


def test_run_param_local_cache_reconcile_and_cofactor_prefixes(tmp_path: Path) -> None:
    """End-to-end 3NF SubstanceState parametrization, cofactor prefixing, cache hit, and reparametrize."""
    proj_dir, store, pipeline_cfg = _seed_param_project(tmp_path)
    reg = EngineRegistry()
    reg.register(_FakeParamAdapter())

    dry = run_param(
        proj_dir,
        store,
        pipeline_cfg,
        system="T1_f1_RYZ",
        dry_run=True,
        registry=reg,
    )
    assert dry.execution_mode == "dry_run"
    assert dry.missing_states == _EXPECTED_TWO_STATES
    assert dry.cached_states == 0

    first = run_param(
        proj_dir,
        store,
        pipeline_cfg,
        system="T1_f1_RYZ",
        local=True,
        registry=reg,
        scratch_root=tmp_path / "scratch",
    )
    assert first.execution_mode == "local"
    assert first.reconciled_states == _EXPECTED_TWO_STATES
    assert first.manifest_path is not None

    manifest_data = json.loads(first.manifest_path.read_text(encoding="utf-8"))
    prefixes = {t["state_hash"]: t["atom_type_prefix"] for t in manifest_data["tasks"]}
    assert prefixes == {"st_lig01": "1", "st_cof01": "6"}

    second = run_param(
        proj_dir,
        store,
        pipeline_cfg,
        system="T1_f1_RYZ",
        local=True,
        registry=reg,
    )
    assert second.execution_mode == "cache_hit"
    assert second.cached_states == _EXPECTED_TWO_STATES
    assert second.missing_states == 0

    reparam = run_param(
        proj_dir,
        store,
        pipeline_cfg,
        state="st_lig01",
        forcefield="gaff2",
        charge_method="bcc",
        reparametrize=True,
        local=True,
        registry=reg,
        scratch_root=tmp_path / "scratch",
    )
    assert reparam.execution_mode == "local"
    assert reparam.reconciled_states == 1


def test_doctor_includes_orca_bin_and_cli_parses_param(tmp_path: Path) -> None:
    """Verifies `tool:orca_bin` in doctor checks, adapter registration, and `sbdd param` CLI."""
    reg = EngineRegistry()
    register_param_adapters(reg)
    assert (
        reg.get("param", LIGAND_PARAM_ENGINE_NAME).engine_name
        == LIGAND_PARAM_ENGINE_NAME
    )

    cfg_path = tmp_path / "pipeline.yaml"
    store_root = tmp_path / "store"
    store_root.mkdir()
    cfg_path.write_text(
        "schema_version: 2\n"
        "cluster_name: test\n"
        "storage:\n"
        "  backend: nfs\n"
        f"  nfs_root: {store_root}\n"
        "slurm:\n"
        "  partition: main\n"
        "tools:\n"
        f"  orca_bin: {sys.executable}\n",
        encoding="utf-8",
    )
    checks = collect_doctor_checks(config_path=cfg_path, project_dir=tmp_path)
    orca_checks = [c for c in checks if c.name == "tool:orca_bin"]
    assert len(orca_checks) == 1
    assert orca_checks[0].passed is True

    parser = build_parser()
    parsed = parser.parse_args(
        [
            "param",
            "--system",
            "SYS1",
            "--forcefield",
            "gaff2",
            "--charge-method",
            "bcc",
            "--local",
        ]
    )
    assert parsed.subcommand == "param"
    assert parsed.system == "SYS1"
    assert parsed.forcefield == "gaff2"
    assert parsed.charge_method == "bcc"
    assert parsed.local is True


def test_param_preflight_rejects_missing_hydrogens_for_ashgc_and_skips_ion_ligand(
    tmp_path: Path,
) -> None:
    """Verifies pre-flight H check runs before dispatch (even for ashgc) and ion ligands are skipped."""
    proj_dir, store, pipeline_cfg = _seed_param_project(tmp_path)
    reg = EngineRegistry()
    reg.register(_FakeParamAdapter())

    no_h_mol = Chem.RemoveHs(_build_3d_mol("CCO"))
    no_h_sdf = tmp_path / "no_h.sdf"
    write_v2000_sdf(no_h_sdf, [no_h_mol])
    no_h_ref = store.put_file("substances/IK_NOH/states/st_noh01/no_h.sdf", no_h_sdf)

    engine, factory = init_project_db(
        proj_dir / "sbdd_state.db", create_if_missing=False
    )
    try:
        with session_scope(factory) as session:
            register_artifact(session, no_h_ref, kind="sdf")
            sub_noh = Substance(
                inchikey="IK_NOH",
                smiles="CCO",
                name="NOH",
                res_name="NOH",
                substance_type="ligand",
            )
            sub_ion = Substance(
                inchikey="IK_ION",
                smiles="[Mg+2]",
                name="MG2",
                res_name="MG",
                substance_type="ion",
            )
            session.add_all([sub_noh, sub_ion])
            session.flush()
            st_noh = SubstanceState(
                substance_id=sub_noh.id,
                state_hash="st_noh01",
                isomeric_smiles="CCO",
                formal_charge=0,
                sdf_artifact_key=no_h_ref.key,
            )
            st_ion = SubstanceState(
                substance_id=sub_ion.id,
                state_hash="st_ion01",
                isomeric_smiles="[Mg+2]",
                formal_charge=2,
                sdf_artifact_key=no_h_ref.key,
            )
            session.add_all([st_noh, st_ion])
            session.flush()
            tgt = session.query(Target).first()
            frame = session.query(ReceptorFrame).first()
            assert tgt is not None
            assert frame is not None
            ion_sys = MdSystem(
                target_id=tgt.id,
                receptor_frame_id=frame.id,
                ligand_state_id=st_ion.id,
                name="T1_f1_MG",
            )
            session.add(ion_sys)
    finally:
        engine.dispose()

    ion_res = run_param(
        proj_dir,
        store,
        pipeline_cfg,
        system="T1_f1_MG",
        dry_run=True,
        registry=reg,
    )
    assert ion_res.execution_mode == "cache_hit"
    assert ion_res.total_states == 0

    with pytest.raises(ValueError, match="lacks explicit hydrogens"):
        run_param(
            proj_dir,
            store,
            pipeline_cfg,
            state="st_noh01",
            forcefield="openff-2.3.0",
            charge_method="ashgc",
            local=True,
            registry=reg,
        )


def test_worker_sets_isolated_xdg_cache_for_openff_and_orca_prefers_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies isolated XDG_CACHE_HOME/HOME for OpenFF worker and container-first ORCA resolution."""

    container_dir = tmp_path / "containers_bin"
    container_dir.mkdir()
    container_orca = container_dir / "orca"
    container_orca.write_text("#!/bin/sh\n", encoding="utf-8")
    container_orca.chmod(0o755)

    path_dir = tmp_path / "path_bin"
    path_dir.mkdir()
    path_orca = path_dir / "orca"
    path_orca.write_text("#!/bin/sh\n", encoding="utf-8")
    path_orca.chmod(0o755)

    monkeypatch.setenv("PATH", str(path_dir))
    assert str(resolve_binary("orca", containers_bin_dir=container_dir, prefer_containers=True)) == str(container_orca.resolve())

    work_dir = tmp_path / "worker_run"
    work_dir.mkdir()
    in_sdf = work_dir / "in.sdf"
    write_v2000_sdf(in_sdf, [_build_3d_mol("CCO")])
    captured_envs: list[dict[str, str]] = []

    def _fake_run(
        self: ProcessRunner,
        command: CommandSpec,
        *,
        cwd: Path,
        stdin_text: str | None = None,
        base_env: dict[str, str] | None = None,
    ) -> ProcessResult:
        del self, cwd, stdin_text, base_env
        captured_envs.append(dict(command.env_overrides))
        (work_dir / "out.mol2").write_text("@<TRIPOS>MOLECULE\n", encoding="utf-8")
        (work_dir / "out.frcmod").write_text("Remark\n", encoding="utf-8")
        return ProcessResult(
            argv=command.argv,
            returncode=0,
            stdout="",
            stderr="",
            duration_seconds=0.01,
        )

    monkeypatch.setattr(ProcessRunner, "run", _fake_run)
    monkeypatch.chdir(work_dir)
    param_worker.main(
        [
            "--sdf",
            str(in_sdf),
            "--state_hash",
            "st_cache01",
            "--mol_id",
            "RYZ_st_cache01",
            "--res_name",
            "RYZ",
            "--charge",
            "0",
            "--forcefield",
            "openff-2.3.0",
            "--charge_method",
            "ashgc",
            "--prefix",
            "1",
            "--orca_nprocs",
            "4",
            "--orca_maxcore_mb",
            "2000",
            "--orca_bin",
            str(container_orca),
            "--bcc_scfconv",
            "1.d-10",
            "--bcc_grms_tol",
            "0.0005",
            "--out_mol2",
            str(work_dir / "out.mol2"),
            "--out_frcmod",
            str(work_dir / "out.frcmod"),
            "--out_meta",
            str(work_dir / "param_meta.json"),
        ]
    )
    assert (work_dir / ".cache" / "OPENFF_NAGL_MODELS").is_dir()
    assert captured_envs == [
        {
            "HOME": str(work_dir.resolve()),
            "XDG_CACHE_HOME": str((work_dir / ".cache").resolve()),
        }
    ]


def test_param_scientific_hash_ignores_hardware_fields() -> None:
    """Changing ORCA nprocs/maxcore must not alter param_hash; changing forcefield must."""
    cfg_a = LigandParamTaskConfig(
        state_hash="a" * 64,
        mol_id="LIG1",
        res_name="LIG",
        formal_charge=0,
        forcefield="openff-2.3.0",
        charge_method="resp",
        atom_type_prefix="1",
        orca_nprocs=8,
        orca_maxcore_mb=2000,
    )
    cfg_b = cfg_a.model_copy(update={"orca_nprocs": 16, "orca_maxcore_mb": 4000})
    cfg_c = cfg_a.model_copy(update={"forcefield": "gaff2"})
    assert compute_param_scientific_hash(cfg_a) == compute_param_scientific_hash(cfg_b)
    assert compute_param_scientific_hash(cfg_a) != compute_param_scientific_hash(cfg_c)
