"""Combat-grade unit tests for Config v2, membrane presets, DB overrides, and CLI."""

from pathlib import Path
from typing import Final, Literal

import pytest
import yaml
from pydantic import ValidationError

from sbdd.cli.main import dispatch
from sbdd.config import (
    GMX_MINIM_FLAGS_DEFAULT,
    GMX_OPC3_FLAGS_DEFAULT,
    GMX_OPC_FLAGS_DEFAULT,
    AnalysisConfig,
    ConditionsConfig,
    ConfigRepository,
    DockingConfig,
    MdConfig,
    MembranePreset,
    PipelineConfig,
    PrepConfig,
    ProjectConfig,
    compute_param_hash,
    copy_builtin_membrane_presets,
    list_project_membrane_presets,
    load_membrane_preset,
    resolve_effective_config,
    set_config_override,
    unset_config_override,
)
from sbdd.db import init_project_db, session_scope
from sbdd.domain.errors import ConfigurationError
from sbdd.orchestration import import_receptor, init_project
from sbdd.storage import NfsArtifactStore

_EXPECTED_DETAIL_NUM_MODES: Final[int] = 16
_EXPECTED_DETAIL_REFINE_STEP: Final[int] = 5
_EXPECTED_DOCK_BATCH_SIZE: Final[int] = 500


def _write_minimal_pdb(path: Path) -> None:
    path.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
        "ATOM      2  CA  GLY A   2       3.800   0.000   0.000  1.00 20.00           C\n"
        "END\n",
        encoding="utf-8",
    )


def _write_pipeline_yaml(tmp_path: Path) -> Path:
    store_dir = tmp_path / "store"
    store_dir.mkdir(exist_ok=True)
    pipe_file = tmp_path / "pipeline.yaml"
    pipe_file.write_text(
        "schema_version: 2\n"
        "cluster_name: test_cluster\n"
        "storage:\n"
        "  backend: nfs\n"
        f"  nfs_root: {store_dir}\n"
        "slurm:\n"
        "  partition: main\n",
        encoding="utf-8",
    )
    return pipe_file


# 1. PipelineConfig tests
def test_pipeline_config_loads_and_validates_nfs_and_s3(tmp_path: Path) -> None:
    pipe_file = _write_pipeline_yaml(tmp_path)
    cfg = ConfigRepository.load_pipeline_config(pipe_file)
    assert cfg.cluster_name == "test_cluster"
    assert cfg.storage.backend == "nfs"
    assert cfg.slurm.partition == "main"

    s3_cfg = PipelineConfig.model_validate(
        {
            "cluster_name": "rustfs_cluster",
            "storage": {
                "backend": "s3",
                "s3_endpoint": "https://s3.internal",
                "s3_bucket": "sbdd",
            },
            "slurm": {"partition": "gpu"},
        }
    )
    assert s3_cfg.storage.s3_bucket == "sbdd"


def test_pipeline_config_rejects_relative_nfs_root_and_missing_s3_fields() -> None:
    with pytest.raises(ValidationError, match="absolute path"):
        PipelineConfig.model_validate(
            {
                "cluster_name": "bad",
                "storage": {"backend": "nfs", "nfs_root": "relative/path"},
                "slurm": {"partition": "main"},
            }
        )
    with pytest.raises(ValidationError, match="s3_endpoint"):
        PipelineConfig.model_validate(
            {
                "cluster_name": "bad",
                "storage": {"backend": "s3"},
                "slurm": {"partition": "main"},
            }
        )


# 2. Config v2 SOTA defaults, SSOT conditions, and derived physics invariants
@pytest.mark.parametrize(
    ("water", "expected_leaprc", "expected_box", "expected_gpu_flags"),
    [
        ("opc", "leaprc.water.opc", "OPCBOX", GMX_OPC_FLAGS_DEFAULT),
        ("opc3", "leaprc.water.opc3", "OPC3BOX", GMX_OPC3_FLAGS_DEFAULT),
    ],
)
def test_conditions_water_derives_leaprc_box_and_safe_gmx_flags(
    water: Literal["opc", "opc3"],
    expected_leaprc: str,
    expected_box: str,
    expected_gpu_flags: str,
) -> None:
    cond = ConditionsConfig(water=water)
    assert cond.water_leaprc == expected_leaprc
    assert cond.water_box == expected_box
    assert cond.default_gmx_gpu_flags == expected_gpu_flags

    md = MdConfig()
    minim, eq, prod = md.effective_gmx_flags(cond)
    assert minim == GMX_MINIM_FLAGS_DEFAULT
    assert eq == expected_gpu_flags
    assert prod == expected_gpu_flags
    if water == "opc":
        assert "-update gpu" not in prod
    else:
        assert "-update gpu" in prod


@pytest.mark.parametrize(
    ("search_mode", "explicit_refine", "expected_refine"),
    [
        ("detail", None, 5),
        ("balance", None, 3),
        ("fast", None, 3),
        ("detail", 8, 8),
    ],
)
def test_docking_config_sota_defaults_and_refine_step(
    search_mode: Literal["fast", "balance", "detail"],
    explicit_refine: int | None,
    expected_refine: int,
) -> None:
    cfg = DockingConfig(search_mode=search_mode, refine_step=explicit_refine)
    assert cfg.effective_refine_step == expected_refine

    default_dock = DockingConfig()
    assert default_dock.search_mode == "detail"
    assert default_dock.num_modes == _EXPECTED_DETAIL_NUM_MODES
    assert default_dock.effective_refine_step == _EXPECTED_DETAIL_REFINE_STEP
    assert default_dock.batch_size == _EXPECTED_DOCK_BATCH_SIZE


def test_md_and_analysis_physics_invariants_and_fail_fast() -> None:
    md = MdConfig()
    assert md.protein_forcefield == "leaprc.protein.ff19SB"
    assert md.ligand_forcefield == "openff-2.3.0"
    assert md.hmr is True
    assert md.hmr_mode == "spectral"
    assert md.dt_ps == pytest.approx(0.004)
    assert md.effective_disp_corr(is_membrane=True) == "no"
    assert md.effective_disp_corr(is_membrane=False) == "EnerPres"

    analysis = AnalysisConfig()
    assert analysis.effective_mmpbsa_method(is_membrane=True) == "pb"
    assert analysis.effective_mmpbsa_method(is_membrane=False) == "gb"

    with pytest.raises(ValidationError, match="without HMR enabled"):
        MdConfig(hmr=False, dt_ps=0.004)
    with pytest.raises(ValidationError, match="chunk_size_ns"):
        MdConfig(total_time_ns=10.0, chunk_size_ns=20.0)
    with pytest.raises(ValidationError):
        PrepConfig(ph_tolerance=0.0)


def test_project_config_concise_yaml_has_zero_junk_keys() -> None:
    cfg = ProjectConfig(project_id="ryanozole_v2")
    concise = cfg.to_concise_yaml_dict()
    assert set(concise.keys()) == {
        "project_id",
        "conditions",
        "docking",
        "prime_mmgbsa",
        "md",
        "analysis",
    }
    for forbidden in ("schema_version", "mode", "membrane", "targets"):
        assert forbidden not in concise
    md_block = concise["md"]
    assert isinstance(md_block, dict)
    assert "restraint_forces" not in md_block
    assert "salt_conc" not in md_block

    # Round-trip validation
    reloaded = ProjectConfig.model_validate(concise)
    assert reloaded == cfg

    # Rejects legacy junk keys fail-fast
    for bad_key, bad_val in [
        ("schema_version", 2),
        ("mode", "screening"),
        ("membrane", "er_membrane"),
        ("targets", []),
    ]:
        with pytest.raises(ValidationError):
            ProjectConfig.model_validate({"project_id": "bad", bad_key: bad_val})


def test_param_hash_is_deterministic_across_yaml_key_order(tmp_path: Path) -> None:
    yaml_a = tmp_path / "a.yaml"
    yaml_b = tmp_path / "b.yaml"
    yaml_a.write_text(
        "project_id: hash_test\nconditions:\n  ph: 7.4\n  water: opc\n",
        encoding="utf-8",
    )
    yaml_b.write_text(
        "conditions:\n  water: opc\n  ph: 7.400000\nproject_id: hash_test\n",
        encoding="utf-8",
    )
    cfg_a = ConfigRepository.load_project_config(yaml_a)
    cfg_b = ConfigRepository.load_project_config(yaml_b)
    assert compute_param_hash(cfg_a) == compute_param_hash(cfg_b)
    assert compute_param_hash(ConditionsConfig(water="opc")) != compute_param_hash(
        ConditionsConfig(water="opc3")
    )


# 3. Membrane presets in project folder
def test_init_copies_membrane_presets_and_detects_live_edits(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    init_project(proj, project_id="ryr2_proj")

    presets = list_project_membrane_presets(proj)
    assert presets == ["er_membrane", "mom", "plasma_mammalian", "popc_simple"]

    er_preset, sha_before = load_membrane_preset(proj, "er_membrane")
    assert er_preset.ppm_type == "ERm"

    # Live edit inside project folder immediately takes effect and changes digest
    er_path = proj / "presets" / "membranes" / "er_membrane.yaml"
    er_path.write_text(
        er_path.read_text(encoding="utf-8").replace("54:25:10:5:6", "50:30:10:5:5"),
        encoding="utf-8",
    )
    er_updated, sha_after = load_membrane_preset(proj, "er_membrane")
    assert er_updated.lipids.upper_leaflet.ratio == "50:30:10:5:5"
    assert sha_after != sha_before

    # Re-running copy without force preserves user edit
    copy_builtin_membrane_presets(proj, force=False)
    er_preserved, sha_preserved = load_membrane_preset(proj, "er_membrane")
    assert er_preserved.lipids.upper_leaflet.ratio == "50:30:10:5:5"
    assert sha_preserved == sha_after


def test_membrane_preset_rejects_bad_ppm_code_and_mismatched_ratios(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match=r"Invalid PPM 3\.0 membrane code"):
        MembranePreset.model_validate(
            {
                "ppm_type": "FAKE_MEM",
                "lipids": {
                    "upper_leaflet": {"composition": "POPC", "ratio": "1"},
                    "lower_leaflet": {"composition": "POPC", "ratio": "1"},
                },
            }
        )
    with pytest.raises(ValidationError, match="same non-zero number"):
        MembranePreset.model_validate(
            {
                "ppm_type": "PMm",
                "lipids": {
                    "upper_leaflet": {"composition": "POPC:POPE", "ratio": "1"},
                    "lower_leaflet": {"composition": "POPC", "ratio": "1"},
                },
            }
        )
    with pytest.raises(ConfigurationError, match="not found"):
        load_membrane_preset(tmp_path, "missing_preset")


# 4. Explicit --membrane on import + DB hierarchical overrides + CLI `sbdd config`
def test_explicit_membrane_import_db_overrides_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pipe_file = _write_pipeline_yaml(tmp_path)
    proj = tmp_path / "campaign"
    proj.mkdir()
    pdb_file = tmp_path / "ryr2.pdb"
    _write_minimal_pdb(pdb_file)

    assert dispatch(["init", str(proj), "--name", "ryr2_v2"]) == 0
    monkeypatch.chdir(proj)

    # Membrane target import with strict --membrane + --chains + --topo
    assert (
        dispatch(
            [
                "add",
                "receptor",
                str(pdb_file),
                "--target",
                "RyR2",
                "--frame",
                "ryr2_f1",
                "--membrane",
                "er_membrane",
                "--chains",
                "A,B,C,D",
                "--topo",
                "in",
                "--config",
                str(pipe_file),
            ]
        )
        == 0
    )

    # Fail-fast negative cases
    store = NfsArtifactStore(root_dir=tmp_path / "store")
    with pytest.raises(ValueError, match="--chains and --topo cannot be specified"):
        import_receptor(
            proj,
            store,
            pdb_path=pdb_file,
            target_name="SolubleBad",
            membrane_preset="none",
            membrane_chains="A",
        )
    with pytest.raises(ValueError, match="--chains is required"):
        import_receptor(
            proj,
            store,
            pdb_path=pdb_file,
            target_name="MemBad",
            membrane_preset="er_membrane",
            membrane_topo="in",
        )

    # Verify tree displays membrane preset + chains + topo
    capsys.readouterr()
    assert dispatch(["tree"]) == 0
    tree_out = capsys.readouterr().out
    assert "membrane: er_membrane | chains: A,B,C,D | topo: in" in tree_out

    # Set hierarchical DB overrides (target -> system) via CLI
    assert dispatch(["config", "set", "--target", "RyR2", "conditions.ph=7.0"]) == 0
    assert (
        dispatch(
            [
                "config",
                "set",
                "--system",
                "ryr2_f1",
                "conditions.water=opc3",
                "md.total_time_ns=500",
            ]
        )
        == 0
    )

    # Verify effective resolution cascades target -> frame -> system
    base_cfg = ConfigRepository.load_project_config(proj / "project.yaml")
    raw_yaml = yaml.safe_load((proj / "project.yaml").read_text(encoding="utf-8"))
    _, factory = init_project_db(proj / "sbdd_state.db", create_if_missing=False)
    with session_scope(factory) as session:
        eff_cfg, entries = resolve_effective_config(
            base_cfg,
            raw_yaml_dict=raw_yaml,
            session=session,
            system_name="ryr2_f1",
        )
        assert eff_cfg.conditions.ph == pytest.approx(7.0)
        assert eff_cfg.conditions.water == "opc3"
        assert eff_cfg.md.total_time_ns == pytest.approx(500.0)
        entry_map = {e.dotted_key: e for e in entries}
        assert entry_map["conditions.ph"].source == "db:target:RyR2"
        assert entry_map["conditions.water"].source == "db:system:ryr2_f1"
        assert entry_map["conditions.salt_conc"].source == "project.yaml"

        # Invalid override rejected fail-fast before DB write
        with pytest.raises(ConfigurationError, match="Override validation failed"):
            set_config_override(
                session,
                base_cfg,
                scope_type="system",
                scope_name="ryr2_f1",
                assignments={"conditions.water": "tip3p"},
            )

        removed = unset_config_override(
            session,
            scope_type="system",
            scope_name="ryr2_f1",
            keys=["conditions.water"],
        )
        assert removed == 1

    # CLI `sbdd config show` and `sbdd config presets`
    capsys.readouterr()
    assert dispatch(["config", "show", "--system", "ryr2_f1"]) == 0
    show_out = capsys.readouterr().out
    assert "db:target:RyR2" in show_out
    assert "500.0" in show_out

    capsys.readouterr()
    assert dispatch(["config", "presets"]) == 0
    presets_out = capsys.readouterr().out
    assert "er_membrane" in presets_out
