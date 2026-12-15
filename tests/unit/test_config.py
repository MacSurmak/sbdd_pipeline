"""Comprehensive invariant, override, hashing, and fail-fast tests for sbdd.config."""

import json
from pathlib import Path
from typing import Final
import pytest
from pydantic import ValidationError

from sbdd.config import (
    DEFAULT_PIPELINE_CONFIG_PATH,
    PIPELINE_CONFIG_ENV_VAR,
    ConfigRepository,
    DockingConfig,
    MdConfig,
    MmpbsaConfig,
    PipelineConfig,
    PrepConfig,
    ProjectConfig,
    SlurmClusterConfig,
    StorageConfig,
    compute_param_hash,
)
from sbdd.domain.errors import ConfigurationError

SHA256_HEX_LEN: Final[int] = 64
EXPECTED_GAT1_PRODUCTION_NS: Final[float] = 200.0
EXPECTED_DEFAULT_PRODUCTION_NS: Final[float] = 100.0
EXPECTED_TIMESTEP_FS: Final[float] = 4.0
EXPECTED_MEMBRANE_DIELECTRIC: Final[float] = 7.0
EXPECTED_MAX_JOBS: Final[int] = 12

VALID_PIPELINE_YAML: Final[str] = """
schema_version: 2
cluster_name: cranberry-slurm
storage:
  backend: nfs
  nfs_root: /srv/sbdd_artifacts
slurm:
  partition: gpu
  gres_gpu: gpu:1
  max_concurrent_jobs: 12
tools:
  gromacs_bin: gmx
  unidock_bin: unidock
  conda_env: sbdd_env
"""

VALID_PROJECT_YAML: Final[str] = """
schema_version: 2
project_id: gat1_ryr2_campaign
prep:
  engine: schrodinger
  ph: 7.4
docking:
  engine: unidock
  search_mode: balance
  autobox_add_angstrom: 4.0
md:
  engine: gromacs
  forcefield_ligand: openff-2.2.0
  timestep_fs: 4.0
  hmr: true
  production_ns: 100.0
  chunk_ns: 25.0
  replicates: 3
  membrane: false
mmpbsa:
  method: gb
  igb: 5
targets:
  - target_id: GAT1
    receptor_path: /data/receptors/gat1.pdb
    reference_ligand_path: /data/ligands/tiagabine.sdf
    overrides:
      md:
        membrane: true
        membrane_lipid: POPC
        production_ns: 200.0
      mmpbsa:
        membrane_dielectric: 7.0
  - target_id: RyR2
    receptor_path: /data/receptors/ryr2.pdb
"""


# ---------------------------------------------------------------------------
# 1. PipelineConfig (infrastructure schema & backend invariants)
# ---------------------------------------------------------------------------


def test_pipeline_config_valid_nfs_and_s3_and_frozen() -> None:
    nfs_cfg = PipelineConfig(
        cluster_name="lab-gpu",
        storage=StorageConfig(backend="nfs", nfs_root=Path("/mnt/nfs/sbdd")),
        slurm=SlurmClusterConfig(partition="gpu"),
    )
    assert nfs_cfg.storage.backend == "nfs"
    assert nfs_cfg.slurm.tmpdir_env_var == "SLURM_TMPDIR"

    s3_cfg = PipelineConfig(
        cluster_name="lab-rustfs",
        storage=StorageConfig(
            backend="s3",
            s3_endpoint="https://s3.home.lab",
            s3_bucket="sbdd-artifacts",
        ),
        slurm=SlurmClusterConfig(partition="gpu"),
    )
    assert s3_cfg.storage.s3_bucket == "sbdd-artifacts"

    with pytest.raises(ValidationError):
        setattr(nfs_cfg, "cluster_name", "mutated")


def test_pipeline_config_rejects_invalid_storage_and_extra_keys() -> None:
    with pytest.raises(ValidationError, match="nfs_root is required"):
        StorageConfig(backend="nfs")

    with pytest.raises(ValidationError, match="absolute path"):
        StorageConfig(backend="nfs", nfs_root=Path("relative/path"))

    with pytest.raises(ValidationError, match="s3_endpoint is required"):
        StorageConfig(backend="s3", s3_bucket="sbdd")

    with pytest.raises(ValidationError, match="s3_bucket is required"):
        StorageConfig(backend="s3", s3_endpoint="https://s3.home.lab")

    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(
            {
                "schema_version": 1,
                "cluster_name": "old",
                "storage": {"backend": "nfs", "nfs_root": "/mnt/nfs"},
                "slurm": {"partition": "gpu"},
            }
        )

    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(
            {
                "cluster_name": "lab",
                "unknown_typo_key": True,
                "storage": {"backend": "nfs", "nfs_root": "/mnt/nfs"},
                "slurm": {"partition": "gpu"},
            }
        )


# ---------------------------------------------------------------------------
# 2. ProjectConfig (per-target overrides, eager validation & fail-fast)
# ---------------------------------------------------------------------------


def test_project_config_resolves_membrane_vs_aqueous_targets_independently(
    tmp_path: Path,
) -> None:
    proj_file = tmp_path / "project.yaml"
    proj_file.write_text(VALID_PROJECT_YAML, encoding="utf-8")

    cfg = ConfigRepository.load_project_config(proj_file)
    gat1 = cfg.resolve_target("GAT1")
    ryr2 = cfg.resolve_target("RyR2")

    assert gat1.md is not None
    assert gat1.md.membrane is True
    assert gat1.md.membrane_lipid == "POPC"
    assert gat1.md.production_ns == EXPECTED_GAT1_PRODUCTION_NS
    assert gat1.md.timestep_fs == EXPECTED_TIMESTEP_FS
    assert gat1.mmpbsa is not None
    assert gat1.mmpbsa.membrane_dielectric == EXPECTED_MEMBRANE_DIELECTRIC

    assert ryr2.md is not None
    assert ryr2.md.membrane is False
    assert ryr2.md.membrane_lipid is None
    assert ryr2.md.production_ns == EXPECTED_DEFAULT_PRODUCTION_NS
    assert ryr2.mmpbsa is not None
    assert ryr2.mmpbsa.membrane_dielectric is None

    with pytest.raises(KeyError, match="Unknown target_id"):
        cfg.resolve_target("NON_EXISTENT")


def test_project_config_eagerly_rejects_invalid_merged_overrides() -> None:
    # Override turns membrane=True without specifying membrane_lipid -> fail at load
    with pytest.raises(ValidationError, match="membrane_lipid is required"):
        ProjectConfig.model_validate(
            {
                "project_id": "bad_mem",
                "md": {"membrane": False, "production_ns": 100.0, "chunk_ns": 25.0},
                "targets": [
                    {
                        "target_id": "GAT1",
                        "receptor_path": "/data/gat1.pdb",
                        "overrides": {"md": {"membrane": True}},
                    }
                ],
            }
        )

    # Override sets chunk_ns > production_ns -> fail at load
    with pytest.raises(ValidationError, match="cannot exceed"):
        ProjectConfig.model_validate(
            {
                "project_id": "bad_chunk",
                "md": {"production_ns": 50.0, "chunk_ns": 25.0},
                "targets": [
                    {
                        "target_id": "GAT1",
                        "receptor_path": "/data/gat1.pdb",
                        "overrides": {"md": {"chunk_ns": 75.0}},
                    }
                ],
            }
        )

    # Override references unconfigured stage -> fail at load
    with pytest.raises(ValidationError, match="stage is not configured"):
        ProjectConfig.model_validate(
            {
                "project_id": "orphan_override",
                "targets": [
                    {
                        "target_id": "GAT1",
                        "receptor_path": "/data/gat1.pdb",
                        "overrides": {"md": {"production_ns": 50.0}},
                    }
                ],
            }
        )


@pytest.mark.parametrize("bad_id", ["", "   ", "bad space", "-leading", "GAT1/v2"])
def test_project_config_rejects_invalid_identifiers(bad_id: str) -> None:
    with pytest.raises(ValidationError):
        ProjectConfig.model_validate(
            {
                "project_id": bad_id,
                "targets": [{"target_id": "T1", "receptor_path": "/data/t1.pdb"}],
            }
        )


def test_project_config_rejects_duplicates_legacy_enabled_and_bad_bounds() -> None:
    # Duplicate target_id
    with pytest.raises(ValidationError, match="Duplicate target_id"):
        ProjectConfig.model_validate(
            {
                "project_id": "dup_test",
                "targets": [
                    {"target_id": "GAT1", "receptor_path": "/a.pdb"},
                    {"target_id": "GAT1", "receptor_path": "/b.pdb"},
                ],
            }
        )

    # Legacy v1 `enabled: true` flag must be rejected by extra="forbid"
    with pytest.raises(ValidationError):
        DockingConfig.model_validate({"engine": "unidock", "enabled": True})

    # Invalid physical bounds
    with pytest.raises(ValidationError, match="positive"):
        DockingConfig(box_dims_angstrom=(20.0, 0.0, 20.0))
    with pytest.raises(ValidationError):
        PrepConfig(ph=14.5)
    with pytest.raises(ValidationError):
        MdConfig(timestep_fs=6.0)
    with pytest.raises(ValidationError):
        MmpbsaConfig(start_fraction=1.0)


# ---------------------------------------------------------------------------
# 3. compute_param_hash (determinism, key-order invariance & sensitivity)
# ---------------------------------------------------------------------------


def test_param_hash_order_invariance_and_sensitivity(tmp_path: Path) -> None:
    yaml_a = tmp_path / "a.yaml"
    yaml_b = tmp_path / "b.yaml"
    yaml_a.write_text(
        "schema_version: 2\nproject_id: p1\ntargets:\n  - target_id: T1\n    receptor_path: /r.pdb\ndocking:\n  engine: unidock\n  search_mode: balance\n  num_modes: 9\n",
        encoding="utf-8",
    )
    yaml_b.write_text(
        "docking:\n  num_modes: 9\n  search_mode: balance\n  engine: unidock\ntargets:\n  - receptor_path: /r.pdb\n    target_id: T1\nproject_id: p1\nschema_version: 2\n",
        encoding="utf-8",
    )

    cfg_a = ConfigRepository.load_project_config(yaml_a)
    cfg_b = ConfigRepository.load_project_config(yaml_b)

    hash_a = compute_param_hash(cfg_a)
    hash_b = compute_param_hash(cfg_b)
    assert len(hash_a) == SHA256_HEX_LEN
    assert hash_a == hash_b

    # Mutating one parameter changes the hash
    md_310 = MdConfig(temperature_kelvin=310.0)
    md_300 = MdConfig(temperature_kelvin=300.0)
    assert compute_param_hash(md_310) != compute_param_hash(md_300)


# ---------------------------------------------------------------------------
# 4. ConfigRepository (env resolution, YAML errors & JSON Schema export)
# ---------------------------------------------------------------------------


def test_repository_env_resolution_and_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(PIPELINE_CONFIG_ENV_VAR, raising=False)
    assert (
        ConfigRepository.resolve_pipeline_config_path() == DEFAULT_PIPELINE_CONFIG_PATH
    )

    cfg_path = tmp_path / "pipeline.yaml"
    cfg_path.write_text(VALID_PIPELINE_YAML, encoding="utf-8")
    monkeypatch.setenv(PIPELINE_CONFIG_ENV_VAR, str(cfg_path))
    assert ConfigRepository.resolve_pipeline_config_path() == cfg_path

    explicit = tmp_path / "other.yaml"
    assert ConfigRepository.resolve_pipeline_config_path(explicit) == explicit

    loaded = ConfigRepository.load_pipeline_config()
    assert loaded.cluster_name == "cranberry-slurm"
    assert loaded.slurm.max_concurrent_jobs == EXPECTED_MAX_JOBS


def test_repository_export_json_schemas(tmp_path: Path) -> None:
    p_schema, proj_schema = ConfigRepository.export_json_schemas(tmp_path / "schemas")
    assert p_schema.exists()
    assert proj_schema.exists()

    p_doc = json.loads(p_schema.read_text(encoding="utf-8"))
    proj_doc = json.loads(proj_schema.read_text(encoding="utf-8"))
    assert "cluster_name" in p_doc["properties"]
    assert "targets" in proj_doc["properties"]


def test_repository_fail_fast_configuration_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="not found"):
        ConfigRepository.load_project_config(tmp_path / "missing.yaml")

    empty_file = tmp_path / "empty.yaml"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="empty"):
        ConfigRepository.load_project_config(empty_file)

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("project_id: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Invalid YAML syntax"):
        ConfigRepository.load_project_config(bad_yaml)

    list_root = tmp_path / "list.yaml"
    list_root.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="YAML mapping"):
        ConfigRepository.load_project_config(list_root)

    invalid_schema = tmp_path / "invalid_schema.yaml"
    invalid_schema.write_text("project_id: ok\ntargets: []\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="validation failed"):
        ConfigRepository.load_project_config(invalid_schema)
