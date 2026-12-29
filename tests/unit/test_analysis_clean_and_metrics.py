"""Combat-grade unit tests for Block 4D trajectory cleaning, QC flagging, and stability metrics."""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
import sys

import pandas as pd
from pydantic import BaseModel
import pytest

from sbdd.config import (
    PipelineConfig,
    ProjectConfig,
    SlurmClusterConfig,
    StorageConfig,
    ToolRuntimeConfig,
)
from sbdd.db import (
    get_or_create_target,
    get_trajectory_replicate_by_name,
    project_session,
    register_artifact,
    upsert_md_system_for_frame,
    upsert_receptor_frame,
    upsert_trajectory_chunk,
)
from sbdd.domain.analysis import AtomSelectionParser
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.analysis import (
    GROMACS_TRJCONV_ENGINE_NAME,
    MD_METRICS_ENGINE_NAME,
    GromacsTrjconvAdapter,
    MdMetricsAdapter,
    MdMetricsSummaryPayload,
    MdMetricsTaskConfig,
    TrjconvTaskConfig,
    build_metrics_summary,
    register_analysis_adapters,
)
from sbdd.engines.analysis.metrics import generate_rmsd_plot
from sbdd.orchestration.analysis_service import (
    flag_trajectory,
    run_clean_traj,
    run_md_metrics,
)
from sbdd.orchestration.contracts import CommandSpec, ResourceSpec, StageName
from sbdd.orchestration.registry import EngineAdapter, EngineRegistry
from sbdd.storage.nfs import NfsArtifactStore


class _FakeAtomGroup:
    """In-memory set-backed AtomGroup implementing `AtomGroupLike`."""

    def __init__(self, indices: set[int]) -> None:
        self.indices = set(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __or__(self, other: _FakeAtomGroup) -> _FakeAtomGroup:
        return _FakeAtomGroup(self.indices | other.indices)

    def __sub__(self, other: _FakeAtomGroup) -> _FakeAtomGroup:
        return _FakeAtomGroup(self.indices - other.indices)

    def __and__(self, other: _FakeAtomGroup) -> _FakeAtomGroup:
        return _FakeAtomGroup(self.indices & other.indices)


class _FakeAtomCollection:
    def __init__(self, total: int) -> None:
        self._total = total

    def __getitem__(self, indices: Sequence[int]) -> _FakeAtomGroup:
        return _FakeAtomGroup({i for i in indices if 0 <= i < self._total})


class _FakeUniverse:
    """Deterministic Universe double mapping MDAnalysis selection strings to atom index sets."""

    def __init__(self, selection_map: dict[str, set[int]], total_atoms: int = 20) -> None:
        self._atoms = _FakeAtomCollection(total_atoms)
        self._map = selection_map

    @property
    def atoms(self) -> _FakeAtomCollection:
        return self._atoms

    def select_atoms(self, sel: str) -> _FakeAtomGroup:
        if sel == "INVALID_SYNTAX":
            raise RuntimeError("synthetic parse error")
        return _FakeAtomGroup(self._map.get(sel, set()))


@pytest.mark.parametrize(
    ("query", "expected_indices"),
    [
        ("Backbone", {0, 1, 2, 3}),
        ("bb", {0, 1, 2, 3}),
        ("C-alpha", {1}),
        ("ca", {1}),
        ("Sidechains", {4, 5}),
        ("sc", {4, 5}),
        ("Ligand", {10, 11}),
        ("lig", {10, 11}),
        ("Pocket", {4}),
        ("Pocket_All", {1, 4}),
        ("MyGroup", {2, 3, 4}),
        ("Backbone + Ligand", {0, 1, 2, 3, 10, 11}),
        ("Backbone - C-alpha", {0, 2, 3}),
        ("Backbone & MyGroup", {2, 3}),
    ],
)
def test_atom_selection_parser_macros_ndx_and_set_algebra(
    query: str,
    expected_indices: set[int],
) -> None:
    """Verifies all biophysical macros, NDX lookups, and `+`/`-`/`&` set algebra."""
    bb_expr = "name C or name CA or name N or name O or name OXT"
    sel_map: dict[str, set[int]] = {
        f"protein and ({bb_expr})": {0, 1, 2, 3},
        "protein and name CA": {1},
        f"protein and not ({bb_expr}) and not name H* and not type H": {4, 5},
        "resname RYZ and not name H* and not type H": {10, 11},
        f"(same residue as (protein and around 5.0 resname RYZ)) and not ({bb_expr}) and not name H* and not type H": {4},
        "(same residue as (protein and around 5.0 resname RYZ)) and not name H* and not type H": {1, 4},
    }
    parser = AtomSelectionParser(
        universe=_FakeUniverse(sel_map),
        ligand_resname="ryz",
        pocket_radius=5.0,
        ndx_groups={"MyGroup": [2, 3, 4]},
    )
    ag = parser.parse(query, desc="unit-test")
    assert isinstance(ag, _FakeAtomGroup)
    assert ag.indices == expected_indices


def test_atom_selection_parser_fail_fast_errors() -> None:
    """Verifies fail-fast ValueError on empty query, missing ligand, empty result, and parse error."""
    u = _FakeUniverse({"protein and name CA": {1}})
    parser_no_lig = AtomSelectionParser(u, "", 5.0, {"EmptyGrp": []})

    with pytest.raises(ValueError, match="Empty atom selection query"):
        parser_no_lig.parse("   ", "test")
    with pytest.raises(ValueError, match="requires --ligand_resname"):
        parser_no_lig.parse("Ligand", "test")
    with pytest.raises(ValueError, match="requires --ligand_resname"):
        parser_no_lig.parse("Pocket", "test")
    with pytest.raises(ValueError, match="resolved to 0 atoms"):
        parser_no_lig.parse("EmptyGrp", "test")
    with pytest.raises(ValueError, match="failed to parse"):
        parser_no_lig.parse("INVALID_SYNTAX", "test")
    with pytest.raises(ValueError, match="resulted in 0 atoms"):
        parser_no_lig.parse("C-alpha - C-alpha", "test")


def test_build_metrics_summary_and_rmsd_plot(tmp_path: Path) -> None:
    """Verifies exact RMSD aggregation math, contact truncation, and non-empty PNG rendering."""
    df_rmsd = pd.DataFrame(
        {
            "Time_ns": [0.0, 5.0, 10.0],
            "Prot_BB_RMSD_A": [1.0, 2.0, 3.0],
            "Prot_Heavy_RMSD_A": [1.2, 2.2, 3.2],
            "Lig_RYZ_RMSD_A": [0.5, 1.5, 1.0],
            "Cofactor_ATP_RMSD_A": [0.8, 0.8, 1.4],
        }
    )
    df_contacts = pd.DataFrame(
        [
            {
                "ResID": 100 + i,
                "ResName": "TYR",
                "Total_Occ_Pct": round(95.0 - i, 1),
                "Hydrophobic_Occ_Pct": 50.0,
                "Polar_Occ_Pct": 40.0,
            }
            for i in range(12)
        ]
    )
    summary = build_metrics_summary(df_rmsd, df_contacts)
    expected_bb_mean = 2.0
    expected_bb_std = 1.0
    expected_bb_last = 3.0
    expected_lig_mean = 1.0
    expected_lig_last = 1.0
    expected_top_contacts = 10

    assert summary.Prot_BB_RMSD_Mean_A == expected_bb_mean
    assert summary.Prot_BB_RMSD_Std_A == expected_bb_std
    assert summary.Prot_BB_RMSD_Last_A == expected_bb_last
    assert summary.Lig_Heavy_RMSD_Mean_A == expected_lig_mean
    assert summary.Lig_Heavy_RMSD_Last_A == expected_lig_last
    assert "Cofactor_ATP_RMSD_A" in summary.Molecules
    assert len(summary.Top_Contacts) == expected_top_contacts

    out_png = tmp_path / "rmsd_plot.png"
    generate_rmsd_plot(df_rmsd, out_png)
    assert out_png.is_file()
    assert out_png.stat().st_size > 0

    with pytest.raises(ValueError, match="empty or missing 'Prot_BB_RMSD_A'"):
        build_metrics_summary(pd.DataFrame(), pd.DataFrame())


def test_analysis_adapters_command_and_collect_contracts(tmp_path: Path) -> None:
    """Verifies registration, argv building, output collection, and fail-fast schema checks."""
    reg = EngineRegistry()
    register_analysis_adapters(reg, gromacs_bin="/opt/containers/bin/gmx")
    trj_adapter = reg.get("analysis", GROMACS_TRJCONV_ENGINE_NAME)
    met_adapter = reg.get("analysis", MD_METRICS_ENGINE_NAME)
    assert isinstance(trj_adapter, GromacsTrjconvAdapter)
    assert isinstance(met_adapter, MdMetricsAdapter)
    assert trj_adapter.default_resources().gpus == 0
    assert met_adapter.default_resources().gpus == 0

    trj_cfg = TrjconvTaskConfig(
        trajectory_name="sys1_rep1",
        chunk_count=2,
        pbc_center="Protein",
        pbc_extract="COMPLEX",
        ligand_resname="RYZ",
    )
    cmd = trj_adapter.build_command(
        {
            "tpr": tmp_path / "c1.tpr",
            "dry_top": tmp_path / "dry.prmtop",
            "xtc_0": tmp_path / "md_1.xtc",
            "xtc_1": tmp_path / "md_2.xtc",
        },
        tmp_path,
        trj_cfg,
    )
    assert "--gmx_bin" in cmd.argv
    assert "/opt/containers/bin/gmx" in cmd.argv

    bad_work = tmp_path / "bad_metrics"
    bad_work.mkdir()
    (bad_work / "md_metrics_summary.json").write_text('{"Prot_BB_RMSD_Mean_A": "nan"}', encoding="utf-8")
    with pytest.raises(OrchestrationError, match="Invalid md_metrics_summary.json"):
        met_adapter.collect_outputs(bad_work, "sys1_rep1")


class _StubTrjconvAdapter(EngineAdapter):
    @property
    def stage(self) -> StageName:
        return "analysis"

    @property
    def engine_name(self) -> str:
        return GROMACS_TRJCONV_ENGINE_NAME

    def config_schema(self) -> type[TrjconvTaskConfig]:
        return TrjconvTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(cpus=2, mem_gb=4, gpus=0, walltime_minutes=15)

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del staged_inputs, work_dir, config
        script = (
            "from pathlib import Path; "
            "[Path(n).write_text('ok\\n', encoding='utf-8') "
            "for n in ('trajectory_clean.xtc', 'complex_ref.pdb', 'complex_clean.ndx')]"
        )
        return CommandSpec(
            argv=(sys.executable, "-c", script),
            timeout_seconds=30,
            resources=self.default_resources(),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        return (
            {
                "clean_xtc": work_dir / "trajectory_clean.xtc",
                "ref_pdb": work_dir / "complex_ref.pdb",
                "clean_ndx": work_dir / "complex_clean.ndx",
            },
            {"cleaned": True},
        )


class _StubMetricsAdapter(EngineAdapter):
    @property
    def stage(self) -> StageName:
        return "analysis"

    @property
    def engine_name(self) -> str:
        return MD_METRICS_ENGINE_NAME

    def config_schema(self) -> type[MdMetricsTaskConfig]:
        return MdMetricsTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(cpus=2, mem_gb=4, gpus=0, walltime_minutes=15)

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del staged_inputs, work_dir, config
        payload = MdMetricsSummaryPayload(
            Prot_BB_RMSD_Mean_A=1.85,
            Prot_BB_RMSD_Std_A=0.22,
            Prot_BB_RMSD_Last_A=1.91,
            Molecules={},
            Lig_Heavy_RMSD_Mean_A=0.95,
            Lig_Heavy_RMSD_Last_A=1.02,
        ).model_dump_json()
        script = (
            "from pathlib import Path; "
            "[Path(n).write_text('ok\\n', encoding='utf-8') "
            "for n in ('rmsd.csv', 'rmsf.csv', 'contacts.csv', 'rmsd_plot.png')]; "
            f"Path('md_metrics_summary.json').write_text({payload!r}, encoding='utf-8')"
        )
        return CommandSpec(
            argv=(sys.executable, "-c", script),
            timeout_seconds=30,
            resources=self.default_resources(),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        return MdMetricsAdapter().collect_outputs(work_dir, output_prefix)


def _seed_completed_md_project(tmp_path: Path) -> tuple[Path, NfsArtifactStore, Path, int]:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    store_root = tmp_path / "store"
    store_root.mkdir()
    store = NfsArtifactStore(root_dir=store_root)
    (proj_dir / "project.yaml").write_text(
        json.dumps(ProjectConfig(project_id="demo").to_concise_yaml_dict()),
        encoding="utf-8",
    )

    seed = tmp_path / "seed"
    seed.mkdir()
    keys_to_seed = {
        "receptors/t1/f1.pdb": "ATOM\n",
        "systems/sys1/md_topology/dry.prmtop": "PRMTOP\n",
        "systems/sys1/md/rep1/c1.tpr": "TPR1\n",
        "systems/sys1/md/rep1/c1.xtc": "XTC1\n",
        "systems/sys1/md/rep1/c1.cpt": "CPT1\n",
        "systems/sys1/md/rep1/c2.tpr": "TPR2\n",
        "systems/sys1/md/rep1/c2.xtc": "XTC2\n",
        "systems/sys1/md/rep1/c2.cpt": "CPT2\n",
        "systems/sys1/md/rep1/c3.tpr": "TPR3\n",
        "systems/sys1/md/rep1/c3.xtc": "XTC3\n",
        "systems/sys1/md/rep1/c3.cpt": "CPT3\n",
    }
    refs = {}
    for k, body in keys_to_seed.items():
        fp = seed / Path(k).name
        fp.write_text(body, encoding="utf-8")
        refs[k] = store.put_file(k, fp)

    with project_session(proj_dir, create_if_missing=True) as s:
        for ref in refs.values():
            register_artifact(s, ref, kind="test")
        tgt = get_or_create_target(s, name="t1")
        frame, _ = upsert_receptor_frame(
            s,
            target_id=tgt.id,
            name="f1",
            source_type="pdb",
            artifact_key="receptors/t1/f1.pdb",
            state="ready",
        )
        md_sys = upsert_md_system_for_frame(
            s,
            target_id=tgt.id,
            receptor_frame_id=frame.id,
            name="sys1",
            ligand_state_id=None,
            cofactors=(),
        )
        md_sys.state = "ready"
        md_sys.prmtop_artifact_key = "systems/sys1/md_topology/dry.prmtop"
        s.flush()
        for idx, (st, en) in enumerate(((0.0, 10.0), (10.0, 20.0)), start=1):
            upsert_trajectory_chunk(
                s,
                md_system_id=md_sys.id,
                replicate=1,
                chunk_index=idx,
                start_ns=st,
                end_ns=en,
                status="completed",
                tpr_key=f"systems/sys1/md/rep1/c{idx}.tpr",
                xtc_key=f"systems/sys1/md/rep1/c{idx}.xtc",
                cpt_key=f"systems/sys1/md/rep1/c{idx}.cpt",
            )
        md_sys_id = md_sys.id

    return proj_dir, store, store_root, md_sys_id


def test_clean_traj_flag_and_metrics_end_to_end_local(tmp_path: Path) -> None:
    """End-to-end 3NF test of clean-traj caching, extension re-clean, flag-traj, and metrics."""
    proj_dir, store, store_root, md_sys_id = _seed_completed_md_project(tmp_path)
    pipe_cfg = PipelineConfig(
        cluster_name="test-cluster",
        storage=StorageConfig(backend="nfs", nfs_root=store_root),
        slurm=SlurmClusterConfig(partition="main"),
        tools=ToolRuntimeConfig(gromacs_bin="gmx"),
    )
    reg = EngineRegistry()
    reg.register(_StubTrjconvAdapter())
    reg.register(_StubMetricsAdapter())

    # 1. First clean-traj processes 20 ns trajectory
    res1 = run_clean_traj(proj_dir, store, pipe_cfg, local=True, registry=reg)
    assert res1.execution_mode == "local"
    assert res1.cleaned_trajectories == 1

    # 2. Immediate second call is cache_hit
    res2 = run_clean_traj(proj_dir, store, pipe_cfg, local=True, registry=reg)
    assert res2.execution_mode == "cache_hit"
    assert res2.dispatched_tasks == 0

    # 3. Extending to chunk 3 (30 ns) triggers automatic re-clean
    with project_session(proj_dir, create_if_missing=False) as s:
        upsert_trajectory_chunk(
            s,
            md_system_id=md_sys_id,
            replicate=1,
            chunk_index=3,
            start_ns=20.0,
            end_ns=30.0,
            status="completed",
            tpr_key="systems/sys1/md/rep1/c3.tpr",
            xtc_key="systems/sys1/md/rep1/c3.xtc",
            cpt_key="systems/sys1/md/rep1/c3.cpt",
        )
    res3 = run_clean_traj(proj_dir, store, pipe_cfg, local=True, registry=reg)
    assert res3.execution_mode == "local"
    assert res3.cleaned_trajectories == 1
    expected_extended_ns = 30.0
    with project_session(proj_dir, create_if_missing=False) as s:
        rep_row = get_trajectory_replicate_by_name(s, "sys1_rep1")
        assert rep_row is not None
        assert rep_row.cleaned_end_ns == expected_extended_ns

    # 4. Run MD metrics locally -> persists scalar stats; second call is cache_hit
    m1 = run_md_metrics(proj_dir, store, pipe_cfg, local=True, registry=reg)
    assert m1.execution_mode == "local"
    assert m1.computed_trajectories == 1
    expected_bb_mean = 1.85
    assert m1.rows[0].prot_bb_rmsd_mean_a == expected_bb_mean

    m2 = run_md_metrics(proj_dir, store, pipe_cfg, local=True, registry=reg)
    assert m2.execution_mode == "cache_hit"
    assert m2.rows[0].prot_bb_rmsd_mean_a == expected_bb_mean

    # 5. Flag trajectory: cleaned -> drifted -> disabled -> cleaned
    f1 = flag_trajectory(proj_dir, trajectory_name="sys1_rep1", status="drifted")
    assert (f1.old_status, f1.new_status) == ("cleaned", "drifted")
    f2 = flag_trajectory(proj_dir, trajectory_name="sys1_rep1", disable=True)
    assert (f2.old_status, f2.new_status) == ("drifted", "disabled")
    f3 = flag_trajectory(proj_dir, trajectory_name="sys1_rep1", enable=True)
    assert (f3.old_status, f3.new_status) == ("disabled", "cleaned")

    with pytest.raises(OrchestrationError, match="both --disable and --enable"):
        flag_trajectory(proj_dir, trajectory_name="sys1_rep1", disable=True, enable=True)
    with pytest.raises(OrchestrationError, match="not found"):
        flag_trajectory(proj_dir, trajectory_name="missing_rep1")
