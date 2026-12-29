"""Combat-grade unit tests for Block 4D conformational clustering and 3D medoid extraction."""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
import sys

import numpy as np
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
    get_receptor_frame_by_name,
    list_clustering_runs,
    list_clusters_for_run,
    project_session,
    query_md_systems,
    register_artifact,
    update_trajectory_replicate_cleaned,
    upsert_md_system_for_frame,
    upsert_receptor_frame,
    upsert_structural_pose,
    upsert_substance,
    upsert_substance_state,
)
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.analysis import (
    MD_CLUSTER_ENGINE_NAME,
    MD_MEDOIDS_ENGINE_NAME,
    BasinStatPayload,
    ClustersManifestPayload,
    FeatureMetaPayload,
    FrameTimeEntry,
    MdClusterAdapter,
    MdClusterTaskConfig,
    MedoidExtractAdapter,
    MedoidExtractTaskConfig,
    compute_basin_statistics,
    compute_fes_2d,
    compute_pca,
    compute_tica,
    find_exact_frame_by_time,
    parse_ndx_zero_based,
    reassign_noise_to_nearest_medoid,
    register_analysis_adapters,
)
from sbdd.engines.analysis.reports import (
    _render_static_landscape_png,
    _write_pymol_session,
)
from sbdd.orchestration.cluster_service import (
    run_cluster,
    run_extract_medoids,
)
from sbdd.orchestration.contracts import CommandSpec, ResourceSpec, StageName
from sbdd.orchestration.registry import EngineAdapter, EngineRegistry
from sbdd.storage.nfs import NfsArtifactStore


def test_parse_ndx_zero_based_and_pca_invariants(tmp_path: Path) -> None:
    """Verifies 1-based->0-based NDX conversion and exact PCA variance/orthogonality invariants."""
    ndx = tmp_path / "index.ndx"
    ndx.write_text("[ Protein ]\n1 2 3\n4 5\n[ Ligand ]\n10 11\n", encoding="utf-8")
    groups = parse_ndx_zero_based(ndx)
    assert groups == {"Protein": [0, 1, 2, 3, 4], "Ligand": [9, 10]}

    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 4.0 * np.pi, 120)
    data = np.column_stack(
        [
            5.0 * np.sin(t),
            2.0 * np.cos(t),
            0.1 * rng.normal(size=120),
            0.05 * rng.normal(size=120),
        ]
    )
    proj, var_exp, k = compute_pca(data, variance_cutoff=0.90)
    min_components = 2
    assert k >= min_components
    assert proj.shape == (120, k)
    assert float(np.sum(var_exp)) == pytest.approx(1.0, abs=1e-9)
    assert var_exp[0] > var_exp[1] > var_exp[2]
    # Orthogonal principal projections (off-diagonal dot product ~ 0)
    cov_off = float(np.dot(proj[:, 0], proj[:, 1]))
    ortho_tol = 1e-8
    assert abs(cov_off) < ortho_tol


def test_tica_replicate_boundary_isolation_and_fail_fast() -> None:
    """Verifies TICA produces identical eigenvalues regardless of replicate order and fails on short reps."""
    t = np.linspace(0.0, 6.0 * np.pi, 80)
    rep1 = np.column_stack([np.sin(t), np.cos(t), np.sin(2.0 * t)])
    rep2 = np.column_stack([np.sin(t + 1.0), np.cos(t + 1.0), np.cos(2.0 * t)])

    proj_ab, var_ab, k_ab = compute_tica([rep1, rep2], lag_steps=5, variance_cutoff=0.95)
    proj_ba, var_ba, k_ba = compute_tica([rep2, rep1], lag_steps=5, variance_cutoff=0.95)
    assert k_ab == k_ba
    assert proj_ab.shape == (160, k_ab)
    assert proj_ba.shape == (160, k_ba)
    np.testing.assert_allclose(var_ab, var_ba, atol=1e-10)

    with pytest.raises(ValueError, match="shorter than TICA lag steps"):
        compute_tica([rep1[:4]], lag_steps=5, variance_cutoff=0.90)


def test_noise_reassignment_and_frechet_medoid_ranking() -> None:
    """Verifies 0% HDBSCAN noise discard, exact Fréchet medoid index, and rank ordering."""
    # Two well-separated clusters in 3D (1 heavy atom = 3 coords)
    # Cluster 0: 3 points around (0,0,0), exact medoid is index 1 (0,0,0)
    # Cluster 1: 5 points around (10,0,0), exact medoid is index 5 (10,0,0)
    # Frame 8 is noise (-1) at (0.1, 0, 0) -> must reassign to cluster 0
    coords = np.array(
        [
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [9.0, 0.0, 0.0],
            [9.5, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.5, 0.0, 0.0],
            [11.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    raw_labels = np.array([0, 0, 0, 1, 1, 1, 1, 1, -1], dtype=np.int64)
    clean_labels = reassign_noise_to_nearest_medoid(raw_labels, coords)
    assert int(np.sum(clean_labels == -1)) == 0
    assert int(clean_labels[8]) == 0

    umap_2d = coords[:, :2]
    proj = coords[:, :2]
    time_map = [
        FrameTimeEntry(
            global_frame=i,
            raw_frame=i * 10,
            replicate="rep_1" if i < len(coords) // 2 else "rep_2",
            time_ns=float(i),
        )
        for i in range(len(coords))
    ]
    stats = compute_basin_statistics(
        labels=clean_labels,
        coords=coords,
        umap_2d=umap_2d,
        proj=proj,
        time_map=time_map,
    )
    expected_basins = 2
    expected_top_medoid = 5
    expected_second_medoid = 1
    assert len(stats) == expected_basins
    # Basin #1 must be cluster 1 (5 frames > 4 frames)
    assert stats[0].rank == 1
    assert stats[0].raw_cluster_id == 1
    assert stats[0].medoid_frame == expected_top_medoid
    expected_second_rank = 2
    assert stats[1].rank == expected_second_rank
    assert stats[1].raw_cluster_id == 0
    assert stats[1].medoid_frame == expected_second_medoid

    with pytest.raises(RuntimeError, match="zero valid non-noise clusters"):
        reassign_noise_to_nearest_medoid(np.array([-1, -1], dtype=np.int64), coords[:2])


def test_compute_fes_2d_boltzmann_invariants_and_static_report(tmp_path: Path) -> None:
    """Verifies Boltzmann FES min(dG)==0, NaN masking, temperature scaling, PNG and PyMOL output."""
    rng = np.random.default_rng(123)
    c1 = np.concatenate([rng.normal(-2.0, 0.4, 300), rng.normal(2.0, 0.5, 150)])
    c2 = np.concatenate([rng.normal(0.0, 0.4, 300), rng.normal(1.0, 0.5, 150)])

    xc_300, yc_300, dg_300 = compute_fes_2d(c1, c2, temp_k=300.0, bins=40)
    _, _, dg_600 = compute_fes_2d(c1, c2, temp_k=600.0, bins=40)
    expected_bins = 40
    assert len(xc_300) == expected_bins
    assert len(yc_300) == expected_bins
    assert float(np.nanmin(dg_300)) == pytest.approx(0.0, abs=1e-12)
    assert bool(np.any(np.isnan(dg_300)))
    # Linear temperature scaling of dG = -kB * T * ln(P/P_max)
    valid = ~np.isnan(dg_300)
    np.testing.assert_allclose(dg_600[valid], 2.0 * dg_300[valid], rtol=1e-9, atol=1e-9)

    # Render static PNG + PyMOL script
    n = len(c1)
    umap_2d = np.column_stack([c1, c2])
    labels = np.array([0] * 300 + [1] * 150, dtype=np.int64)
    time_map = [
        FrameTimeEntry(global_frame=i, raw_frame=i, replicate="rep_1", time_ns=float(i) * 0.1)
        for i in range(n)
    ]
    medoids = [
        BasinStatPayload(
            rank=1,
            raw_cluster_id=0,
            population_count=300,
            population_pct=66.67,
            medoid_frame=10,
            medoid_time_ns=1.0,
            medoid_replicate="rep_1",
            compactness_spread=0.45,
            replicate_breakdown={"rep_1": 300},
            umap_coords=(-2.0, 0.0),
            pca_coords=(-2.0, 0.0),
        ),
        BasinStatPayload(
            rank=2,
            raw_cluster_id=1,
            population_count=150,
            population_pct=33.33,
            medoid_frame=350,
            medoid_time_ns=35.0,
            medoid_replicate="rep_1",
            compactness_spread=0.55,
            replicate_breakdown={"rep_1": 150},
            umap_coords=(2.0, 1.0),
            pca_coords=(2.0, 1.0),
        ),
    ]
    png_path = tmp_path / "landscape.png"
    _render_static_landscape_png(
        umap_2d=umap_2d,
        proj=umap_2d,
        labels=labels,
        medoids=medoids,
        time_map=time_map,
        temp_k=310.15,
        png_path=png_path,
    )
    assert png_path.is_file()
    assert png_path.stat().st_size > 0

    pml_path = tmp_path / "inspect_clusters.pml"
    _write_pymol_session(medoids, pml_path)
    pml_txt = pml_path.read_text(encoding="utf-8")
    assert "sbdd extract-medoids" in pml_txt
    assert "Basin #1" in pml_txt


class _FakeTimestep:
    def __init__(self, frame: int, time: float) -> None:
        self._frame = frame
        self._time = time

    @property
    def frame(self) -> int:
        return self._frame

    @property
    def time(self) -> float:
        return self._time


class _FakeTraj:
    def __init__(self, times_ps: list[float]) -> None:
        self._steps = [_FakeTimestep(i, t) for i, t in enumerate(times_ps)]

    def __len__(self) -> int:
        return len(self._steps)

    def __getitem__(self, idx: int) -> _FakeTimestep:
        return self._steps[idx]

    def __iter__(self) -> Iterator[_FakeTimestep]:
        return iter(self._steps)


class _FakeTimeUniverse:
    def __init__(self, times_ps: list[float]) -> None:
        self._traj = _FakeTraj(times_ps)

    @property
    def trajectory(self) -> _FakeTraj:
        return self._traj


def test_find_exact_frame_by_time_and_adapter_contracts(tmp_path: Path) -> None:
    """Verifies exact medoid frame timestamp matching, fail-fast tolerance, and adapter contracts."""
    u = _FakeTimeUniverse([0.0, 500.0, 1000.0, 1500.0])
    expected_frame = 2
    assert find_exact_frame_by_time(u, 1.0, "rep_1", 1) == expected_frame
    with pytest.raises(ValueError, match="not found"):
        find_exact_frame_by_time(u, 5.0, "rep_1", 1)

    reg = EngineRegistry()
    register_analysis_adapters(
        reg,
        gromacs_bin="/opt/containers/bin/gmx",
        schrodinger_bin="/opt/containers/bin/schrodinger",
    )
    cl_ad = reg.get("analysis", MD_CLUSTER_ENGINE_NAME)
    me_ad = reg.get("analysis", MD_MEDOIDS_ENGINE_NAME)
    assert isinstance(cl_ad, MdClusterAdapter)
    assert isinstance(me_ad, MedoidExtractAdapter)
    assert cl_ad.default_resources().gpus == 0
    assert me_ad.default_resources().gpus == 0

    cl_cmd = cl_ad.build_command(
        {"ref_pdb": tmp_path / "ref.pdb", "xtc_0": tmp_path / "r1.xtc"},
        tmp_path,
        MdClusterTaskConfig(system_name="sys1", rep_names=("rep_1",)),
    )
    assert "--algorithm" in cl_cmd.argv

    me_cmd = me_ad.build_command(
        {
            "spec_json": tmp_path / "spec.json",
            "ref_pdb": tmp_path / "ref.pdb",
            "xtc_0": tmp_path / "r1.xtc",
        },
        tmp_path,
        MedoidExtractTaskConfig(
            system_name="sys1", clustering_name="Ligand_auto_kmeans", rep_names=("rep_1",)
        ),
    )
    assert "/opt/containers/bin/schrodinger" in me_cmd.argv


class _StubClusterAdapter(EngineAdapter):
    @property
    def stage(self) -> StageName:
        return "analysis"

    @property
    def engine_name(self) -> str:
        return MD_CLUSTER_ENGINE_NAME

    def config_schema(self) -> type[MdClusterTaskConfig]:
        return MdClusterTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(cpus=2, mem_gb=4, gpus=0, walltime_minutes=15)

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del staged_inputs, work_dir
        cfg = MdClusterTaskConfig.model_validate(config)
        manifest = ClustersManifestPayload(
            system=cfg.system_name,
            n_frames=20,
            n_clusters=2,
            align_group=cfg.align_group,
            cluster_group=cfg.cluster_group,
            dim_reduction=cfg.dim_reduction,
            algorithm=cfg.algorithm,
            html_report="macro_clustering_interactive.html",
            png_overview="macro_clustering_landscape.png",
            pymol_session="inspect_clusters.pml",
            basins=(
                BasinStatPayload(
                    rank=1,
                    raw_cluster_id=0,
                    population_count=14,
                    population_pct=70.0,
                    medoid_frame=5,
                    medoid_time_ns=5.0,
                    medoid_replicate="rep_1",
                    compactness_spread=0.42,
                    replicate_breakdown={"rep_1": 14},
                    umap_coords=(0.1, 0.2),
                    pca_coords=(0.3, 0.4),
                ),
                BasinStatPayload(
                    rank=2,
                    raw_cluster_id=1,
                    population_count=6,
                    population_pct=30.0,
                    medoid_frame=15,
                    medoid_time_ns=15.0,
                    medoid_replicate="rep_1",
                    compactness_spread=0.61,
                    replicate_breakdown={"rep_1": 6},
                    umap_coords=(2.1, 2.2),
                    pca_coords=(2.3, 2.4),
                ),
            ),
            feature_metadata=FeatureMetaPayload(
                align_group=cfg.align_group,
                cluster_group=cfg.cluster_group,
                dim_reduction=cfg.dim_reduction,
                n_frames=20,
                n_features=6,
                n_align_atoms=4,
                n_cluster_atoms=2,
                cluster_atom_indices=(0, 1),
                cluster_atom_names=("C1", "C2"),
                cluster_resnames=("RYZ",),
                k_components=2,
                variance_explained=(0.8, 0.2),
            ),
        ).model_dump_json()
        script = (
            "from pathlib import Path; "
            "[Path(n).write_text('ok\\n', encoding='utf-8') for n in ("
            "'cluster_labels.npy', 'frame_time_map.json', "
            "'macro_clustering_landscape.png', 'macro_clustering_interactive.html', "
            "'inspect_clusters.pml', 'reference.pdb')]; "
            f"Path('clusters_manifest.json').write_text({manifest!r}, encoding='utf-8')"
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
        return MdClusterAdapter().collect_outputs(work_dir, output_prefix)


class _StubMedoidAdapter(EngineAdapter):
    @property
    def stage(self) -> StageName:
        return "analysis"

    @property
    def engine_name(self) -> str:
        return MD_MEDOIDS_ENGINE_NAME

    def config_schema(self) -> type[MedoidExtractTaskConfig]:
        return MedoidExtractTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(cpus=2, mem_gb=4, gpus=0, walltime_minutes=15)

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del work_dir, config
        spec_path = staged_inputs["spec_json"]
        script = (
            "import json; from pathlib import Path; "
            f"spec = json.loads(Path({str(spec_path)!r}).read_text(encoding='utf-8')); "
            "cl = spec['clusters'][0]; "
            "fname = f\"{spec['system_name']}_{spec['clustering_name']}_c{cl['rank']}\"; "
            "fdir = Path('frames') / fname; fdir.mkdir(parents=True, exist_ok=True); "
            "(fdir / 'receptor.pdb').write_text('ATOM\\n', encoding='utf-8'); "
            "(fdir / 'receptor.mae').write_text('MAE\\n', encoding='utf-8'); "
            "lig = spec['ligand']; "
            "pname = f\"{fname}_{lig['res_name']}_centroid\"; "
            "pdir = Path('poses') / pname; pdir.mkdir(parents=True, exist_ok=True); "
            "(pdir / f\"{lig['res_name']}_pose.sdf\").write_text('SDF\\n', encoding='utf-8'); "
            "(pdir / f\"{lig['res_name']}_pose.mae\").write_text('MAE\\n', encoding='utf-8'); "
            "rec = {"
            "'frames': [{'target_name': spec['target_name'], 'frame_name': fname, "
            "'source_cluster_id': cl['cluster_id'], 'parent_frame_id': spec['parent_frame_id'], "
            "'rank': cl['rank'], 'pdb_relpath': f'frames/{fname}/receptor.pdb', "
            "'mae_relpath': f'frames/{fname}/receptor.mae', "
            "'pdb_logical_name': f'frame_pdb_{fname}', 'mae_logical_name': f'frame_mae_{fname}'}], "
            "'poses': [{'frame_name': fname, 'pose_name': pname, 'inchikey': lig['inchikey'], "
            "'res_name': lig['res_name'], 'state_id': lig['state_id'], 'is_primary_ligand': True, "
            "'sdf_relpath': f'poses/{pname}/{lig[\"res_name\"]}_pose.sdf', "
            "'mae_relpath': f'poses/{pname}/{lig[\"res_name\"]}_pose.mae', "
            "'sdf_logical_name': f'pose_sdf_{pname}', 'mae_logical_name': f'pose_mae_{pname}'}], "
            "'systems': [{'target_name': spec['target_name'], "
            "'system_name': f\"{fname}_{lig['res_name']}\", 'frame_name': fname, "
            "'membrane': spec['membrane'], 'ligand_pose_name': pname, "
            "'ligand_state_id': lig['state_id'], 'cofactor_pose_names': []}]}; "
            "Path('medoids_receipt.json').write_text(json.dumps(rec), encoding='utf-8')"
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
        return MedoidExtractAdapter().collect_outputs(work_dir, output_prefix)


def test_cluster_and_extract_medoids_end_to_end_local(tmp_path: Path) -> None:
    """Full local 3NF roundtrip: cluster -> ClusteringRun/TrajectoryCluster -> extract-medoids."""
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
    artifacts = {
        "receptors/t1/f1.pdb": "ATOM\n",
        "substances/ryz/state1.sdf": "SDF\n",
        "systems/sys1/md/clean/rep1/trajectory_clean.xtc": "XTC\n",
        "systems/sys1/md/clean/rep1/complex_ref.pdb": "PDB\n",
        "systems/sys1/md/clean/rep1/complex_clean.ndx": "[ Protein ]\n1\n",
    }
    refs = {}
    for k, body in artifacts.items():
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
        subst, _ = upsert_substance(
            s,
            inchikey="AAAAAAAAAAAAAA-BBBBBBBBBB-N",
            smiles="CCO",
            name="ryz",
            res_name="RYZ",
            substance_type="ligand",
        )
        state = upsert_substance_state(
            s,
            substance_id=subst.id,
            state_hash="h1",
            isomeric_smiles="CCO",
            sdf_artifact_key="substances/ryz/state1.sdf",
            formal_charge=0,
        )
        upsert_structural_pose(
            s,
            substance_state_id=state.id,
            receptor_frame_id=frame.id,
            name="f1_RYZ",
            role="ligand",
            res_name="RYZ",
            chain_id="A",
            resnum=1,
            origin="crystal",
            artifact_key="substances/ryz/state1.sdf",
        )
        md_sys = upsert_md_system_for_frame(
            s,
            target_id=tgt.id,
            receptor_frame_id=frame.id,
            name="sys1",
            ligand_state_id=state.id,
            cofactors=(),
        )
        md_sys.state = "ready"
        s.flush()
        update_trajectory_replicate_cleaned(
            s,
            md_system_id=md_sys.id,
            replicate=1,
            name="sys1_rep1",
            cleaned_end_ns=20.0,
            clean_xtc_key="systems/sys1/md/clean/rep1/trajectory_clean.xtc",
            ref_pdb_key="systems/sys1/md/clean/rep1/complex_ref.pdb",
            clean_ndx_key="systems/sys1/md/clean/rep1/complex_clean.ndx",
        )

    pipe_cfg = PipelineConfig(
        cluster_name="test-cluster",
        storage=StorageConfig(backend="nfs", nfs_root=store_root),
        slurm=SlurmClusterConfig(partition="main"),
        tools=ToolRuntimeConfig(gromacs_bin="gmx", schrodinger_bin="schrodinger"),
    )
    reg = EngineRegistry()
    reg.register(_StubClusterAdapter())
    reg.register(_StubMedoidAdapter())

    # 1. Run clustering locally and persist to 3NF DB
    c_res = run_cluster(
        proj_dir,
        store,
        pipe_cfg,
        cluster_group="Ligand",
        algorithm="auto_kmeans",
        local=True,
        save=True,
        registry=reg,
    )
    assert c_res.execution_mode == "local"
    assert c_res.saved_runs == 1
    assert len(c_res.previews) == 1

    with project_session(proj_dir, create_if_missing=False) as s:
        runs = list_clustering_runs(s, name="Ligand_auto_kmeans")
        assert len(runs) == 1
        basins = list_clusters_for_run(s, clustering_run_id=runs[0].id)
        expected_basins = 2
        assert len(basins) == expected_basins
        assert basins[0].medoid_replicate == 1

    # 2. Duplicate save without --overwrite fails fast
    with pytest.raises(OrchestrationError, match="already exists"):
        run_cluster(
            proj_dir,
            store,
            pipe_cfg,
            cluster_group="Ligand",
            algorithm="auto_kmeans",
            local=True,
            save=True,
            overwrite=False,
            registry=reg,
        )

    # 3. Extract rank #1 medoid locally -> creates ReceptorFrame + StructuralPose + MdSystem
    m_res = run_extract_medoids(
        proj_dir,
        store,
        pipe_cfg,
        clustering="Ligand_auto_kmeans",
        ranks=["#1"],
        local=True,
        registry=reg,
    )
    assert m_res.execution_mode == "local"
    assert m_res.frames_upserted == 1
    assert m_res.poses_upserted == 1
    assert m_res.systems_upserted == 1

    with project_session(proj_dir, create_if_missing=False) as s:
        med_frame = get_receptor_frame_by_name(s, "sys1_Ligand_auto_kmeans_c1")
        assert med_frame.source_type == "md_centroid"
        assert med_frame.source_cluster_id is not None
        med_systems = query_md_systems(s, systems=["sys1_Ligand_auto_kmeans_c1_RYZ"])
        assert len(med_systems) == 1
        assert med_systems[0].ligand_pose_id is not None
