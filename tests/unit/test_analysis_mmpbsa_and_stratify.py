"""Combat-grade unit tests for MM-PBSA/GBSA worker, adapter, stratification, and 3NF service."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Final

import numpy as np
from pydantic import BaseModel
import pytest

from sbdd.config.pipeline import PipelineConfig, SlurmClusterConfig, StorageConfig
from sbdd.config.project import ProjectConfig
from sbdd.db import (
    ClusterBasinInput,
    MdSystem,
    ReceptorFrame,
    Substance,
    SubstanceState,
    Target,
    TrajectoryReplicate,
    list_clustering_runs,
    list_clusters_for_run,
    list_mmpbsa_replicates,
    open_project_db,
    register_artifact,
    save_clustering_run,
    session_scope,
)
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.analysis.adapters import (
    GMX_MMPBSA_ENGINE_NAME,
    GmxMmpbsaAdapter,
    MmpbsaTaskConfig,
)
from sbdd.engines.analysis.manifold import FrameTimeEntry
from sbdd.engines.analysis.stratify import (
    StratifyReplicateInput,
    compute_replicate_mad,
    detect_plateaus_exclusion,
    stratify_system_mmpbsa,
    zero_phase_ema,
)
from sbdd.engines.gromacs.mmpbsa import (
    DEFAULT_MMPBSA_TEMPLATES_DIR,
    MmpbsaMethod,
    render_decomp_mmpbsa_input,
    render_primary_mmpbsa_input,
    resolve_mmpbsa_template_name,
    sanitize_mmpbsa_delta_csv,
)
from sbdd.orchestration.contracts import CommandSpec, ResourceSpec, StageName
from sbdd.orchestration.free_energy_service import run_mmpbsa, run_stratify
from sbdd.orchestration.registry import EngineAdapter, EngineRegistry
from sbdd.storage import NfsArtifactStore

_EXPECTED_SANITIZED_LINES: Final[int] = 4
_JUMP_START_NS: Final[float] = 12.0
_JUMP_MID_NS: Final[float] = 13.0
_JUMP_END_NS: Final[float] = 14.0
_MAD_FLOOR: Final[float] = 0.04
_TOTAL_STRAT_SAMPLES: Final[int] = 62
_EXPECTED_CPUS: Final[int] = 4
_REP_TWO: Final[int] = 2
_SPLIT_NS: Final[float] = 9.5
_SPLIT_FRAME: Final[int] = 10
_EXPECTED_REPLICATES: Final[int] = 2


def test_sanitize_mmpbsa_delta_csv_and_fail_fast(tmp_path: Path) -> None:
    raw_csv = tmp_path / "thermodynamics_mmpbsa_pb.csv"
    raw_csv.write_text(
        "COMPLEX:\n"
        "Frame #,VDWAALS,EEL,TOTAL\n"
        "1,-100.0,-200.0,-300.0\n"
        "\n"
        "DELTA Energy Terms\n"
        "Frame #,VDWAALS,EEL,EPB,ENPOLAR,TOTAL\n"
        "1,-35.0,-12.0,15.0,-4.0,-36.0\n"
        "2,-34.0,-11.0,14.0,-3.0,-34.0\n"
        "3,-36.0,-13.0,16.0,-5.0,-38.0\n"
        "Average,-35.0,-12.0,15.0,-4.0,-36.0\n"
        "Std. Dev.,1.0,1.0,1.0,1.0,2.0\n"
        "Std. Err.,0.5,0.5,0.5,0.5,1.15\n",
        encoding="utf-8",
    )

    vals = sanitize_mmpbsa_delta_csv(raw_csv)
    assert vals == pytest.approx([-36.0, -34.0, -38.0])
    assert (tmp_path / "raw_thermodynamics_mmpbsa_pb.csv").exists()
    sanitized_lines = raw_csv.read_text(encoding="utf-8").splitlines()
    assert len(sanitized_lines) == _EXPECTED_SANITIZED_LINES
    assert sanitized_lines[0].startswith("Frame #")

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("COMPLEX:\nFrame #,VDWAALS\n1,-10.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="DELTA"):
        sanitize_mmpbsa_delta_csv(bad_csv)

    empty_delta = tmp_path / "empty_delta.csv"
    empty_delta.write_text(
        "DELTA Energy Terms\nFrame #,TOTAL\nAverage,-10.0\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Zero numeric frame rows"):
        sanitize_mmpbsa_delta_csv(empty_delta)


@pytest.mark.parametrize(
    ("method", "is_membrane", "expected_tmpl", "expected_eff"),
    [
        ("auto", True, "pb_mem.in", "pb"),
        ("auto", False, "gb.in", "gb"),
        ("pb", True, "pb_mem.in", "pb"),
        ("pb", False, "pb_solv.in", "pb"),
        ("gb", True, "gb.in", "gb"),
        ("gb", False, "gb.in", "gb"),
    ],
)
def test_mmpbsa_template_resolution_and_rendering(
    method: MmpbsaMethod,
    is_membrane: bool,
    expected_tmpl: str,
    expected_eff: str,
) -> None:
    tmpl_name, eff = resolve_mmpbsa_template_name(method, is_membrane=is_membrane)
    assert tmpl_name == expected_tmpl
    assert eff == expected_eff

    tmpl_path = DEFAULT_MMPBSA_TEMPLATES_DIR / tmpl_name
    assert tmpl_path.exists()
    rendered = render_primary_mmpbsa_input(
        tmpl_path.read_text(encoding="utf-8"),
        start_frame=10,
        step_frames=5,
        temp_k=310.15,
        salt_conc=0.15,
        gb_model=2,
        membrane_thickness=36.5 if is_membrane else None,
        emem=7.0,
        indi=4.0,
        fillratio=1.25,
    )
    assert "{" not in rendered and "}" not in rendered
    assert "startframe = 10" in rendered
    assert "interval = 5" in rendered

    decomp_path = DEFAULT_MMPBSA_TEMPLATES_DIR / "decomp_gb.in"
    rendered_decomp = render_decomp_mmpbsa_input(
        decomp_path.read_text(encoding="utf-8"),
        start_frame=10,
        step_frames=5,
        temp_k=310.15,
        salt_conc=0.15,
        gb_model=2,
    )
    assert "{" not in rendered_decomp and "}" not in rendered_decomp
    assert "idecomp = 2" in rendered_decomp


@pytest.mark.parametrize(
    ("paradigm", "z_crit"),
    [
        ("adaptive_zscore", 3.0),
        ("macro_step", 1.5),
        ("running_range", 1.5),
        ("inverted_vel", 1.0),
    ],
)
def test_plateau_detection_excludes_step_jump_and_preserves_quiescent_basins(
    paradigm: str, z_crit: float
) -> None:
    times = np.linspace(0.0, 30.0, 301, dtype=np.float64)
    rmsd = np.where(
        times < _JUMP_START_NS,
        1.0,
        np.where(
            times > _JUMP_END_NS,
            4.5,
            1.0 + 3.5 * (times - _JUMP_START_NS) / 2.0,
        ),
    )
    clusters = np.where(times < _JUMP_MID_NS, 0, 1).astype(np.int64)

    smoothed = zero_phase_ema(rmsd, times, 0.5)
    assert smoothed.shape == rmsd.shape
    mad = compute_replicate_mad(rmsd, smoothed)
    assert mad >= _MAD_FLOOR

    mask, _, _ = detect_plateaus_exclusion(
        times,
        rmsd,
        clusters,
        paradigm=paradigm,
        tau_ns=0.4,
        z_crit=z_crit,
        buffer_ns=0.5,
        min_dwell_ns=4.0,
        enforce_cluster=True,
    )
    idx_jump = int(np.argmin(np.abs(times - _JUMP_MID_NS)))
    idx_plat0 = int(np.argmin(np.abs(times - 5.0)))
    idx_plat1 = int(np.argmin(np.abs(times - 23.0)))
    assert int(mask[idx_jump]) == 0
    assert int(mask[idx_plat0]) == 1
    assert int(mask[idx_plat1]) == 1


def test_stratify_system_mmpbsa_excludes_transient_basin_and_computes_sem(
    tmp_path: Path,
) -> None:
    times_full = np.linspace(0.0, 30.0, 301, dtype=np.float64)
    rmsd_vals = np.where(
        times_full < _JUMP_START_NS,
        1.0,
        np.where(
            times_full > _JUMP_END_NS,
            5.0,
            1.0 + 4.0 * (times_full - _JUMP_START_NS) / 2.0,
        ),
    )

    sample_times = np.linspace(0.0, 30.0, 31, dtype=np.float64)
    labels_list: list[int] = []
    time_map_entries: list[dict[str, str | int | float]] = []
    manifest_records: list[StratifyReplicateInput] = []

    for rep_idx, offset in ((1, 0.0), (2, -2.0)):
        rep_label = f"rep_{rep_idx}"
        rmsd_csv = tmp_path / f"{rep_label}_rmsd.csv"
        rmsd_lines = ["Time_ns,Prot_BB_RMSD_A,Lig_LIG_Heavy_RMSD_A"]
        for t, r in zip(times_full, rmsd_vals, strict=True):
            rmsd_lines.append(f"{t:.3f},1.2,{r:.4f}")
        rmsd_csv.write_text("\n".join(rmsd_lines) + "\n", encoding="utf-8")

        mm_csv = tmp_path / f"{rep_label}_mmpbsa.csv"
        mm_lines = ["Frame #,TOTAL"]
        for idx, t in enumerate(sample_times, start=1):
            if t < _JUMP_START_NS:
                cid, dg = 0, -30.0 + offset
            elif t <= _JUMP_END_NS:
                cid, dg = 2, -10.0 + offset
            else:
                cid, dg = 1, -20.0 + offset
            labels_list.append(cid)
            entry = FrameTimeEntry(
                global_frame=len(labels_list) - 1,
                replicate=rep_label,
                raw_frame=idx - 1,
                time_ns=float(t),
            )
            time_map_entries.append(
                {
                    "global_frame": entry.global_frame,
                    "replicate": entry.replicate,
                    "raw_frame": entry.raw_frame,
                    "time_ns": entry.time_ns,
                }
            )
            mm_lines.append(f"{idx},{dg:.3f}")
        mm_csv.write_text("\n".join(mm_lines) + "\n", encoding="utf-8")
        manifest_records.append(
            StratifyReplicateInput(
                replicate=rep_label, mmpbsa_csv=mm_csv, rmsd_csv=rmsd_csv
            )
        )

    labels_path = tmp_path / "cluster_labels.npy"
    np.save(labels_path, np.asarray(labels_list, dtype=np.int64))
    time_map_path = tmp_path / "frame_time_map.json"
    time_map_path.write_text(json.dumps(time_map_entries, indent=2), encoding="utf-8")

    out_json = tmp_path / "stratification_summary.json"
    out_plot = tmp_path / "stratified_rmsd.png"
    out_ts = tmp_path / "stratified_timeseries.tsv"

    summary = stratify_system_mmpbsa(
        system_name="SYS_STRAT",
        labels_path=labels_path,
        time_map_path=time_map_path,
        manifest_records=manifest_records,
        plateau_enabled=True,
        paradigm="macro_step",
        smoothing_tau_ns=0.4,
        significance_z_crit=1.5,
        dilation_buffer_ns=0.8,
        min_dwell_ns=4.0,
        enforce_cluster_continuity=True,
        out_json=out_json,
        out_plot=out_plot,
        out_timeseries=out_ts,
    )

    assert out_json.exists() and out_json.stat().st_size > 0
    assert out_plot.exists() and out_plot.stat().st_size > 0
    assert out_ts.exists() and out_ts.stat().st_size > 0
    assert summary.total_independent_samples == _TOTAL_STRAT_SAMPLES
    assert summary.equilibrium_samples < _TOTAL_STRAT_SAMPLES

    by_cid = {c.cluster_id: c for c in summary.clusters}
    assert by_cid[0].equilibrium_state == "equilibrium"
    assert by_cid[0].delta_g_mean == pytest.approx(-31.0, abs=1e-3)
    assert by_cid[0].delta_g_sem == pytest.approx(1.0, abs=1e-3)
    assert by_cid[1].equilibrium_state == "equilibrium"
    assert by_cid[1].delta_g_mean == pytest.approx(-21.0, abs=1e-3)
    assert by_cid[1].delta_g_sem == pytest.approx(1.0, abs=1e-3)
    assert by_cid[2].equilibrium_state == "transient_excluded"
    assert by_cid[2].delta_g_mean is None
    assert by_cid[2].plateau_samples == 0
    assert sum(c.population_fraction for c in summary.clusters) == pytest.approx(
        1.0, abs=1e-3
    )


def test_gmx_mmpbsa_adapter_contract_and_fail_fast(tmp_path: Path) -> None:
    adapter = GmxMmpbsaAdapter(gmx_mmpbsa_bin="/opt/containers/bin/gmx_MMPBSA")
    staged = {
        "clean_xtc": Path("../in/trajectory_clean.xtc"),
        "ref_pdb": Path("../in/complex_ref.pdb"),
        "topol": Path("../in/sys_dry.prmtop"),
        "ndx": Path("../in/complex_clean.ndx"),
    }
    cfg_mem = MmpbsaTaskConfig(
        system_name="SYS_MEM",
        replicate=1,
        ligand_resname="RYZ",
        start_ns=1.0,
        sample_interval_ps=500.0,
        temp_k=310.15,
        salt_conc=0.15,
        cpus=_EXPECTED_CPUS,
        method="auto",
        membrane=True,
        membrane_thickness=35.0,
        decomp=True,
    )
    cmd = adapter.build_command(staged, tmp_path, cfg_mem)
    assert "--membrane" in cmd.argv
    assert "35.0" in cmd.argv
    assert "--decomp" in cmd.argv
    assert cmd.resources is not None and cmd.resources.cpus == _EXPECTED_CPUS

    cfg_bad_mem = cfg_mem.model_copy(update={"membrane_thickness": None})
    with pytest.raises(OrchestrationError, match="membrane_thickness"):
        adapter.build_command(staged, tmp_path, cfg_bad_mem)


class _StubMmpbsaAdapter(EngineAdapter):
    @property
    def stage(self) -> StageName:
        return "analysis"

    @property
    def engine_name(self) -> str:
        return GMX_MMPBSA_ENGINE_NAME

    def config_schema(self) -> type[MmpbsaTaskConfig]:
        return MmpbsaTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(cpus=2, mem_gb=4, gpus=0, walltime_minutes=30)

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del staged_inputs, work_dir
        cfg = MmpbsaTaskConfig.model_validate(config)
        offset = -2.0 if cfg.replicate == _REP_TWO else 0.0
        script = (
            "from pathlib import Path\n"
            "import json\n"
            f"offset = {offset!r}\n"
            "lines = ['Frame #,TOTAL']\n"
            "vals = []\n"
            "for idx in range(1, 21):\n"
            "    v = (-30.0 if idx <= 10 else -20.0) + offset\n"
            "    vals.append(v)\n"
            "    lines.append(f'{idx},{v:.3f}')\n"
            "Path('thermodynamics_mmpbsa_pb.csv').write_text('\\n'.join(lines) + '\\n', encoding='utf-8')\n"
            "Path('thermodynamics_mmpbsa_pb.dat').write_text('DELTA TOTAL = -25.0\\n', encoding='utf-8')\n"
            "mean_v = sum(vals) / len(vals)\n"
            "summary = {\n"
            "  'method': 'gb', 'n_frames': len(vals), 'delta_g_mean': round(mean_v, 4),\n"
            "  'delta_g_sem': 0.5, 'delta_g_std': 2.0, 'start_frame': 1, 'step_frames': 1, 'has_decomp': False\n"
            "}\n"
            "Path('mmpbsa_summary.json').write_text(json.dumps(summary), encoding='utf-8')\n"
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
        return GmxMmpbsaAdapter().collect_outputs(work_dir, output_prefix)


def _seed_mmpbsa_project(tmp_path: Path) -> tuple[Path, NfsArtifactStore, PipelineConfig]:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    store_root = tmp_path / "store"
    proj_store = store_root / "mmpbsa_demo"
    proj_store.mkdir(parents=True)
    store = NfsArtifactStore(root_dir=proj_store)

    proj_cfg = ProjectConfig(project_id="mmpbsa_demo")
    (proj_dir / "project.yaml").write_text(
        json.dumps(proj_cfg.to_concise_yaml_dict()), encoding="utf-8"
    )
    pipeline_cfg = PipelineConfig(
        cluster_name="unit-test",
        storage=StorageConfig(backend="nfs", nfs_root=store_root),
        slurm=SlurmClusterConfig(partition="main"),
    )

    ref_pdb_ref = store.put_bytes("systems/SYS1/md/clean/rep_1/ref.pdb", b"ATOM 1 CA ALA A 1\n")
    ndx_ref = store.put_bytes(
        "systems/SYS1/md/clean/rep_1/clean.ndx",
        b"[ MMPBSA_REC ]\n1\n[ MMPBSA_LIG ]\n2\n",
    )
    prmtop_ref = store.put_bytes("systems/SYS1/md/setup/dry.prmtop", b"%VERSION\n")

    labels_all: list[int] = []
    time_map_all: list[dict[str, str | int | float]] = []
    rep_refs: dict[int, tuple[str, str]] = {}

    for rep_idx in (1, 2):
        xtc_r = store.put_bytes(
            f"systems/SYS1/md/clean/rep_{rep_idx}/trajectory_clean.xtc", b"XTC"
        )
        rmsd_lines = ["Time_ns,Prot_BB_RMSD_A,Lig_LIG_Heavy_RMSD_A"]
        for t_i in range(200):
            t_ns = t_i * 0.1
            r_val = 1.0 if t_ns < _SPLIT_NS else 1.05
            rmsd_lines.append(f"{t_ns:.2f},1.0,{r_val:.3f}")
        rmsd_r = store.put_bytes(
            f"systems/SYS1/md/metrics/rep_{rep_idx}/rmsd.csv",
            ("\n".join(rmsd_lines) + "\n").encode("utf-8"),
        )
        rep_refs[rep_idx] = (xtc_r.key, rmsd_r.key)
        for f_i in range(20):
            labels_all.append(0 if f_i < _SPLIT_FRAME else 1)
            entry = FrameTimeEntry(
                global_frame=len(labels_all) - 1,
                replicate=f"rep_{rep_idx}",
                raw_frame=f_i,
                time_ns=float(f_i),
            )
            time_map_all.append(
                {
                    "global_frame": entry.global_frame,
                    "replicate": entry.replicate,
                    "raw_frame": entry.raw_frame,
                    "time_ns": entry.time_ns,
                }
            )

    lbl_tmp = tmp_path / "labels_seed.npy"
    np.save(lbl_tmp, np.asarray(labels_all, dtype=np.int64))
    labels_ref = store.put_file("systems/SYS1/md/clusters/h1/cluster_labels.npy", lbl_tmp)
    tmap_ref = store.put_bytes(
        "systems/SYS1/md/clusters/h1/frame_time_map.json",
        json.dumps(time_map_all).encode("utf-8"),
    )

    engine, factory = open_project_db(proj_dir, create_if_missing=True)
    with session_scope(factory) as session:
        for ref_obj, kind in (
            (ref_pdb_ref, "pdb"),
            (ndx_ref, "ndx"),
            (prmtop_ref, "prmtop"),
            (labels_ref, "npy"),
            (tmap_ref, "json"),
        ):
            register_artifact(session, ref_obj, kind=kind, overwrite=True)

        tgt = Target(name="T1")
        session.add(tgt)
        session.flush()
        frame = ReceptorFrame(
            target_id=tgt.id,
            name="T1_F1",
            source_type="experimental",
            state="ready",
            artifact_key=ref_pdb_ref.key,
        )
        subst = Substance(
            inchikey="AAAAAAAAAAAAAA-BBBBBBBBBB-N",
            smiles="CC",
            name="LIG1",
            res_name="LIG",
            substance_type="ligand",
        )
        session.add_all([frame, subst])
        session.flush()
        state = SubstanceState(
            substance_id=subst.id,
            state_hash="h1",
            isomeric_smiles="CC",
            formal_charge=0,
        )
        session.add(state)
        session.flush()

        sys_holo = MdSystem(
            target_id=tgt.id,
            receptor_frame_id=frame.id,
            ligand_state_id=state.id,
            name="SYS1",
            state="ready",
            membrane=False,
            prmtop_artifact_key=prmtop_ref.key,
        )
        sys_apo = MdSystem(
            target_id=tgt.id,
            receptor_frame_id=frame.id,
            ligand_state_id=None,
            name="SYS_APO",
            state="ready",
            membrane=False,
            prmtop_artifact_key=prmtop_ref.key,
        )
        session.add_all([sys_holo, sys_apo])
        session.flush()

        for rep_idx in (1, 2):
            xtc_k, rmsd_k = rep_refs[rep_idx]
            register_artifact(session, store.stat(xtc_k), kind="xtc", overwrite=True)
            register_artifact(session, store.stat(rmsd_k), kind="csv", overwrite=True)
            session.add(
                TrajectoryReplicate(
                    md_system_id=sys_holo.id,
                    replicate=rep_idx,
                    name=f"SYS1_rep{rep_idx}",
                    status="cleaned",
                    cleaned_end_ns=20.0,
                    clean_xtc_artifact_key=xtc_k,
                    ref_pdb_artifact_key=ref_pdb_ref.key,
                    clean_ndx_artifact_key=ndx_ref.key,
                    rmsd_csv_artifact_key=rmsd_k,
                )
            )

        session.add(
            TrajectoryReplicate(
                md_system_id=sys_apo.id,
                replicate=1,
                name="SYS_APO_rep1",
                status="cleaned",
                cleaned_end_ns=20.0,
                clean_xtc_artifact_key=rep_refs[1][0],
                ref_pdb_artifact_key=ref_pdb_ref.key,
                clean_ndx_artifact_key=ndx_ref.key,
            )
        )
        save_clustering_run(
            session,
            md_system_id=sys_holo.id,
            name="Ligand_auto_kmeans",
            feature_group="Ligand",
            align_group="Backbone",
            algorithm="auto_kmeans",
            dim_reduction="tica",
            labels_artifact_key=labels_ref.key,
            time_map_artifact_key=tmap_ref.key,
            start_ns=proj_cfg.analysis.start_ns,
            sample_interval_ps=proj_cfg.analysis.sample_interval_ps,
            basins=[
                ClusterBasinInput(
                    cluster_index=0,
                    cluster_rank=1,
                    population_fraction=0.5,
                    frame_count=20,
                    medoid_replicate=1,
                    medoid_frame=5,
                    medoid_time_ns=5.0,
                    compactness_spread=0.3,
                ),
                ClusterBasinInput(
                    cluster_index=1,
                    cluster_rank=2,
                    population_fraction=0.5,
                    frame_count=20,
                    medoid_replicate=1,
                    medoid_frame=15,
                    medoid_time_ns=15.0,
                    compactness_spread=0.4,
                ),
            ],
        )
    engine.dispose()
    return proj_dir, store, pipeline_cfg


def test_mmpbsa_and_stratify_end_to_end_local_3nf(tmp_path: Path) -> None:
    proj_dir, store, pipeline_cfg = _seed_mmpbsa_project(tmp_path)
    registry = EngineRegistry()
    registry.register(_StubMmpbsaAdapter())

    with pytest.raises(OrchestrationError, match="Apo system"):
        run_mmpbsa(
            proj_dir,
            store,
            pipeline_cfg,
            registry=registry,
            systems=["SYS_APO"],
            local=True,
        )

    mm_res = run_mmpbsa(
        proj_dir,
        store,
        pipeline_cfg,
        registry=registry,
        systems=["SYS1"],
        local=True,
    )
    assert mm_res.execution_mode == "local"
    assert mm_res.replicates_saved == _EXPECTED_REPLICATES
    assert len(mm_res.previews) == _EXPECTED_REPLICATES

    engine, factory = open_project_db(proj_dir)
    with session_scope(factory) as session:
        mm_rows = list_mmpbsa_replicates(session)
        assert len(mm_rows) == _EXPECTED_REPLICATES
        assert {r.replicate for r in mm_rows} == {1, 2}

    strat_results = run_stratify(
        proj_dir,
        store,
        system="SYS1",
        plateau_enabled=False,
    )
    assert len(strat_results) == 1
    st = strat_results[0]
    assert st.system_name == "SYS1"
    assert st.equilibrium_mean_delta_g == pytest.approx(-26.0, abs=1e-3)
    assert st.equilibrium_sem_delta_g == pytest.approx(1.0, abs=1e-3)
    assert store.exists(st.summary_artifact_key)
    assert store.exists(st.plot_artifact_key)
    assert store.exists(st.timeseries_artifact_key)

    with session_scope(factory) as session:
        c_runs = list_clustering_runs(session, name="Ligand_auto_kmeans")
        assert len(c_runs) == 1
        assert c_runs[0].equilibrium_delta_g_mean == pytest.approx(-26.0, abs=1e-3)
        clusters = list_clusters_for_run(session, clustering_run_id=c_runs[0].id)
        by_idx = {c.cluster_index: c for c in clusters}
        assert by_idx[0].delta_g_mean == pytest.approx(-31.0, abs=1e-3)
        assert by_idx[1].delta_g_mean == pytest.approx(-21.0, abs=1e-3)
        c_runs[0].start_ns = 99.0

    with pytest.raises(OrchestrationError, match="provenance conflict"):
        run_stratify(proj_dir, store, system="SYS1", plateau_enabled=False)

    engine.dispose()
