"""
File: cli/commands/dock.py
Description: CLI handler for 'sbdd dock' and 'sbdd redock' with 3NF SQLite param_hash caching.

ENGINE ARCHITECTURE POLICY:
  Uni-Dock is the sole primary default GPU docking engine of the platform.
  Glide and GNINA are legacy/optional tools and never drive cache architecture.
  All configured `num_modes` poses per substance are persisted on disk under
  `docking/cache/<frame>/<engine>_<param_hash[:12]>/<inchikey[:2]>/<inchikey>.sdf`
  independent of `DockingRun.name`, and linked Many-to-Many via `DockingRunPose`.
"""

import csv
import json
import math
from pathlib import Path
from typing import Final
import pandas as pd
from rdkit import Chem
from rich.console import Console
from sqlalchemy.orm import Session
from cli.views.tables import render_redocking_table, render_screening_tables
from core.chem.formats.sdf import (
    extract_mol_title,
    parse_mol_float_property,
    write_v2000_sdf,
)
from core.chem.isomorphism import (
    compute_pairwise_symmetry_rmsd_matrix,
    compute_symmetry_rmsd,
)
from core.config import ConfigDict, build_nextflow_args, load_project_configs
from core.config.schemas.docking import build_screen_config_dict
from core.db import (
    DockedPose,
    DockingRun,
    DockingRunPose,
    Library,
    Pose,
    ReceptorFrame,
    Substance,
    System,
    get_session,
    library_substances,
    query_ready_structural_frames,
    resolve_frame_structural_poses,
)
from core.runtime.cache import (
    build_glide_param_hash,
    build_unidock_param_hash,
    compute_file_sha256,
    verify_cached_artifacts,
)
from core.runtime.orchestrator import execute_nextflow
from workers.docking.summarize import export_ranking_tables

type ReceptorPlanEntry = dict[str, str | list[str]]
type LigandPlanEntry = dict[str, str | int | bool]
type SummaryRow = dict[str, float | int | str | None]
type CrossRmsdBucket = dict[tuple[int, int], dict[str, list[tuple[DockedPose, Chem.Mol]]]]

console: Final[Console] = Console()


def _write_text_if_changed(path: Path, content: str) -> None:
    """Writes text atomically only when content differs."""
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return
    path.write_text(content, encoding="utf-8")


def _cached_file_sha256(path: Path, digest_cache: dict[str, str]) -> str:
    """Computes and memoizes file SHA-256 digests within a single planning pass."""
    key = str(path.resolve())
    if key not in digest_cache:
        digest_cache[key] = compute_file_sha256(path)
    return digest_cache[key]


def _resolve_active_engines(screen_cfg: ConfigDict) -> list[str]:
    """Returns ordered list of enabled docking engines (primary: unidock; legacy: glide)."""
    dock_engine = str(screen_cfg["dock_engine"]).strip().lower()
    if dock_engine == "unidock":
        return ["unidock"]
    if dock_engine == "glide":
        return ["glide"]
    if dock_engine == "both":
        return ["unidock", "glide"]
    raise ValueError(f"FATAL: Unsupported dock_engine '{dock_engine}'!")


def _compute_pair_param_hash(
    engine: str,
    screen_cfg: ConfigDict,
    rec_entry: ReceptorPlanEntry,
    lig_sdf: Path,
    lig_mae: Path,
    digest_cache: dict[str, str],
) -> str:
    """Computes deterministic physical param_hash for one (receptor_frame, substance, engine)."""
    if engine == "unidock":
        cof_sdfs = rec_entry["cofactor_sdfs"]
        ion_sdfs = rec_entry["ion_sdfs"]
        cof_hashes = [
            _cached_file_sha256(Path(str(p)), digest_cache)
            for p in (cof_sdfs if isinstance(cof_sdfs, list) else [])
        ]
        ion_hashes = [
            _cached_file_sha256(Path(str(p)), digest_cache)
            for p in (ion_sdfs if isinstance(ion_sdfs, list) else [])
        ]
        return build_unidock_param_hash(
            search_mode=str(screen_cfg["unidock_search_mode"]),
            scoring=str(screen_cfg["unidock_scoring"]),
            refine_step=int(str(screen_cfg["unidock_refine_step"])),
            num_modes=int(str(screen_cfg["unidock_num_modes"])),
            energy_range=float(str(screen_cfg["unidock_energy_range"])),
            epik_penalties=(
                str(screen_cfg["unidock_epik_penalties"]).strip().lower() == "true"
            ),
            autobox_add=float(str(screen_cfg["autobox_add"])),
            seed=int(str(screen_cfg["unidock_seed"])),
            ss_cutoff=float(str(screen_cfg["ss_cutoff"])),
            receptor_pdb_sha256=_cached_file_sha256(
                Path(str(rec_entry["path_pdb"])), digest_cache
            ),
            ref_pose_sdf_sha256=_cached_file_sha256(
                Path(str(rec_entry["ref_sdf"])), digest_cache
            ),
            cofactor_sdf_sha256s=cof_hashes,
            ion_sdf_sha256s=ion_hashes,
            ligand_sdf_sha256=_cached_file_sha256(lig_sdf, digest_cache),
        )
    if engine == "glide":
        cof_maes = rec_entry["cofactor_maes"]
        ion_maes = rec_entry["ion_maes"]
        cof_m_hashes = [
            _cached_file_sha256(Path(str(p)), digest_cache)
            for p in (cof_maes if isinstance(cof_maes, list) else [])
        ]
        ion_m_hashes = [
            _cached_file_sha256(Path(str(p)), digest_cache)
            for p in (ion_maes if isinstance(ion_maes, list) else [])
        ]
        return build_glide_param_hash(
            precision=str(screen_cfg["glide_precision"]),
            poses_per_lig=int(str(screen_cfg["poses_per_lig"])),
            forcefield=str(screen_cfg["glide_forcefield"]),
            epik_penalties=bool(screen_cfg["glide_epik_penalties"]),
            postdock=bool(screen_cfg["glide_postdock"]),
            recep_vscale=float(str(screen_cfg["glide_recep_vscale"])),
            lig_vscale=float(str(screen_cfg["glide_lig_vscale"])),
            recep_ccut=float(str(screen_cfg["glide_recep_ccut"])),
            lig_ccut=float(str(screen_cfg["glide_lig_ccut"])),
            inner_box=str(screen_cfg["inner_box"]),
            outer_box=str(screen_cfg["outer_box"]),
            receptor_mae_sha256=_cached_file_sha256(
                Path(str(rec_entry["path_mae"])), digest_cache
            ),
            ref_pose_mae_sha256=_cached_file_sha256(
                Path(str(rec_entry["ref_mae"])), digest_cache
            ),
            cofactor_mae_sha256s=cof_m_hashes,
            ion_mae_sha256s=ion_m_hashes,
            ligand_mae_sha256=_cached_file_sha256(lig_mae, digest_cache),
        )
    raise ValueError(f"FATAL: Unsupported docking engine '{engine}'!")


def _build_receptor_plan_entry(
    r: ReceptorFrame, ref_pose: Pose, cof_poses: list[Pose]
) -> ReceptorPlanEntry:
    if not r.path_mae or not r.path_pdb:
        raise ValueError(
            f"FATAL: ReceptorFrame '{r.name}' is missing path_mae or path_pdb in 3NF database!"
        )
    path_mae = Path(r.path_mae).resolve()
    path_pdb = Path(r.path_pdb).resolve()
    if not path_mae.exists() or not path_pdb.exists():
        raise FileNotFoundError(
            f"FATAL: Receptor deliverables missing on disk for '{r.name}': {path_mae}, {path_pdb}"
        )

    if not ref_pose.path_sdf or not ref_pose.path_mae:
        raise ValueError(
            f"FATAL: Reference Pose '{ref_pose.name}' for '{r.name}' is missing path_sdf or path_mae!"
        )
    pose_sdf = Path(ref_pose.path_sdf).resolve()
    pose_mae = Path(ref_pose.path_mae).resolve()
    if not pose_sdf.exists() or not pose_mae.exists():
        raise FileNotFoundError(
            f"FATAL: Reference pose deliverables missing on disk: {pose_sdf}, {pose_mae}"
        )

    ion_sdfs: list[str] = []
    ion_maes: list[str] = []
    ion_resnames: list[str] = []
    cof_sdfs: list[str] = []
    cof_maes: list[str] = []
    cof_resnames: list[str] = []
    for c in cof_poses:
        if not c.path_sdf:
            raise ValueError(
                f"FATAL: Structural cofactor/ion Pose '{c.name}' is missing path_sdf in 3NF DB!"
            )
        if c.substance is not None and c.substance.substance_type == "ion":
            ion_sdfs.append(str(Path(c.path_sdf).resolve()))
            if c.path_mae:
                ion_maes.append(str(Path(c.path_mae).resolve()))
            ion_resnames.append(c.res_name)
        else:
            cof_sdfs.append(str(Path(c.path_sdf).resolve()))
            if c.path_mae:
                cof_maes.append(str(Path(c.path_mae).resolve()))
            cof_resnames.append(c.res_name)

    if ref_pose.substance is None:
        raise ValueError(
            f"FATAL: Reference Pose '{ref_pose.name}' is missing parent Substance!"
        )

    return {
        "name": r.name,
        "path_mae": str(path_mae),
        "path_pdb": str(path_pdb),
        "ref_sdf": str(pose_sdf),
        "ref_mae": str(pose_mae),
        "native_ligand": ref_pose.substance.name,
        "ion_sdfs": ion_sdfs,
        "ion_maes": ion_maes,
        "ion_resnames": ion_resnames,
        "cofactor_sdfs": cof_sdfs,
        "cofactor_maes": cof_maes,
        "cofactor_resnames": cof_resnames,
    }


def _load_legacy_glide_csv_scores(
    frame_dir: Path, frame_name: str
) -> dict[str, list[float]]:
    """Loads legacy Glide CSV docking scores if present alongside Glide SDF."""
    scores: dict[str, list[float]] = {}
    glide_csv = frame_dir / f"{frame_name}_dock.csv"
    if not glide_csv.exists() or glide_csv.stat().st_size == 0:
        return scores
    with open(glide_csv, "r", encoding="utf-8", errors="ignore") as cf:
        for row in csv.DictReader(cf):
            t_str = ""
            for tk in ("title", "Title", "s_m_title"):
                if tk in row and row[tk] is not None and str(row[tk]).strip():
                    t_str = str(row[tk]).strip()
                    break
            sc_raw = ""
            for sk in ("r_i_docking_score", "docking_score", "r_i_glide_gscore"):
                if sk in row and row[sk] is not None and str(row[sk]).strip():
                    sc_raw = str(row[sk]).strip()
                    break
            if t_str and sc_raw:
                if t_str not in scores:
                    scores[t_str] = []
                scores[t_str].append(float(sc_raw))
    return scores


def _parse_dock_receipt(cwd: Path) -> dict[tuple[str, str], Path]:
    """Reads and validates `dock_receipt.tsv` emitted by the cluster runner."""
    receipt_file = cwd / "dock_receipt.tsv"
    if not receipt_file.exists() or receipt_file.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Execution receipt {receipt_file} was not generated!"
        )
    receipt_map: dict[tuple[str, str], Path] = {}
    with open(receipt_file, "r", encoding="utf-8") as rf:
        for line_num, line in enumerate(rf, start=1):
            line_clean = line.strip()
            if not line_clean:
                continue
            parts = line_clean.split("\t")
            if len(parts) < 3:
                raise ValueError(
                    f"FATAL: Corrupted line {line_num} in {receipt_file}: '{line_clean}'"
                )
            r_frame_id, r_engine, r_sdf_path = parts[0], parts[1], parts[2]
            sdf_file = Path(r_sdf_path).resolve()
            if not sdf_file.exists() or sdf_file.stat().st_size == 0:
                raise FileNotFoundError(
                    f"FATAL: Published pose file specified in receipt does not exist or is empty: {sdf_file}"
                )
            receipt_map[(r_frame_id, r_engine)] = sdf_file
    return receipt_map


def _cache_sdf_path(
    cwd: Path, frame_name: str, engine: str, param_hash: str, inchikey: str
) -> Path:
    """
    Returns deterministic, run-independent permanent cache path for all `num_modes`
    poses of one `(frame, substance, engine, param_hash)`, sharded by `inchikey[:2]`.
    """
    return (
        cwd
        / "docking"
        / "cache"
        / frame_name
        / f"{engine}_{param_hash[:12]}"
        / inchikey[:2]
        / f"{inchikey}.sdf"
    ).resolve()


def _sanitize_rdkit_mol(mol: Chem.Mol) -> Chem.Mol:
    """Returns a sanitized copy of an RDKit molecule for symmetry-aware RMSD checks."""
    mol_clean = Chem.Mol(mol)
    mol_clean.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol_clean)
    return mol_clean


def _group_receipt_mols_by_title(
    sdf_file: Path, substance_by_title: dict[str, Substance]
) -> dict[str, list[Chem.Mol]]:
    """Parses a published SDF receipt and groups all pose modes by canonical substance title."""
    mols_by_title: dict[str, list[Chem.Mol]] = {}
    suppl = Chem.SDMolSupplier(str(sdf_file), removeHs=False, sanitize=False)
    for rec_idx, mol in enumerate(suppl, start=1):
        if mol is None:
            raise ValueError(
                f"FATAL: Corrupted molecule record at index {rec_idx} in {sdf_file}!"
            )
        m_title = extract_mol_title(mol)
        if not m_title:
            raise ValueError(
                f"FATAL: Unnamed molecule record at index {rec_idx} in {sdf_file}!"
            )
        if m_title not in substance_by_title:
            raise KeyError(
                f"FATAL: Substance '{m_title}' in {sdf_file} was not declared in docking plan!"
            )
        if m_title not in mols_by_title:
            mols_by_title[m_title] = []
        mols_by_title[m_title].append(mol)
    return mols_by_title


def _extract_mode_scores(
    mol: Chem.Mol,
    eng: str,
    m_title: str,
    m_idx: int,
    glide_csv_scores: dict[str, list[float]],
) -> tuple[float | None, float | None, float | None, float | None]:
    """Extracts (glide_score, vina_affinity, cnn_score, cnn_affinity) from a pose record."""
    g_score: float | None = None
    v_aff: float | None = None
    if eng == "glide":
        g_score = parse_mol_float_property(
            mol,
            (
                "r_i_docking_score",
                "docking_score",
                "r_i_glide_gscore",
                "gscore",
            ),
        )
        if g_score is None and m_title in glide_csv_scores:
            sc_list = glide_csv_scores[m_title]
            if m_idx <= len(sc_list):
                g_score = sc_list[m_idx - 1]
    else:
        v_aff = parse_mol_float_property(
            mol, ("unidock_vina_score", "minimizedAffinity", "affinity")
        )
    c_score = parse_mol_float_property(mol, ("CNNscore",))
    c_aff = parse_mol_float_property(mol, ("CNNaffinity",))
    return g_score, v_aff, c_score, c_aff


def _save_substance_poses_to_cache(
    session: Session,
    cwd: Path,
    r_frame: ReceptorFrame,
    sub_obj: Substance,
    eng: str,
    p_hash: str,
    mol_list: list[Chem.Mol],
    glide_csv_scores: dict[str, list[float]],
    ref_mol_by_frame: dict[str, tuple[Substance, Chem.Mol]] | None,
    parsed_for_xrmsd: CrossRmsdBucket,
) -> list[DockedPose]:
    """
    Persists ALL `num_modes` poses for one `(frame, substance, engine, param_hash)` into its
    permanent sharded SDF and replaces any stale `DockedPose` rows for that exact cache key.
    """
    perm_sdf = _cache_sdf_path(cwd, r_frame.name, eng, p_hash, sub_obj.inchikey)
    write_v2000_sdf(perm_sdf, mol_list)

    old_rows = (
        session.query(DockedPose)
        .filter_by(
            receptor_frame_id=r_frame.id,
            substance_id=sub_obj.id,
            engine=eng,
            param_hash=p_hash,
        )
        .all()
    )
    for old_dp in old_rows:
        session.delete(old_dp)
    if old_rows:
        session.flush()

    saved: list[DockedPose] = []
    for m_idx, mol in enumerate(mol_list, start=1):
        g_score, v_aff, c_score, c_aff = _extract_mode_scores(
            mol, eng, sub_obj.name, m_idx, glide_csv_scores
        )
        insitu_rmsd_val: float | None = None
        mol_clean: Chem.Mol | None = None
        if ref_mol_by_frame is not None and r_frame.name in ref_mol_by_frame:
            ref_pair = ref_mol_by_frame[r_frame.name]
            if ref_pair[0].id == sub_obj.id:
                mol_clean = _sanitize_rdkit_mol(mol)
                insitu_rmsd_val = round(
                    compute_symmetry_rmsd(ref_pair[1], mol_clean), 3
                )

        dp = DockedPose(
            receptor_frame_id=r_frame.id,
            substance_id=sub_obj.id,
            substance_state_id=None,
            engine=eng,
            param_hash=p_hash,
            mode_index=m_idx,
            glide_score=g_score,
            vina_affinity=v_aff,
            cnn_score=c_score,
            cnn_affinity=c_aff,
            insitu_rmsd=insitu_rmsd_val,
            path_sdf=str(perm_sdf),
        )
        session.add(dp)
        saved.append(dp)

        if ref_mol_by_frame is not None:
            clean_for_x = mol_clean if mol_clean is not None else _sanitize_rdkit_mol(mol)
            p_key = (r_frame.id, sub_obj.id)
            if p_key not in parsed_for_xrmsd:
                parsed_for_xrmsd[p_key] = {}
            if eng not in parsed_for_xrmsd[p_key]:
                parsed_for_xrmsd[p_key][eng] = []
            parsed_for_xrmsd[p_key][eng].append((dp, clean_for_x))

    return saved


def _update_cross_engine_rmsd(parsed_for_xrmsd: CrossRmsdBucket) -> None:
    """Computes pairwise cross-engine symmetry RMSD when both Uni-Dock and legacy Glide ran."""
    for eng_dict in parsed_for_xrmsd.values():
        glide_list = eng_dict["glide"] if "glide" in eng_dict else []
        unidock_list = eng_dict["unidock"] if "unidock" in eng_dict else []
        if glide_list and unidock_list:
            g_mols = [item[1] for item in glide_list]
            u_mols = [item[1] for item in unidock_list]
            min_for_g, min_for_u = compute_pairwise_symmetry_rmsd_matrix(g_mols, u_mols)
            for g_idx, (g_dp, _) in enumerate(glide_list):
                g_dp.cross_engine_rmsd = min_for_g[g_idx]
            for u_idx, (u_dp, _) in enumerate(unidock_list):
                u_dp.cross_engine_rmsd = min_for_u[u_idx]


def _ingest_delta_poses_into_cache(
    session: Session,
    cwd: Path,
    frame_by_name: dict[str, ReceptorFrame],
    substance_by_title: dict[str, Substance],
    param_hash_by_key: dict[tuple[int, int, str], str],
    ref_mol_by_frame: dict[str, tuple[Substance, Chem.Mol]] | None,
) -> list[DockedPose]:
    """
    Streams receipt SDFs from a delta docking run, writes ALL `num_modes` poses of each
    substance to its permanent sharded cache SDF, and registers every mode in `DockedPose`.
    """
    receipt_map = _parse_dock_receipt(cwd)
    new_poses: list[DockedPose] = []
    parsed_for_xrmsd: CrossRmsdBucket = {}

    for (frame_name, eng), sdf_file in sorted(receipt_map.items()):
        if frame_name not in frame_by_name:
            raise KeyError(
                f"FATAL: Frame '{frame_name}' in receipt was not declared in docking plan!"
            )
        r_frame = frame_by_name[frame_name]
        glide_csv_scores = (
            _load_legacy_glide_csv_scores(sdf_file.parent, frame_name)
            if eng == "glide"
            else {}
        )
        mols_by_title = _group_receipt_mols_by_title(sdf_file, substance_by_title)

        for m_title, mol_list in mols_by_title.items():
            sub_obj = substance_by_title[m_title]
            key = (r_frame.id, sub_obj.id, eng)
            if key not in param_hash_by_key:
                raise KeyError(
                    f"FATAL: Missing param_hash for ({frame_name}, {m_title}, {eng})!"
                )
            saved = _save_substance_poses_to_cache(
                session=session,
                cwd=cwd,
                r_frame=r_frame,
                sub_obj=sub_obj,
                eng=eng,
                p_hash=param_hash_by_key[key],
                mol_list=mol_list,
                glide_csv_scores=glide_csv_scores,
                ref_mol_by_frame=ref_mol_by_frame,
                parsed_for_xrmsd=parsed_for_xrmsd,
            )
            new_poses.extend(saved)

    _update_cross_engine_rmsd(parsed_for_xrmsd)
    session.flush()
    return new_poses


def _link_poses_to_docking_run(
    session: Session,
    run_name: str,
    mode: str,
    all_poses: list[DockedPose],
) -> DockingRun:
    """Creates/replaces a `DockingRun` and links all cached + new `DockedPose` rows via M2M."""
    existing_run = session.query(DockingRun).filter_by(name=run_name).first()
    if existing_run:
        session.delete(existing_run)
        session.flush()

    dock_run = DockingRun(name=run_name, mode=mode)
    session.add(dock_run)
    session.flush()

    seen_dp_ids: set[int] = set()
    link_objects: list[DockingRunPose] = []
    for dp in all_poses:
        if dp.id not in seen_dp_ids:
            seen_dp_ids.add(dp.id)
            link_objects.append(
                DockingRunPose(docking_run_id=dock_run.id, docked_pose_id=dp.id)
            )
    session.bulk_save_objects(link_objects)
    session.commit()
    return dock_run


def _best_mode_by_energy(poses: list[DockedPose], engine: str) -> DockedPose:
    """Selects lowest-energy pose among modes 1..N for one (frame, substance, engine)."""
    if engine == "glide":
        return min(
            poses,
            key=lambda p: (
                float(p.glide_score)
                if (p.glide_score is not None and math.isfinite(p.glide_score))
                else float("inf"),
                p.mode_index,
            ),
        )
    return min(
        poses,
        key=lambda p: (
            float(p.vina_affinity)
            if (p.vina_affinity is not None and math.isfinite(p.vina_affinity))
            else float("inf"),
            p.mode_index,
        ),
    )


def _export_and_render_screening(
    session: Session,
    cwd: Path,
    run_name: str,
    receptors_plan: list[ReceptorPlanEntry],
    all_poses: list[DockedPose],
) -> None:
    """
    Builds complete screening ranking tables (`ranking.csv`, `docking_combined_raw.csv`,
    `cross_frame_matrix.csv`, `summary.json`) directly from 3NF SQLite `DockedPose` records
    (covering both cached and newly docked substances) and renders Rich summary tables.
    """
    by_pair: dict[tuple[str, str], dict[str, list[DockedPose]]] = {}
    for dp in all_poses:
        pair_key = (dp.receptor_frame.name, dp.substance.name)
        if pair_key not in by_pair:
            by_pair[pair_key] = {}
        if dp.engine not in by_pair[pair_key]:
            by_pair[pair_key][dp.engine] = []
        by_pair[pair_key][dp.engine].append(dp)

    raw_records: list[SummaryRow] = []
    summary_rows: list[SummaryRow] = []
    for (f_name, s_name), eng_map in sorted(by_pair.items()):
        g_list = eng_map["glide"] if "glide" in eng_map else []
        u_list = eng_map["unidock"] if "unidock" in eng_map else []
        g_best = _best_mode_by_energy(g_list, "glide") if g_list else None
        u_best = _best_mode_by_energy(u_list, "unidock") if u_list else None
        pair_rmsd = (
            g_best.cross_engine_rmsd
            if (g_best is not None and g_best.cross_engine_rmsd is not None)
            else (u_best.cross_engine_rmsd if u_best is not None else None)
        )
        raw_records.append(
            {
                "Title": s_name,
                "Receptor": f_name,
                "Frame": f_name,
                "Glide_Modes": len(g_list),
                "UniDock_Modes": len(u_list),
                "GlideScore": g_best.glide_score if g_best else None,
                "Glide_CNNscore": g_best.cnn_score if g_best else None,
                "Glide_CNNaffinity": g_best.cnn_affinity if g_best else None,
                "Glide_MMGBSA": g_best.mmgbsa_dg_bind if g_best else None,
                "UniDock_Vina": u_best.vina_affinity if u_best else None,
                "UniDock_CNNscore": u_best.cnn_score if u_best else None,
                "UniDock_CNNaffinity": u_best.cnn_affinity if u_best else None,
                "UniDock_MMGBSA": u_best.mmgbsa_dg_bind if u_best else None,
                "Pose_RMSD": pair_rmsd,
            }
        )
        summary_rows.append(
            {
                "frame": f_name,
                "title": s_name,
                "n_glide": len(g_list),
                "n_unidock": len(u_list),
                "g_score": g_best.glide_score if g_best else None,
                "g_cnn_aff": g_best.cnn_affinity if g_best else None,
                "g_cnn_sc": g_best.cnn_score if g_best else None,
                "g_mmgbsa": g_best.mmgbsa_dg_bind if g_best else None,
                "u_vina": u_best.vina_affinity if u_best else None,
                "u_cnn_aff": u_best.cnn_affinity if u_best else None,
                "u_cnn_sc": u_best.cnn_score if u_best else None,
                "u_mmgbsa": u_best.mmgbsa_dg_bind if u_best else None,
                "pair_rmsd": pair_rmsd,
            }
        )

    native_ligand_name = ""
    for sys_obj in session.query(System).all():
        if sys_obj.pose and sys_obj.pose.origin == "crystal" and sys_obj.pose.substance:
            native_ligand_name = sys_obj.pose.substance.name
            break

    reports_dir = cwd / "reports"
    export_ranking_tables(
        df=pd.DataFrame(raw_records),
        out_dir=reports_dir,
        native_ligand=native_ligand_name,
        glide_rmsd_map={},
        unidock_rmsd_map={},
    )
    render_screening_tables(
        run_name=run_name,
        receptors_plan=receptors_plan,
        summary_rows=summary_rows,
        total_modes_saved=len(all_poses),
        ranking_csv_path=(reports_dir / "ranking.csv"),
    )


def _query_ready_ligands(
    session: Session,
    library_names: list[str] | None,
    ligand_names: list[str] | None,
) -> list[Substance]:
    """Queries deduplicated ready ligand Substances filtered by M2M Library and/or name."""
    lig_query = session.query(Substance).filter_by(
        substance_type="ligand", state="ready"
    )
    if library_names:
        existing_libs = (
            session.query(Library).filter(Library.name.in_(library_names)).all()
        )
        found_libs = {lib.name for lib in existing_libs}
        missing_libs = sorted(set(library_names) - found_libs)
        if missing_libs:
            raise ValueError(
                f"FATAL: Requested Library name(s) not found in database: {missing_libs}"
            )
        lib_ids = [lib.id for lib in existing_libs]
        lig_query = (
            lig_query.join(
                library_substances,
                library_substances.c.substance_id == Substance.id,
            )
            .filter(library_substances.c.library_id.in_(lib_ids))
            .distinct()
        )

    if not ligand_names or ligand_names == ["all"]:
        ligands = lig_query.order_by(Substance.name).all()
        if not ligands:
            scope_desc = f" for library '{library_names}'" if library_names else ""
            raise ValueError(
                f"FATAL: No ready ligands found in database{scope_desc}! "
                "Run 'sbdd add ligand' and 'sbdd prep' first."
            )
        return ligands

    ligands = (
        lig_query.filter(Substance.name.in_(ligand_names))
        .order_by(Substance.name)
        .all()
    )
    if len(ligands) != len(set(ligand_names)):
        found = {lig.name for lig in ligands}
        missing = sorted(set(ligand_names) - found)
        raise ValueError(
            f"FATAL: Ligands not found in DB or not ready: {missing}"
        )
    return ligands


def _collect_dock_receptors(
    session: Session, frames: list[ReceptorFrame]
) -> tuple[
    list[ReceptorPlanEntry],
    dict[int, ReceptorPlanEntry],
    dict[str, ReceptorFrame],
]:
    """Resolves structural poses and validates disk deliverables for selected ReceptorFrames."""
    all_receptors_plan: list[ReceptorPlanEntry] = []
    rec_entry_by_frame_id: dict[int, ReceptorPlanEntry] = {}
    frame_by_name: dict[str, ReceptorFrame] = {}
    for r in frames:
        pose_obj, cof_poses = resolve_frame_structural_poses(session, r)
        if not pose_obj or not pose_obj.substance:
            raise ValueError(
                f"FATAL: ReceptorFrame '{r.name}' has no structural reference pose "
                "('crystal' or 'md_centroid') to define the binding pocket!"
            )
        r_entry = _build_receptor_plan_entry(r, pose_obj, cof_poses)
        all_receptors_plan.append(r_entry)
        rec_entry_by_frame_id[r.id] = r_entry
        frame_by_name[r.name] = r
    return all_receptors_plan, rec_entry_by_frame_id, frame_by_name


def _collect_dock_ligands(
    ligands: list[Substance],
) -> tuple[dict[int, tuple[Path, Path]], dict[str, Substance]]:
    """Validates LigPrep deliverables on disk for all selected ready Substances."""
    lig_paths: dict[int, tuple[Path, Path]] = {}
    substance_by_title: dict[str, Substance] = {}
    for lig in ligands:
        if lig.state != "ready" or not lig.path_mae or not lig.path_sdf:
            raise ValueError(
                f"FATAL: Chemical Ligand '{lig.name}' is in state '{lig.state}'! Run 'sbdd prep' first."
            )
        l_mae = Path(lig.path_mae).resolve()
        l_sdf = Path(lig.path_sdf).resolve()
        if not l_mae.exists() or not l_sdf.exists():
            raise FileNotFoundError(
                f"FATAL: Prepared files missing for '{lig.name}' ({l_mae}). Run 'sbdd prep' first."
            )
        lig_paths[lig.id] = (l_sdf, l_mae)
        substance_by_title[lig.name] = lig
    return lig_paths, substance_by_title


def _partition_cached_and_delta_pairs(
    session: Session,
    frames: list[ReceptorFrame],
    ligands: list[Substance],
    active_engines: list[str],
    screen_cfg: ConfigDict,
    rec_entry_by_frame_id: dict[int, ReceptorPlanEntry],
    lig_paths: dict[int, tuple[Path, Path]],
    force: bool,
) -> tuple[
    dict[tuple[int, int, str], str],
    list[DockedPose],
    list[LigandPlanEntry],
    set[int],
    int,
    int,
]:
    """
    Evaluates SQLite 3NF `param_hash` cache + disk artifact integrity for every
    `(frame, substance)` pair and partitions into cached hits vs. uncomputed delta.
    """
    digest_cache: dict[str, str] = {}
    param_hash_by_key: dict[tuple[int, int, str], str] = {}
    cached_poses: list[DockedPose] = []
    delta_ligands_plan: list[LigandPlanEntry] = []
    delta_frame_ids: set[int] = set()
    cached_pair_count = 0
    delta_pair_count = 0

    for r in frames:
        r_entry = rec_entry_by_frame_id[r.id]
        for lig in ligands:
            l_sdf, l_mae = lig_paths[lig.id]
            pair_cached: list[DockedPose] = []
            pair_needs_compute = False
            for eng in active_engines:
                p_hash = _compute_pair_param_hash(
                    engine=eng,
                    screen_cfg=screen_cfg,
                    rec_entry=r_entry,
                    lig_sdf=l_sdf,
                    lig_mae=l_mae,
                    digest_cache=digest_cache,
                )
                param_hash_by_key[(r.id, lig.id, eng)] = p_hash
                existing_dps = (
                    session.query(DockedPose)
                    .filter_by(
                        receptor_frame_id=r.id,
                        substance_id=lig.id,
                        engine=eng,
                        param_hash=p_hash,
                    )
                    .order_by(DockedPose.mode_index)
                    .all()
                )
                cache_ok = (
                    not force
                    and len(existing_dps) > 0
                    and verify_cached_artifacts([Path(dp.path_sdf) for dp in existing_dps])
                )
                if cache_ok:
                    pair_cached.extend(existing_dps)
                else:
                    pair_needs_compute = True

            if pair_needs_compute:
                delta_pair_count += 1
                delta_frame_ids.add(r.id)
                delta_ligands_plan.append(
                    {
                        "name": f"{r.name}__{lig.name}",
                        "receptor": r.name,
                        "path_sdf": str(l_sdf),
                        "path_mae": str(l_mae),
                        "is_native": False,
                        "ligand_title": lig.name,
                        "substance_id": lig.id,
                    }
                )
            else:
                cached_poses.extend(pair_cached)
                cached_pair_count += 1

    return (
        param_hash_by_key,
        cached_poses,
        delta_ligands_plan,
        delta_frame_ids,
        cached_pair_count,
        delta_pair_count,
    )


def _dispatch_nextflow_docking(
    cwd: Path,
    configs: ConfigDict,
    screen_cfg: ConfigDict,
    plan_mode: str,
    plan_stem: str,
    run_name: str,
    receptors_plan: list[ReceptorPlanEntry],
    ligands_plan: list[LigandPlanEntry],
    urgent: bool,
    local: bool,
    resume: bool,
) -> None:
    """Writes immutable JSON plan files and executes Nextflow docking entrypoint."""
    ligands_plan_file = cwd / f"{plan_stem}_ligands.json"
    _write_text_if_changed(
        ligands_plan_file,
        json.dumps({"mode": plan_mode, "ligands": ligands_plan}, indent=2),
    )
    plan = {
        "config": screen_cfg,
        "mode": plan_mode,
        "receptors": receptors_plan,
        "ligands": ligands_plan,
        "ligands_plan": str(ligands_plan_file.resolve()),
        "pairs": [],
    }
    plan_file = cwd / f"{plan_stem}_plan.json"
    _write_text_if_changed(plan_file, json.dumps(plan, indent=2))
    (cwd / "dock_receipt.tsv").unlink(missing_ok=True)

    nf_args = build_nextflow_args(configs, cwd, entrypoint="screen")
    nf_args.extend(
        [
            "--dock_plan",
            str(plan_file.resolve()),
            "--dock_run_name",
            run_name,
        ]
    )
    if urgent:
        nf_args.extend(["--queue", "urgent"])

    ret_code = execute_nextflow(
        "screen",
        nf_args,
        cwd,
        profile="local" if local else "slurm",
        resume=resume,
        auto_clean=False,
        configs=configs,
    )
    if ret_code != 0:
        raise RuntimeError(
            f"FATAL: Cluster docking ({plan_mode}) failed with exit code {ret_code}."
        )


def run_dock(
    target: str | None,
    frame_names: list[str] | None,
    library_names: list[str] | None,
    ligand_names: list[str] | None,
    name: str | None,
    force: bool,
    urgent: bool,
    local: bool,
    resume: bool,
) -> None:
    """
    Runs Virtual Screening / Cross-Docking of library substances into ReceptorFrames.
    Uses 3NF SQLite `DockedPose.param_hash` as the sole persistent docking cache:
    already-docked `(frame, substance, engine, param_hash)` tuples are reused directly,
    strictly uncomputed delta pairs are dispatched to the cluster, and all `num_modes`
    poses per substance are saved permanently on disk.
    """
    cwd = Path.cwd()
    session = get_session()
    try:
        configs = load_project_configs(cwd)
        screen_cfg = build_screen_config_dict(configs, cwd)
        active_engines = _resolve_active_engines(screen_cfg)

        frames = query_ready_structural_frames(session, target, frame_names)
        ligands = _query_ready_ligands(session, library_names, ligand_names)
        all_receptors_plan, rec_entry_by_frame_id, frame_by_name = (
            _collect_dock_receptors(session, frames)
        )
        lig_paths, substance_by_title = _collect_dock_ligands(ligands)

        (
            param_hash_by_key,
            cached_poses,
            delta_ligands_plan,
            delta_frame_ids,
            cached_pair_count,
            delta_pair_count,
        ) = _partition_cached_and_delta_pairs(
            session=session,
            frames=frames,
            ligands=ligands,
            active_engines=active_engines,
            screen_cfg=screen_cfg,
            rec_entry_by_frame_id=rec_entry_by_frame_id,
            lig_paths=lig_paths,
            force=force,
        )

        run_name = name.strip() if name else f"screen_{len(frames)}x{len(ligands)}"
        total_pairs = len(frames) * len(ligands)
        console.print(
            f"[bold cyan]Docking Plan '{run_name}': {len(frames)} Frame(s) x {len(ligands)} Substance(s) "
            f"({total_pairs} pair(s) | [green]{cached_pair_count} cached in SQLite[/green], "
            f"[yellow]{delta_pair_count} to compute[/yellow])[/bold cyan]"
        )

        new_poses: list[DockedPose] = []
        if delta_ligands_plan:
            delta_receptors_plan = [
                rec_entry_by_frame_id[r.id] for r in frames if r.id in delta_frame_ids
            ]
            _dispatch_nextflow_docking(
                cwd=cwd,
                configs=configs,
                screen_cfg=screen_cfg,
                plan_mode="delta",
                plan_stem="dock",
                run_name=run_name,
                receptors_plan=delta_receptors_plan,
                ligands_plan=delta_ligands_plan,
                urgent=urgent,
                local=local,
                resume=resume,
            )
            new_poses = _ingest_delta_poses_into_cache(
                session=session,
                cwd=cwd,
                frame_by_name=frame_by_name,
                substance_by_title=substance_by_title,
                param_hash_by_key=param_hash_by_key,
                ref_mol_by_frame=None,
            )
        else:
            console.print(
                "[bold green]✓ 100% SQLite param_hash cache hit! Skipping cluster execution.[/bold green]"
            )

        all_run_poses = cached_poses + new_poses
        _link_poses_to_docking_run(
            session=session,
            run_name=run_name,
            mode="matrix",
            all_poses=all_run_poses,
        )
        _export_and_render_screening(
            session=session,
            cwd=cwd,
            run_name=run_name,
            receptors_plan=all_receptors_plan,
            all_poses=all_run_poses,
        )
    finally:
        session.close()


def _build_redock_plans(
    active_frames: list[tuple[ReceptorFrame, Pose, Substance, list[Pose]]],
    active_engines: list[str],
    screen_cfg: ConfigDict,
) -> tuple[
    list[ReceptorPlanEntry],
    list[LigandPlanEntry],
    dict[str, ReceptorFrame],
    dict[str, Substance],
    dict[str, tuple[Substance, Chem.Mol]],
    dict[tuple[int, int, str], str],
]:
    """Builds 1-to-1 redocking plans, reference RDKit mols, and physical param_hashes."""
    receptors_plan: list[ReceptorPlanEntry] = []
    ligands_plan: list[LigandPlanEntry] = []
    frame_by_name: dict[str, ReceptorFrame] = {}
    substance_by_title: dict[str, Substance] = {}
    ref_mol_by_frame: dict[str, tuple[Substance, Chem.Mol]] = {}
    param_hash_by_key: dict[tuple[int, int, str], str] = {}
    digest_cache: dict[str, str] = {}

    for r, native_pose, native_lig, cof_poses in active_frames:
        r_entry = _build_receptor_plan_entry(r, native_pose, cof_poses)
        receptors_plan.append(r_entry)
        frame_by_name[r.name] = r
        substance_by_title[native_lig.name] = native_lig

        if not native_pose.path_sdf:
            raise ValueError(
                f"FATAL: Native pose '{native_pose.name}' for '{r.name}' is missing path_sdf!"
            )
        pose_sdf = Path(native_pose.path_sdf).resolve()
        ref_suppl = Chem.SDMolSupplier(str(pose_sdf), removeHs=False, sanitize=False)
        ref_mol = next((m for m in ref_suppl if m is not None), None)
        if ref_mol is None:
            raise ValueError(f"FATAL: Failed to parse reference SDF {pose_sdf}")
        ref_mol_by_frame[r.name] = (native_lig, ref_mol)

        if (
            native_lig.state != "ready"
            or not native_lig.path_mae
            or not native_lig.path_sdf
        ):
            raise ValueError(
                f"FATAL: Chemical Substance '{native_lig.name}' is in state '{native_lig.state}'! "
                "Run 'sbdd prep' first so LigPrep generates canonical 3D states."
            )
        lig_mae = Path(native_lig.path_mae).resolve()
        lig_sdf = Path(native_lig.path_sdf).resolve()
        if not lig_mae.exists() or not lig_sdf.exists():
            raise FileNotFoundError(
                f"FATAL: LigPrep deliverables missing for '{native_lig.name}': {lig_mae}"
            )

        for eng in active_engines:
            param_hash_by_key[(r.id, native_lig.id, eng)] = _compute_pair_param_hash(
                engine=eng,
                screen_cfg=screen_cfg,
                rec_entry=r_entry,
                lig_sdf=lig_sdf,
                lig_mae=lig_mae,
                digest_cache=digest_cache,
            )

        ligands_plan.append(
            {
                "name": f"{r.name}_{native_lig.name}",
                "path_sdf": str(lig_sdf),
                "path_mae": str(lig_mae),
                "is_native": True,
                "receptor": r.name,
                "ligand_title": native_lig.name,
                "substance_id": native_lig.id,
            }
        )

    return (
        receptors_plan,
        ligands_plan,
        frame_by_name,
        substance_by_title,
        ref_mol_by_frame,
        param_hash_by_key,
    )


def _build_redock_summary_rows(new_poses: list[DockedPose]) -> list[SummaryRow]:
    """Aggregates best-RMSD redocking rows per `(frame, native_substance)`."""
    by_pair: dict[tuple[str, str], dict[str, list[DockedPose]]] = {}
    for dp in new_poses:
        p_key = (dp.receptor_frame.name, dp.substance.name)
        if p_key not in by_pair:
            by_pair[p_key] = {}
        if dp.engine not in by_pair[p_key]:
            by_pair[p_key][dp.engine] = []
        by_pair[p_key][dp.engine].append(dp)

    summary_rows: list[SummaryRow] = []
    for (f_name, m_title), eng_dict in by_pair.items():
        glide_list = eng_dict["glide"] if "glide" in eng_dict else []
        unidock_list = eng_dict["unidock"] if "unidock" in eng_dict else []
        g_top = (
            min(
                glide_list,
                key=lambda p: (
                    p.insitu_rmsd if p.insitu_rmsd is not None else float("inf")
                ),
            )
            if glide_list
            else None
        )
        u_top = (
            min(
                unidock_list,
                key=lambda p: (
                    p.insitu_rmsd if p.insitu_rmsd is not None else float("inf")
                ),
            )
            if unidock_list
            else None
        )
        pair_rmsd = (
            g_top.cross_engine_rmsd
            if (g_top is not None and g_top.cross_engine_rmsd is not None)
            else (u_top.cross_engine_rmsd if u_top is not None else None)
        )
        summary_rows.append(
            {
                "frame": f_name,
                "title": m_title,
                "n_glide": len(glide_list),
                "n_unidock": len(unidock_list),
                "g_mode": g_top.mode_index if g_top else None,
                "g_score": g_top.glide_score if g_top else None,
                "g_cnn_aff": g_top.cnn_affinity if g_top else None,
                "g_cnn_sc": g_top.cnn_score if g_top else None,
                "g_rmsd": g_top.insitu_rmsd if g_top else None,
                "u_mode": u_top.mode_index if u_top else None,
                "u_vina": u_top.vina_affinity if u_top else None,
                "u_cnn_aff": u_top.cnn_affinity if u_top else None,
                "u_cnn_sc": u_top.cnn_score if u_top else None,
                "u_rmsd": u_top.insitu_rmsd if u_top else None,
                "pair_rmsd": pair_rmsd,
            }
        )

    summary_rows.sort(
        key=lambda r: min(
            float(r["g_rmsd"]) if r["g_rmsd"] is not None else float("inf"),
            float(r["u_rmsd"]) if r["u_rmsd"] is not None else float("inf"),
        )
    )
    return summary_rows


def run_redock(
    target: str | None,
    frame_names: list[str] | None,
    name: str | None,
    urgent: bool,
    local: bool,
    resume: bool,
) -> None:
    """
    Runs 1-to-1 Redocking of each ReceptorFrame's native structural ligand ('crystal' or
    'md_centroid') back into its own pocket, persisting all `num_modes` poses into the
    3NF `DockedPose` cache keyed by `param_hash` and linked via `DockingRunPose`.
    """
    cwd = Path.cwd()
    session = get_session()
    try:
        configs = load_project_configs(cwd)
        screen_cfg = build_screen_config_dict(configs, cwd)
        active_engines = _resolve_active_engines(screen_cfg)

        frames = query_ready_structural_frames(session, target, frame_names)
        active_frames: list[tuple[ReceptorFrame, Pose, Substance, list[Pose]]] = []
        for r in frames:
            native_pose, cof_poses = resolve_frame_structural_poses(session, r)
            if not native_pose or not native_pose.substance:
                continue
            active_frames.append((r, native_pose, native_pose.substance, cof_poses))

        if not active_frames:
            raise ValueError(
                "FATAL: None of the selected ready frames have a native structural ligand pose "
                "('crystal' or 'md_centroid') for redocking!"
            )

        (
            receptors_plan,
            ligands_plan,
            frame_by_name,
            substance_by_title,
            ref_mol_by_frame,
            param_hash_by_key,
        ) = _build_redock_plans(active_frames, active_engines, screen_cfg)

        run_name = name.strip() if name else f"redock_{len(active_frames)}"
        console.print(
            f"[bold green]✓ 1-to-1 Redocking Mode: Matched {len(active_frames)} receptor frame(s) directly to their native ligands.[/bold green]"
        )

        _dispatch_nextflow_docking(
            cwd=cwd,
            configs=configs,
            screen_cfg=screen_cfg,
            plan_mode="self",
            plan_stem="redock",
            run_name=run_name,
            receptors_plan=receptors_plan,
            ligands_plan=ligands_plan,
            urgent=urgent,
            local=local,
            resume=resume,
        )

        new_poses = _ingest_delta_poses_into_cache(
            session=session,
            cwd=cwd,
            frame_by_name=frame_by_name,
            substance_by_title=substance_by_title,
            param_hash_by_key=param_hash_by_key,
            ref_mol_by_frame=ref_mol_by_frame,
        )
        _link_poses_to_docking_run(
            session=session,
            run_name=run_name,
            mode="self",
            all_poses=new_poses,
        )
        summary_rows = _build_redock_summary_rows(new_poses)
    finally:
        session.close()

    render_redocking_table(
        run_name=run_name,
        summary_rows=summary_rows,
        total_modes_saved=len(new_poses),
    )
