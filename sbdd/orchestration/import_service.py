"""Application services for v2 project initialization and 3NF macromolecular/ligand import."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeAlias

import yaml
from rdkit import Chem

from sbdd.config import (
    SOLUBLE_MEMBRANE_TOKEN,
    PipelineConfig,
    ProjectConfig,
    copy_builtin_membrane_presets,
    load_membrane_preset,
)
from sbdd.db import (
    DbSession,
    ProjectTreeSnapshot,
    SubstanceBulkRow,
    SubstanceLineageSnapshot,
    bulk_register_artifacts,
    bulk_upsert_library_substances,
    StructuralPose,
    get_or_create_target,
    open_project_db,
    load_substance_name_to_inchikey,
    query_project_tree_snapshot,
    query_substance_lineage,
    register_artifact,
    session_scope,
    update_target_sequence,
    upsert_md_system_for_frame,
    upsert_receptor_frame,
    upsert_structural_pose,
    upsert_substance,
    upsert_substance_state,
)
from sbdd.domain.chem.constants import format_pdb_resname
from sbdd.domain.chem.identity import (
    format_stereo_tag,
    get_microstate_identity,
    get_mol_identity,
)
from sbdd.domain.chem.sdf import write_v2000_sdf
from sbdd.domain.chem.structure import (
    detect_chain_gaps,
    enumerate_heterogen_instances,
    parse_fasta_records,
    resolve_target_sequence,
    sanitize_and_split_models,
)
from sbdd.domain.errors import OrchestrationError
from sbdd.engines.prep.adapters import DEFAULT_SCHRODINGER_BIN
from sbdd.storage import ArtifactRef, ArtifactStore, NfsArtifactStore

PROJECT_CONFIG_FILENAME: Final[str] = "project.yaml"
PROJECT_DB_FILENAME: Final[str] = "sbdd_state.db"
_PROJECT_ID_FALLBACK_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9_-]+")
_EXTRACT_BONDS_SCRIPT: Final[Path] = (
    Path(__file__).resolve().parent.parent / "engines" / "prep" / "scripts" / "extract_bonds.py"
)
_EXTRACT_BONDS_TIMEOUT_S: Final[int] = 600
_MISSING_RESIDUE_RC: Final[int] = 42

HeterogenExtractorFn: TypeAlias = Callable[[Path, str, Path], None]


@dataclass(frozen=True, slots=True)
class ProjectInitResult:
    """Result of `init_project`."""

    project_dir: Path
    project_id: str
    config_path: Path
    db_path: Path


@dataclass(frozen=True, slots=True)
class ImportedFrameSummary:
    """Summary of one imported ReceptorFrame and its extracted structural poses."""

    frame_name: str
    state: str
    has_gaps: bool
    artifact_key: str
    pose_count: int
    system_name: str


@dataclass(frozen=True, slots=True)
class ImportedReceptorResult:
    """Result of `import_receptor`."""

    target_name: str
    has_reference_sequence: bool
    frames: tuple[ImportedFrameSummary, ...]


@dataclass(frozen=True, slots=True)
class ImportedFastaResult:
    """Result of `import_fasta`."""

    updated_targets: tuple[str, ...]
    skipped_headers: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ImportedLibraryResult:
    """Result of `import_ligands`."""

    library_name: str
    total_records: int
    unique_substances: int
    failed_records: int


def open_store_from_pipeline(pipeline_cfg: PipelineConfig) -> ArtifactStore:
    """Builds the configured ArtifactStore from validated PipelineConfig."""
    if pipeline_cfg.storage.backend != "nfs" or pipeline_cfg.storage.nfs_root is None:
        raise OrchestrationError(
            f"Unsupported storage backend {pipeline_cfg.storage.backend!r}; expected 'nfs' with nfs_root"
        )
    return NfsArtifactStore(root_dir=pipeline_cfg.storage.nfs_root)


def _sanitize_identifier(raw: str, *, fallback: str) -> str:
    cleaned = _PROJECT_ID_FALLBACK_RE.sub("_", raw.strip()).strip("_-")
    return cleaned if cleaned else fallback


def _project_paths(project_dir: Path) -> tuple[Path, Path, Path]:
    resolved = project_dir.expanduser().resolve()
    return resolved, resolved / PROJECT_CONFIG_FILENAME, resolved / PROJECT_DB_FILENAME


def init_project(
    project_dir: Path,
    *,
    project_id: str | None = None,
    force: bool = False,
) -> ProjectInitResult:
    """Initializes a v2 project directory (`project.yaml`, `./presets/membranes/`, and 3NF SQLite)."""
    resolved_dir, cfg_path, db_path = _project_paths(project_dir)
    if not resolved_dir.exists():
        raise FileNotFoundError(
            f"FATAL: Target project directory does not exist: {resolved_dir}. "
            "Create it explicitly before running `sbdd init`."
        )
    if not resolved_dir.is_dir():
        raise NotADirectoryError(
            f"FATAL: Target project path is not a directory: {resolved_dir}."
        )
    resolved_pid = _sanitize_identifier(
        project_id if project_id is not None else resolved_dir.name,
        fallback="sbdd_project",
    )
    open_project_db(resolved_dir, create_if_missing=True)
    copy_builtin_membrane_presets(resolved_dir, force=force)

    if not cfg_path.exists() or force:
        payload = ProjectConfig(project_id=resolved_pid).to_concise_yaml_dict()
        cfg_path.write_text(
            yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
        )

    return ProjectInitResult(
        project_dir=resolved_dir,
        project_id=resolved_pid,
        config_path=cfg_path,
        db_path=db_path,
    )


def extract_heterogen_with_schrodinger(
    rec_path: Path,
    spec_token: str,
    out_sdf: Path,
    *,
    schrodinger_bin: str = DEFAULT_SCHRODINGER_BIN,
) -> None:
    """
    Crosses into the isolated Schrödinger Apptainer runtime (`extract_bonds.py`)
    to perceive exact CCD bond orders and formal charges for a raw PDB heterogen.
    """
    if not _EXTRACT_BONDS_SCRIPT.is_file():
        raise FileNotFoundError(
            f"FATAL: Extraction script not found at {_EXTRACT_BONDS_SCRIPT}"
        )
    out_sdf.parent.mkdir(parents=True, exist_ok=True)
    runner = schrodinger_bin.strip()
    if not runner:
        raise OrchestrationError("schrodinger_bin must be a non-empty executable path.")

    cmd = (
        [runner, "python3"] if runner.endswith("/run") else [runner, "run", "python3"]
    ) + [
        str(_EXTRACT_BONDS_SCRIPT.resolve()),
        str(rec_path.resolve()),
        spec_token.strip().upper(),
        str(out_sdf.resolve()),
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        timeout=_EXTRACT_BONDS_TIMEOUT_S,
        check=False,
    )
    if res.returncode == _MISSING_RESIDUE_RC and "RESIDUE_NOT_FOUND:" in res.stderr:
        raise ValueError(
            f"FATAL: Heterogen '{spec_token}' not found in {rec_path.name}: {res.stderr.strip()}"
        )
    if res.returncode != 0:
        raise OrchestrationError(
            f"FATAL: Schrödinger bond extraction failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}"
        )
    if not out_sdf.is_file() or out_sdf.stat().st_size == 0:
        raise OrchestrationError(
            f"FATAL: Heterogen extraction failed to produce non-empty SDF at {out_sdf}"
        )


def _validate_membrane_import_args(
    project_dir: Path,
    *,
    membrane_preset: str,
    membrane_chains: str | None,
    membrane_topo: str | None,
) -> tuple[str | None, str | None, str | None]:
    cleaned = membrane_preset.strip()
    if not cleaned:
        raise ValueError(
            "FATAL: --membrane is required (use '--membrane none' for soluble proteins "
            "or '--membrane <preset>' from ./presets/membranes/)."
        )
    if cleaned == SOLUBLE_MEMBRANE_TOKEN:
        if membrane_chains is not None or membrane_topo is not None:
            raise ValueError(
                "FATAL: --chains and --topo cannot be specified when --membrane is 'none'."
            )
        return None, None, None
    load_membrane_preset(project_dir, cleaned)
    if membrane_chains is None or not membrane_chains.strip():
        raise ValueError(
            f"FATAL: --chains is required when --membrane is {cleaned!r} (e.g. --chains A,B,C,D)."
        )
    if membrane_topo not in ("in", "out"):
        raise ValueError(
            f"FATAL: --topo must be 'in' or 'out' when --membrane is {cleaned!r}, got {membrane_topo!r}."
        )
    return cleaned, membrane_chains.strip(), membrane_topo


def _extract_and_register_heterogen_group(
    session: DbSession,
    store: ArtifactStore,
    *,
    target_name: str,
    frame_name: str,
    frame_id: int,
    complex_pdb: Path,
    resname: str,
    role: str,
    extractor: HeterogenExtractorFn,
    tmp_root: Path,
) -> list[StructuralPose]:
    clean_res = format_pdb_resname(resname)
    instances = enumerate_heterogen_instances(complex_pdb, clean_res)
    if role == "ligand" and len(instances) > 1:
        raise ValueError(
            f"FATAL: Active ligand '{clean_res}' has {len(instances)} copies in frame '{frame_name}'! "
            "Ensure the structure contains a single primary chain or unique ligand residue ID."
        )

    multi_instance = len(instances) > 1
    created_poses: list[StructuralPose] = []
    for c_id, r_num in instances:
        pose_name = (
            f"{frame_name}_{clean_res}_{c_id}{r_num}_crystal"
            if multi_instance
            else f"{frame_name}_{clean_res}_crystal"
        )
        tmp_sdf = tmp_root / f"{pose_name}.sdf"
        spec_token = f"{c_id}:{r_num}:{clean_res}"
        extractor(complex_pdb, spec_token, tmp_sdf)

        (
            parent_ik,
            parent_smi,
            mol_name,
            state_hash,
            iso_smi,
            formal_charge,
        ) = get_microstate_identity(tmp_sdf)

        base_key = f"substances/{parent_ik[:2]}/{parent_ik}/{clean_res}_{state_hash}_base.sdf"
        base_ref = (
            store.stat(base_key)
            if store.exists(base_key)
            else store.put_file(base_key, tmp_sdf)
        )
        register_artifact(session, base_ref, kind="substance_base_sdf")

        pose_key = f"receptors/{target_name}/{frame_name}/poses/{pose_name}.sdf"
        pose_ref = store.put_file(pose_key, tmp_sdf, overwrite=True)
        register_artifact(session, pose_ref, kind="structural_pose_sdf")

        sub_row, _ = upsert_substance(
            session,
            inchikey=parent_ik,
            smiles=parent_smi,
            name=mol_name if mol_name else clean_res,
            res_name=clean_res,
            substance_type=role,
            artifact_key=base_ref.key,
            sdf_sha256=base_ref.sha256,
        )
        state_row = upsert_substance_state(
            session,
            substance_id=sub_row.id,
            state_hash=state_hash,
            isomeric_smiles=iso_smi,
            formal_charge=formal_charge,
            state="raw",
            sdf_artifact_key=base_ref.key,
        )
        pose_row = upsert_structural_pose(
            session,
            substance_state_id=state_row.id,
            receptor_frame_id=frame_id,
            name=pose_name,
            role=role,
            res_name=clean_res,
            chain_id=c_id,
            resnum=r_num,
            origin="crystal",
            artifact_key=pose_ref.key,
        )
        created_poses.append(pose_row)
    return created_poses


def import_receptor(
    project_dir: Path,
    store: ArtifactStore,
    *,
    pdb_path: Path,
    target_name: str,
    frame_name: str | None = None,
    source_type: str = "crystal",
    ligand_resname: str | None = None,
    cofactor_resnames: Sequence[str] = (),
    ion_resnames: Sequence[str] = (),
    membrane_preset: str = SOLUBLE_MEMBRANE_TOKEN,
    membrane_chains: str | None = None,
    membrane_topo: str | None = None,
    fasta_path: Path | None = None,
    reference_ligand_path: Path | None = None,
    schrodinger_bin: str = DEFAULT_SCHRODINGER_BIN,
    heterogen_extractor: HeterogenExtractorFn | None = None,
) -> ImportedReceptorResult:
    """
    Imports a PDB/mmCIF receptor structure into ArtifactStore + 3NF DB with full
    v1-legacy scientific parity: sanitization, multi-model splitting, chain-gap
    detection (`broken` vs `raw`), FASTA clamping, CCD bond extraction of declared
    ligand/cofactors/ions into `StructuralPose(chain_id, resnum)`, and raw `MdSystem`.
    """
    resolved_dir, _, db_path = _project_paths(project_dir)
    mem_preset, mem_chains, mem_topo = _validate_membrane_import_args(
        resolved_dir,
        membrane_preset=membrane_preset,
        membrane_chains=membrane_chains,
        membrane_topo=membrane_topo,
    )
    src_struct = pdb_path.expanduser().resolve()
    if not src_struct.is_file() or src_struct.stat().st_size == 0:
        raise FileNotFoundError(f"Receptor file not found or empty: {src_struct}")

    safe_lig = format_pdb_resname(ligand_resname) if ligand_resname else None
    safe_cofs = [format_pdb_resname(c) for c in cofactor_resnames]
    safe_ions = [format_pdb_resname(i) for i in ion_resnames]
    base_name = frame_name if frame_name is not None else src_struct.stem

    extractor: HeterogenExtractorFn = (
        heterogen_extractor
        if heterogen_extractor is not None
        else lambda p, tok, out: extract_heterogen_with_schrodinger(
            p, tok, out, schrodinger_bin=schrodinger_bin
        )
    )

    summaries: list[ImportedFrameSummary] = []
    with tempfile.TemporaryDirectory(prefix="sbdd_rec_import_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        sanitized_frames = sanitize_and_split_models(
            src_struct,
            tmp_root / "frames",
            base_name,
            allowed_ligand=safe_lig,
            allowed_cofactors=safe_cofs,
            allowed_ions=safe_ions,
        )
        ensemble_has_gaps = any(
            detect_chain_gaps(frame_pdb) for _, frame_pdb in sanitized_frames
        )
        ref_seq = resolve_target_sequence(
            src_struct, fasta_path=fasta_path, has_gaps=ensemble_has_gaps
        )

        _, factory = open_project_db(resolved_dir, create_if_missing=False)
        with session_scope(factory) as session:
            target = get_or_create_target(
                session,
                name=target_name,
                reference_sequence=ref_seq,
                description=f"Target {target_name}",
                membrane_preset=mem_preset,
                membrane_chains=mem_chains,
                membrane_topo=mem_topo,
            )
            has_ref_seq = bool(target.reference_sequence)

            for f_name, complex_pdb in sanitized_frames:
                has_gaps = detect_chain_gaps(complex_pdb)
                initial_state = "broken" if has_gaps else "raw"
                art_key = f"receptors/{target_name}/{f_name}/raw.pdb"
                art_ref = store.put_file(art_key, complex_pdb, overwrite=True)
                register_artifact(session, art_ref, kind="receptor_raw")

                frame_row, _ = upsert_receptor_frame(
                    session,
                    target_id=target.id,
                    name=f_name,
                    source_type=source_type,
                    state=initial_state,
                    artifact_key=art_ref.key,
                    membrane_preset=mem_preset,
                    membrane_chains=mem_chains,
                    membrane_topo=mem_topo,
                )

                main_lig_pose: StructuralPose | None = None
                if safe_lig is not None:
                    lig_poses = _extract_and_register_heterogen_group(
                        session,
                        store,
                        target_name=target_name,
                        frame_name=f_name,
                        frame_id=frame_row.id,
                        complex_pdb=complex_pdb,
                        resname=safe_lig,
                        role="ligand",
                        extractor=extractor,
                        tmp_root=tmp_root,
                    )
                    main_lig_pose = lig_poses[0]

                hetero_poses: list[StructuralPose] = []
                for cof in safe_cofs:
                    hetero_poses.extend(
                        _extract_and_register_heterogen_group(
                            session,
                            store,
                            target_name=target_name,
                            frame_name=f_name,
                            frame_id=frame_row.id,
                            complex_pdb=complex_pdb,
                            resname=cof,
                            role="cofactor",
                            extractor=extractor,
                            tmp_root=tmp_root,
                        )
                    )
                for ion in safe_ions:
                    hetero_poses.extend(
                        _extract_and_register_heterogen_group(
                            session,
                            store,
                            target_name=target_name,
                            frame_name=f_name,
                            frame_id=frame_row.id,
                            complex_pdb=complex_pdb,
                            resname=ion,
                            role="ion",
                            extractor=extractor,
                            tmp_root=tmp_root,
                        )
                    )

                sys_name = f"{f_name}_{safe_lig}" if safe_lig is not None else f_name
                upsert_md_system_for_frame(
                    session,
                    target_id=target.id,
                    receptor_frame_id=frame_row.id,
                    name=sys_name,
                    ligand_state_id=(
                        main_lig_pose.substance_state_id
                        if main_lig_pose is not None
                        else None
                    ),
                    cofactors=hetero_poses,
                )
                pose_total = len(hetero_poses) + (1 if main_lig_pose is not None else 0)
                summaries.append(
                    ImportedFrameSummary(
                        frame_name=f_name,
                        state=initial_state,
                        has_gaps=has_gaps,
                        artifact_key=art_ref.key,
                        pose_count=pose_total,
                        system_name=sys_name,
                    )
                )

    _ = reference_ligand_path
    return ImportedReceptorResult(
        target_name=target_name,
        has_reference_sequence=has_ref_seq,
        frames=tuple(summaries),
    )


def import_fasta(project_dir: Path, *, fasta_path: Path) -> ImportedFastaResult:
    """Imports FASTA reference sequences and associates them with existing Targets."""
    resolved_dir, _, _ = _project_paths(project_dir)
    records = parse_fasta_records(fasta_path)
    _, factory = open_project_db(resolved_dir, create_if_missing=False)
    updated: list[str] = []
    skipped: list[str] = []
    with session_scope(factory) as session:
        for header, seq in records.items():
            if update_target_sequence(session, name=header, reference_sequence=seq):
                updated.append(header)
            else:
                skipped.append(header)
    return ImportedFastaResult(
        updated_targets=tuple(updated),
        skipped_headers=tuple(skipped),
    )


def _split_sdf_blocks(target_path: Path) -> list[tuple[int, str]]:
    raw_text = target_path.read_text(encoding="utf-8", errors="replace")
    blocks: list[tuple[int, str]] = []
    for chunk in raw_text.split("$$$$"):
        cleaned = chunk.lstrip("\r\n")
        if cleaned.strip():
            blocks.append((len(blocks) + 1, cleaned))
    if not blocks:
        raise ValueError(f"FATAL: No valid molecule blocks found in {target_path}")
    return blocks


def _resolve_unique_title(
    base_title: str,
    stereo_suffix: str,
    parent_inchikey: str,
    name_to_ik: dict[str, str],
) -> str:
    mol_title = base_title
    if mol_title in name_to_ik and name_to_ik[mol_title] != parent_inchikey:
        mol_title = f"{base_title}_{stereo_suffix}"
        if mol_title in name_to_ik and name_to_ik[mol_title] != parent_inchikey:
            mol_title = f"{base_title}_{parent_inchikey.split('-')[1]}"
    name_to_ik[mol_title] = parent_inchikey
    return mol_title


def _stamp_molblock_title(block_text: str, mol_title: str) -> bytes:
    lines = block_text.splitlines()
    if lines:
        lines[0] = mol_title
    body = "\n".join(lines).rstrip("\r\n")
    sep = "\n$$$$\n" if body.endswith("M  END") else "\n\n$$$$\n"
    return (body + sep).encode("utf-8")


def _parse_smiles_entries(
    src_path: Path, name_override: str | None
) -> tuple[list[tuple[int, Chem.Mol, str]], int]:
    parsed: list[tuple[int, Chem.Mol, str]] = []
    failed = 0
    for idx, raw_line in enumerate(
        src_path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        mol = Chem.MolFromSmiles(parts[0])
        if mol is None or mol.GetNumAtoms() == 0:
            failed += 1
            continue
        title = (
            parts[1]
            if len(parts) > 1
            else (f"{name_override}_{idx:05d}" if name_override else f"{src_path.stem}_{idx:05d}")
        )
        mol.SetProp("_Name", title)
        parsed.append((idx, mol, title))
    return parsed, failed


def _import_sdf_library(
    session: DbSession,
    store: ArtifactStore,
    *,
    src_path: Path,
    library_name: str,
    name_override: str | None,
    force: bool,
) -> ImportedLibraryResult:
    blocks = _split_sdf_blocks(src_path)
    total_mols = len(blocks)
    name_to_ik = load_substance_name_to_inchikey(session)
    seen_inchikeys: set[str] = set()
    art_refs: list[ArtifactRef] = []
    bulk_rows: list[SubstanceBulkRow] = []
    failed = 0

    for idx, block_text in blocks:
        raw_mol = Chem.MolFromMolBlock(block_text, removeHs=False, sanitize=True)
        if raw_mol is None or raw_mol.GetNumAtoms() == 0:
            failed += 1
            continue

        parent_ik, parent_smi, _, _ = get_mol_identity(raw_mol)
        if total_mols == 1 and name_override:
            base_title = name_override.strip()
        elif raw_mol.HasProp("_Name") and raw_mol.GetProp("_Name").strip():
            base_title = raw_mol.GetProp("_Name").strip()
        elif name_override:
            base_title = f"{name_override}_{idx:05d}"
        else:
            base_title = f"{src_path.stem}_{idx:05d}"

        stereo_suffix = format_stereo_tag(raw_mol, parent_ik)
        mol_title = _resolve_unique_title(
            base_title, stereo_suffix, parent_ik, name_to_ik
        )
        art_key = f"substances/{parent_ik[:2]}/{parent_ik}/raw.sdf"
        if store.exists(art_key) and not force:
            art_ref = store.stat(art_key)
        else:
            payload = _stamp_molblock_title(block_text, mol_title)
            art_ref = store.put_bytes(art_key, payload, overwrite=force)

        art_refs.append(art_ref)
        bulk_rows.append(
            SubstanceBulkRow(
                inchikey=parent_ik,
                smiles=parent_smi,
                name=mol_title,
                res_name="LIG",
                substance_type="ligand",
                artifact_key=art_ref.key,
                sdf_sha256=art_ref.sha256,
            )
        )
        seen_inchikeys.add(parent_ik)

    bulk_register_artifacts(session, art_refs, kind="ligand_raw_sdf", overwrite=force)
    bulk_upsert_library_substances(session, library_name, bulk_rows, force=force)

    return ImportedLibraryResult(
        library_name=library_name,
        total_records=total_mols,
        unique_substances=len(seen_inchikeys),
        failed_records=failed,
    )


def _import_smiles_library(
    session: DbSession,
    store: ArtifactStore,
    *,
    src_path: Path,
    library_name: str,
    name_override: str | None,
    force: bool,
) -> ImportedLibraryResult:
    entries, failed = _parse_smiles_entries(src_path, name_override)
    total_records = len(entries) + failed
    name_to_ik = load_substance_name_to_inchikey(session)
    seen_inchikeys: set[str] = set()
    art_refs: list[ArtifactRef] = []
    bulk_rows: list[SubstanceBulkRow] = []

    with tempfile.TemporaryDirectory(prefix="sbdd_smi_import_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for _idx, mol, base_title in entries:
            parent_ik, parent_smi, _, _ = get_mol_identity(mol)
            stereo_suffix = format_stereo_tag(mol, parent_ik)
            mol_title = _resolve_unique_title(
                base_title, stereo_suffix, parent_ik, name_to_ik
            )
            mol.SetProp("_Name", mol_title)

            art_key = f"substances/{parent_ik[:2]}/{parent_ik}/raw.sdf"
            if store.exists(art_key) and not force:
                art_ref = store.stat(art_key)
            else:
                sdf_file = tmp_root / f"{parent_ik}.sdf"
                write_v2000_sdf(sdf_file, [mol])
                art_ref = store.put_file(art_key, sdf_file, overwrite=force)

            art_refs.append(art_ref)
            bulk_rows.append(
                SubstanceBulkRow(
                    inchikey=parent_ik,
                    smiles=parent_smi,
                    name=mol_title,
                    res_name="LIG",
                    substance_type="ligand",
                    artifact_key=art_ref.key,
                    sdf_sha256=art_ref.sha256,
                )
            )
            seen_inchikeys.add(parent_ik)

    bulk_register_artifacts(session, art_refs, kind="ligand_raw_sdf", overwrite=force)
    bulk_upsert_library_substances(session, library_name, bulk_rows, force=force)

    return ImportedLibraryResult(
        library_name=library_name,
        total_records=total_records,
        unique_substances=len(seen_inchikeys),
        failed_records=failed,
    )


def import_ligands(
    project_dir: Path,
    store: ArtifactStore,
    *,
    input_path: Path,
    library_name: str | None = None,
    name: str | None = None,
    force: bool = False,
) -> ImportedLibraryResult:
    """
    Imports SDF or SMILES ligands, deduplicates strictly by desalted neutral Standard
    InChIKey, resolves stereochemical title collisions, stores canonical SDFs in
    ArtifactStore, and links Many-to-Many to `library_name`.
    """
    _, _, db_path = _project_paths(project_dir)
    src_path = input_path.expanduser().resolve()
    if not src_path.is_file() or src_path.stat().st_size == 0:
        raise FileNotFoundError(f"Ligand input file not found or empty: {src_path}")

    effective_lib = (
        library_name.strip()
        if (library_name is not None and library_name.strip())
        else src_path.stem
    )
    suffix = src_path.suffix.lower()
    _, factory = open_project_db(project_dir, create_if_missing=False)
    with session_scope(factory) as session:
        if suffix == ".sdf":
            return _import_sdf_library(
                session,
                store,
                src_path=src_path,
                library_name=effective_lib,
                name_override=name,
                force=force,
            )
        if suffix in {".smi", ".smiles", ".txt"}:
            return _import_smiles_library(
                session,
                store,
                src_path=src_path,
                library_name=effective_lib,
                name_override=name,
                force=force,
            )
    raise OrchestrationError(
        f"Unsupported ligand format {suffix!r}; expected .sdf or .smi/.smiles"
    )


def get_project_tree_snapshot(
    project_dir: Path, *, library: str | None = None
) -> ProjectTreeSnapshot:
    """Loads a read-only 3NF relational snapshot for `sbdd tree` and `sbdd status`."""
    resolved_dir, _, _ = _project_paths(project_dir)
    _, factory = open_project_db(resolved_dir, create_if_missing=False)
    with session_scope(factory) as session:
        return query_project_tree_snapshot(session, library_filter=library)


def get_substance_lineage(
    project_dir: Path, query: str
) -> SubstanceLineageSnapshot | None:
    """Loads targeted 3NF lineage for `sbdd tree --substance <name|inchikey>`."""
    resolved_dir, _, _ = _project_paths(project_dir)
    _, factory = open_project_db(resolved_dir, create_if_missing=False)
    with session_scope(factory) as session:
        return query_substance_lineage(session, query)
