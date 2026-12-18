"""2D substance profiling service: RDKit physchem/drug-likeness/SA/alerts and LE backfill."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from sbdd.db import (
    SQLITE_IN_BATCH_SIZE,
    DockingPose,
    DockingRun,
    DockingRunPose,
    Library,
    Substance,
    SubstancePhyschem,
    SubstancePhyschemBulkRow,
    bulk_backfill_ligand_efficiency,
    bulk_upsert_substance_physchem,
    init_project_db,
    library_substances,
    session_scope,
)
from sbdd.domain.chem.descriptors import (
    compute_physchem_param_hash,
    compute_physchem_profile,
)
from sbdd.orchestration.import_service import PROJECT_DB_FILENAME


@dataclass(frozen=True, slots=True)
class ProfileRunResult:
    """Summary returned by `run_profile` after ACID commit to 3NF SQLite/PostgreSQL."""

    total_substances: int
    physchem_computed: int
    physchem_cached: int
    le_backfilled: int
    param_hash: str


def _split_csv_tokens(raw: str) -> list[str]:
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def _select_substances_by_run(
    session: Session,
    run_name: str,
    *,
    top_k: int | None,
) -> list[Substance]:
    run = session.scalar(select(DockingRun).where(DockingRun.name == run_name))
    if run is None:
        raise ValueError(f"FATAL: DockingRun '{run_name}' not found in project database.")

    pose_rows = session.execute(
        select(DockingPose.substance_id, DockingPose.vina_affinity)
        .join(DockingRunPose, DockingRunPose.docking_pose_id == DockingPose.id)
        .where(DockingRunPose.docking_run_id == run.id)
        .order_by(DockingPose.vina_affinity.asc(), DockingPose.mode_index.asc())
    ).all()

    ordered_ids: list[int] = []
    seen: set[int] = set()
    for sub_id_raw, _ in pose_rows:
        sub_id = int(sub_id_raw)
        if sub_id in seen:
            continue
        seen.add(sub_id)
        ordered_ids.append(sub_id)
        if top_k is not None and len(ordered_ids) >= top_k:
            break

    if not ordered_ids:
        return []

    sub_by_id: dict[int, Substance] = {}
    for start in range(0, len(ordered_ids), SQLITE_IN_BATCH_SIZE):
        chunk = ordered_ids[start : start + SQLITE_IN_BATCH_SIZE]
        for sub in session.scalars(select(Substance).where(Substance.id.in_(chunk))).all():
            sub_by_id[sub.id] = sub
    return [sub_by_id[sid] for sid in ordered_ids if sid in sub_by_id]


def _select_target_substances(
    session: Session,
    *,
    library: str | None,
    run_name: str | None,
    top_k: int | None,
    ligands: Sequence[str] | None,
) -> list[Substance]:
    if top_k is not None and top_k <= 0:
        raise ValueError(f"FATAL: --top must be a positive integer, got {top_k}.")
    if top_k is not None and run_name is None:
        raise ValueError("FATAL: --top requires --run <docking_run_name>.")

    if run_name is not None:
        return _select_substances_by_run(session, run_name, top_k=top_k)

    if library is not None:
        lib_names = _split_csv_tokens(library)
        libs = list(session.scalars(select(Library).where(Library.name.in_(lib_names))).all())
        found_names = {lib.name for lib in libs}
        missing = [n for n in lib_names if n not in found_names]
        if missing:
            raise ValueError(f"FATAL: Library not found: {', '.join(missing)}")
        lib_ids = [lib.id for lib in libs]
        return list(
            session.scalars(
                select(Substance)
                .join(library_substances, library_substances.c.substance_id == Substance.id)
                .where(library_substances.c.library_id.in_(lib_ids))
                .distinct()
                .order_by(Substance.id.asc())
            ).all()
        )

    if ligands:
        tokens = [t.strip() for t in ligands if t.strip()]
        return list(
            session.scalars(
                select(Substance)
                .where((Substance.name.in_(tokens)) | (Substance.inchikey.in_(tokens)))
                .order_by(Substance.id.asc())
            ).all()
        )

    return list(session.scalars(select(Substance).order_by(Substance.id.asc())).all())


def _fetch_cached_physchem_ids(
    session: Session,
    substance_ids: Sequence[int],
    param_hash: str,
) -> set[int]:
    cached: set[int] = set()
    for start in range(0, len(substance_ids), SQLITE_IN_BATCH_SIZE):
        chunk = substance_ids[start : start + SQLITE_IN_BATCH_SIZE]
        rows = session.execute(
            select(SubstancePhyschem.substance_id).where(
                SubstancePhyschem.substance_id.in_(chunk),
                SubstancePhyschem.param_hash == param_hash,
            )
        ).all()
        for r in rows:
            cached.add(int(r[0]))
    return cached


def run_profile(
    project_dir: Path,
    *,
    library: str | None = None,
    run_name: str | None = None,
    top_k: int | None = None,
    ligands: Sequence[str] | None = None,
    physchem_only: bool = True,
    force: bool = False,
) -> ProfileRunResult:
    """
    Computes 2D RDKit physicochemical, drug-likeness, SA Score, and medchem alert
    profiles into 3NF `substance_physchem` and backfills `docking_poses.ligand_efficiency`.
    """
    _ = physchem_only
    resolved_dir = project_dir.expanduser().resolve()
    _, factory = init_project_db(resolved_dir / PROJECT_DB_FILENAME, create_if_missing=False)
    param_hash = compute_physchem_param_hash()

    with session_scope(factory) as session:
        selected = _select_target_substances(
            session,
            library=library,
            run_name=run_name,
            top_k=top_k,
            ligands=ligands,
        )
        if not selected:
            return ProfileRunResult(
                total_substances=0,
                physchem_computed=0,
                physchem_cached=0,
                le_backfilled=0,
                param_hash=param_hash,
            )

        selected_ids = [s.id for s in selected]
        cached_ids = (
            set()
            if force
            else _fetch_cached_physchem_ids(session, selected_ids, param_hash)
        )

        rows_to_write: list[SubstancePhyschemBulkRow] = []
        for sub in selected:
            if sub.id in cached_ids:
                continue
            profile = compute_physchem_profile(sub.smiles)
            rows_to_write.append(
                SubstancePhyschemBulkRow(
                    substance_id=sub.id,
                    param_hash=param_hash,
                    profile=profile,
                )
            )

        written = bulk_upsert_substance_physchem(session, rows_to_write, force=force)
        le_updated = bulk_backfill_ligand_efficiency(session, substance_ids=selected_ids)

    return ProfileRunResult(
        total_substances=len(selected),
        physchem_computed=written,
        physchem_cached=len(selected) - len(rows_to_write),
        le_backfilled=le_updated,
        param_hash=param_hash,
    )
