"""Database repository helpers for 2D physchem and ADMET substance profiling."""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import select

from sbdd.db.bulk import SQLITE_IN_BATCH_SIZE
from sbdd.db.models import (
    DockingPose,
    DockingRun,
    DockingRunPose,
    Library,
    Substance,
    SubstanceAdmet,
    SubstancePhyschem,
    library_substances,
)
from sbdd.db.session import DbSession


def query_substances_by_docking_run(
    session: DbSession,
    run_name: str,
    *,
    top_k: int | None = None,
) -> list[Substance]:
    """Returns unique Substances ranked by best Vina affinity in a DockingRun."""
    run = session.scalar(select(DockingRun).where(DockingRun.name == run_name))
    if run is None:
        raise ValueError(
            f"FATAL: DockingRun '{run_name}' not found in project database."
        )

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
        for sub in session.scalars(
            select(Substance).where(Substance.id.in_(chunk))
        ).all():
            sub_by_id[sub.id] = sub
    return [sub_by_id[sid] for sid in ordered_ids if sid in sub_by_id]


def query_substances_by_libraries(
    session: DbSession,
    library_names: Sequence[str],
) -> list[Substance]:
    """Returns distinct Substances belonging to one or more named Libraries."""
    libs = list(
        session.scalars(select(Library).where(Library.name.in_(library_names))).all()
    )
    found_names = {lib.name for lib in libs}
    missing = [n for n in library_names if n not in found_names]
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


def query_substances_by_tokens(
    session: DbSession,
    tokens: Sequence[str],
) -> list[Substance]:
    """Returns Substances matching any name or InChIKey in `tokens`."""
    return list(
        session.scalars(
            select(Substance)
            .where((Substance.name.in_(tokens)) | (Substance.inchikey.in_(tokens)))
            .order_by(Substance.id.asc())
        ).all()
    )


def list_all_substances(session: DbSession) -> list[Substance]:
    """Returns all Substance rows ordered by primary key."""
    return list(session.scalars(select(Substance).order_by(Substance.id.asc())).all())


def query_cached_physchem_substance_ids(
    session: DbSession,
    substance_ids: Sequence[int],
    param_hash: str,
) -> set[int]:
    """Returns Substance IDs that already have cached physchem rows for `param_hash`."""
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


def query_cached_admet_substance_ids(
    session: DbSession,
    substance_ids: Sequence[int],
    *,
    engine: str,
    param_hash: str,
) -> set[int]:
    """Returns Substance IDs that already have cached ADMET rows for `(engine, param_hash)`."""
    cached: set[int] = set()
    for start in range(0, len(substance_ids), SQLITE_IN_BATCH_SIZE):
        chunk = substance_ids[start : start + SQLITE_IN_BATCH_SIZE]
        rows = session.execute(
            select(SubstanceAdmet.substance_id).where(
                SubstanceAdmet.substance_id.in_(chunk),
                SubstanceAdmet.engine == engine,
                SubstanceAdmet.param_hash == param_hash,
            )
        ).all()
        for r in rows:
            cached.add(int(r[0]))
    return cached


__all__ = [
    "list_all_substances",
    "query_cached_admet_substance_ids",
    "query_cached_physchem_substance_ids",
    "query_substances_by_docking_run",
    "query_substances_by_libraries",
    "query_substances_by_tokens",
]
