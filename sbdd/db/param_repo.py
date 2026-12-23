"""Database repository helpers for ligand and cofactor parametrization."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import select

from sbdd.db.models import (
    MdSystem,
    StructuralPose,
    Substance,
    SubstanceState,
    md_system_cofactors,
)
from sbdd.db.session import DbSession
from sbdd.domain.errors import OrchestrationError


@dataclass(frozen=True, slots=True)
class ParamStateRow:
    """Read-only projection of a SubstanceState and its parent Substance for parametrization."""

    state_id: int
    state_hash: str
    inchikey: str
    substance_name: str
    res_name: str
    formal_charge: int
    sdf_artifact_key: str | None
    mol2_artifact_key: str | None
    frcmod_artifact_key: str | None
    cached_forcefield: str | None
    cached_charge_method: str | None


def query_cofactor_state_order(session: DbSession) -> tuple[int, ...]:
    """
    Returns deterministic ordered non-ion organic cofactor SubstanceState IDs attached
    to any MdSystem for disjoint AMBER atom-type namespace allocation.
    """
    rows = session.execute(
        select(SubstanceState.id)
        .join(Substance, SubstanceState.substance_id == Substance.id)
        .join(StructuralPose, StructuralPose.substance_state_id == SubstanceState.id)
        .join(
            md_system_cofactors,
            md_system_cofactors.c.structural_pose_id == StructuralPose.id,
        )
        .where(Substance.substance_type != "ion")
        .distinct()
        .order_by(SubstanceState.id)
    ).all()
    return tuple(int(r[0]) for r in rows)


def query_param_target_state_ids(
    session: DbSession,
    *,
    system_names: Sequence[str],
    state_hashes: Sequence[str],
) -> list[int]:
    """Resolves target organic SubstanceState IDs from hashes, MdSystem names, or project fallback."""
    if state_hashes:
        rows = session.execute(
            select(SubstanceState.id, SubstanceState.state_hash)
            .where(SubstanceState.state_hash.in_(state_hashes))
            .order_by(SubstanceState.id)
        ).all()
        found = {str(r[1]) for r in rows}
        missing = [h for h in state_hashes if h not in found]
        if missing:
            raise OrchestrationError(
                f"SubstanceState hash(es) not found in database: {', '.join(missing)}"
            )
        return [int(r[0]) for r in rows]

    sys_stmt = select(MdSystem).order_by(MdSystem.id)
    if system_names:
        sys_stmt = sys_stmt.where(MdSystem.name.in_(system_names))
    systems = list(session.scalars(sys_stmt).all())
    if system_names:
        found_sys = {s.name for s in systems}
        missing_sys = [n for n in system_names if n not in found_sys]
        if missing_sys:
            raise OrchestrationError(
                f"MdSystem(s) not found in database: {', '.join(missing_sys)}"
            )

    state_ids: set[int] = set()
    sys_ids = [s.id for s in systems]
    if sys_ids:
        lig_rows = session.scalars(
            select(SubstanceState.id)
            .join(MdSystem, MdSystem.ligand_state_id == SubstanceState.id)
            .join(Substance, Substance.id == SubstanceState.substance_id)
            .where(
                MdSystem.id.in_(sys_ids),
                Substance.substance_type != "ion",
            )
        ).all()
        state_ids.update(int(sid) for sid in lig_rows)
        cof_rows = session.scalars(
            select(SubstanceState.id)
            .join(StructuralPose, StructuralPose.substance_state_id == SubstanceState.id)
            .join(
                md_system_cofactors,
                md_system_cofactors.c.structural_pose_id == StructuralPose.id,
            )
            .join(Substance, Substance.id == SubstanceState.substance_id)
            .where(
                md_system_cofactors.c.md_system_id.in_(sys_ids),
                Substance.substance_type != "ion",
            )
        ).all()
        state_ids.update(int(sid) for sid in cof_rows)

    if not state_ids and not system_names:
        rows = session.execute(
            select(SubstanceState.id)
            .join(Substance, SubstanceState.substance_id == Substance.id)
            .where(
                Substance.substance_type != "ion",
                SubstanceState.sdf_artifact_key.is_not(None),
            )
            .order_by(SubstanceState.id)
        ).all()
        return [int(r[0]) for r in rows]

    return sorted(state_ids)


def query_param_state_rows(
    session: DbSession,
    state_ids: Sequence[int],
) -> list[ParamStateRow]:
    """Loads ParamStateRow projections for the given SubstanceState IDs."""
    if not state_ids:
        return []
    rows = session.execute(
        select(
            SubstanceState.id,
            SubstanceState.state_hash,
            Substance.inchikey,
            Substance.name,
            Substance.res_name,
            SubstanceState.formal_charge,
            SubstanceState.sdf_artifact_key,
            SubstanceState.mol2_artifact_key,
            SubstanceState.frcmod_artifact_key,
            SubstanceState.forcefield,
            SubstanceState.charge_method,
        )
        .join(Substance, SubstanceState.substance_id == Substance.id)
        .where(SubstanceState.id.in_(state_ids))
        .order_by(SubstanceState.id)
    ).all()
    return [
        ParamStateRow(
            state_id=int(r[0]),
            state_hash=str(r[1]),
            inchikey=str(r[2]),
            substance_name=str(r[3]),
            res_name=str(r[4]),
            formal_charge=int(r[5]),
            sdf_artifact_key=str(r[6]) if r[6] is not None else None,
            mol2_artifact_key=str(r[7]) if r[7] is not None else None,
            frcmod_artifact_key=str(r[8]) if r[8] is not None else None,
            cached_forcefield=str(r[9]) if r[9] is not None else None,
            cached_charge_method=str(r[10]) if r[10] is not None else None,
        )
        for r in rows
    ]


def mark_substance_state_parametrized(
    session: DbSession,
    *,
    state_id: int,
    state_hash: str,
    mol2_artifact_key: str,
    frcmod_artifact_key: str,
    forcefield: str,
    charge_method: str,
) -> None:
    """Updates a SubstanceState with verified mol2/frcmod artifacts and marks it ready."""
    state_obj = session.get(SubstanceState, state_id)
    if state_obj is None:
        raise OrchestrationError(
            f"SubstanceState id={state_id} ({state_hash}) not found during reconcile."
        )
    state_obj.mol2_artifact_key = mol2_artifact_key
    state_obj.frcmod_artifact_key = frcmod_artifact_key
    state_obj.forcefield = forcefield
    state_obj.charge_method = charge_method
    state_obj.state = "ready"


__all__ = [
    "ParamStateRow",
    "mark_substance_state_parametrized",
    "query_cofactor_state_order",
    "query_param_state_rows",
    "query_param_target_state_ids",
]
