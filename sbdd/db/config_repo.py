"""Database repository helpers for hierarchical configuration resolution."""

from __future__ import annotations

from typing import Literal, TypeAlias

from sqlalchemy import select

from sbdd.db.models import MdSystem, ReceptorFrame, Target
from sbdd.db.session import DbSession
from sbdd.domain.errors import ConfigurationError

ConfigScopeType: TypeAlias = Literal["target", "frame", "system"]


def resolve_config_scope_chain(
    session: DbSession,
    *,
    target_name: str | None = None,
    frame_name: str | None = None,
    system_name: str | None = None,
) -> list[tuple[ConfigScopeType, int, str]]:
    """Resolves target -> frame -> system scope ancestry for DB config overrides."""
    specified = sum(x is not None for x in (target_name, frame_name, system_name))
    if specified > 1:
        raise ConfigurationError(
            "Specify at most one scope (--target, --frame, or --system)."
        )
    if target_name is not None:
        target = session.scalar(select(Target).where(Target.name == target_name))
        if target is None:
            raise ConfigurationError(
                f"Target {target_name!r} not found in project database."
            )
        return [("target", target.id, f"db:target:{target.name}")]

    if frame_name is not None:
        frame_row = session.execute(
            select(
                ReceptorFrame.id,
                ReceptorFrame.name,
                ReceptorFrame.target_id,
                Target.name,
            )
            .join(Target, Target.id == ReceptorFrame.target_id)
            .where(ReceptorFrame.name == frame_name)
        ).first()
        if frame_row is None:
            raise ConfigurationError(
                f"ReceptorFrame {frame_name!r} not found in project database."
            )
        f_id, f_name, t_id, t_name = frame_row
        return [
            ("target", int(t_id), f"db:target:{t_name}"),
            ("frame", int(f_id), f"db:frame:{f_name}"),
        ]

    if system_name is not None:
        sys_row = session.execute(
            select(
                MdSystem.id,
                MdSystem.name,
                MdSystem.target_id,
                Target.name,
                MdSystem.receptor_frame_id,
                ReceptorFrame.name,
            )
            .join(Target, Target.id == MdSystem.target_id)
            .join(ReceptorFrame, ReceptorFrame.id == MdSystem.receptor_frame_id)
            .where(MdSystem.name == system_name)
        ).first()
        if sys_row is None:
            raise ConfigurationError(
                f"MdSystem {system_name!r} not found in project database."
            )
        s_id, s_name, t_id, t_name, f_id, f_name = sys_row
        return [
            ("target", int(t_id), f"db:target:{t_name}"),
            ("frame", int(f_id), f"db:frame:{f_name}"),
            ("system", int(s_id), f"db:system:{s_name}"),
        ]

    return []


def get_target_by_id(session: DbSession, target_id: int) -> Target | None:
    """Fetches a Target row by primary key."""
    return session.get(Target, target_id)


__all__ = [
    "ConfigScopeType",
    "get_target_by_id",
    "resolve_config_scope_chain",
]
