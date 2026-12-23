"""DB-first hierarchical configuration resolver (SOTA defaults -> project.yaml -> DB overrides)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, TypeAlias

import yaml
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from sbdd.config.presets import MembranePreset, load_membrane_preset
from sbdd.config.project import ProjectConfig
from sbdd.db.models import MdSystem, ReceptorFrame, Target
from sbdd.db.repositories import (
    delete_config_override,
    list_config_overrides,
    upsert_config_override,
)
from sbdd.domain.errors import ConfigurationError

ScopeType: TypeAlias = Literal["target", "frame", "system"]
JsonScalar: TypeAlias = str | int | float | bool | None
JsonNode: TypeAlias = JsonScalar | list["JsonNode"] | dict[str, "JsonNode"]

CONCISE_DISPLAY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "conditions.ph",
        "conditions.salt_conc",
        "conditions.temperature_k",
        "conditions.water",
        "docking.search_mode",
        "docking.scoring",
        "docking.num_modes",
        "docking.energy_range",
        "docking.epik_penalties",
        "docking.autobox_add",
        "prime_mmgbsa.top_n",
        "prime_mmgbsa.poses_per_substance",
        "prime_mmgbsa.job_type",
        "md.total_time_ns",
        "md.chunk_size_ns",
        "md.replicates",
        "md.ligand_charges",
        "analysis.start_ns",
        "analysis.sample_interval_ps",
        "analysis.mmpbsa_method",
        "analysis.per_residue_decomp",
    }
)


@dataclass(frozen=True, slots=True)
class ResolvedConfigEntry:
    """Single resolved dotted parameter with its effective value and origin."""

    dotted_key: str
    value: JsonNode
    source: str


@dataclass(frozen=True, slots=True)
class ResolvedMembraneSpec:
    """Effective membrane assignment for a Target/ReceptorFrame (or soluble when preset is None)."""

    preset_name: str | None
    chains: str | None
    topo: Literal["in", "out"] | None
    preset: MembranePreset | None
    preset_sha256: str | None

    @property
    def is_membrane(self) -> bool:
        """Returns True if this structure is embedded in a lipid bilayer."""
        return self.preset_name is not None


def _flatten_mapping(
    data: Mapping[str, JsonNode],
    *,
    prefix: str = "",
) -> dict[str, JsonNode]:
    out: dict[str, JsonNode] = {}
    for key, val in data.items():
        dotted = f"{prefix}.{key}" if prefix else key
        if isinstance(val, dict):
            out.update(_flatten_mapping(val, prefix=dotted))
        else:
            out[dotted] = val
    return out


def _set_dotted_key(target: dict[str, JsonNode], dotted_key: str, value: JsonNode) -> None:
    parts = [p.strip() for p in dotted_key.split(".") if p.strip()]
    if not parts or parts[0] == "project_id":
        raise ConfigurationError(
            f"Invalid or immutable configuration key: {dotted_key!r}"
        )
    cursor: dict[str, JsonNode] = target
    for part in parts[:-1]:
        existing = cursor.get(part)
        if not isinstance(existing, dict):
            nested: dict[str, JsonNode] = {}
            cursor[part] = nested
            cursor = nested
        else:
            cursor = existing
    cursor[parts[-1]] = value


def parse_cli_override_value(raw_value: str) -> JsonNode:
    """Parses a CLI `key=value` string via safe YAML scalar/list parsing."""
    try:
        parsed = yaml.safe_load(raw_value)
    except yaml.YAMLError as exc:
        raise ConfigurationError(
            f"Cannot parse override value {raw_value!r}: {exc}"
        ) from exc
    if not isinstance(parsed, (str, int, float, bool, list, type(None))):
        raise ConfigurationError(
            f"Unsupported override value type {type(parsed).__name__} for {raw_value!r}"
        )
    return parsed


def _resolve_scope_chain(
    session: Session,
    *,
    target_name: str | None = None,
    frame_name: str | None = None,
    system_name: str | None = None,
) -> list[tuple[ScopeType, int, str]]:
    specified = sum(x is not None for x in (target_name, frame_name, system_name))
    if specified > 1:
        raise ConfigurationError(
            "Specify at most one scope (--target, --frame, or --system)."
        )
    if target_name is not None:
        target = session.scalar(select(Target).where(Target.name == target_name))
        if target is None:
            raise ConfigurationError(f"Target {target_name!r} not found in project database.")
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
            raise ConfigurationError(f"ReceptorFrame {frame_name!r} not found in project database.")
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
            raise ConfigurationError(f"MdSystem {system_name!r} not found in project database.")
        s_id, s_name, t_id, t_name, f_id, f_name = sys_row
        return [
            ("target", int(t_id), f"db:target:{t_name}"),
            ("frame", int(f_id), f"db:frame:{f_name}"),
            ("system", int(s_id), f"db:system:{s_name}"),
        ]

    return []


def resolve_effective_config(
    base_cfg: ProjectConfig,
    *,
    raw_yaml_dict: Mapping[str, JsonNode] | None = None,
    session: Session | None = None,
    target_name: str | None = None,
    frame_name: str | None = None,
    system_name: str | None = None,
) -> tuple[ProjectConfig, list[ResolvedConfigEntry]]:
    """
    Resolves effective ProjectConfig across:
      SOTA defaults -> project.yaml -> DB target -> DB frame -> DB system.
    """
    merged: dict[str, JsonNode] = base_cfg.model_dump(mode="json")
    sources: dict[str, str] = {}

    default_flat = _flatten_mapping(ProjectConfig(project_id=base_cfg.project_id).model_dump(mode="json"))
    for k in default_flat:
        sources[k] = "default"

    if raw_yaml_dict is not None:
        for k in _flatten_mapping(raw_yaml_dict):
            sources[k] = "project.yaml"

    if session is not None:
        chain = _resolve_scope_chain(
            session,
            target_name=target_name,
            frame_name=frame_name,
            system_name=system_name,
        )
        for scope_type, scope_id, label in chain:
            rows = list_config_overrides(session, scope_type=scope_type, scope_id=scope_id)
            for row in rows:
                val: JsonNode = json.loads(row.value_json)
                _set_dotted_key(merged, row.dotted_key, val)
                sources[row.dotted_key] = label

    try:
        resolved_cfg = ProjectConfig.model_validate_json(json.dumps(merged))
    except ValidationError as exc:
        raise ConfigurationError(f"Resolved configuration is invalid:\n{exc}") from exc

    final_flat = _flatten_mapping(resolved_cfg.model_dump(mode="json"))
    entries = [
        ResolvedConfigEntry(
            dotted_key=k,
            value=final_flat[k],
            source=sources.get(k, "default"),
        )
        for k in sorted(final_flat)
        if k != "project_id"
    ]
    return resolved_cfg, entries


def set_config_override(
    session: Session,
    base_cfg: ProjectConfig,
    *,
    scope_type: ScopeType,
    scope_name: str,
    assignments: Mapping[str, str],
) -> ProjectConfig:
    """Validates and persists one or more DB config overrides for a Target, Frame, or System."""
    if not assignments:
        raise ConfigurationError("Provide at least one key=value assignment.")

    chain = _resolve_scope_chain(
        session,
        target_name=scope_name if scope_type == "target" else None,
        frame_name=scope_name if scope_type == "frame" else None,
        system_name=scope_name if scope_type == "system" else None,
    )
    _, scope_id, _ = chain[-1]

    merged: dict[str, JsonNode] = base_cfg.model_dump(mode="json")
    for s_type, s_id, _ in chain:
        for row in list_config_overrides(session, scope_type=s_type, scope_id=s_id):
            _set_dotted_key(merged, row.dotted_key, json.loads(row.value_json))

    parsed_pairs: list[tuple[str, JsonNode]] = []
    for key, raw_val in assignments.items():
        parsed = parse_cli_override_value(raw_val)
        _set_dotted_key(merged, key, parsed)
        parsed_pairs.append((key, parsed))

    try:
        validated = ProjectConfig.model_validate_json(json.dumps(merged))
    except ValidationError as exc:
        raise ConfigurationError(
            f"Override validation failed for {scope_type} '{scope_name}':\n{exc}"
        ) from exc

    for key, parsed in parsed_pairs:
        upsert_config_override(
            session,
            scope_type=scope_type,
            scope_id=scope_id,
            dotted_key=key,
            value_json=json.dumps(parsed),
        )
    return validated


def unset_config_override(
    session: Session,
    *,
    scope_type: ScopeType,
    scope_name: str,
    keys: Sequence[str],
) -> int:
    """Removes one or more DB config overrides from a Target, Frame, or System."""
    if not keys:
        raise ConfigurationError("Provide at least one dotted key to unset.")
    chain = _resolve_scope_chain(
        session,
        target_name=scope_name if scope_type == "target" else None,
        frame_name=scope_name if scope_type == "frame" else None,
        system_name=scope_name if scope_type == "system" else None,
    )
    _, scope_id, _ = chain[-1]
    removed = 0
    for key in keys:
        if delete_config_override(
            session, scope_type=scope_type, scope_id=scope_id, dotted_key=key
        ):
            removed += 1
    return removed


def resolve_frame_membrane(
    project_dir: Path,
    frame: ReceptorFrame,
    *,
    session: Session | None = None,
) -> ResolvedMembraneSpec:
    """Resolves membrane preset + topology for a ReceptorFrame (inheriting from its Target)."""
    needs_target = (
        frame.membrane_preset is None
        or frame.membrane_chains is None
        or frame.membrane_topo is None
    )
    target: Target | None = None
    if needs_target:
        if session is None:
            raise ConfigurationError(
                f"Cannot inherit membrane settings for ReceptorFrame '{frame.name}' "
                "without an active database session."
            )
        target = session.get(Target, frame.target_id)
    preset_name = (
        frame.membrane_preset
        if frame.membrane_preset is not None
        else (target.membrane_preset if target is not None else None)
    )
    if preset_name is None:
        return ResolvedMembraneSpec(
            preset_name=None,
            chains=None,
            topo=None,
            preset=None,
            preset_sha256=None,
        )
    chains = (
        frame.membrane_chains
        if frame.membrane_chains is not None
        else (target.membrane_chains if target is not None else None)
    )
    topo_raw = (
        frame.membrane_topo
        if frame.membrane_topo is not None
        else (target.membrane_topo if target is not None else None)
    )
    if not chains or topo_raw not in ("in", "out"):
        raise ConfigurationError(
            f"Membrane preset {preset_name!r} on frame '{frame.name}' is missing valid "
            f"chains ({chains!r}) or topo ({topo_raw!r})."
        )
    preset, digest = load_membrane_preset(project_dir, preset_name)
    topo: Literal["in", "out"] = "in" if topo_raw == "in" else "out"
    return ResolvedMembraneSpec(
        preset_name=preset_name,
        chains=chains,
        topo=topo,
        preset=preset,
        preset_sha256=digest,
    )


__all__ = [
    "CONCISE_DISPLAY_KEYS",
    "JsonNode",
    "JsonScalar",
    "ResolvedConfigEntry",
    "ResolvedMembraneSpec",
    "ScopeType",
    "parse_cli_override_value",
    "resolve_effective_config",
    "resolve_frame_membrane",
    "set_config_override",
    "unset_config_override",
]
