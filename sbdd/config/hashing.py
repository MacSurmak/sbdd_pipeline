"""Deterministic canonical hashing for Pydantic configuration models."""

from collections.abc import Mapping, Sequence
import hashlib
import json
from typing import Final, TypeAlias
from pydantic import BaseModel

FLOAT_ROUND_DECIMALS: Final[int] = 6
_Scalar: TypeAlias = str | int | float | bool | None
_JsonVal: TypeAlias = _Scalar | Sequence["_JsonVal"] | Mapping[str, "_JsonVal"]


def _normalize_value(val: _JsonVal) -> _JsonVal:
    """Recursively rounds floats to 6 decimals and sorts mapping keys for deterministic hashing."""
    if isinstance(val, bool) or val is None or isinstance(val, (int, str)):
        return val
    if isinstance(val, float):
        return round(val, FLOAT_ROUND_DECIMALS)
    if isinstance(val, Mapping):
        return {
            str(k): _normalize_value(v)
            for k, v in sorted(val.items(), key=lambda item: str(item[0]))
        }
    return [_normalize_value(item) for item in val]


def compute_param_hash(model: BaseModel) -> str:
    """
    Computes a canonical, key-order-independent, float-normalized SHA-256 hex digest
    of a Pydantic model's JSON representation for cache keys and DB ConfigSnapshot records.
    """
    raw_payload: dict[str, _JsonVal] = model.model_dump(mode="json")
    normalized = _normalize_value(raw_payload)
    canonical_json = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
