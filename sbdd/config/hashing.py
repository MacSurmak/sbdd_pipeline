"""Deterministic canonical hashing for Pydantic configuration models."""

import hashlib
import json
from pydantic import BaseModel


def compute_param_hash(model: BaseModel) -> str:
    """
    Computes a canonical, key-order-independent SHA-256 hex digest of a Pydantic
    model's JSON representation for cache keys and DB ConfigSnapshot records.
    """
    payload = model.model_dump(mode="json")
    canonical_json = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
