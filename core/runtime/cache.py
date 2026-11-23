"""
=========================================================================================
MODULE: core.runtime.cache
=========================================================================================
ARCHITECTURAL ROLE & DETERMINISTIC 3NF CACHE ENGINE:
  Provides the Single Source of Truth (SSOT) for deterministic physical parameter
  hashing (`compute_param_hash`), file content digests (`compute_file_sha256`), and
  physical artifact validation (`verify_cached_artifacts`).

ENGINE ARCHITECTURE POLICY:
  Uni-Dock is the primary default GPU docking engine of the platform.
  Glide, GNINA, and Prime MM-GBSA are explicitly legacy/optional tools and must NOT
  couple their parameters into Uni-Dock's physical sampling `param_hash`.
=========================================================================================
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from core.runtime.executor import FORBIDDEN_SCRATCH_TOKENS

type CacheScalar = str | int | float | bool | None
type CacheValue = CacheScalar | Sequence["CacheValue"] | Mapping[str, "CacheValue"]

HASH_CHUNK_BYTES: Final[int] = 1048576


def compute_file_sha256(path: Path) -> str:
    """Computes deterministic SHA-256 hex digest of a non-empty file on disk."""
    resolved = path.resolve()
    if not resolved.exists() or not resolved.is_file() or resolved.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Cannot hash missing or empty input file: {resolved}"
        )
    digest = hashlib.sha256()
    with open(resolved, "rb") as fh:
        while True:
            chunk = fh.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_cache_value(val: CacheValue) -> CacheValue:
    """Recursively normalizes floats, mappings, and sequences for canonical JSON hashing."""
    if isinstance(val, bool) or val is None or isinstance(val, (int, str)):
        return val
    if isinstance(val, float):
        return round(val, 6)
    if isinstance(val, Mapping):
        return {
            str(k): _normalize_cache_value(v)
            for k, v in sorted(val.items(), key=lambda item: str(item[0]))
        }
    return [_normalize_cache_value(item) for item in val]


def compute_param_hash(payload: Mapping[str, CacheValue]) -> str:
    """Returns a 64-character SHA-256 hex digest of a canonical physical parameter payload."""
    normalized = _normalize_cache_value(payload)
    canonical = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_cached_artifacts(paths: Sequence[Path]) -> bool:
    """
    Verifies that every permanent deliverable path exists, is non-empty, and does not
    leak ephemeral scratch tokens.
    """
    if not paths:
        return False
    for raw_p in paths:
        resolved = raw_p.resolve()
        p_str = str(resolved)
        for token in FORBIDDEN_SCRATCH_TOKENS:
            if token in p_str:
                return False
        if (
            not resolved.exists()
            or not resolved.is_file()
            or resolved.stat().st_size == 0
        ):
            return False
    return True


def build_unidock_param_hash(
    search_mode: str,
    scoring: str,
    refine_step: int,
    num_modes: int,
    energy_range: float,
    epik_penalties: bool,
    autobox_add: float,
    seed: int,
    ss_cutoff: float,
    receptor_pdb_sha256: str,
    ref_pose_sdf_sha256: str,
    cofactor_sdf_sha256s: Sequence[str],
    ion_sdf_sha256s: Sequence[str],
    ligand_sdf_sha256: str,
) -> str:
    """
    Computes the canonical 64-char SHA-256 physical parameter hash for Uni-Dock sampling.
    Strictly excludes orchestration parameters (batch_size, queue) and optional legacy
    GNINA rescoring parameters so Uni-Dock GPU poses are never invalidated unnecessarily.
    """
    payload: dict[str, CacheValue] = {
        "engine": "unidock",
        "search_mode": search_mode.strip().lower(),
        "scoring": scoring.strip().lower(),
        "refine_step": int(refine_step),
        "num_modes": int(num_modes),
        "energy_range": float(energy_range),
        "epik_penalties": bool(epik_penalties),
        "autobox_add": float(autobox_add),
        "seed": int(seed),
        "ss_cutoff": float(ss_cutoff),
        "receptor_pdb_sha256": receptor_pdb_sha256,
        "ref_pose_sdf_sha256": ref_pose_sdf_sha256,
        "cofactor_sdf_sha256s": sorted(cofactor_sdf_sha256s),
        "ion_sdf_sha256s": sorted(ion_sdf_sha256s),
        "ligand_sdf_sha256": ligand_sdf_sha256,
    }
    return compute_param_hash(payload)


def build_glide_param_hash(
    precision: str,
    poses_per_lig: int,
    forcefield: str,
    epik_penalties: bool,
    postdock: bool,
    recep_vscale: float,
    lig_vscale: float,
    recep_ccut: float,
    lig_ccut: float,
    inner_box: str,
    outer_box: str,
    receptor_mae_sha256: str,
    ref_pose_mae_sha256: str,
    cofactor_mae_sha256s: Sequence[str],
    ion_mae_sha256s: Sequence[str],
    ligand_mae_sha256: str,
) -> str:
    """
    Legacy Glide physical parameter hash (Glide is a legacy secondary engine).
    """
    payload: dict[str, CacheValue] = {
        "engine": "glide",
        "precision": precision.strip().upper(),
        "poses_per_lig": int(poses_per_lig),
        "forcefield": forcefield.strip(),
        "epik_penalties": bool(epik_penalties),
        "postdock": bool(postdock),
        "recep_vscale": float(recep_vscale),
        "lig_vscale": float(lig_vscale),
        "recep_ccut": float(recep_ccut),
        "lig_ccut": float(lig_ccut),
        "inner_box": inner_box.strip(),
        "outer_box": outer_box.strip(),
        "receptor_mae_sha256": receptor_mae_sha256,
        "ref_pose_mae_sha256": ref_pose_mae_sha256,
        "cofactor_mae_sha256s": sorted(cofactor_mae_sha256s),
        "ion_mae_sha256s": sorted(ion_mae_sha256s),
        "ligand_mae_sha256": ligand_mae_sha256,
    }
    return compute_param_hash(payload)
