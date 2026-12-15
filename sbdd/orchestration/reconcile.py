"""Cache delta planners (with physical ArtifactStore verification) and Single-Writer reconciler."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from sbdd.db.models import TrajectoryChunk
from sbdd.db.repositories import (
    get_next_chunk_index,
    query_cached_docking_entries,
    register_artifact,
)
from sbdd.domain.errors import OrchestrationError
from sbdd.orchestration.contracts import TaskResult
from sbdd.storage.protocol import ArtifactRef, ArtifactStore


@dataclass(frozen=True, slots=True)
class DockingDeltaPlan:
    """Exact 3NF + physical-store cache delta separating verified cached vs missing substances."""

    receptor_frame_id: int
    engine: str
    param_hash: str
    cached_substance_ids: tuple[int, ...]
    missing_substance_ids: tuple[int, ...]


def compute_docking_delta(
    session: Session,
    store: ArtifactStore,
    *,
    receptor_frame_id: int,
    engine: str,
    param_hash: str,
    requested_substance_ids: Sequence[int],
) -> DockingDeltaPlan:
    """
    Computes exact docking cache hits vs missing substances strictly by
    `(receptor_frame_id, engine, param_hash)` AND verifies that the backing artifact
    physically exists in `ArtifactStore` (deleted/missing files trigger a cache miss).
    """
    entries = query_cached_docking_entries(
        session,
        receptor_frame_id=receptor_frame_id,
        engine=engine,
        param_hash=param_hash,
    )
    verified_cached: set[int] = {
        sub_id
        for (sub_id, _state_id, art_key) in entries
        if store.exists(art_key)
    }
    unique_req = sorted(set(requested_substance_ids))
    cached = tuple(sid for sid in unique_req if sid in verified_cached)
    missing = tuple(sid for sid in unique_req if sid not in verified_cached)
    return DockingDeltaPlan(
        receptor_frame_id=receptor_frame_id,
        engine=engine,
        param_hash=param_hash,
        cached_substance_ids=cached,
        missing_substance_ids=missing,
    )


@dataclass(frozen=True, slots=True)
class PlannedMdChunk:
    """Single dynamic MD production chunk specification (no static upper chunk limit)."""

    chunk_index: int
    start_ns: float
    end_ns: float


def compute_missing_md_chunks(
    session: Session,
    *,
    md_system_id: int,
    replicate: int,
    target_total_ns: float,
    chunk_ns: float,
) -> list[PlannedMdChunk]:
    """Plans remaining dynamic MD chunks `(chunk_index, start_ns, end_ns)` with zero chunk-count ceiling."""
    if target_total_ns <= 0.0 or chunk_ns <= 0.0:
        raise OrchestrationError(
            f"target_total_ns ({target_total_ns}) and chunk_ns ({chunk_ns}) must be positive"
        )

    done_end_ns = session.scalar(
        select(func.max(TrajectoryChunk.end_ns)).where(
            TrajectoryChunk.md_system_id == md_system_id,
            TrajectoryChunk.replicate == replicate,
            TrajectoryChunk.status == "done",
        )
    )
    current_ns = float(done_end_ns) if done_end_ns is not None else 0.0
    if current_ns >= target_total_ns:
        return []

    next_idx = get_next_chunk_index(
        session, md_system_id=md_system_id, replicate=replicate
    )
    remaining_ns = target_total_ns - current_ns
    num_chunks = math.ceil(remaining_ns / chunk_ns)
    planned: list[PlannedMdChunk] = []
    for offset in range(num_chunks):
        start = current_ns + offset * chunk_ns
        end = min(target_total_ns, start + chunk_ns)
        planned.append(
            PlannedMdChunk(
                chunk_index=next_idx + offset,
                start_ns=round(start, 6),
                end_ns=round(end, 6),
            )
        )
    return planned


@dataclass(frozen=True, slots=True)
class ReconcileSummary:
    """Outcome of Single-Writer receipt reconciliation (Branch-Isolated Failure)."""

    succeeded_results: tuple[TaskResult, ...]
    failed_results: tuple[TaskResult, ...]
    pending_task_ids: tuple[str, ...]
    registered_artifact_keys: tuple[str, ...]


def reconcile_receipts(
    session: Session,
    store: ArtifactStore,
    *,
    expected_receipts: dict[str, str],
) -> ReconcileSummary:
    """
    Single-Writer SQLite coordinator: reads available `task_result.json` receipts from
    `store`, idempotently registers all output artifacts in DB, and isolates failed
    branches so sibling succeeded tasks still commit cleanly.
    """
    succeeded: list[TaskResult] = []
    failed: list[TaskResult] = []
    pending: list[str] = []
    registered_keys: list[str] = []

    for task_id, receipt_key in sorted(expected_receipts.items()):
        if not store.exists(receipt_key):
            pending.append(task_id)
            continue

        raw_bytes = store.read_bytes(receipt_key)
        try:
            result = TaskResult.model_validate_json(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValidationError) as exc:
            raise OrchestrationError(
                f"Corrupted TaskResult receipt at '{receipt_key}': {exc}"
            ) from exc

        if result.task_id != task_id:
            raise OrchestrationError(
                f"Receipt task_id mismatch at '{receipt_key}': "
                f"expected={task_id!r}, actual={result.task_id!r}"
            )

        if result.status == "succeeded":
            for out_art in result.outputs:
                ref = ArtifactRef(
                    key=out_art.artifact_key,
                    sha256=out_art.sha256,
                    size_bytes=out_art.size_bytes,
                )
                register_artifact(session, ref, kind=out_art.kind)
                registered_keys.append(out_art.artifact_key)
            succeeded.append(result)
        elif result.status == "failed":
            failed.append(result)
        else:
            pending.append(task_id)

    return ReconcileSummary(
        succeeded_results=tuple(succeeded),
        failed_results=tuple(failed),
        pending_task_ids=tuple(pending),
        registered_artifact_keys=tuple(registered_keys),
    )
