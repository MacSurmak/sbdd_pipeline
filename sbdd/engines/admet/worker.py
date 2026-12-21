"""Standalone CPU worker for ADMET-AI 2.0.1 batch inference inside `$SLURM_TMPDIR`."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import csv
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import socket
import time
from typing import Final, TypeAlias

from sbdd.domain.chem.descriptors import (
    ADMET_AI_ALL_COLUMNS,
    ADMET_AI_ENGINE_NAME,
    ADMET_AI_MODEL_VERSION,
)
from sbdd.domain.errors import OrchestrationError
from sbdd.orchestration.telemetry import (
    SLURM_JOB_ID_ENV,
    TELEMETRY_TASK_ID_ENV,
    NullTelemetrySink,
    TelemetrySink,
    default_telemetry_sink,
    sample_hardware,
)

PredictChunkFn: TypeAlias = Callable[[Sequence[str]], Sequence[Mapping[str, float]]]

DEFAULT_CHUNK_SIZE: Final[int] = 100
DEFAULT_NUM_WORKERS: Final[int] = 0
_REQUIRED_INPUT_COLS: Final[tuple[str, ...]] = ("substance_id", "inchikey", "smiles")
_CANONICAL_CSV_COLS: Final[tuple[str, ...]] = tuple(
    csv_col for csv_col, _ in ADMET_AI_ALL_COLUMNS
)
_SECONDS_PER_HOUR: Final[int] = 3600
_SECONDS_PER_MINUTE: Final[int] = 60


def _format_mol_eta(done: int, total: int, elapsed_s: float) -> tuple[str, str]:
    if done <= 0 or elapsed_s <= 0.0:
        return "--", "--"
    rate = done / elapsed_s
    speed_str = f"{rate:.1f} mol/s"
    remaining = max(0, total - done)
    if remaining == 0:
        return speed_str, "00:00"
    eta_s = int(remaining / rate)
    hours, rem = divmod(eta_s, _SECONDS_PER_HOUR)
    mins, secs = divmod(rem, _SECONDS_PER_MINUTE)
    eta_str = f"{hours:02d}:{mins:02d}:{secs:02d}" if hours > 0 else f"{mins:02d}:{secs:02d}"
    return speed_str, eta_str


def _resolve_telemetry_task_id() -> str:
    if TELEMETRY_TASK_ID_ENV in os.environ and os.environ[TELEMETRY_TASK_ID_ENV].strip():
        return os.environ[TELEMETRY_TASK_ID_ENV].strip()
    if SLURM_JOB_ID_ENV in os.environ and os.environ[SLURM_JOB_ID_ENV].strip():
        return f"admet_{os.environ[SLURM_JOB_ID_ENV].strip()}"
    return "admet_local"


def _detect_admet_ai_version() -> str:
    try:
        return str(importlib.metadata.version("admet-ai"))
    except importlib.metadata.PackageNotFoundError:
        try:
            return str(importlib.metadata.version("admet_ai"))
        except importlib.metadata.PackageNotFoundError as exc:
            raise OrchestrationError(
                "admet_ai package metadata not found in active Python environment."
            ) from exc


def _build_admet_ai_predictor(*, num_workers: int) -> tuple[PredictChunkFn, str]:
    try:
        admet_mod = importlib.import_module("admet_ai")
    except ImportError as exc:
        raise OrchestrationError(
            "FATAL: 'admet_ai' is not importable in the active Python runtime. "
            "Ensure worker runs inside sbdd_cluster_env."
        ) from exc

    model_cls = getattr(admet_mod, "ADMETModel")
    model = model_cls(num_workers=num_workers)
    version_str = _detect_admet_ai_version()

    def _predict_chunk(smiles_batch: Sequence[str]) -> Sequence[Mapping[str, float]]:
        preds_df = model.predict(smiles=list(smiles_batch))
        records = preds_df.to_dict(orient="records")
        out_rows: list[dict[str, float]] = []
        for row_idx, raw_row in enumerate(records):
            row_map: dict[str, float] = {}
            for csv_col in _CANONICAL_CSV_COLS:
                if csv_col not in raw_row:
                    raise OrchestrationError(
                        f"ADMET-AI output row #{row_idx} missing required endpoint {csv_col!r}."
                    )
                val = float(raw_row[csv_col])
                if not math.isfinite(val):
                    raise OrchestrationError(
                        f"ADMET-AI output row #{row_idx} produced non-finite value "
                        f"{val!r} for endpoint {csv_col!r}."
                    )
                row_map[csv_col] = val
            out_rows.append(row_map)
        return out_rows

    return _predict_chunk, version_str


def _read_input_rows(input_csv: Path) -> list[tuple[int, str, str]]:
    if not input_csv.is_file() or input_csv.stat().st_size == 0:
        raise FileNotFoundError(f"FATAL: ADMET input CSV missing or empty: {input_csv}")
    rows: list[tuple[int, str, str]] = []
    with input_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise OrchestrationError(f"ADMET input CSV has no header: {input_csv}")
        missing_cols = [c for c in _REQUIRED_INPUT_COLS if c not in reader.fieldnames]
        if missing_cols:
            raise OrchestrationError(
                f"ADMET input CSV missing required columns {missing_cols}: {input_csv}"
            )
        for idx, raw in enumerate(reader, start=1):
            sub_id_raw = (raw["substance_id"] or "").strip()
            ik = (raw["inchikey"] or "").strip()
            smi = (raw["smiles"] or "").strip()
            if not sub_id_raw or not ik or not smi:
                raise OrchestrationError(
                    f"ADMET input CSV row #{idx} has empty substance_id/inchikey/smiles."
                )
            rows.append((int(sub_id_raw), ik, smi))
    if not rows:
        raise OrchestrationError(f"ADMET input CSV contains zero rows: {input_csv}")
    return rows


def run_admet_batch(
    input_csv: Path,
    output_csv: Path,
    meta_json: Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    predict_fn: PredictChunkFn | None = None,
    model_version: str | None = None,
    telemetry_sink: TelemetrySink | None = None,
) -> dict[str, float | int | str]:
    """Executes chunked CPU ADMET-AI inference and writes canonical 104-column CSV + metadata."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")

    input_rows = _read_input_rows(input_csv.expanduser().resolve())
    total_mols = len(input_rows)

    if predict_fn is None:
        active_predict, detected_ver = _build_admet_ai_predictor(num_workers=num_workers)
        resolved_version = model_version if model_version is not None else detected_ver
    else:
        active_predict = predict_fn
        resolved_version = (
            model_version if model_version is not None else ADMET_AI_MODEL_VERSION
        )

    resolved_sink = telemetry_sink if telemetry_sink is not None else default_telemetry_sink()
    sink = None if isinstance(resolved_sink, NullTelemetrySink) else resolved_sink
    task_id = _resolve_telemetry_task_id()
    node_name = socket.gethostname()
    t0 = time.monotonic()

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    header = ["substance_id", "inchikey", *_CANONICAL_CSV_COLS]
    done = 0

    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for start in range(0, total_mols, chunk_size):
            chunk = input_rows[start : start + chunk_size]
            smiles_batch = [smi for _, _, smi in chunk]
            pred_rows = active_predict(smiles_batch)
            if len(pred_rows) != len(chunk):
                raise OrchestrationError(
                    f"ADMET-AI returned {len(pred_rows)} row(s) for chunk of {len(chunk)}."
                )
            for (sub_id, ik, _), pred in zip(chunk, pred_rows, strict=True):
                row_vals: list[str | int] = [sub_id, ik]
                for csv_col in _CANONICAL_CSV_COLS:
                    if csv_col not in pred:
                        raise OrchestrationError(
                            f"ADMET-AI prediction for {ik} missing endpoint {csv_col!r}."
                        )
                    val = float(pred[csv_col])
                    if not math.isfinite(val):
                        raise OrchestrationError(
                            f"ADMET-AI prediction for {ik} has non-finite {csv_col!r}={val!r}."
                        )
                    row_vals.append(f"{val:.6f}")
                writer.writerow(row_vals)
            done += len(chunk)
            if sink is not None:
                elapsed = max(0.0, time.monotonic() - t0)
                speed_str, eta_str = _format_mol_eta(done, total_mols, elapsed)
                sink.emit(
                    {
                        "task": task_id,
                        "tool": ADMET_AI_ENGINE_NAME,
                        "event": "update",
                        "step": done,
                        "total": total_mols,
                        "step_info": f"{done}/{total_mols} mols",
                        "speed": speed_str,
                        "eta": eta_str,
                        "node": node_name,
                        "hardware": sample_hardware(
                            allocated_cores=max(1, num_workers), uses_gpu=False
                        ),
                    }
                )

    elapsed_s = round(max(0.0, time.monotonic() - t0), 3)
    meta: dict[str, float | int | str] = {
        "engine": ADMET_AI_ENGINE_NAME,
        "model_version": resolved_version,
        "molecule_count": total_mols,
        "endpoint_count": len(_CANONICAL_CSV_COLS),
        "elapsed_seconds": elapsed_s,
    }
    meta_json.parent.mkdir(parents=True, exist_ok=True)
    meta_json.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sbdd.engines.admet.worker",
        description="Run CPU-only ADMET-AI 2.0.1 inference on a batch CSV inside $SLURM_TMPDIR",
    )
    parser.add_argument("--input", required=True, type=Path, help="Input CSV (substance_id,inchikey,smiles)")
    parser.add_argument("--output", required=True, type=Path, help="Output 104-column predictions CSV")
    parser.add_argument("--meta", required=True, type=Path, help="Output JSON metadata summary")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint invoked by AdmetAiAdapter via `python -m sbdd.engines.admet.worker`."""
    args = _parse_args()
    run_admet_batch(
        args.input,
        args.output,
        args.meta,
        chunk_size=args.chunk_size,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
