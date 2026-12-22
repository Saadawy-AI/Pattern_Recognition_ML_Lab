
"""Repeatable model inference benchmarks and memory-safe batch prediction."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd


def predict_in_batches(model, features: pd.DataFrame, batch_size: int = 2048) -> np.ndarray:
    """Predict large frames in bounded chunks while preserving row order."""
    if not isinstance(features, pd.DataFrame):
        raise TypeError("features must be a pandas DataFrame.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if features.empty:
        return np.asarray([])
    outputs = []
    for start in range(0, len(features), batch_size):
        outputs.append(np.asarray(model.predict(features.iloc[start:start + batch_size])))
    return np.concatenate(outputs, axis=0)


def benchmark_model_artifact(
    artifact_path: str | Path,
    features: pd.DataFrame,
    *,
    batch_sizes: tuple[int, ...] = (1, 32, 256, 1024),
    repeats: int = 5,
    cache_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Measure model load time and warm inference latency/throughput.

    These are local microbenchmarks, not production capacity guarantees.
    The same deterministic input rows are reused for each measured batch size.
    """
    path = Path(artifact_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    if features.empty:
        raise ValueError("At least one feature row is required.")
    if repeats < 1 or repeats > 20:
        raise ValueError("repeats must be between 1 and 20.")

    size_mb = path.stat().st_size / (1024 ** 2)
    load_start = perf_counter()
    if cache_dir is None:
        bundle = joblib.load(path)
    else:
        from src.artifact_compat import load_compatible_artifact

        bundle = load_compatible_artifact(path, cache_dir)
    load_ms = (perf_counter() - load_start) * 1000.0
    model = bundle["model"] if isinstance(bundle, dict) and "model" in bundle else bundle

    rows = []
    for requested_size in batch_sizes:
        if requested_size < 1:
            raise ValueError("All batch sizes must be positive.")
        batch = features.iloc[:min(int(requested_size), len(features))]
        model.predict(batch.iloc[:1])
        latencies = []
        for _ in range(repeats):
            start = perf_counter()
            model.predict(batch)
            latencies.append((perf_counter() - start) * 1000.0)
        median_ms = float(np.median(latencies))
        p95_ms = float(np.percentile(latencies, 95))
        rows.append({
            "batch_size": len(batch),
            "median_latency_ms": median_ms,
            "p95_latency_ms": p95_ms,
            "throughput_rows_per_second": (len(batch) / (median_ms / 1000.0)) if median_ms > 0 else float("inf"),
            "latency_ms_per_row": median_ms / len(batch),
            "model_load_ms": load_ms,
            "artifact_size_mb": size_mb,
            "repeats": repeats,
        })
    details = {"artifact": path.name, "artifact_size_mb": size_mb, "model_load_ms": load_ms}
    return pd.DataFrame(rows), details
