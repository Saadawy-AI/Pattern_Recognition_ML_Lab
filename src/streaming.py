
"""Small utilities for an auto-refreshing, replayable prediction stream demo."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd


def score_stream_batch(
    model,
    batch: pd.DataFrame,
    *,
    sequence_start: int = 1,
) -> pd.DataFrame:
    """Score one stream window and attach sequence and ingest timestamps."""
    if batch.empty:
        raise ValueError("A stream batch must contain at least one row.")
    if sequence_start < 1:
        raise ValueError("sequence_start must be positive.")
    predictions = np.asarray(model.predict(batch))
    if len(predictions) != len(batch):
        raise RuntimeError("Prediction count does not match the input batch.")
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    result = batch.copy().reset_index(drop=True)
    result.insert(0, "stream_sequence", np.arange(sequence_start, sequence_start + len(result)))
    result["prediction"] = predictions
    result["scored_at_utc"] = timestamp
    if hasattr(model, "predict_proba"):
        try:
            result["confidence"] = np.asarray(model.predict_proba(batch)).max(axis=1)
        except Exception:
            pass
    return result


def append_stream_history(
    history: pd.DataFrame | None,
    new_rows: pd.DataFrame,
    *,
    max_rows: int = 200,
) -> pd.DataFrame:
    """Keep a bounded stream history buffer."""
    if max_rows < 1:
        raise ValueError("max_rows must be positive.")
    if history is None or history.empty:
        combined = new_rows.copy()
    else:
        combined = pd.concat([history, new_rows], ignore_index=True, sort=False)
    return combined.tail(max_rows).reset_index(drop=True)
