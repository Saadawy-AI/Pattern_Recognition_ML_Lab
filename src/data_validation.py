"""Shared input validation helpers for Covertype feature tables."""
from __future__ import annotations

import numpy as np
import pandas as pd


def validate_feature_frame(frame: pd.DataFrame, expected_features: list[str]) -> pd.DataFrame:
    """Return ordered finite numeric features or raise ValueError with a useful message."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if frame.empty:
        raise ValueError("The input CSV contains no data rows.")

    missing = [name for name in expected_features if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    features = frame.loc[:, expected_features].apply(pd.to_numeric, errors="coerce")
    invalid = features.columns[features.isna().any()].tolist()
    if invalid:
        raise ValueError(f"Missing or non-numeric values in feature columns: {invalid}")

    values = features.to_numpy(dtype=float, copy=False)
    if not np.isfinite(values).all():
        invalid = features.columns[~np.isfinite(values).all(axis=0)].tolist()
        raise ValueError(f"Infinite values in feature columns: {invalid}")

    return features


def target_free_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove both task targets to provide leakage-safe clustering inputs."""
    return frame.drop(columns=["Cover_Type", "Elevation"], errors="ignore")
