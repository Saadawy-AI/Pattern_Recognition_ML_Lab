
"""Auditable, domain-aware cleaning for uploaded Covertype feature tables."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Broad physical bounds from the Covertype feature definitions.
CONTINUOUS_RULES = {
    "Aspect": (0.0, 360.0, 180.0),
    "Slope": (0.0, 90.0, 0.0),
    "Horizontal_Distance_To_Hydrology": (0.0, None, 0.0),
    "Vertical_Distance_To_Hydrology": (-200.0, 700.0, 0.0),
    "Horizontal_Distance_To_Roadways": (0.0, None, 0.0),
    "Hillshade_9am": (0.0, 255.0, 128.0),
    "Hillshade_Noon": (0.0, 255.0, 128.0),
    "Hillshade_3pm": (0.0, 255.0, 128.0),
    "Horizontal_Distance_To_Fire_Points": (0.0, None, 0.0),
}


def clean_feature_frame(
    frame: pd.DataFrame,
    expected_features: list[str],
    *,
    drop_duplicates: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return a cleaned feature table, per-column audit and summary.

    Text-to-number failures, missing values, infinities and domain-invalid
    values are imputed using a batch median/mode or a documented fallback.
    Binary indicators are restricted to 0/1. Complete soil and wilderness
    one-hot groups are repaired to one active category per row. Exact duplicate
    rows are preserved by default because repeated observations may be valid
    prediction events; pass drop_duplicates=True to remove them intentionally.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if frame.empty:
        raise ValueError("The uploaded CSV contains no data rows.")
    if len(frame) > 50000:
        raise ValueError("Uploads are limited to 50,000 rows.")
    missing_columns = [name for name in expected_features if name not in frame.columns]
    if missing_columns:
        raise ValueError(f"Missing required feature columns: {missing_columns}")

    raw = frame.loc[:, expected_features].copy()
    cleaned = pd.DataFrame(index=raw.index)
    audit_rows = []
    imputed_total = 0

    for name in expected_features:
        original = raw[name]
        parsed = pd.to_numeric(original, errors="coerce")
        non_numeric = int((original.notna() & parsed.isna()).sum())
        infinite = int(np.isinf(parsed.to_numpy(dtype=float)).sum())
        numeric = parsed.replace([np.inf, -np.inf], np.nan)
        missing_before = int(numeric.isna().sum())
        out_of_range = 0

        if name.startswith(("Wilderness_Area_", "Soil_Type_")):
            valid_binary = numeric.isna() | numeric.isin([0, 1])
            out_of_range = int((~valid_binary).sum())
            numeric = numeric.where(valid_binary, np.nan)
            fill_value = float(numeric.mode().iloc[0]) if numeric.notna().any() else 0.0
            numeric = numeric.fillna(fill_value)
        elif name in CONTINUOUS_RULES:
            lower, upper, fallback = CONTINUOUS_RULES[name]
            valid = pd.Series(True, index=numeric.index)
            if lower is not None:
                valid &= numeric.isna() | numeric.ge(lower)
            if upper is not None:
                valid &= numeric.isna() | numeric.le(upper)
            out_of_range = int((~valid).sum())
            numeric = numeric.where(valid, np.nan)
            fill_value = float(numeric.median()) if numeric.notna().any() else fallback
            numeric = numeric.fillna(fill_value)
        else:
            fill_value = float(numeric.median()) if numeric.notna().any() else 0.0
            numeric = numeric.fillna(fill_value)

        imputed = missing_before + out_of_range
        imputed_total += imputed
        cleaned[name] = numeric.astype(float)
        audit_rows.append({
            "feature": name,
            "missing_or_invalid_before": missing_before,
            "non_numeric_values": non_numeric,
            "infinite_values": infinite,
            "out_of_range_values": out_of_range,
            "imputed_cells": imputed,
        })

    group_rows_repaired = 0
    for prefix in ("Wilderness_Area_", "Soil_Type_"):
        cols = [c for c in expected_features if c.startswith(prefix)]
        if len(cols) < 2:
            continue
        values = cleaned[cols].to_numpy(dtype=float)
        totals = values.sum(axis=1)
        repair_mask = ~np.isclose(totals, 1.0)
        prevalence = values.mean(axis=0)
        tie_break = prevalence * 1e-9
        for row_index in np.flatnonzero(repair_mask):
            row = values[row_index]
            chosen = int(np.argmax(prevalence)) if row.sum() <= 0 else int(np.argmax(row + tie_break))
            values[row_index, :] = 0.0
            values[row_index, chosen] = 1.0
        cleaned.loc[:, cols] = values
        group_rows_repaired += int(repair_mask.sum())

    rows_before = len(cleaned)
    duplicates_removed = int(cleaned.duplicated().sum()) if drop_duplicates else 0
    if drop_duplicates and duplicates_removed:
        cleaned = cleaned.loc[~cleaned.duplicated(keep="first")].copy()
    cleaned = cleaned.reset_index(drop=True)
    if cleaned.empty:
        raise ValueError("Cleaning removed every row. Review the uploaded file.")
    if not np.isfinite(cleaned.to_numpy(dtype=float)).all():
        raise ValueError("Cleaning could not produce a finite numeric feature table.")

    summary = {
        "rows_before": rows_before,
        "rows_after": len(cleaned),
        "duplicates_removed": duplicates_removed,
        "cells_imputed": imputed_total,
        "one_hot_rows_repaired": group_rows_repaired,
        "columns_used": len(expected_features),
    }
    return cleaned, pd.DataFrame(audit_rows), summary
