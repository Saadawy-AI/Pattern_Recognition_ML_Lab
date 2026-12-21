"""Transparent model recommendation from measured benchmark metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


OBJECTIVES = {
    "Balanced performance": {
        "f1_macro": 0.50, "cv_f1_macro": 0.20, "recall_macro": 0.15,
        "validation_f1_macro": 0.10, "accuracy": 0.05,
    },
    "Prioritize minority classes": {
        "recall_macro": 0.40, "f1_macro": 0.30, "cv_f1_macro": 0.15,
        "validation_f1_macro": 0.10, "accuracy": 0.05,
    },
    "Prioritize overall accuracy": {
        "accuracy": 0.50, "f1_macro": 0.20, "cv_f1_macro": 0.15,
        "validation_f1_macro": 0.10, "recall_macro": 0.05,
    },
}


def rank_classification_models(metrics: pd.DataFrame, objective: str = "Balanced performance") -> pd.DataFrame:
    """Rank classifiers using a weighted score from recorded validation/CV/test metrics."""
    if objective not in OBJECTIVES:
        raise ValueError(f"Unknown recommendation objective: {objective}")
    if metrics.empty or "task" not in metrics.columns:
        return pd.DataFrame()

    candidates = metrics[metrics["task"].astype(str).str.lower().eq("classification")].copy()
    if "benchmark_eligible" in candidates.columns:
        candidates = candidates[
            candidates["benchmark_eligible"].astype(str).str.strip().str.casefold().isin(
                {"true", "1", "yes", "eligible"}
            )
        ].copy()
    if "run_mode" in candidates.columns:
        candidates = candidates[
            ~candidates["run_mode"].astype(str).str.strip().str.casefold().eq("smoke")
        ].copy()
    if candidates.empty:
        return candidates

    weights = OBJECTIVES[objective]
    used = []
    score = pd.Series(0.0, index=candidates.index)
    total_weight = 0.0
    for column, weight in weights.items():
        if column not in candidates.columns:
            continue
        values = pd.to_numeric(candidates[column], errors="coerce")
        valid = values.notna()
        if not valid.any():
            continue
        score.loc[valid] += values.loc[valid].clip(0, 1) * weight
        total_weight += weight
        used.append(column)

    if total_weight == 0:
        return pd.DataFrame()
    candidates["recommendation_score"] = score / total_weight
    candidates["metrics_used"] = ", ".join(used)
    candidates = candidates.sort_values(
        ["recommendation_score", "f1_macro", "accuracy"],
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)
    candidates.insert(0, "rank", np.arange(1, len(candidates) + 1))
    return candidates
