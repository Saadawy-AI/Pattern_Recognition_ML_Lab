"""On-demand feature and prediction drift metrics for ForestIQ."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def _finite(values) -> np.ndarray:
    series = pd.to_numeric(pd.Series(values), errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return series.to_numpy(dtype=float)


def population_stability_index(reference, current, bins: int = 10) -> float:
    """Calculate PSI using reference quantile bins and a small zero-cell offset."""
    ref = _finite(reference)
    cur = _finite(current)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    quantiles = np.linspace(0.0, 1.0, max(2, int(bins)) + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        edges = np.array([-np.inf, np.inf], dtype=float)
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    epsilon = 1e-6
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), epsilon, None)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), epsilon, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def feature_drift_report(reference: pd.DataFrame, current: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Return per-feature PSI and KS drift statistics for shared numeric columns."""
    rows = []
    for column in reference.columns:
        if column not in current.columns:
            continue
        ref, cur = _finite(reference[column]), _finite(current[column])
        if len(ref) < 2 or len(cur) < 2:
            continue
        ks = ks_2samp(ref, cur, alternative="two-sided", method="auto")
        psi = population_stability_index(ref, cur, bins=bins)
        level = "High" if psi >= 0.20 else ("Moderate" if psi >= 0.10 else "Low")
        rows.append({
            "feature": column,
            "psi": psi,
            "ks_statistic": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
            "drift_level": level,
            "reference_rows": len(ref),
            "current_rows": len(cur),
        })
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True) if rows else pd.DataFrame(
        columns=["feature", "psi", "ks_statistic", "ks_pvalue", "drift_level", "reference_rows", "current_rows"]
    )


def categorical_prediction_drift(reference, current) -> tuple[float, pd.DataFrame]:
    """Compare categorical model-output proportions with PSI."""
    ref = pd.Series(reference).dropna().astype(str)
    cur = pd.Series(current).dropna().astype(str)
    categories = sorted(set(ref.unique()) | set(cur.unique()))
    if not categories or ref.empty or cur.empty:
        return float("nan"), pd.DataFrame(columns=["prediction", "reference_share", "current_share"])
    epsilon = 1e-6
    ref_share = np.array([(ref == c).mean() for c in categories], dtype=float)
    cur_share = np.array([(cur == c).mean() for c in categories], dtype=float)
    ref_safe = np.clip(ref_share, epsilon, None)
    cur_safe = np.clip(cur_share, epsilon, None)
    psi = float(np.sum((cur_safe - ref_safe) * np.log(cur_safe / ref_safe)))
    table = pd.DataFrame({
        "prediction": categories,
        "reference_share": ref_share,
        "current_share": cur_share,
    })
    return psi, table


def numeric_prediction_drift(reference, current) -> dict:
    """Compare a regression output distribution using PSI and KS."""
    ref, cur = _finite(reference), _finite(current)
    if len(ref) < 2 or len(cur) < 2:
        return {"psi": float("nan"), "ks_statistic": float("nan"), "ks_pvalue": float("nan")}
    ks = ks_2samp(ref, cur, alternative="two-sided", method="auto")
    return {
        "psi": population_stability_index(ref, cur),
        "ks_statistic": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
    }

[executed on device: Mohamostafa (0a5c184f-9492-4628-9884-2bb8017d1dfd)]
