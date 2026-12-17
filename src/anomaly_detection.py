"""Reference-based unsupervised anomaly detection for tabular terrain data."""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler


def detect_anomalies(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    contamination: float = 0.02,
    random_state: int = 42,
):
    """Fit on a reference population and score a separate current batch.

    The current batch is never used to fit the detector, preventing it from
    redefining its own normal population.
    """
    if reference.empty or current.empty:
        raise ValueError("Reference and current datasets must both contain rows.")
    if not 0.001 <= float(contamination) <= 0.20:
        raise ValueError("contamination must be between 0.001 and 0.20.")
    if list(reference.columns) != list(current.columns):
        raise ValueError("Reference and current datasets must have identical ordered columns.")

    model = make_pipeline(
        RobustScaler(),
        IsolationForest(
            n_estimators=200,
            contamination=float(contamination),
            random_state=int(random_state),
            n_jobs=-1,
        ),
    )
    model.fit(reference)
    detector = model[-1]
    labels = detector.predict(model[0].transform(current))
    anomaly_scores = -detector.score_samples(model[0].transform(current))

    result = current.copy()
    result["anomaly_label"] = labels
    result["anomaly_status"] = ["Anomaly" if value == -1 else "Normal" for value in labels]
    result["anomaly_score"] = anomaly_scores
    result = result.sort_values("anomaly_score", ascending=False, ignore_index=True)
    return result, model

[executed on device: Mohamostafa (0a5c184f-9492-4628-9884-2bb8017d1dfd)]
