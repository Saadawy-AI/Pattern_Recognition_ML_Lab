"""Offline smoke test for every tracked model and verified sklearn migration."""
from __future__ import annotations

import gc
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.artifact_compat import load_compatible_artifact
from src.benchmark_metrics import load_benchmark_metrics

MODELS_DIR = ROOT / "artifacts" / "models"
METRICS_DIR = ROOT / "artifacts" / "metrics"


def make_smoke_features(feature_names: list[str], rows: int = 8) -> pd.DataFrame:
    """Create deterministic, schema-compatible synthetic inputs without network/data downloads."""
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(
        rng.normal(size=(rows, len(feature_names))),
        columns=feature_names,
    )
    one_hot_groups = {
        "Wilderness": [name for name in feature_names if name.startswith("Wilderness_Area")],
        "Soil": [name for name in feature_names if name.startswith("Soil_Type")],
    }
    for columns in one_hot_groups.values():
        if not columns:
            continue
        frame.loc[:, columns] = 0
        selected = rng.integers(0, len(columns), size=rows)
        for row_index, column_index in enumerate(selected):
            frame.iat[row_index, frame.columns.get_loc(columns[int(column_index)])] = 1

    for column in feature_names:
        if column.startswith(("Wilderness_Area", "Soil_Type")):
            continue
        if column == "Elevation":
            frame[column] = rng.integers(1800, 4000, size=rows)
        elif column == "Aspect":
            frame[column] = rng.integers(0, 361, size=rows)
        elif column == "Slope":
            frame[column] = rng.integers(0, 91, size=rows)
        elif column.startswith("Hillshade"):
            frame[column] = rng.integers(0, 256, size=rows)
        elif "Distance" in column:
            frame[column] = rng.integers(0, 7000, size=rows)
    return frame


def check_supervised_artifact(name: str, cache_dir: Path) -> None:
    path = MODELS_DIR / name
    bundle = load_compatible_artifact(path, cache_dir)
    feature_names = list(bundle["feature_names"])
    features = make_smoke_features(feature_names)
    predictions = bundle["model"].predict(features)
    assert len(predictions) == len(features), f"{name}: prediction row count mismatch"
    print(f"{name}: PASS ({len(predictions)} predictions)", flush=True)
    del bundle, features, predictions
    gc.collect()


def check_kmeans_artifact(cache_dir: Path) -> None:
    path = MODELS_DIR / "kmeans_bundle.joblib"
    bundle = load_compatible_artifact(path, cache_dir)
    features = make_smoke_features(list(bundle["feature_names"]))
    transformed = bundle["scaler"].transform(features)
    labels = bundle["model"].predict(transformed)
    assert len(labels) == len(features), "K-Means assignment row count mismatch"
    print(f"kmeans_bundle.joblib: PASS ({len(labels)} cluster assignments)", flush=True)
    del bundle, features, transformed, labels
    gc.collect()


def check_metrics() -> None:
    frame, source = load_benchmark_metrics(METRICS_DIR)
    assert len(frame) >= 7, f"Expected at least seven algorithm rows, found {len(frame)}."
    assert "algorithm" in frame.columns, "Benchmark table does not contain algorithm names."
    print(f"metrics: PASS ({frame.shape[0]} rows, source={source})", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="forestiq-compatible-models-") as directory:
        compat_cache = Path(directory)
        model_files = [
            "linear_regression.joblib",
            "logistic_regression.joblib",
            "svm.joblib",
            "knn.joblib",
            "naive_bayes.joblib",
            "decision_tree.joblib",
        ]
        for model_file in model_files:
            check_supervised_artifact(model_file, compat_cache)
        check_kmeans_artifact(compat_cache)
        check_metrics()
    print("ALL_MODEL_ARTIFACT_SMOKE_TESTS_PASS", flush=True)
