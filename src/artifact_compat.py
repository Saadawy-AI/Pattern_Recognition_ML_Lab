"""Version-safe loading and verified re-pickling for legacy scikit-learn artifacts."""
from __future__ import annotations

import hashlib
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from packaging.version import Version
import sklearn
from sklearn.exceptions import InconsistentVersionWarning


def _smoke_features(feature_names: list[str], rows: int = 8) -> pd.DataFrame:
    """Build deterministic, domain-shaped rows using the bundle's exact feature schema."""
    rng = np.random.default_rng(2026)
    frame = pd.DataFrame(rng.normal(size=(rows, len(feature_names))), columns=feature_names)

    for prefix in ("Wilderness_Area", "Soil_Type"):
        columns = [name for name in feature_names if name.startswith(prefix)]
        if columns:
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


def _predict_bundle(bundle: Any, features: pd.DataFrame) -> np.ndarray:
    """Run one deterministic inference pass for supervised or scaled K-Means bundles."""
    if not isinstance(bundle, dict) or "model" not in bundle or "feature_names" not in bundle:
        raise TypeError("Expected a ForestIQ model bundle with model and feature_names.")
    model_input: Any = features
    if "scaler" in bundle:
        model_input = bundle["scaler"].transform(features)
    return np.asarray(bundle["model"].predict(model_input))


def _same_predictions(before: np.ndarray, after: np.ndarray) -> bool:
    if before.shape != after.shape:
        return False
    if np.array_equal(before, after):
        return True
    try:
        return bool(np.allclose(before, after, rtol=0.0, atol=1e-12, equal_nan=True))
    except (TypeError, ValueError):
        return False


def _load_with_version_warnings(path: Path) -> tuple[Any, list[InconsistentVersionWarning]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InconsistentVersionWarning)
        bundle = joblib.load(path)
    version_warnings = [
        item.message
        for item in caught
        if issubclass(item.category, InconsistentVersionWarning)
    ]
    return bundle, version_warnings


def load_compatible_artifact(
    artifact_path: str | Path,
    cache_dir: str | Path,
) -> Any:
    """Load and, when needed, safely migrate old sklearn pickle metadata.

    This does not retrain a model. It loads the trusted artifact under the current
    sklearn version, re-pickles it with the current version stamp, reloads the
    migrated copy, and requires predictions to match before using the new copy.
    """
    source = Path(artifact_path)
    if not source.is_file():
        raise FileNotFoundError(f"Model artifact not found: {source}")

    current_version = Version(sklearn.__version__)
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    destination_dir = Path(cache_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / (
        f"{source.stem}-sklearn-{current_version}-{digest.hexdigest()[:16]}.joblib"
    )

    # A previous migration is trusted only when keyed to the exact source bytes
    # and sklearn runtime version. This avoids repeatedly unpickling old artifacts.
    if destination.is_file():
        cached_bundle, cached_warnings = _load_with_version_warnings(destination)
        if not cached_warnings:
            return cached_bundle
        destination.unlink(missing_ok=True)

    bundle, version_warnings = _load_with_version_warnings(source)
    if not version_warnings:
        return bundle

    old_versions = sorted({Version(item.original_sklearn_version) for item in version_warnings})
    if any(version > current_version for version in old_versions):
        versions = ", ".join(str(version) for version in old_versions)
        raise RuntimeError(
            f"{source.name} was saved with newer scikit-learn version(s) {versions}; "
            f"the runtime is {current_version}. Refusing an unsafe downgrade migration."
        )

    feature_names = list(bundle.get("feature_names", [])) if isinstance(bundle, dict) else []
    if not feature_names:
        raise ValueError(f"{source.name} has no feature_names; safe migration cannot be verified.")
    probe = _smoke_features(feature_names)
    expected_predictions = _predict_bundle(bundle, probe)

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{source.stem}-",
        suffix=".tmp.joblib",
        dir=destination_dir,
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)

    try:
        joblib.dump(bundle, temporary_path)
        migrated_bundle, migration_warnings = _load_with_version_warnings(temporary_path)
        if migration_warnings:
            raise RuntimeError(
                f"Re-pickled {source.name} still reports scikit-learn version mismatches."
            )
        migrated_predictions = _predict_bundle(migrated_bundle, probe)
        if not _same_predictions(expected_predictions, migrated_predictions):
            raise RuntimeError(
                f"Predictions changed while migrating {source.name}; original artifact was retained."
            )
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(
        f"Model compatibility migration verified: {source.name} "
        f"({', '.join(map(str, old_versions))} -> {current_version}; predictions unchanged).",
        flush=True,
    )
    return migrated_bundle
