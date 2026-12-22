"""Tests for prediction-preserving migration of legacy sklearn joblib artifacts."""
from __future__ import annotations

import tempfile
import warnings
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.artifact_compat import load_compatible_artifact


class ArtifactCompatibilityTests(unittest.TestCase):
    def _write_legacy_artifact(self, bundle: dict, path: Path) -> None:
        # On the Cloud runtime (1.8+), simulate the project's historical 1.6.1
        # artifacts. On a local 1.6.1 dev environment, use 1.5.2 to preserve
        # a real version mismatch and exercise the same migration path.
        legacy_version = "1.6.1" if sklearn.__version__ != "1.6.1" else "1.5.2"
        with patch("sklearn.base.__version__", legacy_version):
            joblib.dump(bundle, path)

    def test_supervised_artifact_is_repacked_without_changing_predictions(self) -> None:
        X, y = make_classification(
            n_samples=120,
            n_features=4,
            n_informative=3,
            n_redundant=0,
            random_state=42,
        )
        columns = ["Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Roadways"]
        features = pd.DataFrame(X, columns=columns)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, random_state=42))
        model.fit(features, y)
        expected = model.predict(features)
        bundle = {"model": model, "feature_names": columns}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "legacy_classifier.joblib"
            cache = root / "converted"
            self._write_legacy_artifact(bundle, source)

            with warnings.catch_warnings(record=True) as original_warnings:
                warnings.simplefilter("always")
                joblib.load(source)
            self.assertTrue(
                any("InconsistentVersionWarning" in item.category.__name__ for item in original_warnings)
            )

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                migrated = load_compatible_artifact(source, cache)
            self.assertEqual(caught, [])
            actual = migrated["model"].predict(features)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(len(list(cache.glob("*.joblib"))), 1)

            with warnings.catch_warnings(record=True) as cached_warnings:
                warnings.simplefilter("always")
                second_load = load_compatible_artifact(source, cache)
            self.assertEqual(cached_warnings, [])
            np.testing.assert_array_equal(second_load["model"].predict(features), expected)

    def test_scaled_kmeans_bundle_is_repacked_without_changing_assignments(self) -> None:
        rng = np.random.default_rng(7)
        features = pd.DataFrame(
            rng.normal(size=(80, 3)),
            columns=["Elevation", "Aspect", "Slope"],
        )
        scaler = StandardScaler().fit(features)
        transformed = scaler.transform(features)
        model = KMeans(n_clusters=3, random_state=42, n_init=5).fit(transformed)
        expected = model.predict(transformed)
        bundle = {
            "model": model,
            "scaler": scaler,
            "feature_names": list(features.columns),
        }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "legacy_kmeans.joblib"
            cache = root / "converted"
            self._write_legacy_artifact(bundle, source)
            migrated = load_compatible_artifact(source, cache)
            actual = migrated["model"].predict(migrated["scaler"].transform(features))
            np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
