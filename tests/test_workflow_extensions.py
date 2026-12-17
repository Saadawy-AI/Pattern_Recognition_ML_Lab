
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_cleaning import clean_feature_frame
from src.performance import benchmark_model_artifact, predict_in_batches
from src.streaming import append_stream_history, score_stream_batch


class WorkflowExtensionTests(unittest.TestCase):
    def setUp(self):
        self.features = [
            "Aspect", "Slope", "Wilderness_Area_0", "Wilderness_Area_1",
            "Soil_Type_0", "Soil_Type_1",
        ]

    def test_cleaner_repairs_invalid_values_and_one_hot_groups(self):
        raw = pd.DataFrame({
            "Aspect": [45, "bad", 361, 90],
            "Slope": [10, 20, 30, 40],
            "Wilderness_Area_0": [1, 0, 0, 0],
            "Wilderness_Area_1": [0, 0, 0, 0],
            "Soil_Type_0": [1, 1, 0, 0],
            "Soil_Type_1": [0, 0, 0, 1],
            "extra_column": ["ignored"] * 4,
        })
        clean, audit, summary = clean_feature_frame(raw, self.features)
        self.assertEqual(list(clean.columns), self.features)
        self.assertTrue(np.isfinite(clean.to_numpy()).all())
        self.assertEqual(len(clean), 4)
        self.assertTrue((clean[["Wilderness_Area_0", "Wilderness_Area_1"]].sum(axis=1) == 1).all())
        self.assertTrue((clean[["Soil_Type_0", "Soil_Type_1"]].sum(axis=1) == 1).all())
        self.assertGreaterEqual(summary["cells_imputed"], 2)
        self.assertGreaterEqual(summary["one_hot_rows_repaired"], 1)
        self.assertIn("non_numeric_values", audit.columns)

    def test_cleaner_rejects_missing_schema(self):
        with self.assertRaises(ValueError):
            clean_feature_frame(pd.DataFrame({"Aspect": [1]}), self.features)

    def test_cleaner_preserves_duplicates_by_default(self):
        row = {"Aspect": 30, "Slope": 5, "Wilderness_Area_0": 1,
               "Wilderness_Area_1": 0, "Soil_Type_0": 1, "Soil_Type_1": 0}
        clean, _, summary = clean_feature_frame(pd.DataFrame([row, row]), self.features)
        self.assertEqual(len(clean), 2)
        self.assertEqual(summary["duplicates_removed"], 0)

    def test_cleaner_can_drop_duplicates(self):
        row = {"Aspect": 30, "Slope": 5, "Wilderness_Area_0": 1,
               "Wilderness_Area_1": 0, "Soil_Type_0": 1, "Soil_Type_1": 0}
        clean, _, summary = clean_feature_frame(pd.DataFrame([row, row]), self.features, drop_duplicates=True)
        self.assertEqual(len(clean), 1)
        self.assertEqual(summary["duplicates_removed"], 1)

    def _model(self):
        X = pd.DataFrame({"x": [0, 1, 2, 3, 4, 5], "z": [0, 1, 0, 1, 0, 1]})
        y = np.array([0, 0, 0, 1, 1, 1])
        model = DecisionTreeClassifier(random_state=42).fit(X, y)
        return model, X

    def test_chunked_prediction_preserves_rows(self):
        model, X = self._model()
        chunked = predict_in_batches(model, X, batch_size=2)
        np.testing.assert_array_equal(chunked, model.predict(X))
        self.assertEqual(len(predict_in_batches(model, X.iloc[:0])), 0)

    def test_model_benchmark_returns_latency_and_artifact_metrics(self):
        model, X = self._model()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bundle.joblib"
            joblib.dump({"model": model}, path)
            report, details = benchmark_model_artifact(path, X, batch_sizes=(1, 3), repeats=2)
        self.assertEqual(list(report["batch_size"]), [1, 3])
        self.assertTrue((report["median_latency_ms"] >= 0).all())
        self.assertGreaterEqual(details["artifact_size_mb"], 0)

    def test_stream_scoring_and_bounded_history(self):
        model, X = self._model()
        scored = score_stream_batch(model, X.iloc[:3], sequence_start=10)
        self.assertEqual(scored["stream_sequence"].tolist(), [10, 11, 12])
        self.assertIn("scored_at_utc", scored.columns)
        history = append_stream_history(None, scored, max_rows=2)
        self.assertEqual(len(history), 2)
        next_batch = score_stream_batch(model, X.iloc[3:5], sequence_start=13)
        history = append_stream_history(history, next_batch, max_rows=3)
        self.assertEqual(len(history), 3)
        self.assertEqual(history["stream_sequence"].tolist(), [12, 13, 14])


if __name__ == "__main__":
    unittest.main()
