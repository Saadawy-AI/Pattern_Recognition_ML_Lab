"""Regression tests for the advanced ForestIQ capabilities."""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.anomaly_detection import detect_anomalies
from src.explainability import (
    permutation_importance_report,
    local_perturbation_explanation,
    shap_local_explanation,
)
from src.model_advisor import rank_classification_models


class AdvancedCapabilityTests(unittest.TestCase):
    def test_model_advisor_ranks_measured_models(self):
        metrics = pd.DataFrame([
            {"algorithm": "A", "task": "classification", "f1_macro": .80, "cv_f1_macro": .78, "recall_macro": .79, "validation_f1_macro": .80, "accuracy": .90, "benchmark_eligible": "eligible", "run_mode": "full"},
            {"algorithm": "B", "task": "classification", "f1_macro": .65, "cv_f1_macro": .60, "recall_macro": .60, "validation_f1_macro": .62, "accuracy": .93, "benchmark_eligible": "eligible", "run_mode": "full"},
        ])
        ranked = rank_classification_models(metrics, "Balanced performance")
        self.assertEqual(ranked.iloc[0]["algorithm"], "A")
        self.assertEqual(list(ranked["rank"]), [1, 2])

    def test_model_advisor_excludes_smoke_and_ineligible_results(self):
        metrics = pd.DataFrame([
            {"algorithm": "Good", "task": "classification", "f1_macro": .80, "cv_f1_macro": .78, "recall_macro": .79, "validation_f1_macro": .80, "accuracy": .90, "benchmark_eligible": "eligible", "run_mode": "full"},
            {"algorithm": "Smoke", "task": "classification", "f1_macro": .99, "cv_f1_macro": .99, "recall_macro": .99, "validation_f1_macro": .99, "accuracy": .99, "benchmark_eligible": "eligible", "run_mode": "smoke"},
            {"algorithm": "Ineligible", "task": "classification", "f1_macro": .98, "cv_f1_macro": .98, "recall_macro": .98, "validation_f1_macro": .98, "accuracy": .98, "benchmark_eligible": "false", "run_mode": "full"},
        ])
        ranked = rank_classification_models(metrics, "Balanced performance")
        self.assertEqual(ranked["algorithm"].tolist(), ["Good"])

    def test_permutation_importance_and_local_explanation(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame({"signal": rng.normal(size=180), "noise": rng.normal(size=180)})
        y = (X["signal"] > 0).astype(int)
        model = DecisionTreeClassifier(max_depth=2, random_state=42).fit(X, y)
        report = permutation_importance_report(model, X, y, n_repeats=2)
        self.assertEqual(report.iloc[0]["feature"], "signal")
        local = local_perturbation_explanation(model, X.iloc[:40], X.iloc[[50]])
        self.assertEqual(set(local.columns), {"feature", "score_change_when_replaced", "abs_effect"})
        self.assertEqual(len(local), 2)

    @unittest.skipIf(importlib.util.find_spec("shap") is None, "SHAP optional dependency is not installed")
    def test_shap_explanation_returns_feature_contributions(self):
        rng = np.random.default_rng(9)
        X = pd.DataFrame(rng.normal(size=(60, 3)), columns=["x1", "x2", "x3"])
        y = pd.Series(np.where(X["x1"] + X["x2"] > 0, 1, 0))
        model = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X, y)
        report, label, target = shap_local_explanation(model, X.iloc[:20], X.iloc[[30]])
        self.assertEqual(len(report), X.shape[1])
        self.assertEqual(set(report.columns), {"feature", "shap_value", "abs_shap_value"})
        self.assertIn(label, [0, 1])
        self.assertEqual(target, "predicted class probability")

    def test_anomaly_detector_uses_reference_and_scores_current_batch(self):
        rng = np.random.default_rng(7)
        reference = pd.DataFrame(rng.normal(0, 1, size=(250, 3)), columns=["a", "b", "c"])
        current = pd.DataFrame(rng.normal(0, 1, size=(20, 3)), columns=["a", "b", "c"])
        current.loc[0] = [15, 15, 15]
        results, model = detect_anomalies(reference, current, contamination=0.03)
        self.assertEqual(len(results), len(current))
        self.assertIn("anomaly_status", results.columns)
        self.assertIn("anomaly_score", results.columns)
        self.assertEqual(model[-1].contamination, 0.03)
        self.assertIn("Anomaly", set(results["anomaly_status"]))

    def test_anomaly_detector_rejects_schema_mismatch(self):
        reference = pd.DataFrame({"a": [0.0, 1.0], "b": [2.0, 3.0]})
        current = pd.DataFrame({"b": [2.0], "a": [1.0]})
        with self.assertRaises(ValueError):
            detect_anomalies(reference, current)


if __name__ == "__main__":
    unittest.main()
