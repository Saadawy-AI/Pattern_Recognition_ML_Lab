
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.algorithm_experiment_utils import (
    HydrologyFeatureEngineer,
    run_supervised_variants,
    classification_holdout_metrics,
    regression_holdout_metrics,
)


class AlgorithmExperimentUtilityTests(unittest.TestCase):
    def test_hydrology_feature_engineer_adds_euclidean_distance(self):
        frame = pd.DataFrame({
            "Horizontal_Distance_To_Hydrology": [3.0, 5.0],
            "Vertical_Distance_To_Hydrology": [4.0, 12.0],
            "other_feature": [10.0, 20.0],
        })
        transformer = HydrologyFeatureEngineer()
        transformed = transformer.fit_transform(frame)

        np.testing.assert_allclose(
            transformed["Euclidean_Distance_To_Hydrology"].to_numpy(),
            np.array([5.0, 13.0]),
        )
        self.assertEqual(
            list(transformer.get_feature_names_out()),
            list(frame.columns) + ["Euclidean_Distance_To_Hydrology"],
        )
        self.assertEqual(len(transformed), len(frame))

    def test_hydrology_feature_engineer_rejects_missing_columns(self):
        frame = pd.DataFrame({"Horizontal_Distance_To_Hydrology": [3.0]})
        with self.assertRaisesRegex(ValueError, "Missing hydrology distance columns"):
            HydrologyFeatureEngineer().fit(frame)

    def test_smoke_mode_can_run_multiple_parameter_draws(self):
        X, y = make_regression(n_samples=180, n_features=5, noise=8.0, random_state=7)
        frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
        target = pd.Series(y)
        X_train, X_validation = frame.iloc[:120], frame.iloc[120:]
        y_train, y_validation = target.iloc[:120], target.iloc[120:]
        specifications = [{
            "name": "Ridge multi-draw",
            "estimator": Pipeline([
                ("scale", StandardScaler()),
                ("model", Ridge()),
            ]),
            "parameters": {"model__alpha": [0.01, 0.1, 1.0, 10.0]},
            "sample_size": 120,
            "n_iter": 4,
        }]

        with patch.dict("os.environ", {
            "FORESTIQ_NOTEBOOK_SMOKE": "1",
            "FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS": "2",
        }):
            summary, trials, _, _, _ = run_supervised_variants(
                X_train, y_train, X_validation, y_validation, specifications,
                task="regression", scoring="neg_root_mean_squared_error",
                cv_splits=5, n_iter=4, n_jobs=1,
            )

        self.assertEqual(len(trials), 2)
        self.assertEqual(trials["params"].nunique(), 2)
        self.assertEqual(int(summary.iloc[0]["cv_splits"]), 2)

    def test_classification_variants_use_cv_and_validation_selection(self):
        X, y = make_classification(
            n_samples=450, n_features=8, n_informative=6, n_redundant=0,
            n_classes=3, n_clusters_per_class=1, random_state=42
        )
        frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
        target = pd.Series(y)
        X_train, X_val, X_test = frame.iloc[:300], frame.iloc[300:375], frame.iloc[375:]
        y_train, y_val, y_test = target.iloc[:300], target.iloc[300:375], target.iloc[375:]
        specs = [
            {
                "name": "Logistic L2",
                "estimator": Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=500))]),
                "parameters": {"model__C": [0.1, 1.0, 10.0]},
                "sample_size": 250, "n_iter": 2,
            },
            {
                "name": "Linear SVM",
                "estimator": Pipeline([("scale", StandardScaler()), ("model", LinearSVC(dual="auto"))]),
                "parameters": {"model__C": [0.1, 1.0, 10.0]},
                "sample_size": 250, "n_iter": 2,
            },
        ]
        summary, trials, fitted, selected, best = run_supervised_variants(
            X_train, y_train, X_val, y_val, specs,
            task="classification", scoring="f1_macro", cv_splits=5, n_iter=2, n_jobs=1
        )
        self.assertEqual(set(summary["variant"]), {"Logistic L2", "Linear SVM"})
        self.assertGreaterEqual(len(trials), 4)
        self.assertIn(selected, fitted)
        self.assertIs(best, fitted[selected])
        self.assertTrue((summary["cv_splits"] == 5).all())
        metrics, predictions, scores, labels = classification_holdout_metrics(best, X_test, y_test)
        self.assertEqual(len(predictions), len(y_test))
        self.assertIn("f1_macro", metrics)
        self.assertEqual(scores.shape[0], len(y_test))
        self.assertEqual(len(labels), 3)

    def test_regression_variants_select_by_validation_rmse(self):
        X, y = make_regression(n_samples=350, n_features=8, noise=12.0, random_state=42)
        frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
        target = pd.Series(y)
        X_train, X_val, X_test = frame.iloc[:240], frame.iloc[240:300], frame.iloc[300:]
        y_train, y_val, y_test = target.iloc[:240], target.iloc[240:300], target.iloc[300:]
        specs = [
            {
                "name": "Ridge A",
                "estimator": Pipeline([("scale", StandardScaler()), ("model", Ridge())]),
                "parameters": {"model__alpha": [0.1, 1.0, 10.0]},
                "sample_size": 200, "n_iter": 2,
            },
            {
                "name": "Ridge B",
                "estimator": Pipeline([("scale", StandardScaler()), ("model", Ridge())]),
                "parameters": {"model__alpha": [2.0, 5.0, 20.0]},
                "sample_size": 200, "n_iter": 2,
            },
        ]
        summary, trials, fitted, selected, best = run_supervised_variants(
            X_train, y_train, X_val, y_val, specs,
            task="regression", scoring="neg_root_mean_squared_error", cv_splits=5, n_iter=2, n_jobs=1
        )
        self.assertEqual(len(summary), 2)
        self.assertGreaterEqual(len(trials), 4)
        self.assertIn(selected, fitted)
        self.assertTrue((summary["validation_rmse"] > 0).all())
        metrics, predictions = regression_holdout_metrics(best, X_test, y_test)
        self.assertEqual(len(predictions), len(y_test))
        self.assertGreater(metrics["RMSE"], 0)
        self.assertLessEqual(metrics["R2"], 1.0)


if __name__ == "__main__":
    unittest.main()
