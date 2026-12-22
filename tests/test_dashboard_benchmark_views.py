"""Streamlit regression tests for the algorithm-specific and cross-algorithm dashboards."""
from __future__ import annotations

import os
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard.benchmark_views import (
    _format_percentage_columns,
    _flatten_parameter_items,
    _parameter_description,
)


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dashboard" / "app.py"
os.environ["FORESTIQ_SMOKE_TEST"] = "1"


class DashboardBenchmarkViewTests(unittest.TestCase):
    maxDiff = None

    def run_page(self, page: str) -> AppTest:
        app = AppTest.from_file(str(APP), default_timeout=120).run(timeout=120)
        if page in {"Overview", "Algorithm Results", "All Algorithms Comparison"}:
            app.session_state["forestiq_primary_page"] = page
            app.session_state["forestiq_active_navigation"] = "primary"
        else:
            app.session_state["forestiq_advanced_page"] = page
            app.session_state["forestiq_active_navigation"] = "advanced"
        app.run(timeout=120)
        errors = [error.message for error in app.exception]
        self.assertFalse(errors, f"{page}: {errors}")
        markdown = "\n".join(item.value for item in app.markdown)
        self.assertIn(page, markdown)
        return app

    def selectbox_by_label(self, app: AppTest, label: str):
        matches = [widget for widget in app.selectbox if widget.label == label]
        self.assertEqual(
            len(matches), 1,
            f"Expected exactly one selectbox labeled {label!r}; found {[w.label for w in app.selectbox]}",
        )
        return matches[0]

    def test_percentage_display_formats_values_without_mutating_source(self) -> None:
        source = pd.DataFrame({"Macro F1": [0.7547, float("nan")], "Rows": [100, 200]})
        display = _format_percentage_columns(source, ["Macro F1"])
        self.assertEqual(display["Macro F1"].tolist(), ["75.5%", "—"])
        self.assertEqual(source.loc[0, "Macro F1"], 0.7547)
        self.assertEqual(display["Rows"].tolist(), [100, 200])

    def test_hyperparameter_guide_explains_common_estimator_controls(self) -> None:
        self.assertIn("regularization", _parameter_description("model__C").lower())
        self.assertIn("neighbors", _parameter_description("model__n_neighbors").lower())
        self.assertIn("tree", _parameter_description("model__max_depth").lower())
        self.assertIsNone(_parameter_description("model__unrecognized_custom_key"))

    def test_nested_pipeline_parameters_are_flattened(self) -> None:
        values = {
            "model__n_neighbors": 11,
            "scaler": {"estimator": "RobustScaler", "parameters": {"with_centering": True}},
        }
        flattened = dict(_flatten_parameter_items(values))
        self.assertEqual(flattened["model__n_neighbors"], 11)
        self.assertEqual(flattened["scaler.estimator"], "RobustScaler")
        self.assertTrue(flattened["scaler.parameters.with_centering"])

    def test_algorithm_workbench_supports_all_seven_algorithms(self) -> None:
        algorithms = [
            "Decision Tree & Boosting",
            "Logistic Regression",
            "Support Vector Machines",
            "K-Nearest Neighbors",
            "Naive Bayes",
            "Linear Regression",
            "K-Means Clustering",
        ]
        for algorithm in algorithms:
            with self.subTest(algorithm=algorithm):
                app = self.run_page("Algorithm Results")
                selector = self.selectbox_by_label(app, "Choose an algorithm")
                selector.set_value(algorithm).run(timeout=120)
                errors = [error.message for error in app.exception]
                self.assertFalse(errors, f"{algorithm}: {errors}")
                self.assertGreaterEqual(len(app.dataframe), 1)
                self.assertGreaterEqual(len(app.metric), 4)
                self.assertEqual(len(app.tabs), 4)
                self.assertGreaterEqual(len(app.tabs[1].dataframe), 1)
                self.assertGreaterEqual(len(app.tabs[2].dataframe), 1)
                self.assertGreaterEqual(len(app.tabs[2].selectbox), 1)
                self.assertGreaterEqual(len(app.tabs[2].multiselect), 1)
                comparison_selector = app.tabs[2].multiselect[0]
                self.assertGreaterEqual(len(comparison_selector.options), 1)
                comparison_selector.set_value(
                    comparison_selector.options[:min(3, len(comparison_selector.options))]
                ).run(timeout=120)
                errors = [error.message for error in app.exception]
                self.assertFalse(errors, f"Configuration comparison for {algorithm}: {errors}")

    def test_overview_renders_verified_executive_benchmark_brief(self) -> None:
        app = AppTest.from_file(str(APP), default_timeout=120).run(timeout=120)
        errors = [error.message for error in app.exception]
        self.assertFalse(errors, f"Overview: {errors}")
        headings = [item.value for item in app.header] + [item.value for item in app.subheader]
        self.assertIn("Benchmark Executive Brief", headings)
        self.assertIn("Classification: different winners for different priorities", headings)
        self.assertGreaterEqual(len(app.metric), 8)

    def test_cross_algorithm_benchmark_supports_all_tasks(self) -> None:
        for task in ["Classification", "Regression", "Clustering"]:
            with self.subTest(task=task):
                app = self.run_page("All Algorithms Comparison")
                selector = self.selectbox_by_label(app, "Benchmark task")
                selector.set_value(task).run(timeout=120)
                errors = [error.message for error in app.exception]
                self.assertFalse(errors, f"{task}: {errors}")
                self.assertGreaterEqual(len(app.dataframe), 1)
                self.assertEqual(len(app.metric), 4)
                if task == "Classification":
                    self.assertGreaterEqual(len(app.dataframe), 3)
                    self.assertGreaterEqual(len(app.get("plotly_chart")), 2)
                    self.assertTrue(
                        any("Paired-test manifest passed" in item.value for item in app.success),
                        "Current paired-comparison manifest should be verified before displaying significance results.",
                    )

    def test_navigation_switches_cleanly_between_main_and_advanced_views(self) -> None:
        app = AppTest.from_file(str(APP), default_timeout=120).run(timeout=120)
        app.session_state["forestiq_advanced_page"] = "Dataset Explorer"
        app.session_state["forestiq_active_navigation"] = "advanced"
        app.run(timeout=120)
        self.assertFalse([error.message for error in app.exception])
        self.assertTrue(any("Dataset Explorer" in item.value for item in app.markdown) or any("Dataset Explorer" in item.value for item in app.title))

        app.session_state["forestiq_primary_page"] = "Algorithm Results"
        app.session_state["forestiq_active_navigation"] = "primary"
        app.run(timeout=120)
        self.assertFalse([error.message for error in app.exception])
        self.assertTrue(any("Algorithm Results" in item.value for item in app.markdown) or any("Algorithm Results" in item.value for item in app.title))

        app.session_state["forestiq_advanced_page"] = "Model Advisor"
        app.session_state["forestiq_active_navigation"] = "advanced"
        app.run(timeout=120)
        self.assertFalse([error.message for error in app.exception])
        self.assertTrue(any("Model Advisor" in item.value for item in app.markdown) or any("Model Advisor" in item.value for item in app.title))

        app.session_state["forestiq_primary_page"] = "All Algorithms Comparison"
        app.session_state["forestiq_active_navigation"] = "primary"
        app.run(timeout=120)
        self.assertFalse([error.message for error in app.exception])
        self.assertTrue(any("All Algorithms Comparison" in item.value for item in app.markdown) or any("All Algorithms Comparison" in item.value for item in app.title))


if __name__ == "__main__":
    unittest.main()
