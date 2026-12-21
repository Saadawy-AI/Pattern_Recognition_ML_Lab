"""Streamlit regression tests for the algorithm-specific and cross-algorithm dashboards."""
from __future__ import annotations

import os
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dashboard" / "app.py"
os.environ["FORESTIQ_SMOKE_TEST"] = "1"


class DashboardBenchmarkViewTests(unittest.TestCase):
    maxDiff = None

    def run_page(self, page: str) -> AppTest:
        app = AppTest.from_file(str(APP), default_timeout=120).run(timeout=120)
        app.sidebar.radio[0].set_value(page).run(timeout=120)
        errors = [error.message for error in app.exception]
        self.assertFalse(errors, f"{page}: {errors}")
        markdown = "\n".join(item.value for item in app.markdown)
        self.assertIn(page, markdown)
        return app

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
                app = self.run_page("Algorithm Workbench")
                app.selectbox[0].set_value(algorithm).run(timeout=120)
                errors = [error.message for error in app.exception]
                self.assertFalse(errors, f"{algorithm}: {errors}")
                self.assertGreaterEqual(len(app.dataframe), 1)
                self.assertGreaterEqual(len(app.metric), 4)
                self.assertEqual(len(app.tabs), 4)
                self.assertGreaterEqual(len(app.tabs[1].dataframe), 1)
                self.assertGreaterEqual(len(app.tabs[2].dataframe), 1)
                self.assertGreaterEqual(len(app.tabs[2].selectbox), 1)

    def test_cross_algorithm_benchmark_supports_all_tasks(self) -> None:
        for task in ["Classification", "Regression", "Clustering"]:
            with self.subTest(task=task):
                app = self.run_page("Cross-Algorithm Benchmark")
                app.selectbox[0].set_value(task).run(timeout=120)
                errors = [error.message for error in app.exception]
                self.assertFalse(errors, f"{task}: {errors}")
                self.assertGreaterEqual(len(app.dataframe), 1)
                self.assertEqual(len(app.metric), 4)
                if task == "Classification":
                    self.assertGreaterEqual(len(app.dataframe), 3)


if __name__ == "__main__":
    unittest.main()
