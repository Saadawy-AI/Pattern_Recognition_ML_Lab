import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.benchmark_metrics import load_benchmark_metrics, metrics_fingerprint


class BenchmarkMetricsTests(unittest.TestCase):
    def test_prefers_current_consolidated_export_over_legacy_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pd.DataFrame({"algorithm": ["Current"], "accuracy": [0.95]}).to_csv(
                folder / "all_algorithms_metrics.csv", index=False
            )
            pd.DataFrame({"algorithm": ["Legacy"], "accuracy": [0.70]}).to_csv(
                folder / "ALL_MODEL_METRICS.csv", index=False
            )
            frame, source = load_benchmark_metrics(folder)
            self.assertEqual(frame.loc[0, "algorithm"], "Current")
            self.assertEqual(source, "current consolidated notebook export")

    def test_newer_per_algorithm_export_invalidates_older_consolidated_file(self):
        import os
        import time

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            consolidated = folder / "all_algorithms_metrics.csv"
            per_model = folder / "decision_tree_metrics.csv"
            pd.DataFrame({"algorithm": ["Old aggregate"]}).to_csv(consolidated, index=False)
            old_time = time.time() - 60
            os.utime(consolidated, (old_time, old_time))
            pd.DataFrame({"algorithm": ["Fresh tree"]}).to_csv(per_model, index=False)
            frame, source = load_benchmark_metrics(folder)
            self.assertEqual(frame.loc[0, "algorithm"], "Fresh tree")
            self.assertEqual(source, "per-algorithm metrics exports")

    def test_combines_per_algorithm_exports_before_legacy_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pd.DataFrame({"algorithm": ["Tree"], "task": ["classification"]}).to_csv(
                folder / "decision_tree_metrics.csv", index=False
            )
            pd.DataFrame({"algorithm": ["Ridge"], "task": ["regression"]}).to_csv(
                folder / "linear_regression_metrics.csv", index=False
            )
            pd.DataFrame({"algorithm": ["Legacy"]}).to_csv(
                folder / "ALL_MODEL_METRICS.csv", index=False
            )
            frame, source = load_benchmark_metrics(folder)
            self.assertEqual(set(frame["algorithm"]), {"Tree", "Ridge"})
            self.assertEqual(source, "per-algorithm metrics exports")

    def test_uses_legacy_snapshot_only_when_current_exports_are_absent(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pd.DataFrame({"algorithm": ["Legacy"]}).to_csv(
                folder / "ALL_MODEL_METRICS.csv", index=False
            )
            frame, source = load_benchmark_metrics(folder)
            self.assertEqual(frame.loc[0, "algorithm"], "Legacy")
            self.assertEqual(source, "legacy ALL_MODEL_METRICS.csv snapshot")

    def test_filters_legacy_snapshot_rows_from_consolidated_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pd.DataFrame({
                "algorithm": ["Tree", "Stale legacy"],
                "source_file": ["decision_tree_metrics.csv", "ALL_MODEL_METRICS.csv"],
                "algorithm_id": ["decision_tree", "ALL_MODEL_METRICS.csv"],
            }).to_csv(folder / "all_algorithms_metrics.csv", index=False)
            frame, source = load_benchmark_metrics(folder)
            self.assertEqual(frame["algorithm"].tolist(), ["Tree"])
            self.assertEqual(source, "current consolidated notebook export")

    def test_missing_metrics_return_empty_frame(self):
        with tempfile.TemporaryDirectory() as temporary:
            frame, source = load_benchmark_metrics(temporary)
            self.assertTrue(frame.empty)
            self.assertEqual(source, "no benchmark metrics found")

    def test_fingerprint_changes_when_a_metrics_file_is_added(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            before = metrics_fingerprint(folder)
            pd.DataFrame({"accuracy": [0.9]}).to_csv(folder / "model_metrics.csv", index=False)
            after = metrics_fingerprint(folder)
            self.assertNotEqual(before, after)


if __name__ == "__main__":
    unittest.main()
