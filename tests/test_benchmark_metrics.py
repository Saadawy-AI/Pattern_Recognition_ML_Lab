import hashlib
import json
import os
import tempfile
import time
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

    def test_per_model_fallback_recovers_algorithm_and_run_mode_from_model_card(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pd.DataFrame({
                "algorithm": ["Tree"],
                "task": ["classification"],
                "accuracy": [0.91],
            }).to_csv(folder / "decision_tree_metrics.csv", index=False)
            (folder / "decision_tree_model_card.json").write_text(
                json.dumps({"run_mode": "full"}), encoding="utf-8"
            )

            frame, source = load_benchmark_metrics(folder)

            self.assertEqual(frame.loc[0, "algorithm_id"], "decision_tree")
            self.assertEqual(frame.loc[0, "run_mode"], "full")
            self.assertTrue(bool(frame.loc[0, "benchmark_eligible"]))
            self.assertEqual(source, "per-algorithm metrics exports")

    def test_ignores_legacy_snapshot_when_current_exports_are_absent(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pd.DataFrame({"algorithm": ["Legacy"]}).to_csv(
                folder / "ALL_MODEL_METRICS.csv", index=False
            )
            frame, source = load_benchmark_metrics(folder)
            self.assertTrue(frame.empty)
            self.assertEqual(source, "no benchmark metrics found")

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

    def _write_manifest_backed_inputs(self, folder: Path) -> tuple[Path, Path]:
        sources = {
            "decision_tree_metrics.csv": pd.DataFrame({
                "algorithm": ["Fresh Tree"],
                "task": ["classification"],
                "run_mode": ["full"],
                "benchmark_eligible": [True],
            }),
            "decision_tree_variants.csv": pd.DataFrame({
                "variant": ["Random Forest"],
                "validation_f1_macro": [0.78],
            }),
            "decision_tree_cv_trials.csv": pd.DataFrame({
                "variant": ["Random Forest"],
                "mean_test_score": [0.74],
            }),
        }
        records = []
        for filename, frame in sources.items():
            path = folder / filename
            frame.to_csv(path, index=False)
            records.append({
                "file": filename,
                "kind": (
                    "metrics" if filename.endswith("_metrics.csv")
                    else "variants" if filename.endswith("_variants.csv")
                    else "cv_trials"
                ),
                "algorithm_id": "decision_tree",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
        (folder / "all_algorithms_benchmark_manifest.json").write_text(
            json.dumps({
                "source_algorithm_count": 1,
                "source_files": records,
            }),
            encoding="utf-8",
        )
        canonical = folder / "all_algorithms_metrics.csv"
        pd.DataFrame({
            "algorithm": ["Verified consolidated Tree"],
            "algorithm_id": ["decision_tree"],
            "task": ["classification"],
            "run_mode": ["full"],
            "benchmark_eligible": [True],
        }).to_csv(canonical, index=False)
        per_model = folder / "decision_tree_metrics.csv"
        return canonical, per_model

    def test_manifest_verified_consolidated_export_wins_even_if_file_times_are_older(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            canonical, per_model = self._write_manifest_backed_inputs(folder)
            old_time = time.time() - 120
            os.utime(canonical, (old_time, old_time))
            os.utime(per_model, (time.time(), time.time()))

            frame, source = load_benchmark_metrics(folder)

            self.assertEqual(frame.loc[0, "algorithm"], "Verified consolidated Tree")
            self.assertIn("algorithm_id", frame.columns)
            self.assertEqual(source, "current consolidated notebook export")

    def test_modified_manifest_source_invalidates_consolidated_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            canonical, per_model = self._write_manifest_backed_inputs(folder)
            # A model run modified after Notebook 09 must invalidate the prior aggregate.
            pd.DataFrame({
                "algorithm": ["Rerun Tree"],
                "task": ["classification"],
                "run_mode": ["full"],
                "benchmark_eligible": [True],
            }).to_csv(per_model, index=False)
            old_time = time.time() - 120
            os.utime(canonical, (old_time, old_time))

            frame, source = load_benchmark_metrics(folder)

            self.assertEqual(frame.loc[0, "algorithm"], "Rerun Tree")
            self.assertEqual(source, "per-algorithm metrics exports")

    def test_fingerprint_changes_when_a_metrics_file_is_added(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            before = metrics_fingerprint(folder)
            pd.DataFrame({"accuracy": [0.9]}).to_csv(folder / "model_metrics.csv", index=False)
            after = metrics_fingerprint(folder)
            self.assertNotEqual(before, after)

    def test_excludes_smoke_and_ineligible_rows_from_consolidated_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pd.DataFrame({
                "algorithm": ["Full", "Smoke", "Ineligible"],
                "run_mode": ["full", "smoke", "full"],
                "benchmark_eligible": ["eligible", "eligible", "false"],
            }).to_csv(folder / "all_algorithms_metrics.csv", index=False)
            frame, source = load_benchmark_metrics(folder)
            self.assertEqual(frame["algorithm"].tolist(), ["Full"])
            self.assertEqual(source, "current consolidated notebook export")

    def test_excludes_smoke_rows_from_per_algorithm_exports(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pd.DataFrame({
                "algorithm": ["Smoke Tree"],
                "task": ["classification"],
                "run_mode": ["smoke"],
                "benchmark_eligible": ["eligible"],
            }).to_csv(folder / "decision_tree_metrics.csv", index=False)
            frame, source = load_benchmark_metrics(folder)
            self.assertTrue(frame.empty)
            self.assertEqual(source, "no benchmark metrics found")

    def test_smoke_per_model_file_does_not_invalidate_full_consolidated_export(self):
        import os
        import time

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            consolidated = folder / "all_algorithms_metrics.csv"
            pd.DataFrame({
                "algorithm": ["Full aggregate"],
                "run_mode": ["full"],
                "benchmark_eligible": ["eligible"],
            }).to_csv(consolidated, index=False)
            old_time = time.time() - 60
            os.utime(consolidated, (old_time, old_time))
            pd.DataFrame({
                "algorithm": ["Smoke Tree"],
                "run_mode": ["smoke"],
                "benchmark_eligible": ["eligible"],
            }).to_csv(folder / "decision_tree_metrics.csv", index=False)
            frame, source = load_benchmark_metrics(folder)
            self.assertEqual(frame["algorithm"].tolist(), ["Full aggregate"])
            self.assertEqual(source, "current consolidated notebook export")


if __name__ == "__main__":
    unittest.main()
