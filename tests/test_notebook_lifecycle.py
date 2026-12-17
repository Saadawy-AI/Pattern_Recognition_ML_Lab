import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class NotebookLifecycleTests(unittest.TestCase):
    def test_all_algorithm_notebooks_include_full_ml_lifecycle(self):
        required = [
            "Problem Definition", "Data Collection", "Data Integration",
            "Data Understanding", "Exploratory Data Analysis (EDA)",
            "Data Quality Assessment", "Data Cleaning", "Data Preprocessing",
            "Data Splitting", "Feature Engineering", "Feature Extraction",
            "Feature Selection", "Dimensionality Reduction",
            "Handling Imbalanced Data", "Baseline Modeling", "Model Selection",
            "Model Training", "Cross-Validation", "Hyperparameter Optimization",
            "Model Evaluation", "Model Validation & Robustness",
            "Model Saving & Serialization", "Model Deployment", "Model Monitoring",
        ]
        for path in sorted((ROOT / "notebooks").glob("0[1-7]_*.ipynb")):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            markdown = "\n".join(
                "".join(cell.get("source", []))
                for cell in notebook["cells"] if cell["cell_type"] == "markdown"
            )
            for phase in required:
                self.assertIn(phase, markdown, f"{path.name} missing {phase}")

    def test_notebooks_have_executable_quality_eda_and_baseline_cells(self):
        for path in sorted((ROOT / "notebooks").glob("0[1-7]_*.ipynb")):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            code = "\n".join(
                "".join(cell.get("source", []))
                for cell in notebook["cells"] if cell["cell_type"] == "code"
            )
            self.assertIn("Data quality audit:", code, path.name)
            self.assertIn("Compact EDA:", code, path.name)
            self.assertTrue(
                "baseline_model =" in code or "baseline_kmeans =" in code,
                f"{path.name} has no executable baseline",
            )

    def test_notebooks_are_clean_and_do_not_reinstall_dependencies(self):
        for path in sorted((ROOT / "notebooks").glob("0[1-7]_*.ipynb")):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            for cell in notebook["cells"]:
                self.assertTrue("".join(cell.get("source", [])).strip(), path.name)
                if cell["cell_type"] == "code":
                    self.assertNotIn("%pip", "".join(cell.get("source", [])), path.name)
                    self.assertIsNone(cell.get("execution_count"), path.name)
                    self.assertEqual(cell.get("outputs", []), [], path.name)

if __name__ == "__main__":
    unittest.main()
