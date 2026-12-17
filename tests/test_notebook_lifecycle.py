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

if __name__ == "__main__":
    unittest.main()
