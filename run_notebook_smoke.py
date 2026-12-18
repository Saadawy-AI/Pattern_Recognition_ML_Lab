import os
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ROOT / "notebooks"
OUTPUT = ROOT / "notebook_smoke_outputs"
OUTPUT.mkdir(exist_ok=True)
os.environ["FORESTIQ_NOTEBOOK_SMOKE"] = "1"
os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")

from nbclient import NotebookClient

os.chdir(ROOT)
ordered = ["01_Data_Preparation.ipynb", "02_Linear_Regression.ipynb", "03_Logistic_Regression.ipynb", "04_SVM.ipynb", "05_KNN.ipynb", "06_Naive_Bayes.ipynb", "07_Decision_Tree.ipynb", "08_KMeans.ipynb", "09_Model_Comparison.ipynb"]
for path in [NOTEBOOKS / name for name in ordered]:
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    output_path = OUTPUT / path.name
    nbformat.write(notebook, output_path)
    print(f"PASS {path.name}: executed {len(notebook.cells)} cells")
print("ALL_NINE_NOTEBOOKS_EXECUTED_SUCCESSFULLY_IN_SMOKE_MODE")
