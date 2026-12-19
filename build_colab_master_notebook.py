from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK_DIR = ROOT / "notebooks"
NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)

def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}

def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(True),
    }

def stable_cell_id(index: int, cell: dict) -> str:
    source = "".join(cell.get("source", []))
    payload = f"{index}:{cell['cell_type']}:{source}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:8]

CONFIG = r'''from pathlib import Path
# ---------------------------------------------------------------------------
# RUN CONFIGURATION — change only these values before running all cells.
# ---------------------------------------------------------------------------
RUN_MODE = "full"             # "smoke" for a reduced pipeline check; "full" for final experiments
REPO_URL = "https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab.git"
REPO_BRANCH = "main"
COLAB_PROJECT_DIR = Path("/content/Pattern_Recognition_ML_Lab")
INSTALL_DEPENDENCIES = True
AUTO_DOWNLOAD_RESULTS = True
NOTEBOOK_CELL_TIMEOUT_SECONDS = 3600
NOTEBOOK_WALL_TIMEOUT_SECONDS = 6 * 60 * 60

if RUN_MODE not in {"smoke", "full"}:
    raise ValueError("RUN_MODE must be either 'smoke' or 'full'.")
print(f"Selected run mode: {RUN_MODE.upper()}")
print("Smoke mode validates the workflow; use FULL mode for reportable benchmark results.")
'''

REPOSITORY = r'''# Locate or clone the canonical project without overwriting local tracked edits.
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

def run_command(command, *, cwd=None, check=True, timeout=300):
    result = subprocess.run(
        command,
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if check and result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {command}\n"
            f"STDOUT:\n{result.stdout[-4000:]}\nSTDERR:\n{result.stderr[-4000:]}"
        )
    return result

def is_project_root(path: Path) -> bool:
    return (path / ".git").exists() and (path / "notebooks").is_dir()

try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    PROJECT_ROOT = COLAB_PROJECT_DIR.expanduser().resolve()
    if not PROJECT_ROOT.exists():
        PROJECT_ROOT.parent.mkdir(parents=True, exist_ok=True)
        print("Cloning repository:", REPO_URL)
        run_command([
            "git", "clone", "--depth", "1", "--branch", REPO_BRANCH,
            REPO_URL, str(PROJECT_ROOT),
        ], timeout=600)
    elif not is_project_root(PROJECT_ROOT):
        raise RuntimeError(
            f"{PROJECT_ROOT} already exists but is not the expected Git repository. "
            "Move/rename that folder or change COLAB_PROJECT_DIR; it was not overwritten."
        )
    else:
        remote = run_command(
            ["git", "-C", str(PROJECT_ROOT), "remote", "get-url", "origin"]
        ).stdout.strip().rstrip("/").removesuffix(".git").casefold()
        expected_remote = REPO_URL.rstrip("/").removesuffix(".git").casefold()
        if remote != expected_remote:
            raise RuntimeError(
                f"Existing project remote is {remote!r}, expected {expected_remote!r}. "
                "Change COLAB_PROJECT_DIR rather than updating the wrong repository."
            )
        tracked_changes = run_command(
            ["git", "-C", str(PROJECT_ROOT), "status", "--porcelain", "--untracked-files=no"]
        ).stdout.strip()
        if tracked_changes:
            raise RuntimeError(
                "The existing Colab clone has tracked local changes. They were preserved; "
                "commit/stash them or choose a fresh COLAB_PROJECT_DIR before pulling."
            )
        run_command([
            "git", "-C", str(PROJECT_ROOT), "pull", "--ff-only", "origin", REPO_BRANCH
        ], timeout=600)
else:
    candidates = [Path.cwd().resolve(), *Path.cwd().resolve().parents]
    PROJECT_ROOT = next((candidate for candidate in candidates if is_project_root(candidate)), None)
    if PROJECT_ROOT is None:
        raise FileNotFoundError(
            "Could not locate the project root. Open this notebook from inside "
            "the Pattern_Recognition_ML_Lab repository, or run it in Google Colab."
        )

PROJECT_ROOT = PROJECT_ROOT.resolve()
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

git_commit = run_command(
    ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"]
).stdout.strip()
print("Project root:", PROJECT_ROOT)
print("Git commit:", git_commit)
print("Execution environment:", "Google Colab" if IN_COLAB else "Local Jupyter")
'''

DEPENDENCIES = r'''# Install the lightweight notebook-only requirements, then capture the runtime context.
import importlib.metadata
import platform
import shutil
import sys

requirements_file = PROJECT_ROOT / "requirements-notebooks.txt"
if not requirements_file.is_file():
    raise FileNotFoundError(f"Missing notebook requirements file: {requirements_file}")

if INSTALL_DEPENDENCIES:
    print("Installing notebook dependencies from requirements-notebooks.txt ...", flush=True)
    install = run_command(
        [
            sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
            "-q", "-r", str(requirements_file),
        ],
        cwd=PROJECT_ROOT,
        timeout=1800,
    )
    if install.stdout.strip():
        print(install.stdout[-2000:])
    print("Dependency installation completed.")

package_names = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "joblib": "joblib",
    "nbconvert": "nbconvert",
    "nbformat": "nbformat",
    "ipykernel": "ipykernel",
    "pyarrow": "pyarrow",
}
package_versions = {}
missing_packages = []
for distribution in package_names:
    try:
        package_versions[distribution] = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        missing_packages.append(distribution)
if missing_packages:
    raise RuntimeError(
        "Required notebook packages are still missing: " + ", ".join(missing_packages)
    )

disk = shutil.disk_usage(PROJECT_ROOT)
runtime_info = {
    "python": platform.python_version(),
    "platform": platform.platform(),
    "packages": package_versions,
    "free_disk_gb": round(disk.free / (1024 ** 3), 2),
    "run_mode": RUN_MODE,
}
try:
    import psutil
    runtime_info["available_memory_gb"] = round(psutil.virtual_memory().available / (1024 ** 3), 2)
except ImportError:
    runtime_info["available_memory_gb"] = None

try:
    import google.colab
    runtime_info["colab"] = True
except ImportError:
    runtime_info["colab"] = False

print("Runtime diagnostics:")
for key, value in runtime_info.items():
    print(f"  {key}: {value}")
'''

NOTEBOOK_PREFLIGHT = r'''# Validate the complete source sequence before starting expensive model runs.
import hashlib
import json
from pathlib import Path

NOTEBOOK_SEQUENCE = [
    "01_Data_Preparation.ipynb",
    "02_Linear_Regression.ipynb",
    "03_Logistic_Regression.ipynb",
    "04_SVM.ipynb",
    "05_KNN.ipynb",
    "06_Naive_Bayes.ipynb",
    "07_Decision_Tree.ipynb",
    "08_KMeans.ipynb",
    "09_Model_Comparison.ipynb",
]
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"
missing_notebooks = [name for name in NOTEBOOK_SEQUENCE if not (NOTEBOOK_DIR / name).is_file()]
if missing_notebooks:
    raise FileNotFoundError("Missing required notebooks: " + ", ".join(missing_notebooks))

source_manifest = {}
for name in NOTEBOOK_SEQUENCE:
    path = NOTEBOOK_DIR / name
    notebook = json.loads(path.read_text(encoding="utf-8"))
    if notebook.get("nbformat") != 4 or not notebook.get("cells"):
        raise ValueError(f"{name} is not a non-empty nbformat 4 notebook.")
    cell_ids = [cell.get("id") for cell in notebook["cells"]]
    if any(not isinstance(cell_id, str) or not cell_id for cell_id in cell_ids):
        raise ValueError(f"{name} contains cells without valid IDs.")
    if len(cell_ids) != len(set(cell_ids)):
        raise ValueError(f"{name} contains duplicate cell IDs.")
    for index, cell in enumerate(notebook["cells"]):
        if not "".join(cell.get("source", [])).strip():
            raise ValueError(f"{name}, cell {index}: empty cell source.")
        if cell["cell_type"] == "code":
            if cell.get("execution_count") is not None or cell.get("outputs", []):
                raise ValueError(
                    f"{name} is not a clean source notebook; code cell {index} has saved outputs."
                )
    source_manifest[name] = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "cells": len(notebook["cells"]),
        "code_cells": sum(cell["cell_type"] == "code" for cell in notebook["cells"]),
    }

print("Preflight passed. Execution order:")
for index, name in enumerate(NOTEBOOK_SEQUENCE, start=1):
    details = source_manifest[name]
    print(f"  {index:02d}. {name} — {details['cells']} cells / {details['code_cells']} code cells")
'''

EXECUTE_PIPELINE = r'''# Execute each clean source notebook in its own kernel and retain a separate executed copy.
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from IPython.display import display
import pandas as pd

ARTIFACT_DIR_NAME = "artifacts_smoke" if RUN_MODE == "smoke" else "artifacts"
ARTIFACT_DIR = PROJECT_ROOT / ARTIFACT_DIR_NAME
METRICS_DIR = ARTIFACT_DIR / "metrics"
EXECUTED_DIR = PROJECT_ROOT / "executed_notebooks"
LOG_DIR = PROJECT_ROOT / "colab_execution" / "logs"
EXECUTED_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

os.environ["FORESTIQ_NOTEBOOK_SMOKE"] = "1" if RUN_MODE == "smoke" else "0"
os.environ["FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS"] = "2" if RUN_MODE == "smoke" else "4"
os.environ["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")

EXPECTED_METRIC_FILES = {
    "02_Linear_Regression.ipynb": "linear_regression_metrics.csv",
    "03_Logistic_Regression.ipynb": "logistic_regression_metrics.csv",
    "04_SVM.ipynb": "svm_metrics.csv",
    "05_KNN.ipynb": "knn_metrics.csv",
    "06_Naive_Bayes.ipynb": "naive_bayes_metrics.csv",
    "07_Decision_Tree.ipynb": "decision_tree_metrics.csv",
    "08_KMeans.ipynb": "kmeans_metrics.csv",
}

RUN_STARTED_UTC = datetime.now(timezone.utc).isoformat()
RUN_STARTED_EPOCH = time.time()
execution_records = []

def write_execution_manifest(status: str, error: str | None = None) -> Path:
    manifest = {
        "project": "ForestIQ — Pattern Recognition ML Lab",
        "repository_url": REPO_URL,
        "branch": REPO_BRANCH,
        "git_commit": git_commit,
        "run_mode": RUN_MODE,
        "status": status,
        "started_utc": RUN_STARTED_UTC,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": runtime_info,
        "source_notebooks": source_manifest,
        "executions": execution_records,
        "error": error,
    }
    destination = PROJECT_ROOT / "colab_execution" / "run_manifest.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return destination

def verify_notebook_output(name: str) -> None:
    output_path = EXECUTED_DIR / name
    if not output_path.is_file():
        raise FileNotFoundError(f"nbconvert did not create the executed copy: {output_path}")
    executed = json.loads(output_path.read_text(encoding="utf-8"))
    errors = []
    for cell_index, cell in enumerate(executed.get("cells", [])):
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                errors.append({
                    "cell": cell_index,
                    "ename": output.get("ename"),
                    "evalue": output.get("evalue"),
                })
    if errors:
        raise RuntimeError(f"{name} contains notebook error outputs: {errors[:5]}")

def verify_data_handoff() -> dict:
    import pyarrow.parquet as pq

    parquet_path = PROJECT_ROOT / "data" / "processed" / "covertype_preprocessed.parquet"
    manifest_path = PROJECT_ROOT / "data" / "processed" / "covertype_manifest.json"
    if not parquet_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Notebook 01 did not create the shared Parquet file and manifest.")
    metadata = pq.read_metadata(parquet_path)
    data_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if metadata.num_rows <= 0 or metadata.num_columns != 55:
        raise ValueError(
            f"Unexpected shared-data dimensions: {metadata.num_rows} rows, {metadata.num_columns} columns."
        )
    if data_manifest.get("target_column") != "Cover_Type":
        raise ValueError("The shared-data manifest has an unexpected target column.")
    if int(data_manifest.get("rows", -1)) != metadata.num_rows:
        raise ValueError("The shared-data manifest row count does not match the Parquet metadata.")
    return {"rows": metadata.num_rows, "columns": metadata.num_columns}

def verify_model_metrics(name: str) -> dict:
    filename = EXPECTED_METRIC_FILES[name]
    path = METRICS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"{name} did not create its required metric export: {path}")
    if path.stat().st_mtime < RUN_STARTED_EPOCH - 2:
        raise RuntimeError(f"{filename} was not refreshed during this run; refusing stale results.")
    frame = pd.read_csv(path)
    if len(frame) != 1 or frame.empty:
        raise ValueError(f"{filename} must contain exactly one final metrics row.")
    return {"metric_file": filename, "rows": len(frame), "task": str(frame.iloc[0].get("task", "unknown"))}

def verify_comparison_report() -> dict:
    metrics_path = METRICS_DIR / "all_algorithms_metrics.csv"
    manifest_path = METRICS_DIR / "all_algorithms_benchmark_manifest.json"
    for path in (metrics_path, manifest_path):
        if not path.is_file() or path.stat().st_mtime < RUN_STARTED_EPOCH - 2:
            raise RuntimeError(f"Notebook 09 did not freshly generate {path.name}.")
    metrics = pd.read_csv(metrics_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    algorithm_count = metrics["algorithm_id"].nunique() if "algorithm_id" in metrics else len(metrics)
    if algorithm_count != 7:
        raise ValueError(f"Expected seven algorithm records in the consolidated report; found {algorithm_count}.")
    if int(manifest.get("source_algorithm_count", -1)) != 7:
        raise ValueError("The comparison manifest does not report all seven algorithm notebooks.")
    return {
        "algorithms": int(algorithm_count),
        "metric_rows": int(len(metrics)),
        "manifest": manifest_path.name,
    }

try:
    for index, name in enumerate(NOTEBOOK_SEQUENCE, start=1):
        source_path = NOTEBOOK_DIR / name
        output_path = EXECUTED_DIR / name
        if output_path.exists():
            output_path.unlink()

        started = time.time()
        print(f"\n[{index}/{len(NOTEBOOK_SEQUENCE)}] Executing {name} ...", flush=True)
        command = [
            sys.executable, "-m", "jupyter", "nbconvert",
            "--to", "notebook", "--execute",
            str(source_path),
            "--output", name,
            "--output-dir", str(EXECUTED_DIR),
            f"--ExecutePreprocessor.timeout={NOTEBOOK_CELL_TIMEOUT_SECONDS}",
            "--log-level", "ERROR",
        ]
        process_env = os.environ.copy()
        try:
            result = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                env=process_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=NOTEBOOK_WALL_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            log_text = (exc.stdout or "") + "\n" + (exc.stderr or "")
            (LOG_DIR / f"{Path(name).stem}.log").write_text(log_text, encoding="utf-8")
            raise TimeoutError(
                f"{name} exceeded the wall-clock limit of {NOTEBOOK_WALL_TIMEOUT_SECONDS} seconds."
            ) from exc

        log_text = (result.stdout or "") + "\n" + (result.stderr or "")
        (LOG_DIR / f"{Path(name).stem}.log").write_text(log_text, encoding="utf-8")
        elapsed = round(time.time() - started, 2)
        if result.returncode != 0:
            raise RuntimeError(
                f"{name} failed with exit code {result.returncode}. "
                f"Inspect {LOG_DIR / (Path(name).stem + '.log')}.\n"
                f"Last output lines:\n{log_text[-6000:]}"
            )

        verify_notebook_output(name)
        detail = {"data_handoff": verify_data_handoff()} if name == "01_Data_Preparation.ipynb" else {}
        if name in EXPECTED_METRIC_FILES:
            detail.update(verify_model_metrics(name))
        if name == "09_Model_Comparison.ipynb":
            detail.update(verify_comparison_report())

        record = {
            "notebook": name,
            "status": "passed",
            "seconds": elapsed,
            "executed_copy": str(output_path.relative_to(PROJECT_ROOT)),
            **detail,
        }
        execution_records.append(record)
        write_execution_manifest("running")
        print(f"PASS {name} ({elapsed:.1f}s)", flush=True)

except Exception as exc:
    failed_name = name if "name" in locals() else "preflight"
    execution_records.append({
        "notebook": failed_name,
        "status": "failed",
        "error": f"{type(exc).__name__}: {exc}",
    })
    write_execution_manifest("failed", error=f"{type(exc).__name__}: {exc}")
    raise

RUN_FINISHED_UTC = datetime.now(timezone.utc).isoformat()
run_manifest_path = write_execution_manifest("completed")
execution_summary = pd.DataFrame(execution_records)
display(execution_summary)
print("All nine notebooks completed successfully.")
print("Execution manifest:", run_manifest_path)
'''

PACKAGE_RESULTS = r'''# Package only outputs produced by this run, preserving clean source notebooks.
import hashlib
from zipfile import ZIP_DEFLATED, ZipFile

if len(execution_records) != len(NOTEBOOK_SEQUENCE) or not all(
    record["status"] == "passed" for record in execution_records
):
    raise RuntimeError("Results packaging is blocked because the full notebook sequence did not pass.")

results_readme = PROJECT_ROOT / "colab_execution" / "RESULTS_README.txt"
results_readme.write_text(
    "\n".join([
        "ForestIQ — Pattern Recognition ML Lab results",
        f"Run mode: {RUN_MODE}",
        f"Git commit: {git_commit}",
        f"Completed UTC: {RUN_FINISHED_UTC}",
        "",
        "Contents:",
        f"- {ARTIFACT_DIR_NAME}/: model bundles, metrics, family trials and prediction outputs",
        "- data/processed/: canonical shared Parquet dataset and data manifest",
        "- executed_notebooks/: executed copies of notebooks 01–09; source notebooks remain untouched",
        "- colab_execution/: run manifest and per-notebook execution logs",
        "",
        "Important: smoke-mode results are pipeline checks, not final benchmark results.",
    ]),
    encoding="utf-8",
)

archive_path = PROJECT_ROOT / f"Pattern_Recognition_ML_Lab_Results_{RUN_MODE}.zip"
include_roots = [
    PROJECT_ROOT / ARTIFACT_DIR_NAME,
    PROJECT_ROOT / "data" / "processed",
    EXECUTED_DIR,
    PROJECT_ROOT / "colab_execution",
]
files_to_archive = []
for folder in include_roots:
    if not folder.exists():
        continue
    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        if any(part in {".ipynb_checkpoints", "__pycache__"} for part in path.parts):
            continue
        if path.resolve() == archive_path.resolve():
            continue
        files_to_archive.append(path)

if not files_to_archive:
    raise RuntimeError("No result files were found to package.")

with ZipFile(archive_path, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
    for path in sorted(files_to_archive):
        archive.write(path, arcname=path.relative_to(PROJECT_ROOT))

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

archive_size_mb = archive_path.stat().st_size / (1024 ** 2)
archive_sha256 = sha256_file(archive_path)
print("Results archive:", archive_path)
print("Files included:", len(files_to_archive))
print("Archive size (MB):", round(archive_size_mb, 2))
print("SHA-256:", archive_sha256)

if IN_COLAB and AUTO_DOWNLOAD_RESULTS:
    from google.colab import files
    files.download(str(archive_path))
else:
    print("Automatic download skipped. The ZIP is saved in the project root.")
'''

cells = [
    md(
        "# 00 — Google Colab Master Runner\n\n"
        "This is the single entry point for the complete ForestIQ Pattern Recognition project. "
        "It clones or safely updates the GitHub repository, installs notebook dependencies, validates "
        "the canonical source notebooks, runs notebooks 01–09 in dependency order, checks each "
        "handoff and metric export, and packages the results.\n\n"
        "The source notebooks are never overwritten: executed copies and logs are saved separately. "
        "Run this notebook from top to bottom. Use smoke to validate the pipeline and full for "
        "the final experiment searches."
    ),
    md(
        "## 1. Configure the run\n\n"
        "Choose the run mode before executing the remaining cells. Full mode performs the configured "
        "cross-validation and parameter searches and can take substantial time. Smoke mode is only a "
        "pipeline check and must not be presented as final model performance."
    ),
    code(CONFIG),
    md(
        "## 2. Clone or locate the project\n\n"
        "In Colab, the runner clones the configured GitHub branch on first use. An existing clone is "
        "updated only when its remote matches and there are no tracked local edits. In local Jupyter, "
        "the project root is discovered from the current directory; no Git pull is performed."
    ),
    code(REPOSITORY),
    md(
        "## 3. Install dependencies and inspect the runtime\n\n"
        "Only requirements-notebooks.txt is installed here; the full Streamlit dashboard requirements "
        "are not needed to execute the experiment notebooks. The runner checks the required packages "
        "and records Python, package, memory and disk information."
    ),
    code(DEPENDENCIES),
    md(
        "## 4. Validate the notebook sequence\n\n"
        "Before expensive work starts, every required source notebook is checked for valid nbformat, "
        "unique cell IDs, non-empty cells and clean, unexecuted code cells. The required order is data "
        "preparation, six supervised algorithms and K-Means, then task-aware model comparison."
    ),
    code(NOTEBOOK_PREFLIGHT),
    md(
        "## 5. Execute notebooks 01–09\n\n"
        "Each notebook runs in a separate Python kernel via nbconvert. Per-notebook logs and executed "
        "copies are retained. The runner stops at the first failure, records the failed step, verifies "
        "the shared Parquet contract after notebook 01, requires fresh model metric files after notebooks "
        "02–08, and checks that notebook 09 includes all seven algorithms."
    ),
    code(EXECUTE_PIPELINE),
    md(
        "## 6. Package and download the results\n\n"
        "The ZIP contains the selected run-mode artifacts, processed data, executed notebook copies, "
        "execution manifest and logs. Clean source notebooks are excluded. In Google Colab, the ZIP is "
        "downloaded automatically when enabled."
    ),
    code(PACKAGE_RESULTS),
    md(
        "## Completion checklist\n\n"
        "- 01_Data_Preparation.ipynb completed and produced the 55-column shared Parquet artifact.\n"
        "- All seven algorithm notebooks completed and refreshed their metric exports.\n"
        "- 09_Model_Comparison.ipynb produced a seven-algorithm consolidated report.\n"
        "- Executed notebooks, logs and a run manifest were saved separately from source notebooks.\n"
        "- Results were packaged into a run-mode-specific ZIP.\n\n"
        "For a final report, confirm RUN_MODE = \"full\" and use only outputs from a successful full run."
    ),
]

for index, cell in enumerate(cells):
    cell["id"] = stable_cell_id(index, cell)

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"name": "00_Run_All_Notebooks_Colab.ipynb", "provenance": []},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

output = NOTEBOOK_DIR / "00_Run_All_Notebooks_Colab.ipynb"
output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Built {output.name}: {len(cells)} cells, {sum(c['cell_type'] == 'code' for c in cells)} code cells.")
