"""Run notebooks in parallel: python scripts/run_parallel.py smoke|full"""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

mode = sys.argv[1]
names = sys.argv[2:] or ["06_Naive_Bayes", "03_Logistic_Regression", "07_Decision_Tree",
                         "02_Linear_Regression", "05_KNN", "04_SVM"]


def run(name):
    env = dict(os.environ, FORESTIQ_NOTEBOOK_SMOKE="1" if mode == "smoke" else "0",
               LOKY_MAX_CPU_COUNT="8", OMP_NUM_THREADS="4")
    out = ["--output-dir", "notebook_smoke_outputs"] if mode == "smoke" else ["--inplace"]
    cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
           "--ExecutePreprocessor.timeout=-1", *out, f"notebooks/{name}.ipynb"]
    start = time.time()
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
    print(f"{name}: exit={result.returncode} {time.time() - start:.0f}s", flush=True)
    if result.returncode:
        print(result.stderr[-2000:], flush=True)


with ThreadPoolExecutor(3 if mode == "smoke" else 2) as pool:
    list(pool.map(run, names))
print("ALL DONE", flush=True)
