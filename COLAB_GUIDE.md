# Google Colab Run Guide

## Recommended entry point

Open **[notebooks/00_Run_All_Notebooks_Colab.ipynb](https://colab.research.google.com/github/Saadawy-AI/Pattern_Recognition_ML_Lab/blob/main/notebooks/00_Run_All_Notebooks_Colab.ipynb)** directly in Google Colab. The notebook clones the GitHub repository on first run and fast-forward-updates an existing Colab clone; you do not need to upload a source ZIP.

## Execution order

The master notebook runs the canonical pipeline in dependency order:

1. `01_Data_Preparation.ipynb` downloads the UCI Forest CoverType data, performs the shared cleaning/preparation workflow and writes the Parquet handoff.
2. `02`–`08` run Linear Regression, Logistic Regression, SVM, KNN, Naive Bayes, Decision Tree and K-Means experiments.
3. `09_Model_Comparison.ipynb` consolidates test metrics, estimator-family comparisons and sampled hyperparameter trials.

All model notebooks read the shared Parquet artifact created by notebook 01. Learned scaling, feature engineering, feature selection and dimensionality reduction stay inside each model pipeline to avoid data leakage.

## Run modes

In the master notebook, set `RUN_MODE = "smoke"` for a reduced execution check or `RUN_MODE = "full"` for the full experiment search. Smoke results validate the pipeline only; do not report them as final benchmark scores. The master notebook defaults to full mode; change the setting in its configuration cell before running the remaining cells.

The runner installs the lightweight notebook dependencies from `requirements-notebooks.txt` and executes notebooks 01–09 in order with nbconvert. Before execution it checks the source notebook sequence and cell structure. After each run it checks the Parquet handoff or freshly generated metric file; the comparison step must contain all seven algorithms. Source notebooks are never overwritten.

Each notebook gets an executed copy and a separate log. The runner writes `colab_execution/run_manifest.json`, stops on the first error, and packages the selected artifacts, processed data, executed notebooks and logs into a run-mode-specific ZIP archive for download.

## Outputs

- `data/processed/` — shared Parquet dataset and manifest.
- `artifacts/models/` — trained model bundles.
- `artifacts/metrics/` — final metrics, estimator variants and parameter trials.
- `artifacts/predictions/` — held-out predictions and clustering assignments.
- `executed_notebooks/` — executed copies; clean source notebooks remain unchanged.
- `colab_execution/` — run manifest and per-notebook execution logs.

## Important notes

- Keep the Colab runtime connected until all notebooks finish.
- Full searches can take substantial time; use smoke mode first to validate the environment.
- Run notebook 01 before any individual algorithm notebook.
- Use only completed full-run outputs in the final report. Existing files in `reports/COLAB_RESULTS_SUMMARY.md` are explicitly marked as an archived baseline snapshot.
- To run the dashboard locally after downloading/extracting the project, install `requirements.txt` and run `streamlit run dashboard/app.py`.


## Logistic Regression full-run status

The local Logistic Regression notebook has now completed a full-mode execution (not Smoke Mode): all four estimator families were compared with five-fold cross-validation and 14 sampled parameter configurations. The selected family is Liblinear / L2 (one-vs-rest), trained on a 40,000-row family sample and evaluated on separate 10,000-row validation and test slices. The current held-out test results are Macro-F1 **0.4724**, accuracy **0.5833**, and balanced accuracy **0.5642**; the CV Macro-F1 is **0.4932**. These values are recorded in artifacts/metrics/logistic_regression_metrics.csv, and the full-run model bundle is saved in artifacts/models/logistic_regression.joblib. The previous provisional repair metrics have been replaced. The SAGA / Elastic-Net search remains intentionally capped at 20,000 rows and two parameter draws to keep that expensive solver family practical.
