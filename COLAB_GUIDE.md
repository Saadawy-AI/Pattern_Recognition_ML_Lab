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

In the master notebook, set `RUN_MODE = "smoke"` for a reduced execution check or `RUN_MODE = "full"` for the full experiment search. Smoke results validate the pipeline only; do not report them as final benchmark scores.

The Colab runner installs the lightweight notebook dependencies from `requirements-notebooks.txt`, executes notebooks with nbconvert, and packages the generated artifacts, processed data and executed notebook copies into a ZIP archive for download.

## Outputs

- `data/processed/` — shared Parquet dataset and manifest.
- `artifacts/models/` — trained model bundles.
- `artifacts/metrics/` — final metrics, estimator variants and parameter trials.
- `artifacts/predictions/` — held-out predictions and clustering assignments.
- `executed_notebooks/` — executed copies; clean source notebooks remain unchanged.

## Important notes

- Keep the Colab runtime connected until all notebooks finish.
- Full searches can take substantial time; use smoke mode first to validate the environment.
- Run notebook 01 before any individual algorithm notebook.
- Use only completed full-run outputs in the final report. Existing files in `reports/COLAB_RESULTS_SUMMARY.md` are explicitly marked as an archived baseline snapshot.
- To run the dashboard locally after downloading/extracting the project, install `requirements.txt` and run `streamlit run dashboard/app.py`.


## Logistic Regression local artifact note

The checked-in Logistic Regression bundle was repaired locally by refitting the smoke-selected LBFGS/L2 + PCA configuration on a stratified 40,000-row training sample and evaluating it on a separate 10,000-row holdout. Its metrics row is tagged provisional_artifact_repair_refit; CV/tuning fields are intentionally blank because this repair refit did not rerun the full family search. Run the full Colab workflow to replace it with the full five-fold, multi-family search result. The SAGA/Elastic-Net search budget is capped at 20,000 training rows and two parameter draws to keep that expensive solver family practical.
