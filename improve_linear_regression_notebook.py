"""Focused improvements for the Linear Regression notebook.

This pass is intentionally separate from the generic algorithm-notebook generator:
regression has a continuous target, so its EDA, imbalance stage, split and metrics
must not inherit classification assumptions.
"""
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parent
UTILS = ROOT / "src" / "algorithm_experiment_utils.py"
NOTEBOOK_PATH = ROOT / "notebooks" / "01_Linear_Regression.ipynb"

util_text = UTILS.read_text(encoding="utf-8")
if "class HydrologyFeatureEngineer" not in util_text:
    marker = "def _jsonable(value: Any) -> str:"
    transformer = '''class HydrologyFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add a deterministic Euclidean distance-to-hydrology feature to a DataFrame."""

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("HydrologyFeatureEngineer expects a pandas DataFrame.")
        required = {"Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology"}
        missing = required.difference(X.columns)
        if missing:
            raise ValueError(f"Missing hydrology distance columns: {sorted(missing)}")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("HydrologyFeatureEngineer expects a pandas DataFrame.")
        required = {"Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology"}
        missing = required.difference(X.columns)
        if missing:
            raise ValueError(f"Missing hydrology distance columns: {sorted(missing)}")
        transformed = X.copy()
        transformed["Euclidean_Distance_To_Hydrology"] = np.hypot(
            transformed["Horizontal_Distance_To_Hydrology"].astype(float),
            transformed["Vertical_Distance_To_Hydrology"].astype(float),
        )
        return transformed

    def get_feature_names_out(self, input_features=None):
        names = list(input_features if input_features is not None else self.feature_names_in_)
        if "Euclidean_Distance_To_Hydrology" not in names:
            names.append("Euclidean_Distance_To_Hydrology")
        return np.asarray(names, dtype=object)


'''
    if marker not in util_text:
        raise RuntimeError("Could not find insertion point in algorithm_experiment_utils.py")
    util_text = util_text.replace(marker, transformer + marker, 1)
    import_line = "from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, mean_absolute_error, mean_squared_error, r2_score"
    if "from sklearn.base import BaseEstimator, TransformerMixin" not in util_text:
        util_text = util_text.replace(
            import_line,
            import_line + "\nfrom sklearn.base import BaseEstimator, TransformerMixin",
            1,
        )
    UTILS.write_text(util_text, encoding="utf-8")

nb = nbformat.read(NOTEBOOK_PATH, as_version=4)

def set_cell(index, kind, content):
    if kind == "markdown":
        nb.cells[index] = nbformat.v4.new_markdown_cell(content)
    else:
        nb.cells[index] = nbformat.v4.new_code_cell(content)

set_cell(0, "markdown", """# 01 — Linear Regression and Regularised Linear Models

Regression task: estimate the continuous Elevation value from terrain/cartographic predictors in the UCI Covertype dataset.

This notebook compares five estimator families (OLS, Ridge, Lasso, Elastic Net and SGDRegressor), tunes multiple parameter configurations, selects using a validation set, and evaluates once on an untouched test set.""")

set_cell(1, "markdown", """## End-to-End ML Lifecycle

| Stage | How this regression notebook addresses it |
|---|---|
| **Problem Definition** | Predict continuous Elevation; primary selection metric is RMSE, with MAE and R² reported. |
| **Data Collection** | Load the UCI Covertype benchmark through scikit-learn and use its local dataset cache. |
| **Data Integration** | One source is used; joins are not applicable and no artificial integration is added. |
| **Data Understanding** | Inspect dimensions, schema, data types, feature groups, target summary and target range. |
| **Exploratory Data Analysis (EDA)** | Examine Elevation distribution, numeric summaries and strongest predictor/target correlations. |
| **Data Quality Assessment** | Audit missing values, non-finite numeric values, duplicate rows and constant columns. |
| **Data Cleaning** | Validate missing/non-finite values; report duplicate rows for review rather than blindly deleting potentially valid repeated terrain records. |
| **Data Preprocessing** | StandardScaler is fit inside each candidate Pipeline and each CV fold. |
| **Data Splitting** | Reproducible 70/15/15 train/validation/test split; no stratification because the target is continuous. |
| **Feature Engineering** | Add Euclidean distance to hydrology from the horizontal and vertical distance measurements inside the Pipeline. |
| **Feature Extraction** | Optional PCA learns 40 components from scaled training-fold data. |
| **Feature Selection** | SelectKBest with f_regression is an optional searched Pipeline step, fitted within each fold. |
| **Dimensionality Reduction** | Compare passthrough against PCA(40); the transform is learned only from training-fold data. |
| **Handling Imbalanced Data** | Not applicable to continuous regression targets; do not apply class resampling or class weights. Inspect target range and residual patterns instead. |
| **Baseline Modeling** | DummyRegressor predicts the training-target mean; compare its validation MAE, RMSE and R² with tuned models. |
| **Model Selection** | Select the best estimator family using validation RMSE after each family's independent CV search. |
| **Model Training** | Fit candidate pipelines on training-only samples; record sample sizes and tuning time. |
| **Cross-Validation** | Five-fold shuffled KFold in full mode; all learned preprocessing stays within the fold pipeline. |
| **Hyperparameter Optimization** | RandomizedSearchCV explores multiple settings for each of the five estimator families. |
| **Model Evaluation** | Evaluate the selected pipeline once on the untouched test slice using MAE, MSE, RMSE and R². |
| **Model Validation & Robustness** | Compare CV and validation/test RMSE, inspect residual diagnostics and calculate held-out permutation importance. |
| **Model Saving & Serialization** | Export the fitted pipeline, input schema, selected parameters, metrics, CV trials and test predictions. |
| **Model Deployment** | Demonstrate bundle reload and inference; a live API/dashboard deployment is a separate integration step, not performed here. |
| **Model Monitoring** | Monitor input schema, missing/non-finite values, prediction latency, Elevation drift and residual/RMSE once labels arrive. |""")

set_cell(2, "markdown", """## 1. Theory, estimator variants and assumptions

### Model definition and variants
Ordinary Least Squares minimises squared residuals. This notebook compares OLS, Ridge (L2), Lasso (L1), Elastic Net (L1 + L2) and SGDRegressor. Ridge/Lasso/Elastic Net regularisation strengths are sampled on logarithmic scales; Elastic Net also searches its L1 mixture, while SGD searches loss, penalty and regularisation settings.

### Assumptions and preparation
Linear models approximate an additive relationship between terrain predictors and Elevation. Scaling, optional PCA and optional SelectKBest are fitted inside the model Pipeline, so every CV fold learns its own transformations. The engineered hydrology-distance feature is deterministic and uses predictors only.

### Selection strategy
Five-fold shuffled CV uses negative RMSE. A separate validation slice selects the estimator family; the held-out test slice is not used for tuning or selection.""")

set_cell(3, "code", '''import os, time, platform, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, joblib
from IPython.display import display
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, SGDRegressor
from sklearn.dummy import DummyRegressor
from scipy.stats import loguniform

CURRENT_DIR = Path.cwd().resolve()
PROJECT_ROOT = next(
    (candidate for candidate in (CURRENT_DIR, *CURRENT_DIR.parents)
     if (candidate / "src").is_dir() and (candidate / "notebooks").is_dir()),
    None,
)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Could not locate the project root containing src/ and notebooks/.")
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
from src.algorithm_experiment_utils import (
    HydrologyFeatureEngineer, run_supervised_variants, regression_holdout_metrics
)

RANDOM_STATE = 42
FAST_DEMO = os.getenv("FORESTIQ_NOTEBOOK_SMOKE", "0").strip() == "1"
CV_SPLITS = 2 if FAST_DEMO else 5
SEARCH_ITERATIONS = max(1, int(os.getenv("FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS", "1").strip())) if FAST_DEMO else 4
EVALUATION_ROWS = 500 if FAST_DEMO else 10_000
ARTIFACT_DIR = Path("artifacts_smoke") if FAST_DEMO else Path("artifacts")
MODEL_DIR = ARTIFACT_DIR / "models"
METRICS_DIR = ARTIFACT_DIR / "metrics"
PREDICTION_DIR = ARTIFACT_DIR / "predictions"
for folder in (MODEL_DIR, METRICS_DIR, PREDICTION_DIR):
    folder.mkdir(parents=True, exist_ok=True)

print("Python:", platform.python_version())
print("scikit-learn:", __import__("sklearn").__version__)
print("CV folds:", CV_SPLITS, "| search draws/family:", SEARCH_ITERATIONS)
if FAST_DEMO:
    # Load the compact NumPy representation, sample first, then build a small DataFrame.
    dataset = fetch_covtype(as_frame=False)
    sample_size = min(20_000, len(dataset.data))
    sample_indices = np.random.RandomState(RANDOM_STATE).choice(
        len(dataset.data), size=sample_size, replace=False
    )
    df = pd.DataFrame(dataset.data[sample_indices], columns=dataset.feature_names)
    df["Cover_Type"] = np.asarray(dataset.target)[sample_indices]
    del dataset, sample_indices
    print("FAST SMOKE MODE: using a 20,000-row sample for execution validation.")
else:
    df = fetch_covtype(as_frame=True).frame.copy()
print("Dataset shape:", df.shape)
print("Data types:")
display(df.dtypes.astype(str).rename("dtype").to_frame())
display(df.head())
''')

set_cell(4, "code", '''# Data quality audit: inspect first; do not silently discard rows.
numeric = df.select_dtypes(include=[np.number])
quality_report = pd.Series({
    "rows": len(df),
    "columns": df.shape[1],
    "missing_cells": int(df.isna().sum().sum()),
    "duplicate_rows": int(df.duplicated().sum()),
    "non_finite_numeric_values": int((~np.isfinite(numeric.to_numpy())).sum()),
    "constant_columns": int((df.nunique(dropna=False) <= 1).sum()),
})
display(quality_report.rename("value").to_frame())
assert df.columns.is_unique, "Duplicate column names detected."
assert quality_report["missing_cells"] == 0, "Unexpected missing values: define a documented cleaning policy."
assert quality_report["non_finite_numeric_values"] == 0, "Non-finite numeric values detected."
assert df["Elevation"].notna().all(), "Target contains missing values."
print("Cleaning decision: no rows were removed; duplicate count is retained for domain review.")''')

set_cell(5, "code", '''# Compact EDA: regression-specific target analysis with a reproducible sample for plots/correlations.
target_eda = df["Elevation"].astype(float)
display(target_eda.describe().rename("Elevation").to_frame())

eda_rows = min(50_000, len(df))
eda_sample = df.sample(n=eda_rows, random_state=RANDOM_STATE)
display(eda_sample.drop(columns=["Cover_Type"], errors="ignore").describe().T[
    ["mean", "std", "min", "50%", "max"]
].head(20))

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(eda_sample["Elevation"].astype(float), bins=40, kde=True, ax=axes[0])
axes[0].set(title="Elevation target distribution (sample)", xlabel="Elevation")
axes[1].boxplot(eda_sample["Elevation"].astype(float), vert=False)
axes[1].set(title="Elevation range and outliers (sample)", xlabel="Elevation")
plt.tight_layout()
plt.show()

numeric_sample = eda_sample.drop(
    columns=["Cover_Type", "Elevation"], errors="ignore"
).select_dtypes(include=[np.number])
# Exclude constant columns from correlation to avoid undefined correlation warnings.
numeric_sample = numeric_sample.loc[:, numeric_sample.nunique(dropna=False) > 1]
sample_target = eda_sample["Elevation"].astype(float)
target_correlations = numeric_sample.corrwith(sample_target).dropna()
target_correlations = target_correlations.reindex(
    target_correlations.abs().sort_values(ascending=False).index
)
display(target_correlations.head(12).rename("correlation_with_Elevation").to_frame())''')

set_cell(6, "markdown", """## 2. Target, leakage prevention and reproducible split

Elevation is the continuous response. Cover_Type is a separate classification label and is excluded from predictors; Elevation itself is also excluded from X. Feature engineering and all learned transforms are applied without using the target as an input. The final test slice remains isolated until model selection is complete.""")

set_cell(7, "code", '''# Reproducible 70/15/15 train/validation/test partition; regression does not use stratification.
X = df.drop(columns=["Cover_Type", "Elevation"], errors="ignore")
y = df["Elevation"].astype(float)

X_train, X_temporary, y_train, y_temporary = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE
)
X_validation_pool, X_test_pool, y_validation_pool, y_test_pool = train_test_split(
    X_temporary, y_temporary, test_size=0.50, random_state=RANDOM_STATE
)
EVAL_SIZE = min(EVALUATION_ROWS, len(X_validation_pool), len(X_test_pool))
X_validation = X_validation_pool.sample(n=EVAL_SIZE, random_state=RANDOM_STATE)
y_validation = y_validation_pool.loc[X_validation.index]
X_test = X_test_pool.sample(n=EVAL_SIZE, random_state=RANDOM_STATE)
y_test = y_test_pool.loc[X_test.index]

print("Training pool:", X_train.shape)
print("Validation pool/slice:", X_validation_pool.shape, X_validation.shape)
print("Untouched test pool/slice:", X_test_pool.shape, X_test.shape)
print("Target range:", float(y_train.min()), "to", float(y_train.max()))''')

set_cell(8, "code", '''# Regression baseline: predict the training-target mean for every validation row.
baseline_model = DummyRegressor(strategy="mean")
baseline_model.fit(X_train, y_train)
baseline_prediction = baseline_model.predict(X_validation)
baseline_metrics = {
    "MAE": float(mean_absolute_error(y_validation, baseline_prediction)),
    "RMSE": float(np.sqrt(mean_squared_error(y_validation, baseline_prediction))),
    "R2": float(r2_score(y_validation, baseline_prediction)),
}
display(pd.DataFrame([baseline_metrics], index=["DummyRegressor validation"]))
baseline_rmse = baseline_metrics["RMSE"]''')

set_cell(9, "markdown", """## 3. Estimator families and parameter spaces

Each family receives an independent RandomizedSearchCV. The candidate pipeline compares deterministic hydrology feature engineering, scaling, optional PCA(40), optional SelectKBest and the estimator. Every transform is refitted within each CV fold. Five distinct model families are tested; each receives several parameter draws in full mode.""")

set_cell(10, "code", '''FEATURE_SELECTION = [
    "passthrough",
    SelectKBest(score_func=f_regression, k=30),
]
DIMENSIONALITY_REDUCTION = [
    "passthrough",
    PCA(n_components=40, svd_solver="randomized", random_state=RANDOM_STATE),
]
SAMPLE_ROWS = min(80_000, len(X_train))

def make_regression_pipeline(estimator):
    return Pipeline([
        ("feature_engineering", HydrologyFeatureEngineer()),
        ("scale", StandardScaler()),
        ("reduce", "passthrough"),
        ("select", "passthrough"),
        ("model", estimator),
    ])

common_transform_parameters = {
    "reduce": DIMENSIONALITY_REDUCTION,
    "select": FEATURE_SELECTION,
}
specifications = [
    {
        "name": "Ordinary Least Squares",
        "estimator": make_regression_pipeline(LinearRegression()),
        "parameters": {
            **common_transform_parameters,
            "model__fit_intercept": [True, False],
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 4,
    },
    {
        "name": "Ridge Regression (L2)",
        "estimator": make_regression_pipeline(Ridge()),
        "parameters": {
            **common_transform_parameters,
            "model__alpha": loguniform(1e-3, 1e3),
            "model__fit_intercept": [True, False],
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 4,
    },
    {
        "name": "Lasso Regression (L1)",
        "estimator": make_regression_pipeline(
            Lasso(max_iter=10_000, tol=1e-3, random_state=RANDOM_STATE)
        ),
        "parameters": {
            **common_transform_parameters,
            "model__alpha": loguniform(1e-3, 10),
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 4,
    },
    {
        "name": "Elastic Net (L1 + L2)",
        "estimator": make_regression_pipeline(
            ElasticNet(max_iter=10_000, tol=1e-3, random_state=RANDOM_STATE)
        ),
        "parameters": {
            **common_transform_parameters,
            "model__alpha": loguniform(1e-3, 10),
            "model__l1_ratio": [0.10, 0.25, 0.50, 0.75, 0.90],
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 4,
    },
    {
        "name": "SGD Linear Regressor",
        "estimator": make_regression_pipeline(
            SGDRegressor(max_iter=4_000, tol=1e-2, early_stopping=True, n_iter_no_change=5, random_state=RANDOM_STATE)
        ),
        "parameters": {
            **common_transform_parameters,
            "model__loss": ["squared_error", "huber"],
            "model__penalty": ["l2", "elasticnet"],
            "model__alpha": loguniform(1e-6, 1e-3),
            "model__l1_ratio": [0.15, 0.50, 0.85],
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 4,
    },
]
print("Estimator families:", [spec["name"] for spec in specifications])
print("Training rows per family:", SAMPLE_ROWS)
print("Parameter draws per family:", {spec["name"]: spec["n_iter"] for spec in specifications})''')

set_cell(11, "markdown", """## 4. Five-fold CV and validation-based selection

Full mode uses five shuffled KFold splits and four randomized parameter draws per family. Smoke mode intentionally reduces this to two folds and one draw to verify execution. Family selection is based on the separate validation RMSE, never on the final test slice.""")

set_cell(12, "code", '''family_summary, cv_trials, fitted_families, selected_variant, best_model = run_supervised_variants(
    X_train, y_train, X_validation, y_validation, specifications,
    task="regression", scoring="neg_root_mean_squared_error",
    cv_splits=CV_SPLITS, n_iter=SEARCH_ITERATIONS,
    n_jobs=1 if FAST_DEMO else 2, random_state=RANDOM_STATE,
)
display(family_summary)
display(cv_trials.sort_values(["variant", "rank_test_score"]).head(50))
print("Selected family:", selected_variant)
print(best_model)''')

set_cell(13, "markdown", """## 5. Final held-out test metrics, validation checks and exports

After family selection, evaluate the selected pipeline on a fixed random 10,000-row test slice (500 rows in smoke mode). This is a regression holdout, so no stratified sampling is used. Save all family winners, sampled CV trials, metrics, predictions and a reloadable inference bundle.""")

set_cell(14, "code", '''started = time.perf_counter()
test_metrics, test_prediction = regression_holdout_metrics(best_model, X_test, y_test)
prediction_seconds = time.perf_counter() - started

selected_row = family_summary.loc[family_summary["variant"] == selected_variant].iloc[0]
selected_best_trial = cv_trials.loc[
    (cv_trials["variant"] == selected_variant) & (cv_trials["rank_test_score"] == 1)
].iloc[0]
metrics = {
    "algorithm": "Linear Regression",
    "task": "regression",
    "target": "Elevation",
    "selected_variant": selected_variant,
    "train_rows": int(selected_row["sample_rows"]),
    "validation_rows": int(len(X_validation)),
    "test_rows": int(len(X_test)),
    "test_pool_rows": int(len(X_test_pool)),
    "cv_rmse": float(-selected_row["cv_best_score"]),
    "cv_rmse_std": float(selected_best_trial["std_test_score"]),
    "validation_rmse": float(selected_row["validation_rmse"]),
    "baseline_validation_rmse": float(baseline_rmse),
    "validation_test_rmse_gap": float(abs(selected_row["validation_rmse"] - test_metrics["RMSE"])),
    "tuning_seconds": float(family_summary["tuning_seconds"].sum()),
    "selected_family_tuning_seconds": float(selected_row["tuning_seconds"]),
    "prediction_seconds": float(prediction_seconds),
    "best_params": str(selected_row["best_params"]),
    **test_metrics,
}
display(pd.DataFrame([metrics]).T.rename(columns={0: "value"}))

family_summary.to_csv(METRICS_DIR / "linear_regression_variants.csv", index=False)
cv_trials.to_csv(METRICS_DIR / "linear_regression_cv_trials.csv", index=False)
pd.DataFrame([metrics]).to_csv(METRICS_DIR / "linear_regression_metrics.csv", index=False)
pd.DataFrame({
    "actual_elevation": y_test.to_numpy(),
    "predicted_elevation": test_prediction,
}).to_csv(PREDICTION_DIR / "linear_regression_test_predictions.csv", index=False)

model_bundle = {
    "model": best_model,
    "input_feature_names": list(X_train.columns),
    "engineered_feature": "Euclidean_Distance_To_Hydrology",
    "algorithm": "Linear Regression",
    "target": "Elevation",
    "selected_variant": selected_variant,
    "best_params": str(selected_row["best_params"]),
    "metrics": metrics,
}
model_path = MODEL_DIR / "linear_regression.joblib"
joblib.dump(model_bundle, model_path)

# Deployment-readiness check: reload the exact serialized bundle and reproduce sample predictions.
reloaded_bundle = joblib.load(model_path)
reloaded_prediction = reloaded_bundle["model"].predict(X_test.head(5))
np.testing.assert_allclose(reloaded_prediction, test_prediction[:5], rtol=1e-7, atol=1e-7)
print("Saved and successfully reloaded:", model_path)
print("Reloaded inference sample:", np.round(reloaded_prediction, 2))''')

set_cell(15, "markdown", """## 6. Diagnostics, robustness and feature importance

Use held-out residuals to inspect bias, spread and possible heteroscedasticity. Compare the selected family's CV dispersion with validation and test RMSE. Permutation importance is calculated against the raw input schema, so it measures the contribution of each original predictor through the complete fitted Pipeline.""")

set_cell(16, "code", '''residuals = np.asarray(y_test, dtype=float) - test_prediction
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

axes[0].scatter(y_test, test_prediction, alpha=0.25, s=10)
limits = [
    min(float(np.min(y_test)), float(np.min(test_prediction))),
    max(float(np.max(y_test)), float(np.max(test_prediction))),
]
axes[0].plot(limits, limits, "--", color="black")
axes[0].set(title="Actual vs predicted Elevation", xlabel="Actual", ylabel="Predicted")

axes[1].scatter(test_prediction, residuals, alpha=0.25, s=10)
axes[1].axhline(0, linestyle="--", color="black")
axes[1].set(title="Residuals vs predicted", xlabel="Predicted Elevation", ylabel="Residual")

sns.histplot(residuals, bins=40, kde=True, ax=axes[2])
axes[2].set(title="Residual distribution", xlabel="Actual - predicted")
plt.tight_layout()
plt.show()

importance_rows = min(1_500, len(X_test))
X_importance = X_test.sample(n=importance_rows, random_state=RANDOM_STATE)
y_importance = y_test.loc[X_importance.index]
importance = permutation_importance(
    best_model, X_importance, y_importance,
    scoring="neg_root_mean_squared_error",
    n_repeats=3, random_state=RANDOM_STATE, n_jobs=1 if FAST_DEMO else 2,
)
importance_table = pd.DataFrame({
    "feature": X_test.columns,
    "permutation_importance_mean": importance.importances_mean,
    "permutation_importance_std": importance.importances_std,
}).sort_values("permutation_importance_mean", ascending=False)
importance_table.to_csv(
    METRICS_DIR / "linear_regression_feature_importance.csv", index=False
)
display(importance_table.head(20))

plt.figure(figsize=(9, 7))
sns.barplot(
    data=importance_table.head(20),
    x="permutation_importance_mean",
    y="feature",
)
plt.title("Held-out permutation importance (negative RMSE scoring)")
plt.xlabel("Increase in RMSE after feature permutation")
plt.tight_layout()
plt.show()''')

set_cell(17, "markdown", """## 7. Interpretation, deployment and monitoring

Interpret the selected family together with its CV RMSE and dispersion, validation RMSE, final test MAE/RMSE/R², residual plots and permutation importance. A small validation/test gap is reassuring but does not prove generalisation to every geographic region.

**Deployment hand-off:** the artifacts/models/linear_regression.joblib file contains the fitted preprocessing/model Pipeline and the expected raw input feature names. An inference service should validate the input schema and use the bundled model.predict(dataframe); this notebook verifies serialization and sample inference but does not deploy a live endpoint.

**Monitoring checklist:** track schema changes, missing/non-finite inputs, feature and Elevation distribution drift, prediction latency, prediction distribution, and residual MAE/RMSE/R² once ground-truth Elevation labels become available. Define retraining thresholds from observed production behaviour.

**Limitations:** Elevation is the continuous target; Cover_Type is intentionally excluded from predictors. Results depend on the fixed split, training cap, search budget and sampled parameter configurations. Full mode is the benchmark run; smoke mode is only an execution check.""")

for cell in nb.cells:
    if cell.cell_type == "code":
        cell.execution_count = None
        cell.outputs = []
        if not cell.source.strip():
            raise RuntimeError("An empty code cell was produced.")

nbformat.validate(nb)
nbformat.write(nb, NOTEBOOK_PATH)
print("Refined", NOTEBOOK_PATH.name, "cells=", len(nb.cells))
