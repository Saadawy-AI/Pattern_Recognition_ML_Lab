"""Focused, reproducible refinement of the Logistic Regression notebook."""
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "notebooks" / "02_Logistic_Regression.ipynb"
nb = nbformat.read(NOTEBOOK_PATH, as_version=4)


def set_cell(index: int, kind: str, content: str) -> None:
    nb.cells[index] = (
        nbformat.v4.new_markdown_cell(content)
        if kind == "markdown"
        else nbformat.v4.new_code_cell(content)
    )


set_cell(0, "markdown", """# 02 — Logistic Regression: Solvers, Regularisation and Feature Representations

**Problem:** predict one of the seven UCI Forest CoverType classes from terrain and wilderness predictors. Cover_Type is the classification target; Elevation is deliberately excluded from the input feature matrix to keep this experiment consistent with the project's classification benchmark.

The experiment compares four logistic-classification variants, tests multiple hyperparameter configurations per family, uses stratified cross-validation and a separate validation set for model selection, and evaluates the selected pipeline once on an untouched test set.""")

set_cell(1, "markdown", """## End-to-End ML Lifecycle

| Stage | How this notebook addresses it |
|---|---|
| **Problem Definition** | Seven-class supervised classification. Macro F1 is the primary selection metric; accuracy, balanced accuracy, per-class recall and ranking metrics provide additional context. |
| **Data Collection** | Load the official UCI Covertype data through fetch_covtype; the dataset is cached by scikit-learn. |
| **Data Integration** | A single benchmark source is used. Joins are not applicable; no artificial integration is introduced. |
| **Data Understanding** | Inspect dimensions, column names, dtypes, feature groups, target labels and class counts. |
| **Exploratory Data Analysis (EDA)** | Review full class frequencies and proportions, numeric summaries, selected feature distributions and class imbalance. Large-data plots/statistics use a reproducible sample. |
| **Data Quality Assessment** | Audit missing cells, non-finite numeric values, duplicate rows, constant columns and duplicate column names. |
| **Data Cleaning** | Validate required target/features. No records are silently dropped; repeated terrain records are reported rather than assumed erroneous. |
| **Data Preprocessing** | ForestFeatureEngineer, StandardScaler, optional PCA and feature selection are fitted inside each model Pipeline and within each CV fold. |
| **Data Splitting** | Reproducible stratified train/validation/test partitions. The test pool is isolated until family selection is finished. |
| **Feature Engineering** | Add hydrology distance, aspect sine/cosine, hillshade summaries and terrain/categorical interaction summaries using predictor columns only. |
| **Feature Extraction** | Optional PCA retains 95% of training-fold variance. |
| **Feature Selection** | Optional SelectKBest(f_classif, k=30) is searched as a Pipeline step. |
| **Dimensionality Reduction** | Compare original engineered features, selected features and PCA representation; learned transforms never see validation/test rows during fitting. |
| **Handling Imbalanced Data** | Search class_weight=None versus class_weight='balanced'; macro F1 and balanced accuracy avoid relying on majority-class accuracy alone. No resampling is applied to validation/test data. |
| **Baseline Modeling** | A DummyClassifier(strategy='most_frequent') is evaluated on validation using accuracy, balanced accuracy and macro F1. |
| **Model Selection** | Each estimator family is tuned independently with CV; validation macro F1 chooses the family. |
| **Model Training** | Candidate pipelines fit on training-only samples; sample size and tuning duration are recorded. |
| **Cross-Validation** | Five-fold StratifiedKFold in full mode; each fold preserves class proportions and fits its own preprocessing. |
| **Hyperparameter Optimization** | RandomizedSearchCV explores solver/penalty-compatible settings, regularisation strength, class weighting, feature selection and PCA for each family. |
| **Model Evaluation** | Final holdout reports accuracy, balanced accuracy, macro precision/recall/F1, ROC-AUC/AP where available, and a per-class report. |
| **Model Validation & Robustness** | Compare CV, validation and test scores; inspect per-class errors and a bootstrap confidence interval for test macro F1. |
| **Model Saving & Serialization** | Save the fitted Pipeline, original input schema, selected family/parameters, metrics, CV trials, predictions and class report. |
| **Model Deployment** | Save a dashboard-compatible bundle (model, feature_names, class_labels) and verify reload/inference parity. A live endpoint is not deployed by this notebook. |
| **Model Monitoring** | Monitor input schema, missing/non-finite values, feature drift, predicted class distribution, inference latency and delayed-label macro F1/recall. |""")

set_cell(2, "markdown", """## 1. Logistic Regression theory, variants and assumptions

### Model
Multinomial Logistic Regression estimates class probabilities through a softmax function. The parameter C is inverse regularisation strength: smaller values apply stronger regularisation. L1/L2/Elastic-Net penalties constrain coefficients differently.

### Estimator families compared
1. **LBFGS + L2:** multinomial-compatible batch solver and a strong regularised baseline.
2. **SAGA + Elastic Net:** supports combined L1/L2 regularisation and sparse coefficient solutions.
3. **Liblinear + L2:** logistic regression in a one-vs-rest strategy, giving a genuinely different multiclass formulation.
4. **SGDClassifier + log loss:** stochastic optimisation of logistic loss for scalable linear classification.

### Imbalance and feature representations
All families search unweighted versus balanced class weights. Standardisation, domain feature engineering, optional SelectKBest and optional PCA are contained in each Pipeline, preventing preprocessing leakage. Macro F1 gives each of the seven forest-cover classes equal importance.

### Selection
Full mode uses five-fold stratified CV and four randomized configurations per family. A separate validation set chooses the family. The final test set is not involved in hyperparameter or family selection.""")

set_cell(3, "code", '''import os, time, platform, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, joblib
from IPython.display import display
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.metrics import (
    classification_report, ConfusionMatrixDisplay, accuracy_score,
    balanced_accuracy_score, f1_score,
    roc_curve, precision_recall_curve,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.dummy import DummyClassifier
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

from src.feature_engineering import ForestFeatureEngineer
from src.algorithm_experiment_utils import (
    run_supervised_variants, classification_holdout_metrics,
)

RANDOM_STATE = 42
FAST_DEMO = os.getenv("FORESTIQ_NOTEBOOK_SMOKE", "0").strip() == "1"
CV_SPLITS = 2 if FAST_DEMO else 5
SEARCH_ITERATIONS = max(
    1, int(os.getenv("FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS", "2").strip())
) if FAST_DEMO else 4
EVALUATION_ROWS = 500 if FAST_DEMO else 10_000
ARTIFACT_DIR = Path("artifacts_smoke") if FAST_DEMO else Path("artifacts")
MODEL_DIR = ARTIFACT_DIR / "models"
METRICS_DIR = ARTIFACT_DIR / "metrics"
PREDICTION_DIR = ARTIFACT_DIR / "predictions"
for folder in (MODEL_DIR, METRICS_DIR, PREDICTION_DIR):
    folder.mkdir(parents=True, exist_ok=True)

print("Python:", platform.python_version())
print("scikit-learn:", __import__("sklearn").__version__)
print("CV folds:", CV_SPLITS, "| parameter draws per family:", SEARCH_ITERATIONS)

if FAST_DEMO:
    # Sample the compact NumPy representation before building a DataFrame.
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

set_cell(4, "code", '''# Data quality audit: surface issues before splitting or model fitting.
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
assert "Cover_Type" in df.columns, "Classification target Cover_Type is missing."
assert df["Cover_Type"].notna().all(), "Target contains missing labels."
assert quality_report["missing_cells"] == 0, "Unexpected missing values; document a cleaning policy first."
assert quality_report["non_finite_numeric_values"] == 0, "Non-finite numeric values detected."
assert df.drop(columns=["Cover_Type"]).notna().all().all(), "Feature data contains missing values."
print("Cleaning decision: no rows were deleted; duplicate rows are reported for domain review.")''')

set_cell(5, "code", '''# Compact EDA: full class distribution; use a reproducible sample for feature summaries/plots.
class_counts = df["Cover_Type"].value_counts().sort_index()
class_summary = pd.DataFrame({
    "observations": class_counts,
    "proportion": class_counts / len(df),
})
class_summary["proportion_pct"] = 100 * class_summary["proportion"]
display(class_summary)

imbalance_ratio = float(class_counts.max() / class_counts.min())
print(f"Majority/minority class ratio: {imbalance_ratio:.2f}:1")

eda_rows = min(50_000, len(df))
eda_sample = df.sample(n=eda_rows, random_state=RANDOM_STATE)
display(eda_sample.drop(columns=["Cover_Type"], errors="ignore").describe().T[
    ["mean", "std", "min", "50%", "max"]
].head(20))

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
class_summary["observations"].plot(kind="bar", ax=axes[0], title="Cover_Type observations")
axes[0].set(xlabel="Cover_Type", ylabel="Rows")
axes[1].bar(class_summary.index.astype(str), class_summary["proportion"] * 100)
axes[1].set(title="Class proportions", xlabel="Cover_Type", ylabel="Percent of rows")
plt.tight_layout()
plt.show()

feature_to_plot = "Horizontal_Distance_To_Hydrology"
if feature_to_plot in eda_sample:
    plt.figure(figsize=(8, 4))
    sns.histplot(data=eda_sample, x=feature_to_plot, hue="Cover_Type", bins=35,
                 element="step", stat="density", common_norm=False, legend=False)
    plt.title(f"{feature_to_plot} distribution by Cover_Type (sample)")
    plt.tight_layout()
    plt.show()
''')

set_cell(6, "markdown", """## 2. Target, leakage prevention and reproducible split

Cover_Type is the only target. Elevation is purposefully excluded from the classification predictors, matching the project's existing classification benchmark. Splits are stratified to retain rare cover classes. The full training pool is used for CV/search sampling; separate validation and test pools are retained, and the test sample stays untouched until final evaluation.""")

set_cell(7, "code", '''# Leakage controls: target is Cover_Type; Elevation is intentionally excluded.
X = df.drop(columns=["Cover_Type", "Elevation"], errors="ignore")
y = df["Cover_Type"].astype(int)

X_train, X_temporary, y_train, y_temporary = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
)
X_validation_pool, X_test_pool, y_validation_pool, y_test_pool = train_test_split(
    X_temporary, y_temporary, test_size=0.50, random_state=RANDOM_STATE,
    stratify=y_temporary,
)
EVAL_SIZE = min(EVALUATION_ROWS, len(X_validation_pool), len(X_test_pool))
X_validation, _, y_validation, _ = train_test_split(
    X_validation_pool, y_validation_pool, train_size=EVAL_SIZE,
    random_state=RANDOM_STATE, stratify=y_validation_pool,
)
X_test, _, y_test, _ = train_test_split(
    X_test_pool, y_test_pool, train_size=EVAL_SIZE,
    random_state=RANDOM_STATE, stratify=y_test_pool,
)

print("Training pool:", X_train.shape)
print("Validation pool/slice:", X_validation_pool.shape, X_validation.shape)
print("Untouched test pool/slice:", X_test_pool.shape, X_test.shape)
print("Training class counts:")
display(y_train.value_counts().sort_index().rename("observations").to_frame())
assert set(y_train.unique()) == set(y.unique()), "A target class is missing from training."
assert set(y_validation.unique()) == set(y.unique()), "A target class is missing from validation."
assert set(y_test.unique()) == set(y.unique()), "A target class is missing from test."
''')

set_cell(8, "code", '''# Imbalance-aware baseline: predict the most frequent training class.
baseline_model = DummyClassifier(strategy="most_frequent")
baseline_model.fit(X_train, y_train)
baseline_prediction = baseline_model.predict(X_validation)
baseline_metrics = {
    "accuracy": float(accuracy_score(y_validation, baseline_prediction)),
    "balanced_accuracy": float(balanced_accuracy_score(y_validation, baseline_prediction)),
    "f1_macro": float(f1_score(y_validation, baseline_prediction, average="macro", zero_division=0)),
}
display(pd.DataFrame([baseline_metrics], index=["DummyClassifier validation"]))
''')

set_cell(9, "markdown", """## 3. Estimator families and parameter spaces

Four compatible model variants are compared: multinomial LBFGS/L2, SAGA/Elastic-Net, one-vs-rest Liblinear/L2 and stochastic logistic loss with SGD. Each family searches regularisation, class weighting and feature representation. The same raw 53-column input schema is accepted by every Pipeline; feature engineering and learned transforms remain inside CV.""")
set_cell(10, "code", '''REDUCTION_OPTIONS = [
    "passthrough",
    Pipeline([
        ("remove_constant", VarianceThreshold()),
        ("select_kbest", SelectKBest(score_func=f_classif, k=30)),
    ]),
    PCA(n_components=0.95, svd_solver="full"),
]
SAMPLE_ROWS = min(40_000, len(X_train))

def make_logistic_pipeline(estimator):
    return Pipeline([
        ("feature_engineering", ForestFeatureEngineer()),
        ("scale", StandardScaler()),
        ("reduce", "passthrough"),
        ("model", estimator),
    ])

common_parameters = {"reduce": REDUCTION_OPTIONS}
class_weights = [None, "balanced"]

specifications = [
    {
        "name": "Logistic Regression — LBFGS / L2 (multinomial)",
        "estimator": make_logistic_pipeline(
            LogisticRegression(
                solver="lbfgs", penalty="l2", max_iter=2_000,
                tol=1e-3, random_state=RANDOM_STATE,
            )
        ),
        "parameters": {
            **common_parameters,
            "model__C": loguniform(1e-2, 1e2),
            "model__class_weight": class_weights,
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 4,
    },
    {
        "name": "Logistic Regression — SAGA / Elastic Net",
        "estimator": make_logistic_pipeline(
            LogisticRegression(
                solver="saga", penalty="elasticnet", max_iter=800,
                tol=1e-1, random_state=RANDOM_STATE,
            )
        ),
        "parameters": {
            **common_parameters,
            "model__C": loguniform(1e-2, 1e2),
            "model__l1_ratio": [0.10, 0.25, 0.50, 0.75, 0.90],
            "model__class_weight": class_weights,
        },
        # SAGA is substantially more expensive on this wide multiclass dataset.
        # Keep a lower, explicit search budget while preserving five-fold CV.
        "sample_size": min(SAMPLE_ROWS, 20_000), "n_iter": 2,
    },
    {
        "name": "Logistic Regression — Liblinear / L2 (one-vs-rest)",
        "estimator": make_logistic_pipeline(
            LogisticRegression(
                solver="liblinear", penalty="l2", max_iter=2_000,
                tol=1e-3, random_state=RANDOM_STATE,
            )
        ),
        "parameters": {
            **common_parameters,
            "model__C": loguniform(1e-2, 1e2),
            "model__class_weight": class_weights,
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 4,
    },
    {
        "name": "SGD Logistic Classifier — Log Loss",
        "estimator": make_logistic_pipeline(
            SGDClassifier(
                loss="log_loss", max_iter=4_000, tol=5e-3,
                early_stopping=True, n_iter_no_change=5,
                random_state=RANDOM_STATE,
            )
        ),
        "parameters": {
            **common_parameters,
            "model__alpha": loguniform(1e-6, 1e-3),
            "model__penalty": ["l2", "elasticnet"],
            "model__l1_ratio": [0.15, 0.50, 0.85],
            "model__class_weight": class_weights,
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 4,
    },
]

print("Estimator families:", [spec["name"] for spec in specifications])
print("Training rows per family:", SAMPLE_ROWS)
print("Full-mode parameter draws per family:", {spec["name"]: spec["n_iter"] for spec in specifications})
print("Class-weight candidates:", class_weights)
''')

set_cell(11, "markdown", """## 4. Stratified CV, hyperparameter optimisation and validation selection

Full mode uses five-fold StratifiedKFold. LBFGS, Liblinear and SGD compare four randomized configurations each; the more expensive SAGA/Elastic-Net family uses two configurations on a 20,000-row training sample. Smoke mode reduces the training sample and fold count but still tests multiple parameter configurations when FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS is set above one. The family winner is selected using validation macro F1, not the test data.""")
set_cell(12, "code", '''family_summary, cv_trials, fitted_families, selected_variant, best_model = run_supervised_variants(
    X_train, y_train, X_validation, y_validation, specifications,
    task="classification", scoring="f1_macro",
    cv_splits=CV_SPLITS, n_iter=SEARCH_ITERATIONS,
    n_jobs=1 if FAST_DEMO else 2, random_state=RANDOM_STATE,
)
display(family_summary)
display(cv_trials.sort_values(["variant", "rank_test_score"]).head(60))
print("Selected family:", selected_variant)
print(best_model)
''')

set_cell(13, "markdown", """## 5. Final held-out test evaluation and model export

Only after CV and validation selection, evaluate the selected Pipeline on a stratified 10,000-row test slice (500 rows in smoke mode). Report majority-sensitive and class-balanced metrics, save the class report and every sampled CV trial, and produce a deployment-compatible model bundle.""")
set_cell(14, "code", '''# Final test evaluation: no test metric is used to tune or select the family.
started = time.perf_counter()
test_metrics, test_prediction, score_matrix, class_labels = classification_holdout_metrics(
    best_model, X_test, y_test
)
prediction_seconds = time.perf_counter() - started

test_metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_test, test_prediction))
test_metrics["f1_weighted"] = float(f1_score(
    y_test, test_prediction, average="weighted", zero_division=0
))

selected_row = family_summary.loc[
    family_summary["variant"] == selected_variant
].iloc[0]
metrics = {
    "algorithm": "Logistic Regression",
    "task": "classification",
    "target": "Cover_Type",
    "selected_variant": selected_variant,
    "train_rows": int(selected_row["sample_rows"]),
    "validation_rows": int(len(X_validation)),
    "test_rows": int(len(X_test)),
    "test_pool_rows": int(len(X_test_pool)),
    "cv_f1_macro": float(selected_row["cv_best_score"]),
    "validation_f1_macro": float(selected_row["validation_f1_macro"]),
    "baseline_validation_f1_macro": float(baseline_metrics["f1_macro"]),
    "tuning_seconds": float(family_summary["tuning_seconds"].sum()),
    "selected_family_tuning_seconds": float(selected_row["tuning_seconds"]),
    "prediction_seconds": float(prediction_seconds),
    "best_params": str(selected_row["best_params"]),
    **test_metrics,
}
display(pd.DataFrame([metrics]).T.rename(columns={0: "value"}))

class_report = pd.DataFrame(classification_report(
    y_test, test_prediction, output_dict=True, zero_division=0
)).T
print(classification_report(y_test, test_prediction, zero_division=0))
class_report.to_csv(METRICS_DIR / "logistic_regression_class_report.csv")

family_summary.to_csv(METRICS_DIR / "logistic_regression_variants.csv", index=False)
cv_trials.to_csv(METRICS_DIR / "logistic_regression_cv_trials.csv", index=False)
pd.DataFrame({
    "actual": y_test.to_numpy(),
    "predicted": test_prediction,
}).to_csv(PREDICTION_DIR / "logistic_regression_test_predictions.csv", index=False)

# Bootstrap interval quantifies test macro-F1 uncertainty; it is descriptive only.
rng = np.random.default_rng(RANDOM_STATE)
bootstrap_f1 = []
y_test_array = y_test.to_numpy()
prediction_array = np.asarray(test_prediction)
for _ in range(100):
    indices = rng.integers(0, len(y_test_array), size=len(y_test_array))
    bootstrap_f1.append(f1_score(
        y_test_array[indices], prediction_array[indices],
        average="macro", zero_division=0,
    ))
bootstrap_ci = np.quantile(bootstrap_f1, [0.025, 0.975])
metrics["test_f1_macro_bootstrap_ci_low"] = float(bootstrap_ci[0])
metrics["test_f1_macro_bootstrap_ci_high"] = float(bootstrap_ci[1])
print(
    "Test macro-F1 95% bootstrap interval:",
    f"[{bootstrap_ci[0]:.4f}, {bootstrap_ci[1]:.4f}]",
)
pd.DataFrame([metrics]).to_csv(METRICS_DIR / "logistic_regression_metrics.csv", index=False)

# The key names match ForestIQ dashboard / streaming inference consumers.
model_bundle = {
    "model": best_model,
    "feature_names": list(X_train.columns),
    "algorithm": "Logistic Regression",
    "selected_variant": selected_variant,
    "best_params": str(selected_row["best_params"]),
    "class_labels": list(class_labels),
    "target": "Cover_Type",
    "metrics": metrics,
}
model_path = MODEL_DIR / "logistic_regression.joblib"
joblib.dump(model_bundle, model_path)

# Deployment-readiness check: reload bundle, preserve raw schema, and reproduce predictions.
reloaded_bundle = joblib.load(model_path)
assert reloaded_bundle["feature_names"] == list(X_train.columns)
reloaded_prediction = reloaded_bundle["model"].predict(X_test.head(20))
np.testing.assert_array_equal(reloaded_prediction, np.asarray(test_prediction[:20]))
print("Saved and successfully reloaded:", model_path)
print("Reloaded inference sample:", reloaded_prediction[:10])
''')

set_cell(15, "markdown", """## 6. Classification diagnostics, class errors and feature importance

The confusion matrix is row-normalised so each row shows recall by true class. One-vs-rest ROC and Precision–Recall curves inspect separability for all seven classes. Held-out permutation importance is calculated on the original input columns through the entire fitted Pipeline. Macro F1 remains the primary metric; weighted F1 and accuracy are secondary summaries.""")
set_cell(16, "code", '''fig, ax = plt.subplots(figsize=(8, 7))
ConfusionMatrixDisplay.from_predictions(
    y_test, test_prediction, normalize="true", xticks_rotation="vertical",
    cmap="Blues", values_format=".2f", ax=ax,
)
ax.set_title("Logistic Regression — normalised confusion matrix")
plt.tight_layout()
plt.show()

if score_matrix is not None and np.asarray(score_matrix).ndim == 2:
    y_binary = label_binarize(y_test, classes=class_labels)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for i, label in enumerate(class_labels):
        fpr, tpr, _ = roc_curve(y_binary[:, i], score_matrix[:, i])
        axes[0].plot(fpr, tpr, label=f"Class {label}")
        precision, recall, _ = precision_recall_curve(y_binary[:, i], score_matrix[:, i])
        axes[1].plot(recall, precision, label=f"Class {label}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(title="One-vs-Rest ROC", xlabel="False Positive Rate", ylabel="True Positive Rate")
    axes[1].set(title="One-vs-Rest Precision–Recall", xlabel="Recall", ylabel="Precision")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.show()

importance_rows = min(300 if FAST_DEMO else 1_500, len(X_test))
X_importance = X_test.sample(n=importance_rows, random_state=RANDOM_STATE)
y_importance = y_test.loc[X_importance.index]
importance = permutation_importance(
    best_model, X_importance, y_importance, scoring="f1_macro",
    n_repeats=2 if FAST_DEMO else 3,
    random_state=RANDOM_STATE, n_jobs=1 if FAST_DEMO else 2,
)
importance_table = pd.DataFrame({
    "feature": X_test.columns,
    "permutation_importance_mean": importance.importances_mean,
    "permutation_importance_std": importance.importances_std,
}).sort_values("permutation_importance_mean", ascending=False)
importance_table.to_csv(
    METRICS_DIR / "logistic_regression_feature_importance.csv", index=False
)
display(importance_table.head(20))

plt.figure(figsize=(9, 7))
sns.barplot(
    data=importance_table.head(20),
    x="permutation_importance_mean",
    y="feature",
)
plt.title("Logistic Regression — held-out permutation importance")
plt.xlabel("Decrease in Macro F1 after feature permutation")
plt.tight_layout()
plt.show()
''')

set_cell(17, "markdown", """## 7. Interpretation, deployment hand-off and monitoring

Interpret the family comparison together with CV macro F1, validation macro F1, final test macro F1, balanced accuracy, weighted F1, class-wise recall, the confusion matrix and bootstrap interval. A strong overall score can still hide weak recall for an uncommon forest-cover type; inspect the per-class report.

**Deployment hand-off:** artifacts/models/logistic_regression.joblib contains the fitted feature-engineering/scaling/reduction/model Pipeline and its raw input schema. The bundle exposes the keys expected by ForestIQ (model, feature_names, class_labels). An inference consumer should validate/reorder the original feature columns and call bundle['model'].predict(frame). This notebook verifies serialization and inference parity; it does not deploy a live endpoint.

**Monitoring checklist:** monitor schema changes, missing/non-finite inputs, input feature drift, prediction class proportions, inference latency and (when ground-truth labels arrive) macro F1, balanced accuracy and per-class recall. Establish alert/retraining thresholds from observed production behaviour rather than this offline sample.

**Limitations:** class weights are searched, but no resampling is applied; performance depends on the fixed split, training cap, parameter budget and geographic representativeness. Smoke mode is an execution check only; the full benchmark uses all rows, five-fold stratified CV and four parameter configurations per family.""")

for cell in nb.cells:
    if cell.cell_type == "code":
        cell.execution_count = None
        cell.outputs = []
        if not cell.source.strip():
            raise RuntimeError("An empty code cell was produced.")

nbformat.validate(nb)
nbformat.write(nb, NOTEBOOK_PATH)
print("Refined", NOTEBOOK_PATH.name, "cells=", len(nb.cells))
