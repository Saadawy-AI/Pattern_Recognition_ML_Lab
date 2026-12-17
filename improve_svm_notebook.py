"""Focused, reproducible refinement of the Support Vector Machines notebook."""
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "notebooks" / "03_SVM.ipynb"
cells = []

def md(source):
    cells.append(nbformat.v4.new_markdown_cell(source.strip()))

def code(source):
    cells.append(nbformat.v4.new_code_cell(source.strip()))

md("""
# 03 — Support Vector Machines: Linear, Stochastic and Kernel Methods

**Problem:** classify the seven UCI Forest CoverType categories from terrain and wilderness predictors. This experiment compares five SVM estimator families, multiple hyperparameter configurations per family, and raw / engineered / selected / reduced feature representations.

Model selection uses macro F1 so minority cover types matter. Preprocessing stays inside each Pipeline and CV fold. A separate validation set selects the family; the final test set is held back until that decision is complete.
""")

md("""
## End-to-End ML Lifecycle

| Stage | Implementation in this notebook |
|---|---|
| **Problem Definition** | Seven-class classification; macro F1 is the primary selection metric, with balanced accuracy, per-class recall and ranking metrics as context. |
| **Data Collection** | Load the official UCI Covertype benchmark through scikit-learn; the dataset loader caches the source locally. |
| **Data Integration** | A single already-integrated source is used. No artificial joins or fabricated source tables are introduced. |
| **Data Understanding** | Inspect dimensions, schema, dtypes, target labels, feature groups and class counts. |
| **Exploratory Data Analysis (EDA)** | Review full class frequencies/proportions and reproducible samples of numeric distributions and terrain predictors. |
| **Data Quality Assessment** | Audit nulls, non-finite numeric values, duplicate rows, constant columns and duplicate feature names. |
| **Data Cleaning** | Validate schema and values. Report duplicate observations instead of deleting repeated terrain records without domain evidence. |
| **Data Preprocessing** | Apply ForestFeatureEngineer and StandardScaler inside sklearn Pipelines; learned transformations are fitted within CV folds. |
| **Data Splitting** | Use reproducible stratified train/validation/test partitions; the test set is excluded from tuning and family selection. |
| **Feature Engineering** | Derive hydrology distances, aspect sine/cosine, hillshade summaries, slope/aspect interaction, road/fire ratio and categorical summaries. |
| **Feature Extraction** | Use a Nystroem RBF feature map as a scalable approximate kernel representation; PCA is an alternative representation. |
| **Feature Selection** | Compare passthrough features with VarianceThreshold + SelectKBest(f_classif). |
| **Dimensionality Reduction** | Search engineered, selected and PCA representations; Nystroem optionally maps to a tuned component count. |
| **Handling Imbalanced Data** | Search class_weight=None versus balanced; use macro F1 and balanced accuracy. No validation/test resampling is performed. |
| **Baseline Modeling** | Fit a most-frequent DummyClassifier and report validation accuracy, balanced accuracy and macro F1. |
| **Model Selection** | Tune every estimator family independently; validation macro F1 selects the winner. |
| **Model Training** | Fit on training-only samples; record sample sizes, fit time and selected parameters. |
| **Cross-Validation** | Five-fold StratifiedKFold in full mode; each fold fits its own preprocessing and preserves class proportions. |
| **Hyperparameter Optimization** | RandomizedSearchCV explores C, gamma, alpha, penalties, class weights, feature selection and kernel approximation settings. |
| **Model Evaluation** | Evaluate on an untouched test slice using accuracy, balanced accuracy, macro/weighted metrics, ROC-AUC/AP where supported and a class report. |
| **Model Validation & Robustness** | Compare CV/validation/test metrics; calculate a bootstrap interval and inspect class-specific errors and held-out permutation importance. |
| **Model Saving & Serialization** | Export the fitted Pipeline, input schema, selected family/parameters, metrics, CV trials, class report and predictions. |
| **Model Deployment** | Save a reusable bundle with model, feature_names and class_labels; reload it and verify prediction parity. No live endpoint is claimed. |
| **Model Monitoring** | Monitor schema, nulls/non-finite values, feature drift, predicted class proportions, latency and delayed-label macro F1/per-class recall. |
""")

md("""
## 1. SVM theory, estimator families and design choices

Support Vector Machines learn maximum-margin decision boundaries. C controls the penalty for margin violations. Linear kernels learn linear boundaries; RBF kernels represent non-linear relationships through similarities.

Estimator families:
1. LinearSVC — squared-hinge linear maximum-margin optimisation.
2. SGDClassifier with hinge loss — stochastic linear SVM-style optimisation.
3. SVC with a linear kernel — kernel-SVM implementation with a linear boundary.
4. SVC with an RBF kernel — exact non-linear kernel SVM, using a smaller training cap.
5. Nystroem RBF + LinearSVC — approximate RBF feature map followed by a linear margin classifier.

All models use scaling and the same domain feature engineering. Class weighting is tuned. Model-specific training caps are explicit, so this is not a same-compute benchmark.
""")

code(r"""
import os, time, platform, sys
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display
from scipy.stats import loguniform

from sklearn.datasets import fetch_covtype
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.inspection import permutation_importance
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, classification_report,
    ConfusionMatrixDisplay, f1_score, roc_auc_score,
    precision_recall_curve, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import LinearSVC, SVC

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
from src.algorithm_experiment_utils import run_supervised_variants, classification_holdout_metrics

RANDOM_STATE = 42
FAST_DEMO = os.getenv("FORESTIQ_NOTEBOOK_SMOKE", "0").strip() == "1"
if FAST_DEMO:
    os.environ.setdefault("FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS", "2")
CV_SPLITS = 2 if FAST_DEMO else 5
SEARCH_ITERATIONS = max(2, int(os.getenv("FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS", "2"))) if FAST_DEMO else 4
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
    dataset = fetch_covtype(as_frame=False)
    sample_size = min(20_000, len(dataset.data))
    sample_indices = np.random.RandomState(RANDOM_STATE).choice(
        len(dataset.data), size=sample_size, replace=False
    )
    df = pd.DataFrame(dataset.data[sample_indices], columns=dataset.feature_names)
    df["Cover_Type"] = np.asarray(dataset.target)[sample_indices]
    del dataset, sample_indices
    print("SMOKE MODE: reproducible 20,000-row sample; not a final benchmark.")
else:
    df = fetch_covtype(as_frame=True).frame.copy()

print("Dataset shape:", df.shape)
display(df.dtypes.astype(str).rename("dtype").to_frame())
display(df.head())
""")

code(r"""
# Data quality audit: surface issues before splitting or model fitting.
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
assert "Cover_Type" in df.columns, "Cover_Type target is missing."
assert df["Cover_Type"].notna().all(), "Target labels contain missing values."
assert quality_report["missing_cells"] == 0, "Unexpected missing values; document a cleaning policy."
assert quality_report["non_finite_numeric_values"] == 0, "Non-finite numeric values detected."
assert df.drop(columns=["Cover_Type"]).notna().all().all(), "Feature values contain missing cells."
print("Cleaning decision: no rows are silently removed; repeated terrain observations are reported for domain review.")
""")

code(r"""
# Compact EDA: full target distribution; descriptive plots use a reproducible sample.
class_counts = df["Cover_Type"].value_counts().sort_index()
class_summary = pd.DataFrame({
    "observations": class_counts,
    "proportion": class_counts / len(df),
})
class_summary["proportion_pct"] = 100 * class_summary["proportion"]
display(class_summary)
print(f"Majority/minority class ratio: {class_counts.max() / class_counts.min():.2f}:1")

eda_sample = df.sample(n=min(50_000, len(df)), random_state=RANDOM_STATE)
display(eda_sample.drop(columns=["Cover_Type"]).describe().T[
    ["mean", "std", "min", "50%", "max"]
].head(20))

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
class_summary["observations"].plot(kind="bar", ax=axes[0], title="Cover_Type observations")
axes[0].set(xlabel="Cover_Type", ylabel="Rows")
axes[1].bar(class_summary.index.astype(str), class_summary["proportion_pct"])
axes[1].set(title="Class proportions", xlabel="Cover_Type", ylabel="Percent of rows")
plt.tight_layout()
plt.show()

feature_to_plot = "Horizontal_Distance_To_Hydrology"
if feature_to_plot in eda_sample:
    plt.figure(figsize=(8, 4))
    sns.histplot(
        data=eda_sample, x=feature_to_plot, hue="Cover_Type",
        bins=35, element="step", stat="density", common_norm=False, legend=False,
    )
    plt.title(f"{feature_to_plot} by Cover_Type (reproducible sample)")
    plt.tight_layout()
    plt.show()
""")

md("""
## 2. Target definition, leakage prevention and data splitting

Cover_Type is the seven-class target. Elevation is deliberately excluded to stay consistent with the project's classification benchmark. Use a stratified 70/15/15 split, reserving validation and test pools separately. Model selection sees training and validation data only; the test pool is held out until final evaluation.
""")

code(r"""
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
display(y_train.value_counts().sort_index().rename("observations").to_frame())
assert set(y_train.unique()) == set(y.unique()), "A class is missing from training."
assert set(y_validation.unique()) == set(y.unique()), "A class is missing from validation."
assert set(y_test.unique()) == set(y.unique()), "A class is missing from test."
""")

code(r"""
# Majority-class baseline evaluated on validation only.
baseline_model = DummyClassifier(strategy="most_frequent")
baseline_model.fit(X_train, y_train)
baseline_prediction = baseline_model.predict(X_validation)
baseline_metrics = {
    "accuracy": float(accuracy_score(y_validation, baseline_prediction)),
    "balanced_accuracy": float(balanced_accuracy_score(y_validation, baseline_prediction)),
    "f1_macro": float(f1_score(y_validation, baseline_prediction, average="macro", zero_division=0)),
}
display(pd.DataFrame([baseline_metrics], index=["DummyClassifier validation"]))
""")

md("""
## 3. Estimator families, preprocessing and parameter spaces

Every candidate uses ForestFeatureEngineer and StandardScaler. Optional feature selection or PCA is fitted inside the Pipeline. Exact kernel SVC has a smaller explicit training cap because of its computational cost; training caps are recorded in the comparison table.
""")

code(r"""
REDUCTION_OPTIONS = [
    "passthrough",
    Pipeline([
        ("remove_constant", VarianceThreshold()),
        ("select_kbest", SelectKBest(score_func=f_classif, k=40)),
    ]),
    PCA(n_components=0.95, svd_solver="full"),
]
CLASS_WEIGHTS = [None, "balanced"]

def make_svm_pipeline(estimator, approximate_kernel=False):
    steps = [
        ("feature_engineering", ForestFeatureEngineer()),
        ("scale", StandardScaler()),
        ("reduce", "passthrough"),
    ]
    if approximate_kernel:
        steps.append(("kernel_map", Nystroem(kernel="rbf", random_state=RANDOM_STATE)))
    steps.append(("model", estimator))
    return Pipeline(steps)

SAMPLE_LINEAR = min(35_000, len(X_train))
SAMPLE_STOCHASTIC = min(50_000, len(X_train))
SAMPLE_EXACT_KERNEL = min(2_500, len(X_train))
SAMPLE_NYSTROEM = min(25_000, len(X_train))

specifications = [
    {
        "name": "Linear SVM — LinearSVC / Squared Hinge",
        "estimator": make_svm_pipeline(LinearSVC(
            loss="squared_hinge", dual="auto", max_iter=12_000,
            tol=1e-3, random_state=RANDOM_STATE,
        )),
        "parameters": {
            "reduce": REDUCTION_OPTIONS,
            "model__C": loguniform(1e-2, 1e2),
            "model__class_weight": CLASS_WEIGHTS,
        },
        "sample_size": SAMPLE_LINEAR, "n_iter": 4,
    },
    {
        "name": "Linear SVM — SGDClassifier / Hinge",
        "estimator": make_svm_pipeline(SGDClassifier(
            loss="hinge", max_iter=4_000, tol=1e-3, early_stopping=True,
            n_iter_no_change=5, random_state=RANDOM_STATE,
        )),
        "parameters": {
            "reduce": REDUCTION_OPTIONS,
            "model__alpha": loguniform(1e-6, 1e-3),
            "model__penalty": ["l2", "elasticnet"],
            "model__l1_ratio": [0.15, 0.50, 0.85],
            "model__class_weight": CLASS_WEIGHTS,
        },
        "sample_size": SAMPLE_STOCHASTIC, "n_iter": 4,
    },
    {
        "name": "Kernel SVM — SVC / Linear Kernel",
        "estimator": make_svm_pipeline(SVC(kernel="linear", cache_size=750, decision_function_shape="ovr")),
        "parameters": {
            "reduce": REDUCTION_OPTIONS,
            "model__C": loguniform(1e-2, 1e2),
            "model__class_weight": CLASS_WEIGHTS,
        },
        "sample_size": SAMPLE_EXACT_KERNEL, "n_iter": 4,
    },
    {
        "name": "Kernel SVM — SVC / RBF Kernel",
        "estimator": make_svm_pipeline(SVC(kernel="rbf", cache_size=750, decision_function_shape="ovr")),
        "parameters": {
            "reduce": REDUCTION_OPTIONS,
            "model__C": loguniform(1e-1, 1e2),
            "model__gamma": ["scale", "auto"],
            "model__class_weight": CLASS_WEIGHTS,
        },
        "sample_size": SAMPLE_EXACT_KERNEL, "n_iter": 4,
    },
    {
        "name": "Approximate Kernel SVM — Nystroem RBF + LinearSVC",
        "estimator": make_svm_pipeline(LinearSVC(
            loss="squared_hinge", dual="auto", max_iter=12_000,
            tol=1e-3, random_state=RANDOM_STATE,
        ), approximate_kernel=True),
        "parameters": {
            "reduce": REDUCTION_OPTIONS,
            "kernel_map__n_components": [100, 200, 300],
            "kernel_map__gamma": loguniform(1e-3, 1.0),
            "model__C": loguniform(1e-2, 1e2),
            "model__class_weight": CLASS_WEIGHTS,
        },
        "sample_size": SAMPLE_NYSTROEM, "n_iter": 4,
    },
]
for spec in specifications:
    print(f"{spec['name']} | cap={spec['sample_size']:,} | full draws={spec['n_iter']}")
print("Class-weight candidates:", CLASS_WEIGHTS)
""")

md("""
## 4. Stratified cross-validation and hyperparameter optimisation

Each family receives an independent RandomizedSearchCV over its own parameter space. Full mode uses five-fold StratifiedKFold and four configurations per family. Smoke mode reduces data and fold count but still tests at least two configurations per family. Validation macro F1 selects the winner; the test set does not enter this function.
""")

code(r"""
family_summary, cv_trials, fitted_families, selected_variant, best_model = run_supervised_variants(
    X_train, y_train, X_validation, y_validation, specifications,
    task="classification", scoring="f1_macro",
    cv_splits=CV_SPLITS, n_iter=SEARCH_ITERATIONS,
    n_jobs=1 if FAST_DEMO else 2, random_state=RANDOM_STATE,
)
display(family_summary)
display(cv_trials.sort_values(["variant", "rank_test_score"]).head(80))
print("Selected family:", selected_variant)
print(best_model)
print("Executed parameter trials:", len(cv_trials))
if FAST_DEMO:
    assert len(cv_trials) >= len(specifications) * SEARCH_ITERATIONS, (
        "Smoke mode must run at least two parameter configurations per family."
    )
""")

md("""
## 5. Final held-out evaluation, robustness and model export

Evaluate the chosen estimator only now on the held-out test slice (10,000 rows in full mode; 500 in smoke mode). Report class-balanced and weighted metrics. A fixed-label bootstrap interval provides a descriptive uncertainty estimate for test macro F1; it does not replace independent external validation.
""")

code(r"""
started = time.perf_counter()
test_metrics, test_prediction, score_matrix, class_labels = classification_holdout_metrics(
    best_model, X_test, y_test
)
prediction_seconds = time.perf_counter() - started
test_metrics.pop("ranking_metrics_note", None)
test_metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_test, test_prediction))
test_metrics["f1_weighted"] = float(f1_score(
    y_test, test_prediction, average="weighted", zero_division=0
))

# SVM decision_function values are margins, not calibrated probabilities.
# Compute one-vs-rest ranking metrics per class instead of multiclass probability AUC.
if score_matrix is not None and np.asarray(score_matrix).ndim == 2:
    y_binary_scores = label_binarize(y_test, classes=class_labels)
    if score_matrix.shape == y_binary_scores.shape:
        per_class_auc = [
            roc_auc_score(y_binary_scores[:, i], score_matrix[:, i])
            for i in range(len(class_labels))
        ]
        per_class_ap = [
            average_precision_score(y_binary_scores[:, i], score_matrix[:, i])
            for i in range(len(class_labels))
        ]
        test_metrics["roc_auc_ovr_macro"] = float(np.mean(per_class_auc))
        test_metrics["average_precision_macro"] = float(np.mean(per_class_ap))

selected_row = family_summary.loc[family_summary["variant"] == selected_variant].iloc[0]
rng = np.random.default_rng(RANDOM_STATE)
y_test_array = y_test.to_numpy()
prediction_array = np.asarray(test_prediction)
bootstrap_f1 = []
for _ in range(100):
    indices = rng.integers(0, len(y_test_array), size=len(y_test_array))
    bootstrap_f1.append(f1_score(
        y_test_array[indices], prediction_array[indices],
        labels=class_labels, average="macro", zero_division=0,
    ))
bootstrap_ci = np.quantile(bootstrap_f1, [0.025, 0.975])

metrics = {
    "algorithm": "Support Vector Machines",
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
    "tuning_seconds_all_families": float(family_summary["tuning_seconds"].sum()),
    "selected_family_tuning_seconds": float(selected_row["tuning_seconds"]),
    "prediction_seconds": float(prediction_seconds),
    "test_f1_macro_bootstrap_ci_low": float(bootstrap_ci[0]),
    "test_f1_macro_bootstrap_ci_high": float(bootstrap_ci[1]),
    "best_params": str(selected_row["best_params"]),
    **test_metrics,
}
display(pd.DataFrame([metrics]).T.rename(columns={0: "value"}))
print(classification_report(y_test, test_prediction, zero_division=0))

class_report = pd.DataFrame(classification_report(
    y_test, test_prediction, output_dict=True, zero_division=0
)).T
class_report.to_csv(METRICS_DIR / "svm_class_report.csv")
family_summary.to_csv(METRICS_DIR / "svm_variants.csv", index=False)
cv_trials.to_csv(METRICS_DIR / "svm_cv_trials.csv", index=False)
pd.DataFrame([baseline_metrics]).to_csv(METRICS_DIR / "svm_baseline_metrics.csv", index=False)
pd.DataFrame([metrics]).to_csv(METRICS_DIR / "svm_metrics.csv", index=False)
pd.DataFrame({
    "actual": y_test.to_numpy(),
    "predicted": prediction_array,
    "correct": y_test.to_numpy() == prediction_array,
}).to_csv(PREDICTION_DIR / "svm_test_predictions.csv", index=False)

model_bundle = {
    "model": best_model,
    "feature_names": list(X_train.columns),
    "algorithm": "Support Vector Machines",
    "selected_variant": selected_variant,
    "best_params": str(selected_row["best_params"]),
    "class_labels": list(class_labels),
    "target": "Cover_Type",
    "metrics": metrics,
}
model_path = MODEL_DIR / "svm.joblib"
joblib.dump(model_bundle, model_path)
reloaded_bundle = joblib.load(model_path)
assert reloaded_bundle["feature_names"] == list(X_train.columns)
reloaded_prediction = reloaded_bundle["model"].predict(X_test.head(20))
np.testing.assert_array_equal(reloaded_prediction, prediction_array[:20])

print("Test macro-F1 bootstrap 95% interval:", f"[{bootstrap_ci[0]:.4f}, {bootstrap_ci[1]:.4f}]")
print("Saved and reloaded:", model_path)
print("Prediction parity: passed")
""")

md("""
## 6. Classification diagnostics and held-out feature importance

The confusion matrix is normalised by true class. One-vs-rest ROC and Precision–Recall curves are generated when the selected SVM exposes a compatible decision-score matrix. Permutation importance is computed on original input columns through the complete fitted Pipeline.
""")

code(r"""
fig, ax = plt.subplots(figsize=(8, 7))
ConfusionMatrixDisplay.from_predictions(
    y_test, test_prediction, normalize="true",
    xticks_rotation="vertical", values_format=".2f",
    cmap="Blues", ax=ax,
)
ax.set_title(f"{selected_variant} — normalised confusion matrix")
plt.tight_layout()
plt.show()

if score_matrix is not None and np.asarray(score_matrix).ndim == 2:
    y_binary = label_binarize(y_test, classes=class_labels)
    if score_matrix.shape[1] == y_binary.shape[1]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for index, label in enumerate(class_labels):
            fpr, tpr, _ = roc_curve(y_binary[:, index], score_matrix[:, index])
            precision, recall, _ = precision_recall_curve(y_binary[:, index], score_matrix[:, index])
            axes[0].plot(fpr, tpr, label=f"Class {label}")
            axes[1].plot(recall, precision, label=f"Class {label}")
        axes[0].plot([0, 1], [0, 1], "--", color="gray")
        axes[0].set(title="One-vs-Rest ROC", xlabel="False Positive Rate", ylabel="True Positive Rate")
        axes[1].set(title="One-vs-Rest Precision–Recall", xlabel="Recall", ylabel="Precision")
        axes[0].legend(fontsize=8)
        axes[1].legend(fontsize=8)
        plt.tight_layout()
        plt.show()
    else:
        print("ROC/PR plot skipped: score matrix is not class-aligned.")
else:
    print("ROC/PR plot skipped: decision scores are unavailable.")

importance_rows = min(300 if FAST_DEMO else 1_500, len(X_test))
X_importance = X_test.sample(n=importance_rows, random_state=RANDOM_STATE)
y_importance = y_test.loc[X_importance.index]
importance = permutation_importance(
    best_model, X_importance, y_importance,
    scoring="f1_macro", n_repeats=2 if FAST_DEMO else 3,
    random_state=RANDOM_STATE, n_jobs=1 if FAST_DEMO else 2,
)
importance_table = pd.DataFrame({
    "feature": X_test.columns,
    "permutation_importance_mean": importance.importances_mean,
    "permutation_importance_std": importance.importances_std,
}).sort_values("permutation_importance_mean", ascending=False)
importance_table.to_csv(METRICS_DIR / "svm_feature_importance.csv", index=False)
display(importance_table.head(20))

plt.figure(figsize=(9, 7))
sns.barplot(data=importance_table.head(20),
            x="permutation_importance_mean", y="feature")
plt.title(f"{selected_variant} — held-out permutation importance")
plt.xlabel("Decrease in Macro F1 after feature permutation")
plt.tight_layout()
plt.show()
""")

md("""
## 7. Interpretation, deployment hand-off and monitoring

Interpret the result using all family trials, CV macro F1, validation macro F1, held-out test macro F1, balanced accuracy, weighted F1, per-class recall and the bootstrap interval. SVM training caps differ by family, so compare scores alongside the number of training rows and elapsed time.

**Deployment hand-off:** artifacts/models/svm.joblib contains the fitted feature-engineering, scaling, optional feature-selection/reduction, optional kernel-map and SVM steps. It stores model, feature_names and class_labels. An inference consumer must validate and order the original input columns before calling the fitted model's predict method. Serialization and prediction parity are checked here; no online endpoint is deployed.

**Monitoring checklist:** monitor input schema, missing/non-finite values, numerical ranges, feature drift, predicted class proportions, prediction latency and—when true labels arrive—macro F1, balanced accuracy and per-class recall. Set thresholds from representative production baselines.

**Limitations:** exact kernel SVC uses a smaller training budget; Nystroem is an approximation. Class weights are compared but no resampling is used. Results depend on the split, sample cap, search budget and benchmark representativeness. Smoke mode verifies execution only and is not a reportable benchmark.
""")

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
for cell in nb.cells:
    if cell.cell_type == "code":
        cell.execution_count = None
        cell.outputs = []
        if not cell.source.strip():
            raise RuntimeError("An empty code cell was produced.")
nbformat.validate(nb)
nbformat.write(nb, NOTEBOOK_PATH)
print(f"Refined {NOTEBOOK_PATH.name}: {len(nb.cells)} cells, {sum(c.cell_type == 'code' for c in nb.cells)} code cells.")
