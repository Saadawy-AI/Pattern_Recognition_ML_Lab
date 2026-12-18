"""Rebuild the KNN notebook with reproducible, leakage-aware experiments."""
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "notebooks" / "04_KNN.ipynb"
cells = []

def md(source):
    cells.append(nbformat.v4.new_markdown_cell(source.strip()))

def code(source):
    cells.append(nbformat.v4.new_code_cell(source.strip()))

md("""
# 04 — K-Nearest Neighbors: Distance Metrics, Search Structures and Radius Voting

**Problem:** classify the seven UCI Forest CoverType categories using neighborhood-based learning. The notebook compares KNeighborsClassifier search structures and the related RadiusNeighborsClassifier, tunes multiple neighborhood and distance configurations, and measures predictive quality as well as inference cost.

Macro F1 is the primary selection metric because the seven classes are imbalanced. Feature engineering and learned transformations are kept inside each Pipeline and cross-validation fold. A separate validation set selects the winning family; the final test set is untouched until final evaluation.
""")

md("""
## End-to-End ML Lifecycle

| Stage | Implementation in this notebook |
|---|---|
| **Problem Definition** | Seven-class supervised classification; macro F1 selects models, while balanced accuracy, class recall, ranking metrics and inference latency provide additional context. |
| **Data Collection** | Load the official UCI Covertype benchmark through scikit-learn; use the cached dataset in full mode and a reproducible sample in smoke mode. |
| **Data Integration** | One benchmark source is already integrated. No artificial joins or duplicate source tables are introduced. |
| **Data Understanding** | Inspect dimensions, schema, feature types, predictor groups, target labels and class frequencies. |
| **Exploratory Data Analysis (EDA)** | Review class proportions, majority/minority ratio and distributions of terrain features on a reproducible sample. |
| **Data Quality Assessment** | Audit missing cells, non-finite numeric values, duplicate observations, constant columns and duplicate column names. |
| **Data Cleaning** | Validate the target and predictors; preserve repeated rows unless domain evidence identifies them as erroneous. |
| **Data Preprocessing** | Apply domain feature engineering and StandardScaler within the model Pipeline; learned transformations are fitted in CV folds. |
| **Data Splitting** | Create stratified train/validation/test partitions; the test set is not used for tuning or model-family selection. |
| **Feature Engineering** | Derive hydrology distances, aspect sine/cosine, hillshade summaries, slope/aspect interaction and terrain/categorical summaries. |
| **Feature Extraction** | PCA offers a compact representation of the engineered feature space; it is fitted inside each candidate Pipeline. |
| **Feature Selection** | Compare all engineered features with VarianceThreshold + SelectKBest(f_classif). |
| **Dimensionality Reduction** | Search the original representation, selected features and PCA with 95% retained variance. |
| **Handling Imbalanced Data** | Compare uniform and distance-weighted neighbor voting; select by macro F1 and report balanced accuracy and per-class recall. KNN has no class_weight parameter, and no validation/test resampling is used. |
| **Baseline Modeling** | Evaluate a most-frequent DummyClassifier on validation before tuning KNN candidates. |
| **Model Selection** | Tune each neighborhood/search family independently; validation macro F1 chooses the final family. |
| **Model Training** | Fit each candidate on training-only samples and record sample count, best parameters and tuning duration. |
| **Cross-Validation** | Use five-fold StratifiedKFold in full mode; each fold learns preprocessing from its own training portion. |
| **Hyperparameter Optimization** | RandomizedSearchCV searches neighbor count, distance weighting, Minkowski p, leaf size, radius and feature representation. |
| **Model Evaluation** | Use the held-out test set for accuracy, balanced accuracy, macro/weighted metrics, ROC-AUC/AP, confusion matrix and class report. |
| **Model Validation & Robustness** | Compare CV/validation/test results, bootstrap the test macro F1 and inspect errors and subset permutation importance. |
| **Model Saving & Serialization** | Export the fitted Pipeline, raw input schema, family, parameters, metrics, trials, class report and predictions; verify reload parity. |
| **Model Deployment** | Save a reusable bundle exposing model, feature_names and class_labels. The notebook verifies inference readiness but does not deploy a live endpoint. |
| **Model Monitoring** | Monitor input schema/ranges, missing values, feature drift, prediction proportions, inference latency and delayed-label macro F1/per-class recall. |
""")

md("""
## 1. KNN theory, estimator variants and practical constraints

K-Nearest Neighbors predicts from the labels of the closest stored training observations. The number of neighbors controls smoothing; uniform voting gives each neighbor equal influence, while distance weighting gives closer observations more influence. Minkowski p=1 is Manhattan distance and p=2 is Euclidean distance.

The experiment compares:
1. KNeighborsClassifier with brute-force search.
2. KNeighborsClassifier with KD Tree search.
3. KNeighborsClassifier with Ball Tree search.
4. RadiusNeighborsClassifier with a tuned distance radius.

Scaling is essential because KNN is distance-based. Feature selection and PCA can reduce noisy or redundant dimensions. KNN is a lazy learner: prediction can be slower and the serialized estimator stores its reference observations. Exact training caps and latency measurements are therefore reported alongside scores. KD/Ball tree acceleration may be less effective in high-dimensional spaces; the brute-force family remains an important reference.
""")

code(r"""
import os, time, platform, sys, warnings
os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 2)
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
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    classification_report, ConfusionMatrixDisplay, f1_score,
    precision_recall_curve, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

# Some Windows environments cannot report physical core count through loky.
# Suppress only that harmless environment-discovery warning; retain model warnings.
warnings.filterwarnings(
    "ignore", message="Could not find the number of physical cores",
    category=UserWarning,
)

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
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 2))
if FAST_DEMO:
    os.environ.setdefault("FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS", "2")
CV_SPLITS = 2 if FAST_DEMO else 5
SEARCH_ITERATIONS = max(
    2, int(os.getenv("FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS", "2"))
) if FAST_DEMO else 4
EVALUATION_ROWS = 500 if FAST_DEMO else 2_500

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
    print("SMOKE MODE: reproducible 20,000-row sample; execution check only.")
else:
    df = fetch_covtype(as_frame=True).frame.copy()

print("Dataset shape:", df.shape)
display(df.dtypes.astype(str).rename("dtype").to_frame())
display(df.head())
""")

code(r"""
# Data quality audit: surface issues before cleaning or model fitting.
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
assert quality_report["missing_cells"] == 0, "Unexpected missing values; define a cleaning policy."
assert quality_report["non_finite_numeric_values"] == 0, "Non-finite numeric values detected."
assert df.drop(columns=["Cover_Type"]).notna().all().all(), "Feature values contain missing cells."

print(
    "Cleaning decision: no rows are silently removed. Repeated terrain observations "
    "are reported rather than assumed to be invalid."
)
""")

code(r"""
# Compact EDA: full class balance and sampled numeric feature summaries.
class_counts = df["Cover_Type"].value_counts().sort_index()
class_summary = pd.DataFrame({
    "observations": class_counts,
    "proportion": class_counts / len(df),
})
class_summary["proportion_pct"] = 100 * class_summary["proportion"]
display(class_summary)
imbalance_ratio = float(class_counts.max() / class_counts.min())
print(f"Majority/minority class ratio: {imbalance_ratio:.2f}:1")

eda_sample = df.sample(n=min(50_000, len(df)), random_state=RANDOM_STATE)
display(
    eda_sample.drop(columns=["Cover_Type"]).describe().T[
        ["mean", "std", "min", "50%", "max"]
    ].head(20)
)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
class_summary["observations"].plot(
    kind="bar", ax=axes[0], title="Cover_Type observations"
)
axes[0].set(xlabel="Cover_Type", ylabel="Rows")
axes[1].bar(class_summary.index.astype(str), class_summary["proportion_pct"])
axes[1].set(title="Class proportions", xlabel="Cover_Type", ylabel="Percent of rows")
plt.tight_layout()
plt.show()

for feature in ("Horizontal_Distance_To_Hydrology", "Slope"):
    if feature in eda_sample.columns:
        plt.figure(figsize=(8, 4))
        sns.histplot(
            data=eda_sample, x=feature, hue="Cover_Type",
            bins=35, element="step", stat="density",
            common_norm=False, legend=False,
        )
        plt.title(f"{feature} distribution by Cover_Type (sample)")
        plt.tight_layout()
        plt.show()
""")

md("""
## 2. Target, leakage prevention and reproducible split

Cover_Type is the seven-class target. Elevation is deliberately excluded from classification predictors to keep this experiment consistent with the project's existing classification benchmark. The data is split stratified into training, validation and test pools. The model-selection helper receives only training and validation data; the test sample remains isolated until all choices are fixed.
""")

code(r"""
X = df.drop(columns=["Cover_Type", "Elevation"], errors="ignore")
y = df["Cover_Type"].astype(int)

X_train, X_temporary, y_train, y_temporary = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
)
X_validation_pool, X_test_pool, y_validation_pool, y_test_pool = train_test_split(
    X_temporary, y_temporary, test_size=0.50,
    random_state=RANDOM_STATE, stratify=y_temporary,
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

assert set(y_train.unique()) == set(y.unique()), "A target class is missing from training."
assert set(y_validation.unique()) == set(y.unique()), "A target class is missing from validation."
assert set(y_test.unique()) == set(y.unique()), "A target class is missing from test."
""")

code(r"""
# Majority-class baseline on validation data.
baseline_model = DummyClassifier(strategy="most_frequent")
baseline_model.fit(X_train, y_train)
baseline_prediction = baseline_model.predict(X_validation)
baseline_metrics = {
    "accuracy": float(accuracy_score(y_validation, baseline_prediction)),
    "balanced_accuracy": float(balanced_accuracy_score(y_validation, baseline_prediction)),
    "f1_macro": float(f1_score(
        y_validation, baseline_prediction, average="macro", zero_division=0
    )),
}
display(pd.DataFrame([baseline_metrics], index=["DummyClassifier validation"]))
""")

md("""
## 3. Neighborhood estimator families and parameter spaces

All estimator families receive the same raw predictor schema, domain feature engineering and scaling. The optional selection and PCA steps are fitted inside each CV fold. KNN keeps a bounded training reference set because the dataset is large and prediction cost grows with reference-set size. RadiusNeighbors uses an explicit outlier policy so a query with no observations inside its radius can still receive a defined prediction.
""")

code(r"""
OUTLIER_CLASS = int(y_train.value_counts().idxmax())
print("RadiusNeighbors no-neighbor fallback class:", OUTLIER_CLASS)

REDUCTION_OPTIONS = [
    "passthrough",
    Pipeline([
        ("remove_constant", VarianceThreshold()),
        ("select_kbest", SelectKBest(score_func=f_classif, k=30)),
    ]),
    PCA(n_components=0.95, svd_solver="full"),
]

def make_neighbor_pipeline(estimator):
    return Pipeline([
        ("feature_engineering", ForestFeatureEngineer()),
        ("scale", StandardScaler()),
        ("reduce", "passthrough"),
        ("model", estimator),
    ])

SAMPLE_KNN = min(7_000, len(X_train))
SAMPLE_RADIUS = min(4_500, len(X_train))
NEIGHBOR_COUNTS = [3, 5, 7, 11, 15, 21]
VOTING_WEIGHTS = ["uniform", "distance"]

specifications = [
    {
        "name": "KNeighbors — Brute Force",
        "estimator": make_neighbor_pipeline(KNeighborsClassifier(
            algorithm="brute", n_jobs=1,
        )),
        "parameters": {
            "reduce": REDUCTION_OPTIONS,
            "model__n_neighbors": NEIGHBOR_COUNTS,
            "model__weights": VOTING_WEIGHTS,
            "model__p": [1, 2],
        },
        "sample_size": SAMPLE_KNN, "n_iter": 4,
    },
    {
        "name": "KNeighbors — KD Tree",
        "estimator": make_neighbor_pipeline(KNeighborsClassifier(
            algorithm="kd_tree", n_jobs=1,
        )),
        "parameters": {
            "reduce": REDUCTION_OPTIONS,
            "model__n_neighbors": NEIGHBOR_COUNTS,
            "model__weights": VOTING_WEIGHTS,
            "model__p": [1, 2],
            "model__leaf_size": [20, 30, 40, 60],
        },
        "sample_size": SAMPLE_KNN, "n_iter": 4,
    },
    {
        "name": "KNeighbors — Ball Tree",
        "estimator": make_neighbor_pipeline(KNeighborsClassifier(
            algorithm="ball_tree", n_jobs=1,
        )),
        "parameters": {
            "reduce": REDUCTION_OPTIONS,
            "model__n_neighbors": NEIGHBOR_COUNTS,
            "model__weights": VOTING_WEIGHTS,
            "model__p": [1, 2],
            "model__leaf_size": [20, 30, 40, 60],
        },
        "sample_size": SAMPLE_KNN, "n_iter": 4,
    },
    {
        "name": "RadiusNeighbors — Brute Force",
        "estimator": make_neighbor_pipeline(RadiusNeighborsClassifier(
            radius=7.0, weights="distance", algorithm="brute",
            outlier_label=OUTLIER_CLASS, n_jobs=1,
        )),
        "parameters": {
            "reduce": REDUCTION_OPTIONS,
            "model__radius": [4.0, 5.5, 7.0, 8.5, 10.0],
            "model__weights": VOTING_WEIGHTS,
            "model__p": [1, 2],
        },
        "sample_size": SAMPLE_RADIUS, "n_iter": 4,
    },
]

for spec in specifications:
    print(
        f"{spec['name']} | training cap={spec['sample_size']:,} | "
        f"full-mode configurations={spec['n_iter']}"
    )
print("Neighbor-count candidates:", NEIGHBOR_COUNTS)
print("Voting-weight candidates:", VOTING_WEIGHTS)
print("Distance metrics: Manhattan (p=1) and Euclidean (p=2)")
""")

md("""
## 4. Stratified CV, hyperparameter optimisation and validation selection

Each family is tuned independently using RandomizedSearchCV with macro F1. Full mode uses five-fold StratifiedKFold and four sampled configurations per family; smoke mode reduces the training sample and uses two folds but still runs at least two configurations per family. Validation macro F1 chooses the winning family. Training caps and elapsed times are retained because KNN search structures have different computational profiles. For distance-weighted KNN, training-fold scores can approach 1.0 because each training row is its own zero-distance neighbor; do not interpret mean_train_score as an unbiased generalisation estimate. Use CV validation scores and the independent validation/test slices instead.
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
print("Executed parameter configurations:", len(cv_trials))

if FAST_DEMO:
    minimum_trials = len(specifications) * SEARCH_ITERATIONS
    assert len(cv_trials) >= minimum_trials, (
        "Smoke mode must execute at least two parameter configurations per family."
    )
""")

md("""
## 5. Final held-out evaluation, inference cost and model export

Evaluate the selected model only after all tuning and selection are complete. In full mode the held-out test slice contains up to 2,500 rows to keep KNN's distance computations bounded; smoke mode uses 500 rows. In addition to classification quality, measure batch prediction time, per-row latency and serialized artifact size because KNN stores training observations for inference.
""")

code(r"""
started = time.perf_counter()
test_metrics, test_prediction, score_matrix, class_labels = classification_holdout_metrics(
    best_model, X_test, y_test
)
prediction_seconds = time.perf_counter() - started
test_metrics.pop("ranking_metrics_note", None)
test_metrics["balanced_accuracy"] = float(
    balanced_accuracy_score(y_test, test_prediction)
)
test_metrics["f1_weighted"] = float(
    f1_score(y_test, test_prediction, average="weighted", zero_division=0)
)

# Explicit one-vs-rest ranking metrics are valid for KNN class-probability outputs.
if score_matrix is not None and np.asarray(score_matrix).ndim == 2:
    y_binary = label_binarize(y_test, classes=class_labels)
    if score_matrix.shape == y_binary.shape:
        test_metrics["roc_auc_ovr_macro"] = float(np.mean([
            roc_auc_score(y_binary[:, i], score_matrix[:, i])
            for i in range(len(class_labels))
        ]))
        test_metrics["average_precision_macro"] = float(np.mean([
            average_precision_score(y_binary[:, i], score_matrix[:, i])
            for i in range(len(class_labels))
        ]))

selected_row = family_summary.loc[
    family_summary["variant"] == selected_variant
].iloc[0]

# Fixed-label bootstrap interval is descriptive uncertainty, not another tuning set.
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
    "algorithm": "K-Nearest Neighbors",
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
    "prediction_ms_per_row": float(1000 * prediction_seconds / max(1, len(X_test))),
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
class_report.to_csv(METRICS_DIR / "knn_class_report.csv")
family_summary.to_csv(METRICS_DIR / "knn_variants.csv", index=False)
cv_trials.to_csv(METRICS_DIR / "knn_cv_trials.csv", index=False)
pd.DataFrame([baseline_metrics]).to_csv(
    METRICS_DIR / "knn_baseline_metrics.csv", index=False
)
pd.DataFrame({
    "actual": y_test.to_numpy(),
    "predicted": prediction_array,
    "correct": y_test.to_numpy() == prediction_array,
}).to_csv(PREDICTION_DIR / "knn_test_predictions.csv", index=False)

# Save the exact raw schema expected by the fitted Pipeline.
model_bundle = {
    "model": best_model,
    "feature_names": list(X_train.columns),
    "algorithm": "K-Nearest Neighbors",
    "selected_variant": selected_variant,
    "best_params": str(selected_row["best_params"]),
    "class_labels": list(class_labels),
    "target": "Cover_Type",
    "metrics": metrics,
}
model_path = MODEL_DIR / "knn.joblib"
joblib.dump(model_bundle, model_path)
artifact_size_mb = model_path.stat().st_size / (1024 ** 2)
metrics["artifact_size_mb"] = float(artifact_size_mb)
model_bundle["metrics"] = metrics
joblib.dump(model_bundle, model_path)

# Reload and verify inference parity on a fixed sample.
reloaded_bundle = joblib.load(model_path)
assert reloaded_bundle["feature_names"] == list(X_train.columns)
reloaded_prediction = reloaded_bundle["model"].predict(X_test.head(20))
np.testing.assert_array_equal(reloaded_prediction, prediction_array[:20])

pd.DataFrame([metrics]).to_csv(METRICS_DIR / "knn_metrics.csv", index=False)
print("Test macro-F1 bootstrap 95% interval:", f"[{bootstrap_ci[0]:.4f}, {bootstrap_ci[1]:.4f}]")
print(f"Serialized model size: {artifact_size_mb:.3f} MB")
print("Saved and reloaded:", model_path)
print("Prediction parity: passed")
""")

md("""
## 6. Classification diagnostics and feature relevance

The confusion matrix is normalised by true class. One-vs-rest ROC and Precision–Recall curves use the KNN probability outputs. Permutation importance is calculated on a small, deterministic subset because repeatedly querying a stored-neighbor model can be expensive; treat it as a local diagnostic rather than a definitive global explanation.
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
    if score_matrix.shape == y_binary.shape:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for index, label in enumerate(class_labels):
            fpr, tpr, _ = roc_curve(y_binary[:, index], score_matrix[:, index])
            precision, recall, _ = precision_recall_curve(
                y_binary[:, index], score_matrix[:, index]
            )
            axes[0].plot(fpr, tpr, label=f"Class {label}")
            axes[1].plot(recall, precision, label=f"Class {label}")
        axes[0].plot([0, 1], [0, 1], "--", color="gray")
        axes[0].set(
            title="One-vs-Rest ROC",
            xlabel="False Positive Rate",
            ylabel="True Positive Rate",
        )
        axes[1].set(
            title="One-vs-Rest Precision–Recall",
            xlabel="Recall",
            ylabel="Precision",
        )
        axes[0].legend(fontsize=8)
        axes[1].legend(fontsize=8)
        plt.tight_layout()
        plt.show()

# Small deterministic permutation subset limits the cost of repeated KNN inference.
importance_rows = min(100 if FAST_DEMO else 150, len(X_test))
X_importance = X_test.sample(n=importance_rows, random_state=RANDOM_STATE)
y_importance = y_test.loc[X_importance.index]
importance = permutation_importance(
    best_model, X_importance, y_importance,
    scoring="f1_macro", n_repeats=1,
    random_state=RANDOM_STATE, n_jobs=1,
)
importance_table = pd.DataFrame({
    "feature": X_test.columns,
    "permutation_importance_mean": importance.importances_mean,
    "permutation_importance_std": importance.importances_std,
}).sort_values("permutation_importance_mean", ascending=False)
importance_table.to_csv(METRICS_DIR / "knn_feature_importance.csv", index=False)
display(importance_table.head(20))

plt.figure(figsize=(9, 7))
sns.barplot(
    data=importance_table.head(20),
    x="permutation_importance_mean",
    y="feature",
)
plt.title(f"{selected_variant} — subset permutation importance")
plt.xlabel("Decrease in Macro F1 after feature permutation")
plt.tight_layout()
plt.show()
""")

md("""
## 7. Interpretation, deployment hand-off and monitoring

Interpret CV, validation and test macro F1 together with balanced accuracy, weighted F1, per-class recall, ranking metrics, inference latency and model size. A high accuracy score alone can hide weak predictions for uncommon forest-cover types. The family table also reports the different training caps, so quality and runtime should be considered together.

**Deployment hand-off:** artifacts/models/knn.joblib stores the fitted Pipeline and original input schema. Its bundle exposes model, feature_names and class_labels. Validate and order input columns before calling the fitted model's predict or predict_proba method. Serialization and prediction parity are checked here; no live endpoint is deployed.

**Monitoring checklist:** monitor input schema, missing/non-finite values, feature ranges/drift, predicted class proportions, batch and per-row latency, model artifact size and—when true labels arrive—macro F1, balanced accuracy and per-class recall. KNN reference-set growth can increase latency and storage requirements, so track training-row counts and retrain/rebuild the reference set on a controlled cadence.

**Limitations:** KNN performance depends on scaling, distance concentration, feature representation, training sample size and the chosen neighborhood settings. Tree search structures may lose their advantage in high dimensions. RadiusNeighbors requires an explicit policy for observations with no neighbors inside the radius. Smoke mode is an execution test only, not a reportable benchmark.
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
