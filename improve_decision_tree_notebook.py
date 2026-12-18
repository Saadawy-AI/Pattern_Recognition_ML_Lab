"""Rebuild the Decision Tree notebook with reproducible, leakage-aware comparisons."""
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "notebooks" / "06_Decision_Tree.ipynb"
cells = []

def md(source):
    cells.append(nbformat.v4.new_markdown_cell(source.strip()))

def code(source):
    cells.append(nbformat.v4.new_code_cell(source.strip()))

md("""
# 06 — Decision Trees: CART, Extra Trees and Cost-Complexity Pruning

**Problem:** classify the seven UCI Forest CoverType categories from terrain and wilderness predictors. This notebook compares CART with the highly randomized ExtraTree learner and studies how split criteria, tree complexity, feature subsets, class weighting and pruning affect generalisation.

Macro F1 is the primary selection metric for the imbalanced seven-class target. Trees do not require feature standardisation. Domain feature engineering, optional feature selection and optional PCA remain inside sklearn Pipelines so transformations are learned within each CV fold. A separate validation set selects the final family; the test set is held back until all decisions are fixed.
""")

md("""
## End-to-End ML Lifecycle

| Stage | Implementation in this notebook |
|---|---|
| **Problem Definition** | Seven-class classification; macro F1 selects models, with balanced accuracy, weighted F1, per-class recall, ROC-AUC/AP and tree complexity as supporting measures. |
| **Data Collection** | Load the UCI Covertype benchmark using scikit-learn; smoke mode uses a deterministic 20,000-row sample and full mode uses all available rows. |
| **Data Integration** | One already-integrated benchmark is used. No artificial joins or synthetic source records are introduced. |
| **Data Understanding** | Inspect dataset dimensions, schema, dtypes, target labels, terrain predictor groups and class counts. |
| **Exploratory Data Analysis (EDA)** | Analyse class proportions/imbalance ratio and sampled terrain distributions and summary statistics. |
| **Data Quality Assessment** | Audit missing cells, non-finite values, duplicate rows, constant columns and duplicate feature names. |
| **Data Cleaning** | Validate schema and values; preserve repeated terrain measurements unless domain evidence identifies invalid records. |
| **Data Preprocessing** | Apply the domain feature engineer and optional selection/reduction inside each candidate Pipeline; tree splits do not require standard scaling. |
| **Data Splitting** | Use reproducible stratified train/validation/test pools; test rows are isolated from all tuning and model selection. |
| **Feature Engineering** | Derive hydrology distances, aspect sine/cosine, hillshade summaries, slope/aspect interaction and soil/wilderness indicator counts. |
| **Feature Extraction** | PCA is available as a learned representation in an optional branch; original engineered predictors remain the primary tree input. |
| **Feature Selection** | Compare all engineered features with VarianceThreshold + SelectKBest(f_classif), fitted inside CV. |
| **Dimensionality Reduction** | Search original, selected and standardised-PCA representations. PCA scaling is local to its branch; it is not applied to raw tree splits. |
| **Handling Imbalanced Data** | Tune class_weight=None versus balanced; assess macro F1, balanced accuracy and per-class recall. No validation/test resampling is performed. |
| **Baseline Modeling** | Evaluate a most-frequent DummyClassifier on validation before tuning decision-tree families. |
| **Model Selection** | Tune CART and ExtraTree independently; separate validation macro F1 selects the winning family. |
| **Model Training** | Train candidates on bounded training-only samples; record training rows, tuning time and final tree complexity. |
| **Cross-Validation** | Five-fold StratifiedKFold in full mode; each fold fits its own feature engineering, selection and PCA. |
| **Hyperparameter Optimization** | RandomizedSearchCV searches split criterion, splitter, max depth/features, minimum split/leaf sizes, class weights and cost-complexity ccp_alpha. |
| **Model Evaluation** | Evaluate once on an untouched test slice with accuracy, balanced accuracy, macro/weighted metrics, ROC-AUC/AP, confusion matrix and class report. |
| **Model Validation & Robustness** | Compare CV/validation/test scores, bootstrap test macro F1, inspect class-specific errors and compute held-out permutation importance. |
| **Model Saving & Serialization** | Export the fitted Pipeline, raw input schema, selected family/parameters, metrics, all CV trials, class report and predictions; reload and verify prediction parity. |
| **Model Deployment** | Save an inference-ready bundle exposing model, feature_names and class_labels. No live endpoint is claimed. |
| **Model Monitoring** | Monitor schema, missing/non-finite values, feature drift, predicted class proportions, prediction latency, tree complexity and delayed-label macro F1/per-class recall. |
""")

md("""
## 1. Decision Tree theory and estimator variants

A decision tree recursively selects feature/threshold splits that reduce class impurity. CART commonly chooses Gini impurity, entropy or log-loss. max_depth, min_samples_split and min_samples_leaf control model complexity; ccp_alpha applies cost-complexity pruning by penalising additional leaves.

The experiment compares two distinct single-tree learners:

1. **CART DecisionTreeClassifier:** searches the strongest split at each node (best) or samples candidate splits (random); tuned criteria include Gini, entropy and log-loss.
2. **ExtraTreeClassifier:** an extremely randomized single decision tree that randomises split thresholds more aggressively than conventional CART.

Both learn non-linear boundaries and feature interactions without requiring scaling. They can overfit when trees become too deep or leaves too small. class_weight=balanced provides a training-only cost-sensitive alternative for the minority cover types.

Feature selection and PCA are optional representation experiments, not requirements for trees. PCA's branch includes scaling because principal components are sensitive to feature magnitude; the untransformed tree path is deliberately left unscaled for interpretability.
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier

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
if FAST_DEMO:
    os.environ.setdefault("FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS", "2")
CV_SPLITS = 2 if FAST_DEMO else 5
SEARCH_ITERATIONS = max(
    2, int(os.getenv("FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS", "2"))
) if FAST_DEMO else 6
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
    print("SMOKE MODE: deterministic 20,000-row sample; execution check only.")
else:
    df = fetch_covtype(as_frame=True).frame.copy()

print("Dataset shape:", df.shape)
display(df.dtypes.astype(str).rename("dtype").to_frame())
display(df.head())
""")

code(r"""
# Data quality audit: check schema and values before cleaning or model fitting.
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
    "Cleaning decision: preserve repeated terrain observations; do not delete duplicates "
    "without domain evidence. Invalid schema or non-finite values fail explicitly."
)
""")

code(r"""
# Compact EDA: full target distribution with reproducible feature summaries.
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
class_summary["observations"].plot(kind="bar", ax=axes[0], title="Cover_Type observations")
axes[0].set(xlabel="Cover_Type", ylabel="Rows")
axes[1].bar(class_summary.index.astype(str), class_summary["proportion_pct"])
axes[1].set(title="Class proportions", xlabel="Cover_Type", ylabel="Percent of rows")
plt.tight_layout()
plt.show()

for feature in ("Elevation", "Horizontal_Distance_To_Hydrology", "Slope"):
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
## 2. Target definition, leakage prevention and stratified split

Cover_Type is the seven-class target. Elevation is deliberately excluded from predictor columns to keep this experiment consistent with the project's established classification benchmark. A stratified 70/15/15 split produces training, validation and test pools. Search and family selection use training and validation only; the test slice remains untouched until final evaluation.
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

class_labels = np.sort(y.unique())
print("Training pool:", X_train.shape)
print("Validation pool/slice:", X_validation_pool.shape, X_validation.shape)
print("Untouched test pool/slice:", X_test_pool.shape, X_test.shape)
print("Class labels:", class_labels.tolist())
display(y_train.value_counts().sort_index().rename("observations").to_frame())

assert set(y_train.unique()) == set(class_labels), "A target class is missing from training."
assert set(y_validation.unique()) == set(class_labels), "A target class is missing from validation."
assert set(y_test.unique()) == set(class_labels), "A target class is missing from test."
""")

code(r"""
# Baseline: most-frequent class on the validation sample.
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
## 3. Tree pipelines, feature representations and parameter spaces

All candidate pipelines begin with the same domain-specific ForestFeatureEngineer. Tree-based splits do not need standardisation. The reduction step compares:
- **Passthrough:** all engineered predictors.
- **Feature selection:** remove constant columns, then select the strongest 30 features.
- **PCA branch:** standardise and retain 95% explained variance before fitting the tree.

The PCA branch is an explicit experimental comparison, not the default tree representation. CART and ExtraTree tune depth, leaf/split constraints, split criterion, feature subsampling, class weighting and cost-complexity pruning.
""")

code(r"""
REDUCTION_OPTIONS = [
    "passthrough",
    Pipeline([
        ("remove_constant", VarianceThreshold()),
        ("select_kbest", SelectKBest(score_func=f_classif, k=30)),
    ]),
    Pipeline([
        ("scale_for_pca", StandardScaler()),
        ("pca", PCA(n_components=0.95, svd_solver="full")),
    ]),
]
FEATURE_OPTIONS = [None, "sqrt", "log2"]
CLASS_WEIGHTS = [None, "balanced"]
SAMPLE_ROWS = min(120_000, len(X_train))

def make_tree_pipeline(estimator):
    return Pipeline([
        ("feature_engineering", ForestFeatureEngineer()),
        ("reduce", "passthrough"),
        ("model", estimator),
    ])

TREE_COMMON_SPACE = {
    "reduce": REDUCTION_OPTIONS,
    "model__criterion": ["gini", "entropy", "log_loss"],
    "model__max_depth": [None, 8, 12, 20, 30, 45, 60],
    "model__min_samples_split": [2, 5, 10, 20, 40],
    "model__min_samples_leaf": [1, 2, 5, 10, 20],
    "model__max_features": FEATURE_OPTIONS,
    "model__class_weight": CLASS_WEIGHTS,
    "model__ccp_alpha": [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
}

specifications = [
    {
        "name": "CART Decision Tree",
        "estimator": make_tree_pipeline(
            DecisionTreeClassifier(random_state=RANDOM_STATE)
        ),
        "parameters": {
            **TREE_COMMON_SPACE,
            "model__splitter": ["best", "random"],
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 6,
    },
    {
        "name": "Extremely Randomized Tree",
        "estimator": make_tree_pipeline(
            ExtraTreeClassifier(random_state=RANDOM_STATE)
        ),
        "parameters": {
            **TREE_COMMON_SPACE,
            "model__splitter": ["random"],
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 6,
    },
]

for spec in specifications:
    print(
        f"{spec['name']} | training cap={spec['sample_size']:,} | "
        f"full-mode configurations={spec['n_iter']}"
    )
print("Split criteria: gini / entropy / log_loss")
print("Pruning search: ccp_alpha in [0, 1e-2]")
print("Class-weight candidates:", CLASS_WEIGHTS)
""")

md("""
## 4. Stratified cross-validation and hyperparameter optimisation

Each tree family receives its own RandomizedSearchCV. Full mode uses five-fold StratifiedKFold with six configurations per family; smoke mode reduces the training sample and uses two folds but retains at least two configurations per family. CV macro F1 ranks configurations within each family; a separate validation macro F1 selects CART versus ExtraTree. The test slice is not part of either decision.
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
## 5. Final held-out evaluation, tree complexity and model export

Evaluate the winning model only after all tuning and family selection are complete. Full mode uses up to 10,000 held-out test rows; smoke mode uses 500. In addition to predictive metrics, report the selected tree's depth and leaf count: a similar score from a smaller tree may be preferable for interpretability, memory and inference simplicity.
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
selected_tree = best_model.named_steps["model"]
tree_depth = int(selected_tree.get_depth())
tree_leaves = int(selected_tree.get_n_leaves())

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
    "algorithm": "Decision Trees",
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
    "tree_depth": tree_depth,
    "tree_leaf_count": tree_leaves,
    "tree_node_count": int(selected_tree.tree_.node_count),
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
class_report.to_csv(METRICS_DIR / "decision_tree_class_report.csv")
family_summary.to_csv(METRICS_DIR / "decision_tree_variants.csv", index=False)
cv_trials.to_csv(METRICS_DIR / "decision_tree_cv_trials.csv", index=False)
pd.DataFrame([baseline_metrics]).to_csv(
    METRICS_DIR / "decision_tree_baseline_metrics.csv", index=False
)
pd.DataFrame({
    "actual": y_test.to_numpy(),
    "predicted": prediction_array,
    "correct": y_test.to_numpy() == prediction_array,
}).to_csv(PREDICTION_DIR / "decision_tree_test_predictions.csv", index=False)

model_bundle = {
    "model": best_model,
    "feature_names": list(X_train.columns),
    "algorithm": "Decision Trees",
    "selected_variant": selected_variant,
    "best_params": str(selected_row["best_params"]),
    "class_labels": list(class_labels),
    "target": "Cover_Type",
    "metrics": metrics,
}
model_path = MODEL_DIR / "decision_tree.joblib"
joblib.dump(model_bundle, model_path)
artifact_size_mb = model_path.stat().st_size / (1024 ** 2)
metrics["artifact_size_mb"] = float(artifact_size_mb)
model_bundle["metrics"] = metrics
joblib.dump(model_bundle, model_path)

reloaded_bundle = joblib.load(model_path)
assert reloaded_bundle["feature_names"] == list(X_train.columns)
reloaded_prediction = reloaded_bundle["model"].predict(X_test.head(20))
np.testing.assert_array_equal(reloaded_prediction, prediction_array[:20])

pd.DataFrame([metrics]).to_csv(METRICS_DIR / "decision_tree_metrics.csv", index=False)
print("Test macro-F1 bootstrap 95% interval:", f"[{bootstrap_ci[0]:.4f}, {bootstrap_ci[1]:.4f}]")
print(f"Serialized model size: {artifact_size_mb:.3f} MB")
print(f"Selected tree: depth={tree_depth}, leaves={tree_leaves}, nodes={selected_tree.tree_.node_count}")
print("Saved and reloaded:", model_path)
print("Prediction parity: passed")
""")

md("""
## 6. Classification diagnostics and held-out feature importance

The confusion matrix is normalised by true class. One-vs-rest ROC and Precision–Recall curves use the selected tree's class probabilities. Permutation importance is computed on original input features through the entire fitted Pipeline; it therefore includes the effects of feature engineering and optional selection/PCA.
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

importance_rows = min(150 if FAST_DEMO else 500, len(X_test))
X_importance = X_test.sample(n=importance_rows, random_state=RANDOM_STATE)
y_importance = y_test.loc[X_importance.index]
importance = permutation_importance(
    best_model, X_importance, y_importance,
    scoring="f1_macro", n_repeats=1 if FAST_DEMO else 2,
    random_state=RANDOM_STATE, n_jobs=1 if FAST_DEMO else 2,
)
importance_table = pd.DataFrame({
    "feature": X_test.columns,
    "permutation_importance_mean": importance.importances_mean,
    "permutation_importance_std": importance.importances_std,
}).sort_values("permutation_importance_mean", ascending=False)
importance_table.to_csv(METRICS_DIR / "decision_tree_feature_importance.csv", index=False)
display(importance_table.head(20))

plt.figure(figsize=(9, 7))
sns.barplot(
    data=importance_table.head(20),
    x="permutation_importance_mean",
    y="feature",
)
plt.title(f"{selected_variant} — held-out permutation importance")
plt.xlabel("Decrease in Macro F1 after feature permutation")
plt.tight_layout()
plt.show()
""")

md("""
## 7. Interpretation, deployment hand-off and monitoring

Interpret the CV and validation scores alongside held-out macro F1, balanced accuracy, weighted F1, per-class recall, ranking metrics, bootstrap interval, tree depth, leaf count, prediction latency and artifact size. The family comparison records the training cap and tuning duration; do not compare scores without these compute details.

**Deployment hand-off:** the saved artifacts/models/decision_tree.joblib bundle contains the fitted feature-engineering, optional selection/PCA and tree steps. The bundle exposes model, feature_names and class_labels. Validate and order raw input columns before calling predict or predict_proba. Serialization and prediction parity are checked here; no live endpoint is deployed.

**Monitoring checklist:** validate input schema, missing/non-finite values and feature ranges; monitor feature drift, predicted class proportions, prediction latency, tree depth/leaf count after retraining and—once labels arrive—macro F1, balanced accuracy and per-class recall. Tree structure changes can alter the importance and interpretation of individual predictors.

**Limitations:** a single tree has high variance and can be unstable under modest data changes. Pruning and minimum leaf sizes limit complexity but do not guarantee robust performance. PCA can reduce dimensionality while making split explanations less directly interpretable. Smoke mode is an execution check, not a reportable benchmark.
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
