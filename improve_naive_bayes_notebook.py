"""Rebuild the Naive Bayes notebook with leakage-aware model comparisons."""
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "notebooks" / "05_Naive_Bayes.ipynb"
cells = []

def md(source):
    cells.append(nbformat.v4.new_markdown_cell(source.strip()))

def code(source):
    cells.append(nbformat.v4.new_code_cell(source.strip()))

md("""
# 05 — Naive Bayes: Gaussian, Multinomial, Complement, Bernoulli and Categorical

**Problem:** classify the seven UCI Forest CoverType categories from terrain and wilderness predictors. This experiment compares five Naive Bayes likelihood families because each encodes a different assumption about how features are generated.

Macro F1 is the primary model-selection metric for the imbalanced seven-class target. Preprocessing is kept inside sklearn Pipelines and CV folds. The final model family is selected using a separate validation sample; the test set is held back until all choices are fixed.
""")

md("""
## End-to-End ML Lifecycle

| Stage | Implementation in this notebook |
|---|---|
| **Problem Definition** | Seven-class supervised classification; macro F1 selects models, while balanced accuracy, class recall, probability-based ROC-AUC/AP and runtime support evaluation. |
| **Data Collection** | Load the official UCI Covertype benchmark through scikit-learn; use a reproducible subset in smoke mode and the full benchmark in full mode. |
| **Data Integration** | One source is already integrated. No artificial joins or synthetic records are introduced. |
| **Data Understanding** | Inspect dimensions, schema, dtypes, predictor groups, class labels and class frequencies. |
| **Exploratory Data Analysis (EDA)** | Examine target proportions, imbalance ratio, feature summaries and sampled terrain distributions. |
| **Data Quality Assessment** | Audit missing cells, non-finite values, duplicate observations, constant features and duplicate names. |
| **Data Cleaning** | Validate the feature/target schema and values; preserve repeated terrain measurements unless evidence shows they are invalid. |
| **Data Preprocessing** | Apply a domain feature engineer and model-appropriate scaling/discretisation inside each estimator Pipeline. |
| **Data Splitting** | Use a reproducible stratified train/validation/test split; the test partition never participates in search or family selection. |
| **Feature Engineering** | Add hydrology distance, aspect sine/cosine, hillshade summaries, slope/aspect interactions and categorical-count features. |
| **Feature Extraction** | GaussianNB can use PCA; CategoricalNB learns ordinal bins for continuous inputs; other variants use non-negative MinMax-scaled values. |
| **Feature Selection** | Compare passthrough features with VarianceThreshold + SelectKBest(f_classif) within the Pipeline. |
| **Dimensionality Reduction** | Search PCA for GaussianNB; non-negative likelihood families use feature selection instead because PCA may create negative values. |
| **Handling Imbalanced Data** | Compare empirical versus uniform priors for GaussianNB, and fit_prior choices where supported; select with macro F1 and report per-class recall. No validation/test resampling is performed. |
| **Baseline Modeling** | Evaluate a most-frequent DummyClassifier on validation before comparing Naive Bayes families. |
| **Model Selection** | Tune five likelihood families independently; validation macro F1 chooses the final family. |
| **Model Training** | Train on bounded training-only samples and record sample size, selected parameters and tuning duration. |
| **Cross-Validation** | Five-fold StratifiedKFold in full mode; every fold fits its own scaling, feature extraction and selection. |
| **Hyperparameter Optimization** | RandomizedSearchCV explores var_smoothing, alpha, fit_prior, ComplementNB norm, Bernoulli thresholds and categorical bin settings. |
| **Model Evaluation** | Evaluate once on an untouched test slice using accuracy, balanced accuracy, macro/weighted metrics, ROC-AUC/AP, class report and confusion matrix. |
| **Model Validation & Robustness** | Compare CV/validation/test scores, bootstrap macro F1, inspect class-specific errors and compute held-out permutation importance. |
| **Model Saving & Serialization** | Export the fitted Pipeline, schema, family, parameters, metrics, CV trials, class report and predictions; reload and verify prediction parity. |
| **Model Deployment** | Save an inference-ready bundle exposing model, feature_names and class_labels. No live service is claimed. |
| **Model Monitoring** | Monitor schema, missing/non-finite values, feature drift, predicted class proportions, probability quality, latency and delayed-label macro F1/per-class recall. |
""")

md("""
## 1. Naive Bayes assumptions and estimator families

Bayes' rule updates class probabilities using evidence. Naive Bayes makes a simplifying conditional-independence assumption between features given the class. Its likelihood choice should match the representation supplied to it.

- **GaussianNB:** continuous inputs, modelled with a class-specific Gaussian distribution. StandardScaler is used; var_smoothing and empirical/uniform class priors are tuned.
- **MultinomialNB:** non-negative feature magnitudes. MinMaxScaler keeps features non-negative; alpha and fit_prior are tuned.
- **ComplementNB:** uses statistics from the complement of each class and is often useful with imbalanced counts. It receives non-negative inputs; alpha, fit_prior and norm are tuned.
- **BernoulliNB:** binary feature presence/absence. MinMaxScaler is followed by a tuned binarization threshold; alpha and fit_prior are tuned.
- **CategoricalNB:** discrete category codes. KBinsDiscretizer converts continuous terrain features into ordinal bins; n_bins, binning strategy and smoothing are tuned.

These are meaningfully different likelihood models rather than cosmetic changes to one estimator. PCA is restricted to GaussianNB because PCA components can be negative, violating the input constraints of MultinomialNB, ComplementNB and BernoulliNB.
""")

code(r"""
import os, time, platform, sys, warnings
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
from sklearn.naive_bayes import (
    GaussianNB, MultinomialNB, ComplementNB, BernoulliNB, CategoricalNB,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, KBinsDiscretizer, label_binarize,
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
if FAST_DEMO:
    os.environ.setdefault("FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS", "2")
CV_SPLITS = 2 if FAST_DEMO else 5
SEARCH_ITERATIONS = max(
    2, int(os.getenv("FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS", "2"))
) if FAST_DEMO else 4
EVALUATION_ROWS = 500 if FAST_DEMO else 5_000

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
# Data quality audit: run before cleaning, splitting or model fitting.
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
    "Cleaning decision: preserve repeated terrain observations; no rows are removed "
    "without domain evidence. Invalid schema/values fail explicitly."
)
""")

code(r"""
# Compact EDA: full class counts and reproducible feature sample.
class_counts = df["Cover_Type"].value_counts().sort_index()
class_summary = pd.DataFrame({
    "observations": class_counts,
    "proportion": class_counts / len(df),
})
class_summary["proportion_pct"] = 100 * class_summary["proportion"]
display(class_summary)

imbalance_ratio = float(class_counts.max() / class_counts.min())
print(f"Majority/minority ratio: {imbalance_ratio:.2f}:1")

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
## 2. Target definition, leakage controls and stratified data split

Cover_Type is the seven-class target. Elevation is excluded from the classification predictors to remain consistent with the other classification experiments in this project. The dataset is split into training, validation and test pools using stratification. Only training data enters cross-validation and only validation data selects the winning estimator family.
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
uniform_priors = np.full(len(class_labels), 1 / len(class_labels), dtype=float)
print("Training pool:", X_train.shape)
print("Validation pool/slice:", X_validation_pool.shape, X_validation.shape)
print("Untouched test pool/slice:", X_test_pool.shape, X_test.shape)
print("Class labels:", class_labels.tolist())
display(y_train.value_counts().sort_index().rename("observations").to_frame())

assert set(y_train.unique()) == set(class_labels)
assert set(y_validation.unique()) == set(class_labels)
assert set(y_test.unique()) == set(class_labels)
""")

code(r"""
# Baseline: most-frequent class on validation data.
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
## 3. Likelihood families, valid preprocessing and parameter spaces

Each candidate starts with the same domain feature engineering. The subsequent transformation is likelihood-specific: StandardScaler/PCA for GaussianNB; non-negative MinMax scaling for MultinomialNB and ComplementNB; MinMax scaling plus a learned binarization threshold for BernoulliNB; and discretized ordinal categories for CategoricalNB.

The candidate feature selector and all learned transforms are inside the Pipeline. PCA is not offered to non-negative likelihoods because it can produce negative component values.
""")

code(r"""
SELECTOR_OPTIONS = [
    "passthrough",
    Pipeline([
        ("remove_constant", VarianceThreshold()),
        ("select_kbest", SelectKBest(score_func=f_classif, k=30)),
    ]),
]
GAUSSIAN_REPRESENTATIONS = [
    "passthrough",
    SELECTOR_OPTIONS[1],
    PCA(n_components=0.95, svd_solver="full"),
]
SAMPLE_ROWS = min(50_000, len(X_train))

def make_nb_pipeline(transformer, estimator, *, reduce="passthrough", extra_steps=None):
    steps = [("feature_engineering", ForestFeatureEngineer())]
    if transformer is not None:
        steps.append(("transform", transformer))
    steps.append(("reduce", reduce))
    if extra_steps:
        steps.extend(extra_steps)
    steps.append(("model", estimator))
    return Pipeline(steps)

specifications = [
    {
        "name": "Gaussian Naive Bayes",
        "estimator": make_nb_pipeline(StandardScaler(), GaussianNB()),
        "parameters": {
            "reduce": GAUSSIAN_REPRESENTATIONS,
            "model__var_smoothing": loguniform(1e-12, 1e-7),
            "model__priors": [None, uniform_priors],
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 4,
    },
    {
        "name": "Multinomial Naive Bayes",
        "estimator": make_nb_pipeline(MinMaxScaler(), MultinomialNB()),
        "parameters": {
            "reduce": SELECTOR_OPTIONS,
            "model__alpha": loguniform(1e-3, 10.0),
            "model__fit_prior": [True, False],
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 4,
    },
    {
        "name": "Complement Naive Bayes",
        "estimator": make_nb_pipeline(MinMaxScaler(), ComplementNB()),
        "parameters": {
            "reduce": SELECTOR_OPTIONS,
            "model__alpha": loguniform(1e-3, 10.0),
            "model__fit_prior": [True, False],
            "model__norm": [True, False],
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 4,
    },
    {
        "name": "Bernoulli Naive Bayes",
        "estimator": make_nb_pipeline(MinMaxScaler(), BernoulliNB()),
        "parameters": {
            "reduce": SELECTOR_OPTIONS,
            "model__alpha": loguniform(1e-3, 10.0),
            "model__binarize": [0.20, 0.35, 0.50, 0.65, 0.80],
            "model__fit_prior": [True, False],
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 4,
    },
    {
        "name": "Categorical Naive Bayes",
        "estimator": make_nb_pipeline(
            None,
            CategoricalNB(min_categories=16),
            extra_steps=[
                ("remove_constant", VarianceThreshold()),
                ("discretize", KBinsDiscretizer(
                    n_bins=8, encode="ordinal", strategy="quantile",
                    subsample=200_000, random_state=RANDOM_STATE,
                )),
            ],
        ),
        "parameters": {
            "reduce": ["passthrough"],
            "discretize__n_bins": [5, 8, 12],
            "discretize__strategy": ["quantile", "uniform"],
            "model__alpha": loguniform(1e-3, 10.0),
            "model__fit_prior": [True, False],
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 4,
    },
]

for spec in specifications:
    print(f"{spec['name']} | cap={spec['sample_size']:,} | full-mode configurations={spec['n_iter']}")
print("GaussianNB: Gaussian likelihood | MultinomialNB: magnitude likelihood")
print("ComplementNB: complement likelihood | BernoulliNB: binary presence")
print("CategoricalNB: discretized category likelihood")
""")

md("""
## 4. Stratified cross-validation and hyperparameter optimisation

RandomizedSearchCV tunes each likelihood family independently using macro F1. Full mode uses five-fold StratifiedKFold and four sampled parameter configurations per family. Smoke mode uses a reduced training sample and two folds but retains at least two configurations per family. The separate validation macro F1 selects the winning family; the test data is not accepted by the experiment helper.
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
        "Smoke mode must execute at least two configurations per family."
    )
""")

md("""
## 5. Final held-out evaluation, robustness and serialization

Only now is the winning Pipeline evaluated on the untouched test slice (up to 5,000 rows in full mode; 500 in smoke mode). Because all Naive Bayes variants expose class probabilities, calculate one-vs-rest ROC-AUC and average precision from aligned probability columns. A bootstrap confidence interval describes uncertainty in the fixed test predictions; it is not another tuning set.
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
    "algorithm": "Naive Bayes",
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
class_report.to_csv(METRICS_DIR / "naive_bayes_class_report.csv")
family_summary.to_csv(METRICS_DIR / "naive_bayes_variants.csv", index=False)
cv_trials.to_csv(METRICS_DIR / "naive_bayes_cv_trials.csv", index=False)
pd.DataFrame([baseline_metrics]).to_csv(
    METRICS_DIR / "naive_bayes_baseline_metrics.csv", index=False
)
pd.DataFrame({
    "actual": y_test.to_numpy(),
    "predicted": prediction_array,
    "correct": y_test.to_numpy() == prediction_array,
}).to_csv(PREDICTION_DIR / "naive_bayes_test_predictions.csv", index=False)

model_bundle = {
    "model": best_model,
    "feature_names": list(X_train.columns),
    "algorithm": "Naive Bayes",
    "selected_variant": selected_variant,
    "best_params": str(selected_row["best_params"]),
    "class_labels": list(class_labels),
    "target": "Cover_Type",
    "metrics": metrics,
}
model_path = MODEL_DIR / "naive_bayes.joblib"
joblib.dump(model_bundle, model_path)
artifact_size_mb = model_path.stat().st_size / (1024 ** 2)
metrics["artifact_size_mb"] = float(artifact_size_mb)
model_bundle["metrics"] = metrics
joblib.dump(model_bundle, model_path)

reloaded_bundle = joblib.load(model_path)
assert reloaded_bundle["feature_names"] == list(X_train.columns)
reloaded_prediction = reloaded_bundle["model"].predict(X_test.head(20))
np.testing.assert_array_equal(reloaded_prediction, prediction_array[:20])

pd.DataFrame([metrics]).to_csv(METRICS_DIR / "naive_bayes_metrics.csv", index=False)
print("Test macro-F1 bootstrap 95% interval:", f"[{bootstrap_ci[0]:.4f}, {bootstrap_ci[1]:.4f}]")
print(f"Serialized model size: {artifact_size_mb:.3f} MB")
print("Saved and reloaded:", model_path)
print("Prediction parity: passed")
""")

md("""
## 6. Classification diagnostics and held-out feature importance

The confusion matrix is normalised by true class. One-vs-rest ROC and Precision–Recall curves use the selected estimator's probability outputs. Permutation importance evaluates original input columns through the complete fitted Pipeline; it is calculated on a deterministic subset to keep the experiment efficient.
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
importance_table.to_csv(METRICS_DIR / "naive_bayes_feature_importance.csv", index=False)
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

Interpret all five family winners and their CV trials together with validation macro F1, held-out test macro F1, balanced accuracy, weighted F1, per-class recall, ROC-AUC/AP and the bootstrap interval. A different likelihood assumption can change performance substantially; the selected family is specific to this split and representation.

**Deployment hand-off:** the saved artifacts/models/naive_bayes.joblib bundle stores the fitted feature engineering, model-appropriate preprocessing, selected feature representation and Naive Bayes estimator. The bundle exposes model, feature_names and class_labels. Validate and order the original input columns before calling predict or predict_proba. Serialization and prediction parity are verified here; no online endpoint is claimed.

**Monitoring checklist:** validate the input schema, null/non-finite values and feature ranges; monitor feature drift, predicted class proportions, probability distributions, prediction latency and—when true labels arrive—macro F1, balanced accuracy and per-class recall. Track prior shifts because Naive Bayes predictions depend directly on learned class priors.

**Limitations:** the conditional-independence assumption is unlikely to hold exactly for correlated terrain variables. MultinomialNB on scaled continuous magnitudes and BernoulliNB after thresholding are useful likelihood comparisons, not claims that the raw data are literal word counts or natural binary events. CategoricalNB discretisation loses within-bin detail. Smoke mode is an execution test, not a reportable benchmark.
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
