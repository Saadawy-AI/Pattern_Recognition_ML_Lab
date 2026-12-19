
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK_DIR = ROOT / "notebooks"
NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}

def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(True)}

def save_notebook(filename, cells):
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "colab": {"provenance": []},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    path = NOTEBOOK_DIR / filename
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Wrote", path.name, "cells=", len(cells), "bytes=", path.stat().st_size)

INSTALL_LOAD = r'''%pip -q install scikit-learn==1.6.1 pandas numpy scipy matplotlib seaborn joblib

import json, time, warnings, platform, sys, os
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, joblib
from IPython.display import display
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, label_binarize
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.metrics import (
    classification_report, ConfusionMatrixDisplay, accuracy_score,
    precision_score, recall_score, f1_score, roc_curve,
    precision_recall_curve, roc_auc_score, average_precision_score,
    mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.inspection import permutation_importance

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "src").is_dir():
    raise FileNotFoundError("Run this notebook from the extracted project root.")
sys.path.insert(0, str(PROJECT_ROOT))
from src.algorithm_experiment_utils import (
    run_supervised_variants, classification_holdout_metrics, regression_holdout_metrics
)
RANDOM_STATE = 42
FAST_DEMO = os.getenv("FORESTIQ_NOTEBOOK_SMOKE", "0") == "1"
CV_SPLITS = 2 if FAST_DEMO else 5
SEARCH_ITERATIONS = 1 if FAST_DEMO else 4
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
df = fetch_covtype(as_frame=True).frame.copy()
print("Dataset shape:", df.shape)
display(df.head())
display(df["Cover_Type"].value_counts().sort_index().rename("observations").to_frame())
'''

CLASS_SPLIT = r'''# Leakage controls: Cover_Type is the target; Elevation is deliberately excluded.
X = df.drop(columns=["Cover_Type", "Elevation"], errors="ignore")
y = df["Cover_Type"].astype(int)
X_train, X_temporary, y_train, y_temporary = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
)
X_validation_pool, X_test_pool, y_validation_pool, y_test_pool = train_test_split(
    X_temporary, y_temporary, test_size=0.50, random_state=RANDOM_STATE,
    stratify=y_temporary
)
EVAL_SIZE = min(EVALUATION_ROWS, len(X_validation_pool), len(X_test_pool))
X_validation, _, y_validation, _ = train_test_split(
    X_validation_pool, y_validation_pool, train_size=EVAL_SIZE,
    random_state=RANDOM_STATE, stratify=y_validation_pool
)
X_test, _, y_test, _ = train_test_split(
    X_test_pool, y_test_pool, train_size=EVAL_SIZE,
    random_state=RANDOM_STATE, stratify=y_test_pool
)
print("Training pool:", X_train.shape)
print("Validation pool/slice:", X_validation_pool.shape, X_validation.shape)
print("Untouched test pool/slice:", X_test_pool.shape, X_test.shape)
print("Classes:", sorted(y.unique()))
'''

REG_SPLIT = r'''# Elevation is the continuous target; both labels are excluded from predictors.
X = df.drop(columns=["Cover_Type", "Elevation"], errors="ignore")
y = df["Elevation"].astype(float)
X_train, X_temporary, y_train, y_temporary = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE
)
X_validation_pool, X_test_pool, y_validation_pool, y_test_pool = train_test_split(
    X_temporary, y_temporary, test_size=0.50, random_state=RANDOM_STATE
)
EVAL_SIZE = min(EVALUATION_ROWS, len(X_validation_pool), len(X_test_pool))
X_validation, _, y_validation, _ = train_test_split(
    X_validation_pool, y_validation_pool, train_size=EVAL_SIZE, random_state=RANDOM_STATE
)
X_test, _, y_test, _ = train_test_split(
    X_test_pool, y_test_pool, train_size=EVAL_SIZE, random_state=RANDOM_STATE
)
print("Training pool:", X_train.shape, "| validation/test rows:", len(X_validation), len(X_test))
'''

CLASS_FINAL = r'''# Test data is used only after CV and validation-based family selection.
started = time.perf_counter()
test_metrics, test_prediction, score_matrix, class_labels = classification_holdout_metrics(
    best_model, X_test, y_test
)
prediction_seconds = time.perf_counter() - started
selected_row = family_summary.loc[family_summary["variant"] == selected_variant].iloc[0]
metrics = {
    "algorithm": ALGORITHM_NAME, "task": "classification",
    "selected_variant": selected_variant,
    "train_rows": int(selected_row["sample_rows"]),
    "validation_rows": int(len(X_validation)), "test_rows": int(len(X_test)),
    "test_pool_rows": int(len(X_test_pool)),
    "cv_f1_macro": float(selected_row["cv_best_score"]),
    "validation_f1_macro": float(selected_row["validation_f1_macro"]),
    "tuning_seconds": float(family_summary["tuning_seconds"].sum()),
    "selected_family_tuning_seconds": float(selected_row["tuning_seconds"]),
    "prediction_seconds": float(prediction_seconds),
    "best_params": str(selected_row["best_params"]), **test_metrics,
}
display(pd.DataFrame([metrics]).T.rename(columns={0: "value"}))
print(classification_report(y_test, test_prediction, zero_division=0))
pd.DataFrame(classification_report(y_test, test_prediction, output_dict=True, zero_division=0)).T.to_csv(
    METRICS_DIR / f"{METRICS_STEM}_class_report.csv"
)
pd.DataFrame([metrics]).to_csv(METRICS_DIR / f"{METRICS_STEM}_metrics.csv", index=False)
family_summary.to_csv(METRICS_DIR / f"{METRICS_STEM}_variants.csv", index=False)
cv_trials.to_csv(METRICS_DIR / f"{METRICS_STEM}_cv_trials.csv", index=False)
pd.DataFrame({"actual": y_test.to_numpy(), "predicted": test_prediction}).to_csv(
    PREDICTION_DIR / f"{METRICS_STEM}_test_predictions.csv", index=False
)
joblib.dump({
    "model": best_model, "feature_names": list(X_train.columns),
    "algorithm": ALGORITHM_NAME, "selected_variant": selected_variant,
    "best_params": str(selected_row["best_params"]), "class_labels": list(class_labels),
}, MODEL_DIR / f"{MODEL_STEM}.joblib")
print("Saved selected model, all family comparisons, CV trials, class report and test predictions.")
'''

CLASS_PLOTS = r'''fig, ax = plt.subplots(figsize=(8, 7))
ConfusionMatrixDisplay.from_predictions(
    y_test, test_prediction, normalize="true", xticks_rotation="vertical",
    cmap="Blues", values_format=".2f", ax=ax
)
ax.set_title(f"{ALGORITHM_NAME} — normalized confusion matrix")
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
    axes[0].legend(fontsize=8); axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.show()

importance_rows = min(1_500, len(X_test))
X_importance = X_test.sample(n=importance_rows, random_state=RANDOM_STATE)
y_importance = y_test.loc[X_importance.index]
importance = permutation_importance(
    best_model, X_importance, y_importance, scoring="f1_macro",
    n_repeats=3, random_state=RANDOM_STATE, n_jobs=2
)
importance_table = pd.DataFrame({
    "feature": X_test.columns,
    "permutation_importance_mean": importance.importances_mean,
    "permutation_importance_std": importance.importances_std,
}).sort_values("permutation_importance_mean", ascending=False)
importance_table.to_csv(METRICS_DIR / f"{METRICS_STEM}_feature_importance.csv", index=False)
display(importance_table.head(20))
plt.figure(figsize=(9, 7))
sns.barplot(data=importance_table.head(20), x="permutation_importance_mean", y="feature")
plt.title(f"{ALGORITHM_NAME} — held-out permutation importance")
plt.xlabel("Decrease in Macro F1 after feature permutation")
plt.tight_layout()
plt.show()
'''

REG_FINAL = r'''started = time.perf_counter()
test_metrics, test_prediction = regression_holdout_metrics(best_model, X_test, y_test)
prediction_seconds = time.perf_counter() - started
selected_row = family_summary.loc[family_summary["variant"] == selected_variant].iloc[0]
metrics = {
    "algorithm": ALGORITHM_NAME, "task": "regression",
    "selected_variant": selected_variant,
    "train_rows": int(selected_row["sample_rows"]),
    "validation_rows": int(len(X_validation)), "test_rows": int(len(X_test)),
    "test_pool_rows": int(len(X_test_pool)),
    "cv_rmse": float(-selected_row["cv_best_score"]),
    "validation_rmse": float(selected_row["validation_rmse"]),
    "tuning_seconds": float(family_summary["tuning_seconds"].sum()),
    "selected_family_tuning_seconds": float(selected_row["tuning_seconds"]),
    "prediction_seconds": float(prediction_seconds),
    "best_params": str(selected_row["best_params"]), **test_metrics,
}
display(pd.DataFrame([metrics]).T.rename(columns={0: "value"}))
family_summary.to_csv(METRICS_DIR / f"{METRICS_STEM}_variants.csv", index=False)
cv_trials.to_csv(METRICS_DIR / f"{METRICS_STEM}_cv_trials.csv", index=False)
pd.DataFrame([metrics]).to_csv(METRICS_DIR / f"{METRICS_STEM}_metrics.csv", index=False)
pd.DataFrame({"actual_elevation": y_test.to_numpy(), "predicted_elevation": test_prediction}).to_csv(
    PREDICTION_DIR / f"{METRICS_STEM}_test_predictions.csv", index=False
)
joblib.dump({
    "model": best_model, "feature_names": list(X_train.columns),
    "algorithm": ALGORITHM_NAME, "selected_variant": selected_variant,
    "best_params": str(selected_row["best_params"]),
}, MODEL_DIR / f"{MODEL_STEM}.joblib")
'''

REG_PLOTS = r'''residuals = np.asarray(y_test, dtype=float) - test_prediction
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(y_test, test_prediction, alpha=0.25, s=10)
limits = [min(float(np.min(y_test)), float(np.min(test_prediction))),
          max(float(np.max(y_test)), float(np.max(test_prediction)))]
axes[0].plot(limits, limits, "--", color="black")
axes[0].set(title="Actual vs predicted Elevation", xlabel="Actual", ylabel="Predicted")
sns.histplot(residuals, bins=40, kde=True, ax=axes[1])
axes[1].set(title="Residual distribution", xlabel="Actual - predicted")
plt.tight_layout(); plt.show()

importance_rows = min(1_500, len(X_test))
X_importance = X_test.sample(n=importance_rows, random_state=RANDOM_STATE)
y_importance = y_test.loc[X_importance.index]
importance = permutation_importance(
    best_model, X_importance, y_importance, scoring="neg_root_mean_squared_error",
    n_repeats=3, random_state=RANDOM_STATE, n_jobs=2
)
importance_table = pd.DataFrame({
    "feature": X_test.columns,
    "permutation_importance_mean": importance.importances_mean,
    "permutation_importance_std": importance.importances_std,
}).sort_values("permutation_importance_mean", ascending=False)
importance_table.to_csv(METRICS_DIR / f"{METRICS_STEM}_feature_importance.csv", index=False)
display(importance_table.head(20))
plt.figure(figsize=(9, 7))
sns.barplot(data=importance_table.head(20), x="permutation_importance_mean", y="feature")
plt.title("Held-out permutation importance (negative RMSE scoring)")
plt.tight_layout(); plt.show()
'''

def supervised_notebook(filename, title, intro, theory, algorithm_name, model_stem,
                        metrics_stem, split_source, specs_source, task, caveat):
    final_cell = CLASS_FINAL if task == "classification" else REG_FINAL
    plots_cell = CLASS_PLOTS if task == "classification" else REG_PLOTS
    final_cell = final_cell.replace("ALGORITHM_NAME", repr(algorithm_name))
    final_cell = final_cell.replace("METRICS_STEM", repr(metrics_stem)).replace("MODEL_STEM", repr(model_stem))
    plots_cell = plots_cell.replace("ALGORITHM_NAME", repr(algorithm_name)).replace("METRICS_STEM", repr(metrics_stem))
    scoring = "f1_macro" if task == "classification" else "neg_root_mean_squared_error"
    cells = [
        md(f"# {title}\n\n{intro}\n\n"
           "Multiple estimator families and hyperparameter settings are tested. Includes theory, preprocessing, five-fold CV, "
           "validation-based selection, held-out testing, diagnostic plots, feature importance and saved artifacts."),
        md("## 1. Theory, estimator variants and assumptions\n\n" + theory),
        code(INSTALL_LOAD),
        md("## 2. Target, leakage prevention and reproducible split\n\n"
           "All learned preprocessing is inside an estimator Pipeline and is fit within each CV fold. "
           "The test slice is not used for tuning or model-family selection."),
        code(split_source),
        md("## 3. Estimator families and parameter spaces\n\n"
           "Each family runs its own RandomizedSearchCV. Multiple parameter combinations are tested for each family. "
           "Training caps are recorded because computational costs differ."),
        code(specs_source),
        md("## 4. Five-fold CV and validation-based selection\n\n"
           "Model-family choice uses a separate validation slice, not the final test slice."),
        code(
            "family_summary, cv_trials, fitted_families, selected_variant, best_model = run_supervised_variants(\n"
            "    X_train, y_train, X_validation, y_validation, specifications,\n"
            f"    task={task!r}, scoring={scoring!r}, cv_splits=CV_SPLITS,\n"
            "    n_iter=SEARCH_ITERATIONS, n_jobs=2, random_state=RANDOM_STATE,\n"
            ")\n"
            "display(family_summary)\n"
            "display(cv_trials.sort_values(['variant', 'rank_test_score']).head(50))\n"
            "print('Selected family:', selected_variant)\n"
            "print(best_model)\n"
        ),
        md("## 5. Final held-out test metrics and exports\n\n"
           "Only after selection, evaluate the chosen model on a stratified 10,000-row test slice. "
           "The variants CSV contains each family winner; the CV-trials CSV contains every sampled parameter configuration."),
        code(final_cell),
        md("## 6. Diagnostics and feature importance\n\n" + caveat),
        code(plots_cell),
        md("## 7. Interpretation\n\n"
           "Inspect the family comparison, all CV trials, validation/CV agreement and class-specific errors (or residuals). "
           "The winner depends on the fixed split, sample size and metric; it is not a guarantee of universal superiority."),
    ]
    save_notebook(filename, cells)

reg_theory = """### Model definition and variants
Ordinary Least Squares minimizes squared residuals. We compare OLS, Ridge (L2), Lasso (L1), Elastic Net (combined penalties) and SGD-based linear regression. Regularisation strengths are sampled logarithmically; Elastic Net searches the L1/L2 mixture.

### Assumptions and preparation
A linear model assumes an approximately additive relationship. StandardScaler and optional SelectKBest feature selection are fitted inside each CV fold. Residual plots expose systematic error and heteroscedasticity.

### Selection
Five-fold CV uses negative RMSE. A separate validation slice selects the family; the test set is evaluated once."""
supervised_notebook(
    "01_Linear_Regression.ipynb", "01 — Linear Regression and Regularised Linear Models",
    "Regression task: estimate Elevation from the remaining terrain/cartographic inputs.",
    reg_theory, "Linear Regression",
    "linear_regression", "linear_regression", REG_SPLIT,
    r'''from scipy.stats import loguniform
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, SGDRegressor
FEATURE_SELECTION = ["passthrough", SelectKBest(score_func=f_regression, k=30)]
SAMPLE_ROWS = min(80_000, len(X_train))
specifications = [
    {"name": "Ordinary Least Squares", "estimator": Pipeline([
        ("scale", StandardScaler()), ("select", "passthrough"), ("model", LinearRegression())]),
     "parameters": {"select": FEATURE_SELECTION, "model__fit_intercept": [True, False]},
     "sample_size": SAMPLE_ROWS, "n_iter": 3},
    {"name": "Ridge Regression (L2)", "estimator": Pipeline([
        ("scale", StandardScaler()), ("select", "passthrough"), ("model", Ridge())]),
     "parameters": {"select": FEATURE_SELECTION, "model__alpha": loguniform(1e-3, 1e3),
                    "model__fit_intercept": [True, False]}, "sample_size": SAMPLE_ROWS, "n_iter": 4},
    {"name": "Lasso Regression (L1)", "estimator": Pipeline([
        ("scale", StandardScaler()), ("select", "passthrough"),
        ("model", Lasso(max_iter=8000, tol=1e-3, random_state=RANDOM_STATE))]),
     "parameters": {"select": FEATURE_SELECTION, "model__alpha": loguniform(1e-3, 10)},
     "sample_size": SAMPLE_ROWS, "n_iter": 4},
    {"name": "Elastic Net (L1 + L2)", "estimator": Pipeline([
        ("scale", StandardScaler()), ("select", "passthrough"),
        ("model", ElasticNet(max_iter=8000, tol=1e-3, random_state=RANDOM_STATE))]),
     "parameters": {"select": FEATURE_SELECTION, "model__alpha": loguniform(1e-3, 10),
                    "model__l1_ratio": [0.10, 0.25, 0.50, 0.75, 0.90]},
     "sample_size": SAMPLE_ROWS, "n_iter": 4},
    {"name": "SGD Linear Regressor", "estimator": Pipeline([
        ("scale", StandardScaler()), ("select", "passthrough"),
        ("model", SGDRegressor(max_iter=3000, tol=1e-3, random_state=RANDOM_STATE))]),
     "parameters": {"select": FEATURE_SELECTION, "model__loss": ["squared_error", "huber"],
                    "model__penalty": ["l2", "elasticnet"], "model__alpha": loguniform(1e-6, 1e-3),
                    "model__l1_ratio": [0.15, 0.5, 0.85]},
     "sample_size": SAMPLE_ROWS, "n_iter": 4},
]
print("Families:", [spec["name"] for spec in specifications], "| cap:", SAMPLE_ROWS)''',
    "regression",
    "Residual plots and held-out permutation importance use negative RMSE. Errors are measured in Elevation units; inspect residual spread alongside MAE, RMSE and R-squared."
)

log_theory = """### Model definition
Multinomial Logistic Regression estimates class probabilities with a softmax transformation. C is inverse regularisation strength.

### Families
- LogisticRegression with LBFGS and L2 penalty.
- LogisticRegression with SAGA and Elastic Net penalty.
- SGDClassifier with log-loss as a stochastic logistic classifier.

### Parameters and preprocessing
Search C, class weights, l1_ratio and regularisation strength; compare all features, SelectKBest and 95%-variance PCA. Scaling and feature reduction are inside each pipeline. Macro F1 gives each cover class equal weight."""
supervised_notebook(
    "02_Logistic_Regression.ipynb", "02 — Logistic Regression: Solvers, Penalties and Feature Representations",
    "Seven-class Cover_Type classification using terrain predictors, excluding Elevation.",
    log_theory, "Logistic Regression",
    "logistic_regression", "logistic_regression", CLASS_SPLIT,
    r'''from scipy.stats import loguniform
from sklearn.linear_model import LogisticRegression, SGDClassifier
REDUCTION_OPTIONS = ["passthrough", SelectKBest(score_func=f_classif, k=30),
                     PCA(n_components=0.95, random_state=RANDOM_STATE)]
SAMPLE_ROWS = min(50_000, len(X_train))
specifications = [
    {"name": "Logistic Regression — LBFGS / L2", "estimator": Pipeline([
        ("scale", StandardScaler()), ("reduce", "passthrough"),
        ("model", LogisticRegression(solver="lbfgs", penalty="l2", max_iter=1800))]),
     "parameters": {"reduce": REDUCTION_OPTIONS, "model__C": loguniform(1e-2, 1e2),
                    "model__class_weight": [None, "balanced"]}, "sample_size": SAMPLE_ROWS, "n_iter": 4},
    {"name": "Logistic Regression — SAGA / Elastic Net", "estimator": Pipeline([
        ("scale", StandardScaler()), ("reduce", "passthrough"),
        ("model", LogisticRegression(solver="saga", penalty="elasticnet", max_iter=2500,
                                     tol=1e-3, random_state=RANDOM_STATE))]),
     "parameters": {"reduce": REDUCTION_OPTIONS, "model__C": loguniform(1e-2, 1e2),
                    "model__l1_ratio": [0.10, 0.25, 0.50, 0.75, 0.90],
                    "model__class_weight": [None, "balanced"]}, "sample_size": SAMPLE_ROWS, "n_iter": 4},
    {"name": "SGD Logistic Classifier — Log Loss", "estimator": Pipeline([
        ("scale", StandardScaler()), ("reduce", "passthrough"),
        ("model", SGDClassifier(loss="log_loss", max_iter=2500, tol=1e-3,
                                random_state=RANDOM_STATE))]),
     "parameters": {"reduce": REDUCTION_OPTIONS, "model__alpha": loguniform(1e-6, 1e-3),
                    "model__penalty": ["l2", "elasticnet"], "model__l1_ratio": [0.15, 0.5, 0.85],
                    "model__class_weight": [None, "balanced"]}, "sample_size": SAMPLE_ROWS, "n_iter": 4},
]
print("Families:", [spec["name"] for spec in specifications], "| cap:", SAMPLE_ROWS)''',
    "classification",
    "Macro F1 and class-wise recall matter because Cover_Type is imbalanced. Inspect accuracy, minority recall and the normalized confusion matrix together."
)

svm_theory = """### Model definition
SVMs seek a maximum-margin boundary. C controls margin violations; kernels can represent non-linear boundaries.

### Families
- LinearSVC with squared-hinge loss.
- SGDClassifier with hinge loss as a stochastic linear SVM-style model.
- Exact RBF SVC on a smaller sample because kernel SVC scales poorly with sample size.
- Nystroem RBF feature approximation followed by LinearSVC for a scalable non-linear approximation.

### Parameters
Search C, class weighting, SGD alpha/penalty, RBF gamma and Nystroem components. StandardScaler and optional feature reduction remain inside the pipeline. Each family has its own recorded training cap."""
supervised_notebook(
    "03_SVM.ipynb", "03 — Support Vector Machines: Linear, Stochastic and Kernel Variants",
    "Seven-class classification using linear and non-linear maximum-margin estimators.",
    svm_theory, "Linear SVM",
    "svm", "svm", CLASS_SPLIT,
    r'''from scipy.stats import loguniform
from sklearn.svm import LinearSVC, SVC
from sklearn.linear_model import SGDClassifier
from sklearn.kernel_approximation import Nystroem
REDUCTION_OPTIONS = ["passthrough", SelectKBest(score_func=f_classif, k=30),
                     PCA(n_components=0.95, random_state=RANDOM_STATE)]
specifications = [
    {"name": "Linear SVM — LinearSVC", "estimator": Pipeline([
        ("scale", StandardScaler()), ("reduce", "passthrough"),
        ("model", LinearSVC(loss="squared_hinge", dual="auto", max_iter=8000,
                            random_state=RANDOM_STATE))]),
     "parameters": {"reduce": REDUCTION_OPTIONS, "model__C": loguniform(1e-2, 1e2),
                    "model__class_weight": [None, "balanced"]},
     "sample_size": min(35_000, len(X_train)), "n_iter": 4},
    {"name": "Linear SVM — SGD Hinge", "estimator": Pipeline([
        ("scale", StandardScaler()), ("reduce", "passthrough"),
        ("model", SGDClassifier(loss="hinge", max_iter=3000, tol=1e-3,
                                random_state=RANDOM_STATE))]),
     "parameters": {"reduce": REDUCTION_OPTIONS, "model__alpha": loguniform(1e-6, 1e-3),
                    "model__penalty": ["l2", "elasticnet"], "model__l1_ratio": [0.15, 0.5, 0.85],
                    "model__class_weight": [None, "balanced"]},
     "sample_size": min(35_000, len(X_train)), "n_iter": 4},
    {"name": "Kernel SVM — Exact RBF SVC", "estimator": Pipeline([
        ("scale", StandardScaler()),
        ("model", SVC(kernel="rbf", cache_size=1500, decision_function_shape="ovr"))]),
     "parameters": {"model__C": loguniform(0.1, 30), "model__gamma": ["scale", "auto"],
                    "model__class_weight": [None, "balanced"]},
     "sample_size": min(4_000, len(X_train)), "n_iter": 3},
    {"name": "Approximate RBF — Nystroem + LinearSVC", "estimator": Pipeline([
        ("scale", StandardScaler()),
        ("kernel", Nystroem(kernel="rbf", random_state=RANDOM_STATE)),
        ("model", LinearSVC(dual="auto", max_iter=8000, random_state=RANDOM_STATE))]),
     "parameters": {"kernel__n_components": [100, 200, 300], "kernel__gamma": [0.01, 0.05, 0.1, 0.5],
                    "model__C": loguniform(1e-2, 10), "model__class_weight": [None, "balanced"]},
     "sample_size": min(25_000, len(X_train)), "n_iter": 4},
]
print("SVM families:", [spec["name"] for spec in specifications])
print("Exact RBF SVC uses a smaller cap; sample-size differences are visible in the family table.")''',
    "classification",
    "Exact kernel SVC uses fewer training rows to control computation. Interpret scores together with sample counts; this is not a same-budget runtime comparison."
)

knn_theory = """### Model definition
KNN predicts from nearby training observations. Feature scaling, number of neighbors, distance metric and voting weights all affect the boundary.

### Variants and parameters
Compare brute-force, KD Tree and Ball Tree search structures. Search n_neighbors, uniform/distance weights, Manhattan/Euclidean distance, leaf size, and all-features/SelectKBest/PCA representations.

### Practical considerations
KNN retains the reference rows and can be expensive at prediction time. Inspect both Macro F1 and inference cost."""
supervised_notebook(
    "04_KNN.ipynb", "04 — K-Nearest Neighbors: Distances and Search Structures",
    "Seven-class classification using neighborhood-based voting.",
    knn_theory, "KNN",
    "knn", "knn", CLASS_SPLIT,
    r'''from sklearn.neighbors import KNeighborsClassifier
REDUCTION_OPTIONS = ["passthrough", SelectKBest(score_func=f_classif, k=30),
                     PCA(n_components=0.95, random_state=RANDOM_STATE)]
SAMPLE_ROWS = min(9_000, len(X_train))
specifications = []
for algorithm_name in ("brute", "kd_tree", "ball_tree"):
    specifications.append({
        "name": f"KNN — {algorithm_name}",
        "estimator": Pipeline([
            ("scale", StandardScaler()), ("reduce", "passthrough"),
            ("model", KNeighborsClassifier(algorithm=algorithm_name, n_jobs=2))
        ]),
        "parameters": {
            "reduce": REDUCTION_OPTIONS,
            "model__n_neighbors": [3, 5, 7, 9, 13, 17, 21],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],
            "model__leaf_size": [20, 30, 40, 60],
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 5,
    })
print("Search structures:", [spec["name"] for spec in specifications], "| training cap:", SAMPLE_ROWS)''',
    "classification",
    "KNN is sensitive to scaling, irrelevant dimensions and class imbalance. Compare minority recall and prediction cost as well as the winning Macro F1."
)

nb_theory = """### Model definition
Naive Bayes applies Bayes' rule with conditional-independence assumptions. Different estimators use different feature likelihood models.

### Families
- GaussianNB models continuous inputs with class-wise Gaussians.
- MultinomialNB uses non-negative inputs; MinMaxScaler is used here.
- ComplementNB learns class statistics from the complement of each class.
- BernoulliNB models binary feature presence; MinMaxScaler plus a tuned threshold forms binary indicators.

### Parameters
Search var_smoothing, alpha, fit_prior, norm and binarize. These are different statistical assumptions, not merely different parameter values."""
supervised_notebook(
    "05_Naive_Bayes.ipynb", "05 — Naive Bayes: Gaussian, Multinomial, Complement and Bernoulli",
    "Seven-class classification comparing the main Naive Bayes likelihood families.",
    nb_theory, "Gaussian Naive Bayes",
    "naive_bayes", "naive_bayes", CLASS_SPLIT,
    r'''from scipy.stats import loguniform
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB, ComplementNB
SAMPLE_ROWS = min(100_000, len(X_train))
specifications = [
    {"name": "Gaussian Naive Bayes", "estimator": Pipeline([
        ("scale", StandardScaler()), ("model", GaussianNB())]),
     "parameters": {"model__var_smoothing": loguniform(1e-12, 1e-7)},
     "sample_size": SAMPLE_ROWS, "n_iter": 5},
    {"name": "Multinomial Naive Bayes", "estimator": Pipeline([
        ("scale", MinMaxScaler()), ("model", MultinomialNB())]),
     "parameters": {"model__alpha": loguniform(1e-3, 10), "model__fit_prior": [True, False]},
     "sample_size": SAMPLE_ROWS, "n_iter": 4},
    {"name": "Complement Naive Bayes", "estimator": Pipeline([
        ("scale", MinMaxScaler()), ("model", ComplementNB())]),
     "parameters": {"model__alpha": loguniform(1e-3, 10), "model__fit_prior": [True, False],
                    "model__norm": [True, False]},
     "sample_size": SAMPLE_ROWS, "n_iter": 4},
    {"name": "Bernoulli Naive Bayes", "estimator": Pipeline([
        ("scale", MinMaxScaler()), ("model", BernoulliNB())]),
     "parameters": {"model__alpha": loguniform(1e-3, 10),
                    "model__binarize": [0.25, 0.50, 0.75], "model__fit_prior": [True, False]},
     "sample_size": SAMPLE_ROWS, "n_iter": 4},
]
print("Variants:", [spec["name"] for spec in specifications], "| cap:", SAMPLE_ROWS)
print("Multinomial, Complement and Bernoulli receive non-negative MinMax-scaled inputs.")''',
    "classification",
    "Multinomial and Complement require non-negative values; Bernoulli applies a threshold. The model-specific transformations are fit inside CV folds."
)

tree_theory = """### Model definition
A Decision Tree recursively partitions the feature space using impurity reduction. It can model non-linear interactions and does not require standardisation.

### Families and parameters
- CART DecisionTreeClassifier: Gini/entropy/log-loss, splitter, max depth, minimum split/leaf sizes, max_features, class_weight and cost-complexity pruning.
- ExtraTreeClassifier: a randomized single-tree variant.

Optional SelectKBest is fitted inside each CV fold. Outputs include class reports, confusion matrices, parameter trials and permutation importance."""
supervised_notebook(
    "06_Decision_Tree.ipynb", "06 — Decision Trees: CART, Extra Trees and Pruning",
    "Seven-class classification using interpretable tree-based decision boundaries.",
    tree_theory, "Decision Tree",
    "decision_tree", "decision_tree", CLASS_SPLIT,
    r'''from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
FEATURE_OPTIONS = ["sqrt", "log2", None]
specifications = [
    {"name": "CART Decision Tree", "estimator": Pipeline([
        ("select", "passthrough"), ("model", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
     "parameters": {
        "select": ["passthrough", SelectKBest(score_func=f_classif, k=30)],
        "model__criterion": ["gini", "entropy", "log_loss"],
        "model__splitter": ["best", "random"],
        "model__max_depth": [None, 10, 20, 30, 40, 60],
        "model__min_samples_split": [2, 5, 10, 20, 50],
        "model__min_samples_leaf": [1, 2, 5, 10, 20],
        "model__max_features": FEATURE_OPTIONS,
        "model__class_weight": [None, "balanced"],
        "model__ccp_alpha": [0.0, 1e-5, 1e-4, 1e-3],
     }, "sample_size": min(120_000, len(X_train)), "n_iter": 7},
    {"name": "Extremely Randomized Tree", "estimator": Pipeline([
        ("select", "passthrough"), ("model", ExtraTreeClassifier(random_state=RANDOM_STATE))]),
     "parameters": {
        "select": ["passthrough", SelectKBest(score_func=f_classif, k=30)],
        "model__criterion": ["gini", "entropy", "log_loss"],
        "model__max_depth": [None, 10, 20, 30, 40, 60],
        "model__min_samples_split": [2, 5, 10, 20],
        "model__min_samples_leaf": [1, 2, 5, 10],
        "model__max_features": FEATURE_OPTIONS,
        "model__class_weight": [None, "balanced"],
     }, "sample_size": min(120_000, len(X_train)), "n_iter": 7},
]
print("Tree variants:", [spec["name"] for spec in specifications])''',
    "classification",
    "Trees do not need standardisation. Deep trees may overfit; inspect depth, leaf size and pruning. ExtraTree is a randomized single tree, not a Random Forest."
)

# K-Means notebook
kcode = r'''%pip -q install scikit-learn==1.6.1 pandas numpy scipy matplotlib seaborn joblib

import json, time, platform, os
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, joblib
from IPython.display import display
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split, ParameterSampler
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, MiniBatchKMeans, BisectingKMeans
from sklearn.base import clone
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score,
                             adjusted_rand_score, normalized_mutual_info_score)
RANDOM_STATE = 42
FAST_DEMO = os.getenv("FORESTIQ_NOTEBOOK_SMOKE", "0") == "1"
ROOT = Path.cwd()
if not (ROOT / "src").is_dir():
    raise FileNotFoundError("Run this notebook from the extracted project root.")
ARTIFACT_ROOT = Path("artifacts_smoke") if FAST_DEMO else Path("artifacts")
MODEL_DIR = ARTIFACT_ROOT / "models"; METRICS_DIR = ARTIFACT_ROOT / "metrics"
PREDICTION_DIR = ARTIFACT_ROOT / "predictions"
for folder in (MODEL_DIR, METRICS_DIR, PREDICTION_DIR):
    folder.mkdir(parents=True, exist_ok=True)
df = fetch_covtype(as_frame=True).frame.copy()
display(df.head())
print("Dataset:", df.shape, "| scikit-learn:", __import__("sklearn").__version__)
'''
ksplit = r'''# Target labels never enter the clustering feature matrix or selection loop.
X_all = df.drop(columns=["Cover_Type", "Elevation"], errors="ignore")
y_external = df["Cover_Type"].astype(int)  # external diagnostic after selection only
SAMPLE_ROWS = min(5_000 if FAST_DEMO else 100_000, len(X_all))
X_cluster = X_all.sample(n=SAMPLE_ROWS, random_state=RANDOM_STATE)
y_cluster_external = y_external.loc[X_cluster.index]
X_train, X_validation, y_train_external, y_validation_external = train_test_split(
    X_cluster, y_cluster_external, test_size=0.25, random_state=RANDOM_STATE
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_validation_scaled = scaler.transform(X_validation)
score_indices = np.random.RandomState(RANDOM_STATE).choice(
    len(X_validation_scaled), min(6_000, len(X_validation_scaled)), replace=False
)
X_validation_score = X_validation_scaled[score_indices]
print("Train/validation rows:", len(X_train), len(X_validation))
'''
ksearch = r'''# Supervised stratified CV is not appropriate for unlabeled clustering.
# Compare candidate configurations using held-out validation silhouette.
SEARCH_SPACES = [
    {"family": "KMeans", "estimator": KMeans,
     "parameters": {"n_clusters": [6, 7, 8, 9, 10], "init": ["k-means++", "random"],
                    "n_init": [10, 20], "algorithm": ["lloyd", "elkan"], "max_iter": [200, 400]},
     "n_iter": 7},
    {"family": "MiniBatchKMeans", "estimator": MiniBatchKMeans,
     "parameters": {"n_clusters": [6, 7, 8, 9, 10], "init": ["k-means++", "random"],
                    "n_init": [5, 10, 20], "batch_size": [512, 1024, 2048],
                    "max_iter": [100, 200, 300], "reassignment_ratio": [0.01, 0.05]},
     "n_iter": 7},
    {"family": "BisectingKMeans", "estimator": BisectingKMeans,
     "parameters": {"n_clusters": [6, 7, 8, 9, 10], "init": ["k-means++", "random"],
                    "n_init": [5, 10], "bisecting_strategy": ["biggest_inertia", "largest_cluster"],
                    "max_iter": [200, 400]},
     "n_iter": 7},
]
if FAST_DEMO:
    for search_space in SEARCH_SPACES:
        search_space["n_iter"] = 1
trial_rows, fitted_candidates = [], []
for family_index, space in enumerate(SEARCH_SPACES):
    candidates = list(ParameterSampler(space["parameters"], n_iter=space["n_iter"],
                                       random_state=RANDOM_STATE + family_index))
    for candidate_index, params in enumerate(candidates, start=1):
        model = space["estimator"](random_state=RANDOM_STATE, **params)
        started = time.perf_counter()
        model.fit(X_train_scaled)
        fit_seconds = time.perf_counter() - started
        validation_labels = model.predict(X_validation_score)
        silhouette = silhouette_score(X_validation_score, validation_labels)
        trial_rows.append({
            "family": space["family"], "candidate": candidate_index,
            "parameters": json.dumps(params, sort_keys=True),
            "validation_silhouette": float(silhouette),
            "training_inertia": float(model.inertia_), "fit_seconds": float(fit_seconds),
            "validation_clusters_found": int(np.unique(validation_labels).size),
        })
        fitted_candidates.append({
            "family": space["family"], "parameters": params, "model": model,
            "validation_silhouette": float(silhouette), "fit_seconds": float(fit_seconds),
        })
        print(f"{space['family']} #{candidate_index}: silhouette={silhouette:.5f}")
variant_results = pd.DataFrame(trial_rows).sort_values(
    "validation_silhouette", ascending=False
).reset_index(drop=True)
display(variant_results)
best_candidate = max(fitted_candidates, key=lambda item: item["validation_silhouette"])
selected_variant, best_parameters = best_candidate["family"], best_candidate["parameters"]
print("Selected:", selected_variant, best_parameters)
'''
kfinal = r'''# Refit selected configuration on the project clustering sample.
best_model = clone(best_candidate["model"])
best_model.set_params(random_state=RANDOM_STATE)
X_all_scaled = scaler.transform(X_cluster)
started = time.perf_counter()
best_model.fit(X_all_scaled)
final_fit_seconds = time.perf_counter() - started
full_labels = best_model.predict(X_all_scaled)
validation_prediction_sample = best_model.predict(X_validation_score)
val_silhouette = silhouette_score(X_validation_score, validation_prediction_sample)
external_labels = y_validation_external.iloc[score_indices].to_numpy()
external_ari = adjusted_rand_score(external_labels, validation_prediction_sample)
external_nmi = normalized_mutual_info_score(external_labels, validation_prediction_sample)

# Compare independent initialisations with label-invariant ARI.
stability_predictions = []
for seed in (11, 42, 73):
    replica = clone(best_model)
    replica.set_params(random_state=seed)
    replica.fit(X_train_scaled)
    stability_predictions.append(replica.predict(X_validation_score))
stability_pairs = [
    adjusted_rand_score(stability_predictions[i], stability_predictions[j])
    for i in range(len(stability_predictions)) for j in range(i + 1, len(stability_predictions))
]
metrics = {
    "algorithm": "K-Means", "task": "clustering",
    "selected_variant": selected_variant, "rows": int(len(X_cluster)),
    "train_rows": int(len(X_train)), "validation_rows": int(len(X_validation)),
    "n_clusters": int(best_model.n_clusters), "inertia": float(best_model.inertia_),
    "silhouette": float(val_silhouette), "validation_silhouette": float(val_silhouette),
    "davies_bouldin": float(davies_bouldin_score(X_validation_score, validation_prediction_sample)),
    "calinski_harabasz": float(calinski_harabasz_score(X_validation_score, validation_prediction_sample)),
    "external_ari_diagnostic_only": float(external_ari),
    "external_nmi_diagnostic_only": float(external_nmi),
    "stability_ari_mean": float(np.mean(stability_pairs)),
    "fit_seconds": float(final_fit_seconds), "best_params": json.dumps(best_parameters, sort_keys=True),
}
display(pd.DataFrame([metrics]).T.rename(columns={0: "value"}))
variant_results.to_csv(METRICS_DIR / "kmeans_variants.csv", index=False)
pd.DataFrame([metrics]).to_csv(METRICS_DIR / "kmeans_metrics.csv", index=False)

# PCA projection is for visualisation only; clustering uses all scaled features.
pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
pca_2d.fit(X_train_scaled)
projection = pca_2d.transform(X_all_scaled)
plt.figure(figsize=(9, 7))
plt.scatter(projection[:, 0], projection[:, 1], c=full_labels, s=4, alpha=0.45, cmap="tab10")
plt.xlabel("Principal Component 1"); plt.ylabel("Principal Component 2")
plt.title(f"{selected_variant} — PCA projection of full-feature clusters")
plt.tight_layout(); plt.show()

cluster_profiles = X_cluster.copy()
cluster_profiles["cluster"] = full_labels
profile = cluster_profiles.groupby("cluster").mean(numeric_only=True)
profile.to_csv(METRICS_DIR / "kmeans_cluster_profiles.csv")
display(profile.iloc[:, :12])
pd.DataFrame({
    "row_index": X_cluster.index, "cluster": full_labels,
    "external_cover_type_for_diagnostic": y_cluster_external.to_numpy(),
}).to_csv(PREDICTION_DIR / "kmeans_cluster_assignments.csv", index=False)
joblib.dump({
    "scaler": scaler, "pca": pca_2d, "model": best_model,
    "feature_names": list(X_cluster.columns), "selected_variant": selected_variant,
    "best_params": json.dumps(best_parameters, sort_keys=True),
}, MODEL_DIR / "kmeans_bundle.joblib")
print("Saved clusterer, all parameter trials, profiles and row assignments.")
'''
kmeans_theory = """### Model definition
K-Means partitions observations by minimizing within-cluster squared Euclidean distance. KMeans uses full-batch centroid updates; MiniBatchKMeans uses mini-batches; BisectingKMeans recursively splits clusters.

### Parameter search
Search k (6–10), initialisation, n_init, max_iter, algorithm, mini-batch size and bisecting strategy. A held-out validation silhouette selects the model; ordinary stratified CV does not apply to unlabeled clustering.

### Evaluation and caution
Silhouette, Davies–Bouldin and Calinski–Harabasz are internal metrics. ARI/NMI against Cover_Type are computed only after selection as external diagnostics. Three seeds are compared for stability. PCA is used only for display; the clustering model uses all scaled features."""
save_notebook("07_KMeans.ipynb", [
    md("# 07 — K-Means: KMeans, MiniBatchKMeans and BisectingKMeans\n\n"
       "Unsupervised clustering; both Cover_Type and Elevation are excluded from input features. "
       "This notebook compares multiple clustering implementations, cluster counts and optimisation settings."),
    md("## 1. Theory and estimator variants\n\n" + kmeans_theory),
    code(kcode),
    md("## 2. Target-free features and held-out validation\n\n"
       "The labels remain outside the feature matrix. The scaler is fit on training rows only."),
    code(ksplit),
    md("## 3. Multi-family hyperparameter search\n\n"
       "Candidates are selected by validation silhouette. Every tested parameter set, inertia, fit time and cluster count is exported."),
    code(ksearch),
    md("## 4. Final clustering, stability and output artifacts\n\n"
       "The selected model is refit on the project clustering sample. PCA is only for visualisation; all scaled features remain in the clustering fit."),
    code(kfinal),
    md("## 5. Interpretation and limitations\n\n"
       "- Higher silhouette suggests stronger Euclidean separation in the scaled feature space, not agreement with cover-type labels.\n"
       "- Lower Davies–Bouldin and higher Calinski–Harabasz are generally preferred.\n"
       "- External ARI/NMI are diagnostic only and do not select k or the estimator.\n"
       "- K-Means can be sensitive to outliers, scale, initialisation, k and non-spherical structures.\n"
       "- Cluster IDs are not predictions of Cover_Type."),
])

# Update overview text in the master Colab notebook.
controller_path = ROOT / "00_Colab_Run_All.ipynb"
if controller_path.exists():
    controller = json.loads(controller_path.read_text(encoding="utf-8"))
    controller["cells"][0]["source"] = [
        "# Colab — Run the complete Pattern Recognition Lab\n\n",
        "This controller installs dependencies, extracts the source ZIP, and runs EDA → seven algorithm notebooks → model comparison → advanced experiments. Each supervised notebook compares several estimator families and parameter settings using five-fold CV; K-Means compares multiple clustering implementations and cluster counts using held-out internal validation.\n\n",
        "**Before running:** upload this notebook to Colab and run cells in order. The upload cell asks for Pattern_Recognition_ML_Lab_Source.zip. Full parameter searches may require substantial compute time; keep the Colab session connected."
    ]
    controller_path.write_text(json.dumps(controller, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Updated master Colab controller overview.")
print("All seven algorithm notebooks rebuilt.")

# Apply the cleaned lifecycle map, data audit, EDA and baseline cells after rebuilding core experiments.
import runpy
runpy.run_path(str(ROOT / "improve_notebook_cells.py"))
runpy.run_path(str(ROOT / "improve_linear_regression_notebook.py"))
runpy.run_path(str(ROOT / "improve_logistic_regression_notebook.py"))
runpy.run_path(str(ROOT / "improve_svm_notebook.py"))
runpy.run_path(str(ROOT / "improve_knn_notebook.py"))
runpy.run_path(str(ROOT / "improve_naive_bayes_notebook.py"))
runpy.run_path(str(ROOT / "improve_decision_tree_notebook.py"))
runpy.run_path(str(ROOT / "improve_kmeans_notebook.py"))
runpy.run_path(str(ROOT / "restructure_notebooks.py"))
# Replace the short data-preparation notebook written by restructure_notebooks.py with the complete one.
runpy.run_path(str(ROOT / "build_data_preparation_notebook.py"))
# Finally add the explicit 18-stage lifecycle sections (idempotent; runs after renumbering).
runpy.run_path(str(ROOT / "add_lifecycle_stage_sections.py"), run_name="__main__")
# Close the remaining Linear Regression gaps (idempotent; must run after the lifecycle sections).
runpy.run_path(str(ROOT / "finalize_linear_regression_notebook.py"), run_name="__main__")
# Close the remaining Logistic Regression gaps (idempotent; must run after the lifecycle sections).
runpy.run_path(str(ROOT / "finalize_logistic_regression_notebook.py"), run_name="__main__")
# Apply the final KNN quality pass after renumbering/lifecycle stages.
runpy.run_path(str(ROOT / "finalize_knn_notebook.py"), run_name="__main__")
# Finalise Naive Bayes after notebook numbering and lifecycle sections.
runpy.run_path(str(ROOT / "finalize_naive_bayes_notebook.py"), run_name="__main__")
# Finalise Decision Tree after notebook numbering and lifecycle sections.
runpy.run_path(str(ROOT / "finalize_decision_tree_notebook.py"), run_name="__main__")
# Finalise K-Means after notebook numbering and lifecycle sections.
# Build the task-aware comparison report after all seven algorithm notebooks are final.
runpy.run_path(str(ROOT / "build_model_comparison_notebook.py"), run_name="__main__")
runpy.run_path(str(ROOT / "finalize_kmeans_notebook.py"), run_name="__main__")
