
"""Shared, leakage-aware experiment helpers used by the algorithm notebooks."""
from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, KFold, train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import BaseEstimator, TransformerMixin


class HydrologyFeatureEngineer(BaseEstimator, TransformerMixin):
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


def _jsonable(value: Any) -> str:
    """Stable readable representation for estimators and scipy distributions."""
    try:
        return json.dumps(value, default=lambda obj: repr(obj), sort_keys=True)
    except Exception:
        return repr(value)


def make_classification_sample(X, y, sample_size: int, random_state: int = 42):
    """Draw a stratified training sample without touching validation/test rows."""
    if sample_size is None or sample_size >= len(X):
        return X.copy(), y.copy()
    X_part, _, y_part, _ = train_test_split(
        X, y, train_size=sample_size, random_state=random_state, stratify=y
    )
    return X_part, y_part


def run_supervised_variants(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    specifications: list[dict],
    *,
    task: str,
    scoring: str,
    cv_splits: int = 5,
    n_iter: int = 4,
    n_jobs: int = 2,
    random_state: int = 42,
):
    """Tune several estimator families independently and compare on validation.

    Every search uses cross-validation on a training-only sample. Model-family
    selection uses a separate validation set. The final test set is deliberately
    not accepted by this function, preventing accidental test-set selection.
    Returns a family summary, every CV parameter trial, and all fitted family
    winners. The final selected model should be chosen by validation_score.
    """
    if task not in {"classification", "regression"}:
        raise ValueError("task must be classification or regression.")
    if cv_splits < 2:
        raise ValueError("cv_splits must be at least 2.")

    fast_smoke = os.getenv("FORESTIQ_NOTEBOOK_SMOKE", "0").strip() == "1"
    if fast_smoke:
        cv_splits = min(cv_splits, 2)
        smoke_iterations = max(
            1, int(os.getenv("FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS", "1").strip())
        )
        n_iter = smoke_iterations
        print(
            "FAST SMOKE MODE: reduced training sample and CV folds; "
            f"{smoke_iterations} parameter draw(s) per family."
        )

    summaries = []
    trial_frames = []
    fitted_models = {}

    for index, spec in enumerate(specifications):
        name = str(spec["name"])
        estimator = spec["estimator"]
        parameter_space = spec["parameters"]
        sample_size = spec.get("sample_size")
        if fast_smoke:
            sample_size = min(int(sample_size or len(X_train)), 1_200)
        if task == "classification":
            X_fit, y_fit = make_classification_sample(
                X_train, y_train, int(sample_size or len(X_train)), random_state + index
            )
            cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
        else:
            if sample_size and sample_size < len(X_train):
                X_fit, _, y_fit, _ = train_test_split(
                    X_train, y_train, train_size=int(sample_size),
                    random_state=random_state + index,
                )
            else:
                X_fit, y_fit = X_train.copy(), y_train.copy()
            cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

        search_iterations = n_iter if fast_smoke else int(spec.get("n_iter", n_iter))
        search_iterations = max(1, search_iterations)
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=parameter_space,
            n_iter=search_iterations,
            scoring=scoring,
            cv=cv,
            refit=True,
            random_state=random_state + index,
            n_jobs=n_jobs,
            verbose=0,
            return_train_score=True,
            error_score="raise",
        )

        started = time.perf_counter()
        search.fit(X_fit, y_fit)
        tuning_seconds = time.perf_counter() - started
        family_model = search.best_estimator_
        # Tune cheaply on a sample, then refit the winning parameters on more rows.
        fitted_rows = len(X_fit)
        refit_rows = min(int(spec.get("refit_rows") or 0), len(X_train))
        if not fast_smoke and refit_rows > fitted_rows:
            if refit_rows == len(X_train):
                X_big, y_big = X_train, y_train
            else:
                X_big, _, y_big, _ = train_test_split(
                    X_train, y_train, train_size=refit_rows, random_state=random_state,
                    stratify=y_train if task == "classification" else None,
                )
            started_refit = time.perf_counter()
            family_model = clone(search.best_estimator_).fit(X_big, y_big)
            tuning_seconds += time.perf_counter() - started_refit
            fitted_rows = len(X_big)
        validation_prediction = family_model.predict(X_validation)

        if task == "classification":
            validation_f1 = float(f1_score(
                y_validation, validation_prediction, average="macro", zero_division=0
            ))
            validation_score = (float(accuracy_score(y_validation, validation_prediction))
                                if scoring == "accuracy" else validation_f1)
            validation_metrics = {
                "validation_accuracy": float(accuracy_score(y_validation, validation_prediction)),
                "validation_f1_macro": validation_f1,
            }
        else:
            validation_rmse = float(np.sqrt(mean_squared_error(y_validation, validation_prediction)))
            validation_score = -validation_rmse
            validation_metrics = {
                "validation_mae": float(mean_absolute_error(y_validation, validation_prediction)),
                "validation_rmse": validation_rmse,
                "validation_r2": float(r2_score(y_validation, validation_prediction)),
            }

        best_cv_score = float(search.best_score_)
        summaries.append({
            "variant": name,
            "sample_rows": int(fitted_rows),
            "cv_splits": cv_splits,
            "cv_best_score": best_cv_score,
            "validation_score": validation_score,
            "tuning_seconds": float(tuning_seconds),
            "best_params": _jsonable(search.best_params_),
            **validation_metrics,
        })
        fitted_models[name] = family_model

        cv_table = pd.DataFrame(search.cv_results_)
        keep = [
            column for column in (
                "params", "mean_test_score", "std_test_score", "rank_test_score",
                "mean_train_score", "std_train_score", "mean_fit_time",
                "std_fit_time", "mean_score_time", "std_score_time",
            ) if column in cv_table.columns
        ]
        cv_table = cv_table[keep].copy()
        cv_table.insert(0, "variant", name)
        cv_table.insert(1, "sample_rows", int(len(X_fit)))
        cv_table["params"] = cv_table["params"].map(_jsonable)
        cv_table["family_best_validation_score"] = validation_score
        cv_table["family_best_cv_score"] = best_cv_score
        trial_frames.append(cv_table)

        print(
            f"{name}: CV={best_cv_score:.5f} | "
            f"validation={validation_score:.5f} | "
            f"rows={len(X_fit):,} | {tuning_seconds:.1f}s"
        )

    family_summary = pd.DataFrame(summaries)
    family_summary = family_summary.sort_values(
        "validation_score", ascending=False
    ).reset_index(drop=True)
    cv_trials = pd.concat(trial_frames, ignore_index=True) if trial_frames else pd.DataFrame()
    selected_name = str(family_summary.iloc[0]["variant"])
    selected_model = fitted_models[selected_name]
    return family_summary, cv_trials, fitted_models, selected_name, selected_model


def classification_holdout_metrics(model, X_test, y_test):
    """Compute final multiclass metrics and return prediction/score matrices."""
    from sklearn.preprocessing import label_binarize
    from sklearn.metrics import roc_auc_score, average_precision_score

    prediction = np.asarray(model.predict(X_test))
    labels = np.asarray(model.classes_) if hasattr(model, "classes_") else np.unique(y_test)
    score_matrix = None
    score_source = "unavailable"

    if hasattr(model, "predict_proba"):
        try:
            score_matrix = np.asarray(model.predict_proba(X_test))
            score_source = "predict_proba"
        except Exception:
            score_matrix = None
    if score_matrix is None and hasattr(model, "decision_function"):
        try:
            score_matrix = np.asarray(model.decision_function(X_test))
            score_source = "decision_function"
        except Exception:
            score_matrix = None

    metrics = {
        "accuracy": float(accuracy_score(y_test, prediction)),
        "precision_macro": float(precision_score(
            y_test, prediction, average="macro", zero_division=0
        )),
        "recall_macro": float(recall_score(
            y_test, prediction, average="macro", zero_division=0
        )),
        "f1_macro": float(f1_score(y_test, prediction, average="macro", zero_division=0)),
        "score_source": score_source,
    }

    if score_matrix is not None:
        try:
            if score_matrix.ndim == 2 and score_matrix.shape[1] == len(labels):
                y_binary = label_binarize(y_test, classes=labels)
                metrics["roc_auc_ovr_macro"] = float(roc_auc_score(
                    y_test, score_matrix, multi_class="ovr", average="macro", labels=labels
                ))
                metrics["average_precision_macro"] = float(average_precision_score(
                    y_binary, score_matrix, average="macro"
                ))
        except Exception as exc:
            metrics["ranking_metrics_note"] = str(exc)

    return metrics, prediction, score_matrix, labels


def regression_holdout_metrics(model, X_test, y_test):
    """Compute regression metrics and return test predictions."""
    prediction = np.asarray(model.predict(X_test), dtype=float)
    metrics = {
        "MAE": float(mean_absolute_error(y_test, prediction)),
        "MSE": float(mean_squared_error(y_test, prediction)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, prediction))),
        "R2": float(r2_score(y_test, prediction)),
    }
    return metrics, prediction
