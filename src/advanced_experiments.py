"""Reproducible advanced experiments: feature engineering, baselines,
imbalance handling and repeated-split robustness.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_covtype
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import VotingClassifier, HistGradientBoostingClassifier

from src.feature_engineering import ForestFeatureEngineer
from src.imbalance import RandomOverSamplerClassifier


def _pipeline(model, scale: bool = True, engineer: bool = True) -> Pipeline:
    steps = []
    if engineer:
        steps.append(("features", ForestFeatureEngineer()))
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def _metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def run_advanced_experiments(
    output_dir: str | Path,
    data_home: str | Path = "data/cache",
    train_size: int = 12_000,
    test_size: int = 2_500,
    robustness_train_size: int = 8_000,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Run comparable baseline/oversampling tests and small-sample robustness checks.

    All preprocessing and feature creation occur inside sklearn Pipelines.
    Random oversampling is performed inside estimator.fit(), after each CV
    splitter would select its training fold, so validation rows are never
    duplicated into a training fold.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    bunch = fetch_covtype(data_home=str(data_home), download_if_missing=True, as_frame=True)
    frame = bunch.frame
    X = frame.drop(columns=["Cover_Type", "Elevation"], errors="ignore")
    y = frame["Cover_Type"].astype(int)

    X_pool, X_test_pool, y_pool, y_test_pool = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )
    actual_train = min(int(train_size), len(X_pool))
    actual_test = min(int(test_size), len(X_test_pool))
    X_train, _, y_train, _ = train_test_split(
        X_pool, y_pool, train_size=actual_train, random_state=random_state, stratify=y_pool
    )
    X_test, _, y_test, _ = train_test_split(
        X_test_pool, y_test_pool, train_size=actual_test, random_state=random_state, stratify=y_test_pool
    )

    model_specs = {
        "Logistic Regression": (_pipeline(LogisticRegression(max_iter=1200, solver="lbfgs")), True),
        "Linear SVM": (_pipeline(LinearSVC(dual="auto", max_iter=5000, random_state=random_state)), True),
        "KNN": (_pipeline(KNeighborsClassifier(n_neighbors=5, weights="uniform", n_jobs=2)), True),
        "Gaussian Naive Bayes": (_pipeline(GaussianNB()), True),
        "Decision Tree": (_pipeline(DecisionTreeClassifier(random_state=random_state)), False),
        "Histogram Gradient Boosting": (_pipeline(
            HistGradientBoostingClassifier(
                learning_rate=0.08,
                max_iter=250,
                max_leaf_nodes=63,
                l2_regularization=1.0,
                random_state=random_state,
                early_stopping=False,
            ),
            scale=False,
        ), False),
    }
    ensemble = VotingClassifier(
        estimators=[
            ("logistic", _pipeline(
                LogisticRegression(max_iter=1200, solver="lbfgs", class_weight="balanced")
            )),
            ("knn", _pipeline(
                KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=2)
            )),
            ("naive_bayes", _pipeline(GaussianNB())),
            ("decision_tree", _pipeline(
                DecisionTreeClassifier(
                    max_depth=18,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=random_state,
                ),
                scale=False,
            )),
        ],
        voting="soft",
        weights=[2, 1, 1, 2],
        n_jobs=1,
    )
    model_specs["Soft Voting Ensemble"] = (ensemble, True)

    result_rows = []
    per_class_rows = []
    for name, (estimator, _scaled) in model_specs.items():
        for strategy in ("Baseline", "Random Oversampling"):
            candidate = estimator if strategy == "Baseline" else RandomOverSamplerClassifier(
                estimator=estimator, random_state=random_state
            )
            started = time.perf_counter()
            candidate.fit(X_train, y_train)
            fit_seconds = time.perf_counter() - started
            started = time.perf_counter()
            prediction = candidate.predict(X_test)
            predict_seconds = time.perf_counter() - started
            row = {
                "experiment": "baseline_vs_imbalance",
                "algorithm": name,
                "strategy": strategy,
                "train_rows_original": len(X_train),
                "train_rows_after_resampling": getattr(candidate, "n_samples_after_resampling_", len(X_train)),
                "test_rows": len(X_test),
                "fit_seconds": fit_seconds,
                "prediction_seconds": predict_seconds,
                **_metrics(y_test, prediction),
            }
            result_rows.append(row)
            report = classification_report(y_test, prediction, output_dict=True, zero_division=0)
            for label, values in report.items():
                if isinstance(values, dict):
                    per_class_rows.append({
                        "algorithm": name,
                        "strategy": strategy,
                        "class_label": label,
                        "precision": values["precision"],
                        "recall": values["recall"],
                        "f1_score": values["f1-score"],
                        "support": values["support"],
                    })

    # Feature engineering ablation on the same samples and target.
    ablation_rows = []
    for feature_mode in ("Original Features", "Engineered Features"):
        estimator = _pipeline(
            DecisionTreeClassifier(random_state=random_state),
            scale=False,
            engineer=(feature_mode == "Engineered Features"),
        )
        started = time.perf_counter()
        estimator.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        prediction = estimator.predict(X_test)
        predict_seconds = time.perf_counter() - started
        ablation_rows.append({
            "experiment": "feature_engineering_ablation",
            "algorithm": "Decision Tree",
            "feature_strategy": feature_mode,
            "original_feature_count": X_train.shape[1],
            "model_feature_count": estimator.named_steps["features"].transform(X_train.head(1)).shape[1]
                if "features" in estimator.named_steps else X_train.shape[1],
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "fit_seconds": fit_seconds,
            "prediction_seconds": predict_seconds,
            **_metrics(y_test, prediction),
        })

    # Repeated stratified training subsamples quantify sensitivity to sample choice.
    robustness_rows = []
    for seed in (11, 42, 73):
        subset_size = min(int(robustness_train_size), len(X_pool))
        X_sub, _, y_sub, _ = train_test_split(
            X_pool, y_pool, train_size=subset_size, random_state=seed, stratify=y_pool
        )
        estimator = _pipeline(DecisionTreeClassifier(random_state=seed), scale=False, engineer=True)
        started = time.perf_counter()
        estimator.fit(X_sub, y_sub)
        fit_seconds = time.perf_counter() - started
        prediction = estimator.predict(X_test)
        robustness_rows.append({
            "experiment": "repeated_split_robustness",
            "algorithm": "Decision Tree + Engineered Features",
            "random_state": seed,
            "train_rows": len(X_sub),
            "test_rows": len(X_test),
            "fit_seconds": fit_seconds,
            **_metrics(y_test, prediction),
        })

    results = pd.DataFrame(result_rows)
    per_class = pd.DataFrame(per_class_rows)
    ablation = pd.DataFrame(ablation_rows)
    robustness = pd.DataFrame(robustness_rows)
    robustness_summary = robustness[["accuracy", "balanced_accuracy", "f1_macro"]].agg(["mean", "std"]).T.reset_index()
    robustness_summary.columns = ["metric", "mean", "std"]
    results.to_csv(output / "ADVANCED_BASELINE_IMBALANCE.csv", index=False)
    per_class.to_csv(output / "ADVANCED_PER_CLASS_REPORT.csv", index=False)
    ablation.to_csv(output / "FEATURE_ENGINEERING_ABLATION.csv", index=False)
    robustness.to_csv(output / "ROBUSTNESS_BY_SEED.csv", index=False)
    robustness_summary.to_csv(output / "ROBUSTNESS_SUMMARY.csv", index=False)
    return {
        "baseline_imbalance": results,
        "per_class": per_class,
        "feature_engineering": ablation,
        "robustness": robustness,
        "robustness_summary": robustness_summary,
    }
