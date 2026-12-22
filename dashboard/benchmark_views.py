from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.benchmark_metrics import _canonical_export_matches_source_manifest


ALGORITHM_CATALOG: dict[str, dict[str, str]] = {
    "decision_tree": {
        "name": "Decision Tree & Boosting",
        "task": "classification",
        "prefix": "decision_tree",
        "target": "Cover_Type · 7 classes",
        "summary": "CART, Extra Trees, Random Forest and Histogram Gradient Boosting.",
    },
    "logistic_regression": {
        "name": "Logistic Regression",
        "task": "classification",
        "prefix": "logistic_regression",
        "target": "Cover_Type · 7 classes",
        "summary": "Multinomial and one-vs-rest linear probabilistic classifiers.",
    },
    "svm": {
        "name": "Support Vector Machines",
        "task": "classification",
        "prefix": "svm",
        "target": "Cover_Type · 7 classes",
        "summary": "Linear, SGD, exact kernel and approximate Nystroem-RBF classifiers.",
    },
    "knn": {
        "name": "K-Nearest Neighbors",
        "task": "classification",
        "prefix": "knn",
        "target": "Cover_Type · 7 classes",
        "summary": "Brute Force, KD Tree and Ball Tree with tuned distance and weighting.",
    },
    "naive_bayes": {
        "name": "Naive Bayes",
        "task": "classification",
        "prefix": "naive_bayes",
        "target": "Cover_Type · 7 classes",
        "summary": "Gaussian, Multinomial, Complement, Bernoulli and categorical likelihoods.",
    },
    "linear_regression": {
        "name": "Linear Regression",
        "task": "regression",
        "prefix": "linear_regression",
        "target": "Elevation · metres",
        "summary": "OLS, Ridge, Lasso, Elastic Net and SGD regression variants.",
    },
    "kmeans": {
        "name": "K-Means Clustering",
        "task": "clustering",
        "prefix": "kmeans",
        "target": "Unsupervised · 7 clusters",
        "summary": "KMeans, MiniBatchKMeans and BisectingKMeans.",
    },
}

TASK_LABELS = {
    "classification": "Classification",
    "regression": "Regression",
    "clustering": "Clustering",
}


@st.cache_data(show_spinner=False)
def _read_csv_export(path_text: str, modified_ns: int) -> pd.DataFrame:
    path = Path(path_text)
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def _read_json_export(path_text: str, modified_ns: int) -> dict[str, Any]:
    path = Path(path_text)
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}


def _load_export(metrics_dir: Path, filename: str) -> pd.DataFrame:
    path = metrics_dir / filename
    if not path.is_file():
        return pd.DataFrame()
    return _read_csv_export(str(path), path.stat().st_mtime_ns)


def _load_card(metrics_dir: Path, filename: str) -> dict[str, Any]:
    path = metrics_dir / filename
    if not path.is_file():
        return {}
    return _read_json_export(str(path), path.stat().st_mtime_ns)


def _parse_json_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return {}
    text = str(value).strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {"raw_configuration": text}



PARAMETER_DESCRIPTIONS = {
    "C": "Regularization inverse for Logistic Regression/SVM: smaller values apply stronger regularization.",
    "alpha": "Model-dependent strength: regularization for linear regression, additive smoothing for Naive Bayes.",
    "n_neighbors": "Number of nearest neighbors (training observations) used to vote or average in KNN.",
    "weights": "KNN contribution rule: uniform gives equal weight; distance gives nearer neighbors more weight.",
    "p": "Minkowski distance power: 1 is Manhattan distance; 2 is Euclidean distance.",
    "leaf_size": "Tree leaf-size setting used by KNN search structures; affects speed and memory, not the neighbor definition.",
    "kernel": "Similarity function used by the SVM decision boundary.",
    "gamma": "Kernel influence scale for RBF-style SVMs; larger values make influence more local.",
    "n_components": "Number of components or mapped basis features retained by a dimensionality-reduction/kernel mapping step.",
    "criterion": "Split-quality objective used to choose a decision-tree split.",
    "max_depth": "Maximum allowed depth of a decision tree or tree ensemble.",
    "max_leaf_nodes": "Upper limit on the number of terminal leaves in a decision tree.",
    "min_samples_leaf": "Minimum number of training observations required in a leaf.",
    "min_samples_split": "Minimum number of observations needed before an internal node may be split.",
    "n_estimators": "Number of trees or boosting stages in an ensemble.",
    "learning_rate": "Contribution/shrinkage applied at each boosting or iterative learning step.",
    "l2_regularization": "L2 penalty that discourages overly complex fitted models.",
    "class_weight": "Class reweighting strategy; balanced weights compensate for class-frequency differences.",
    "splitter": "Decision-tree split strategy: best chooses the strongest split; random samples candidate splits.",
    "ccp_alpha": "Cost-complexity pruning strength; larger values prune more aggressively.",
    "var_smoothing": "Numerical variance floor used by Gaussian Naive Bayes.",
    "fit_prior": "Whether Naive Bayes learns class priors from observed class frequencies.",
    "priors": "Explicit class prior probabilities supplied to Naive Bayes.",
    "n_bins": "Number of discrete bins used to transform continuous values for a categorical/discretized model.",
    "n_clusters": "Requested number of groups produced by the clustering algorithm.",
    "batch_size": "Number of observations processed per MiniBatchKMeans update.",
    "n_init": "Number of independent initializations tried; the best objective is retained.",
    "max_iter": "Maximum number of optimization iterations.",
    "init": "Initialization strategy for the cluster centers.",
    "algorithm": "Optimization algorithm used by the estimator.",
    "bisecting_strategy": "Rule for choosing which existing cluster to split in BisectingKMeans.",
    "reduce": "Feature-reduction transformation used inside the training pipeline; PCA changes coordinates, while passthrough leaves features unchanged.",
    "select": "Feature-selection transformation; SelectKBest retains the highest-scoring features.",
    "scale": "Feature scaling transformation fitted on training data only.",
    "scaler": "Scaling transformation applied to input features.",
    "selection": "Feature-selection transformation applied before model fitting.",
    "reduction": "Dimensionality-reduction transformation applied before model fitting.",
    "model": "Estimator-level setting. The exact meaning depends on the selected model family.",
}

def _flatten_parameter_items(value: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Flatten nested estimator/pipeline parameter dictionaries for guidance."""
    items: list[tuple[str, Any]] = []
    if isinstance(value, dict):
        for key, child in value.items():
            full_key = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(child, dict):
                items.extend(_flatten_parameter_items(child, full_key))
            else:
                items.append((full_key, child))
    elif prefix:
        items.append((prefix, value))
    return items


def _parameter_description(parameter_name: str) -> str | None:
    tail = parameter_name.split("__")[-1].split(".")[-1]
    if tail in PARAMETER_DESCRIPTIONS:
        return PARAMETER_DESCRIPTIONS[tail]
    if "pca" in parameter_name.casefold():
        return "Principal Component Analysis: projects correlated input features into fewer orthogonal components."
    if "standardscaler" in str(parameter_name).casefold():
        return "StandardScaler centers features and scales them to unit variance."
    if "robustscaler" in str(parameter_name).casefold():
        return "RobustScaler uses robust location/scale statistics and is less sensitive to outliers."
    return None


def _numeric(row: pd.Series, key: str) -> float | None:
    try:
        value = float(row.get(key))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _fmt(value: Any, mode: str = "number", digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    if mode == "percent":
        return f"{number:.1%}"
    if mode == "seconds":
        return f"{number:,.1f} s"
    if mode == "rows":
        return f"{number:,.0f}"
    return f"{number:,.{digits}f}"


def _format_percentage_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Format 0–1 metric columns for presentation while keeping exports numeric."""
    display = frame.copy()
    for column in columns:
        if column not in display.columns:
            continue
        numeric = pd.to_numeric(display[column], errors="coerce")
        display[column] = numeric.map(
            lambda value: f"{value:.1%}" if pd.notna(value) and math.isfinite(value) else "—"
        )
    return display


def _card_metric(container: Any, label: str, value: Any, delta: str | None = None) -> None:
    container.metric(label, value, delta=delta)


def _load_algorithm_data(metrics_dir: Path, algorithm_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    families = _load_export(metrics_dir, "all_algorithms_family_comparison.csv")
    trials = _load_export(metrics_dir, "all_algorithms_parameter_trials.csv")
    if "algorithm_id" in families:
        families = families[families["algorithm_id"].astype(str).eq(algorithm_id)].copy()
    else:
        families = pd.DataFrame()
    if "algorithm_id" in trials:
        trials = trials[trials["algorithm_id"].astype(str).eq(algorithm_id)].copy()
    else:
        trials = pd.DataFrame()
    return families, trials


def _task_metric_cards(row: pd.Series, task: str) -> None:
    if task == "classification":
        specs = [
            ("Accuracy", "accuracy", "percent"),
            ("Macro F1", "f1_macro", "percent"),
            ("Balanced accuracy", "balanced_accuracy", "percent"),
            ("ROC-AUC · OvR", "roc_auc_ovr_macro", "percent"),
        ]
    elif task == "regression":
        specs = [
            ("RMSE", "RMSE", "number"),
            ("MAE", "MAE", "number"),
            ("R²", "R2", "number"),
            ("CV RMSE", "cv_rmse", "number"),
        ]
    else:
        specs = [
            ("Silhouette", "silhouette", "number"),
            ("Davies–Bouldin", "davies_bouldin", "number"),
            ("Stability ARI", "stability_ari_mean", "number"),
            ("Clusters", "n_clusters", "rows"),
        ]
    cols = st.columns(len(specs))
    for col, (label, key, mode) in zip(cols, specs):
        value = row.get(key)
        shown = _fmt(value, mode)
        col.metric(label, shown)


def _render_family_comparison(
    family_rows: pd.DataFrame,
    trials: pd.DataFrame,
    task: str,
) -> None:
    st.subheader("Model-family comparison")
    if family_rows.empty:
        st.info("No family-level export is available for this algorithm.")
    else:
        view = family_rows.copy()
        if task == "classification":
            primary = "validation_f1_macro" if "validation_f1_macro" in view else "validation_score"
            cv_name = "cv_best_score"
            direction = False
            caption = "Families are ranked by validation Macro F1. CV scores are from the training folds."
        elif task == "regression":
            primary = "validation_rmse" if "validation_rmse" in view else "validation_score"
            cv_name = "cv_rmse_from_neg_score" if "cv_rmse_from_neg_score" in view else "cv_best_score"
            direction = True
            caption = "Lower validation RMSE is better. The stored CV score may be a negative RMSE scorer."
        else:
            primary = "validation_silhouette" if "validation_silhouette" in view else "validation_score"
            cv_name = "cv_silhouette_mean" if "cv_silhouette_mean" in view else "cv_best_score"
            direction = False
            caption = "Higher validation Silhouette is better; cluster coverage and minimum-cluster share are also audited."

        display_columns = ["variant", "sample_rows"]
        if task == "regression":
            cv_values = pd.to_numeric(view[cv_name], errors="coerce") if cv_name in view else pd.Series(np.nan, index=view.index)
            view["CV RMSE"] = -cv_values if cv_values.notna().any() and cv_values.median() < 0 else cv_values
            view["Validation RMSE"] = pd.to_numeric(view[primary], errors="coerce") if primary in view else np.nan
            display_columns.extend(["CV RMSE", "Validation RMSE"])
        else:
            for col in (cv_name, primary):
                if col in view and col not in display_columns:
                    display_columns.append(col)
        for col in ("validation_accuracy", "validation_f1_macro",
                    "validation_davies_bouldin", "cv_silhouette_mean", "tuning_seconds",
                    "selection_eligible"):
            if col in view and col not in display_columns:
                display_columns.append(col)
        if primary in view:
            view = view.sort_values(primary, ascending=direction, na_position="last")
        st.caption(caption)
        family_display_names = {
            "variant": "Model family",
            "sample_rows": "Training rows",
            "cv_best_score": (
                "Best CV Macro F1" if task == "classification"
                else "Best CV score"
            ),
            "validation_score": "Validation score",
            "validation_f1_macro": "Validation Macro F1",
            "validation_accuracy": "Validation accuracy",
            "validation_silhouette": "Validation Silhouette",
            "cv_silhouette_mean": "Mean CV Silhouette",
            "validation_davies_bouldin": "Validation Davies–Bouldin",
            "tuning_seconds": "Tuning time (s)",
            "selection_eligible": "Eligible for selection",
        }
        family_table = view[display_columns].rename(columns=family_display_names)
        if task == "classification":
            family_table = _format_percentage_columns(
                family_table,
                ["Best CV Macro F1", "Validation Macro F1", "Validation accuracy"],
            )
        st.dataframe(family_table, use_container_width=True, hide_index=True)

        if primary in view and view[primary].notna().any():
            chart_rows = view.dropna(subset=[primary]).copy()
            chart = px.bar(
                chart_rows.sort_values(primary, ascending=direction),
                x=primary,
                y="variant",
                orientation="h",
                color="variant",
                text=primary,
                title="Validation performance by model family",
                hover_data=[x for x in ["sample_rows", "cv_splits", "tuning_seconds"] if x in chart_rows],
            )
            if task == "classification":
                chart.update_traces(texttemplate="%{text:.1%}", textposition="outside", cliponaxis=False)
                chart.update_layout(xaxis_tickformat=".0%")
            else:
                chart.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
            chart.update_layout(showlegend=False, xaxis_title=primary, yaxis_title="")
            chart.update_layout(margin=dict(l=10, r=40, t=55, b=20), height=max(300, 75 * len(chart_rows)))
            st.plotly_chart(chart, use_container_width=True)

        st.markdown("#### Best configuration found in each family")
        for _, family in family_rows.iterrows():
            name = str(family.get("variant", "Model family"))
            params = _parse_json_value(family.get("best_params"))
            with st.expander(name, expanded=False):
                left, right = st.columns(2)
                left.metric("Training sample", _fmt(family.get("sample_rows"), "rows"))
                right.metric("Tuning time", _fmt(family.get("tuning_seconds"), "seconds"))
                st.json(params if params else {"note": "No parameter dictionary exported."})

    trial_family_column = (
        "variant" if "variant" in trials.columns and trials["variant"].notna().any()
        else "family" if "family" in trials.columns
        else None
    )
    if not trials.empty and trial_family_column:
        st.markdown("#### Cross-validation score distribution")
        score_col = (
            "mean_test_score" if task in {"classification", "regression"}
            else "cv_silhouette_mean"
        )
        if score_col in trials.columns:
            chart_data = trials.copy()
            chart_data[score_col] = pd.to_numeric(chart_data[score_col], errors="coerce")
            chart_data = chart_data.dropna(subset=[score_col])
            if task == "regression":
                if "cv_rmse_from_neg_score" in chart_data.columns and chart_data["cv_rmse_from_neg_score"].notna().any():
                    score_col = "cv_rmse_from_neg_score"
                    chart_data[score_col] = pd.to_numeric(chart_data[score_col], errors="coerce")
                    title = "Cross-validation RMSE by tested configuration · lower is better"
                else:
                    chart_data[score_col] = -chart_data[score_col]
                    title = "Cross-validation RMSE proxy · lower is better"
                y_title = "CV RMSE"
            else:
                title = (
                    "Cross-validation Silhouette by tested configuration"
                    if task == "clustering"
                    else "Cross-validation Macro F1 by tested configuration"
                )
                y_title = "CV Silhouette" if task == "clustering" else "CV Macro F1"
            chart = px.strip(
                chart_data,
                x=trial_family_column,
                y=score_col,
                color=trial_family_column,
                hover_data=[x for x in [
                    "rank_test_score", "trial_rank_within_algorithm", "sample_rows",
                    "candidate", "cv_folds", "cv_silhouette_std", "std_test_score",
                ] if x in chart_data],
                title=title,
            )
            chart.update_layout(showlegend=False, xaxis_title="", yaxis_title=y_title, height=350)
            if task == "classification":
                chart.update_yaxes(tickformat=".0%")
            st.plotly_chart(chart, use_container_width=True)


def _render_parameter_trials(trials: pd.DataFrame, task: str) -> None:
    st.subheader("Hyperparameter experiments")
    st.caption(
        "The table contains the configurations actually sampled and evaluated during this run. "
        "It is not a claim that every possible value in the search space was tested."
    )
    if trials.empty:
        st.info("No parameter-trial export is available.")
        return

    family_column = (
        "variant" if "variant" in trials.columns and trials["variant"].notna().any()
        else "family"
    )
    if family_column not in trials.columns:
        st.dataframe(trials, use_container_width=True, hide_index=True)
        return

    family_names = sorted(trials[family_column].dropna().astype(str).unique().tolist())
    selected_family = st.selectbox(
        "Filter by model family",
        ["All families", *family_names],
        key=f"parameter_family_{str(trials.get('algorithm_id', pd.Series(['algo'])).iloc[0])}",
    )
    view = trials.copy()
    if selected_family != "All families":
        view = view[view[family_column].astype(str).eq(selected_family)].copy()

    if task == "clustering":
        for col in ("cv_silhouette_mean", "cv_silhouette_std", "cv_davies_bouldin_mean",
                    "cv_calinski_harabasz_mean", "fit_seconds_total", "cv_min_cluster_share_min",
                    "cv_cluster_coverage_min"):
            if col in view:
                view[col] = pd.to_numeric(view[col], errors="coerce")
        sort_column = "cv_silhouette_mean" if "cv_silhouette_mean" in view else None
        if sort_column:
            view = view.sort_values(sort_column, ascending=False, na_position="last")
        columns = [
            x for x in ["family", "candidate", "cv_folds", "cv_silhouette_mean",
                        "cv_silhouette_std", "cv_davies_bouldin_mean",
                        "cv_calinski_harabasz_mean", "cv_min_cluster_share_min",
                        "cv_cluster_coverage_min", "fit_seconds_total", "parameters"]
            if x in view.columns
        ]
        config_col = "parameters"
    else:
        for col in ("rank_test_score", "mean_test_score", "std_test_score",
                    "mean_fit_time", "mean_score_time", "sample_rows",
                    "cv_rmse_from_neg_score"):
            if col in view:
                view[col] = pd.to_numeric(view[col], errors="coerce")
        if task == "regression":
            if "cv_rmse_from_neg_score" in view and view["cv_rmse_from_neg_score"].notna().any():
                view["CV RMSE"] = view["cv_rmse_from_neg_score"]
            elif "mean_test_score" in view:
                view["CV RMSE"] = -view["mean_test_score"]
            else:
                view["CV RMSE"] = np.nan
            if "std_test_score" in view:
                view["CV RMSE std"] = view["std_test_score"]
            sort_keys = [x for x in ["variant", "CV RMSE"] if x in view.columns]
            ascending = [True, True][:len(sort_keys)]
            columns = [
                x for x in ["variant", "sample_rows", "CV RMSE", "CV RMSE std",
                            "mean_fit_time", "mean_score_time", "params"]
                if x in view.columns
            ]
        else:
            sort_keys = [x for x in ["variant", "rank_test_score"] if x in view.columns]
            ascending = [True, True][:len(sort_keys)]
            columns = [
                x for x in ["variant", "rank_test_score", "sample_rows", "mean_test_score",
                            "std_test_score", "mean_fit_time", "mean_score_time",
                            "family_best_cv_score", "family_best_validation_score", "params"]
                if x in view.columns
            ]
        if sort_keys:
            view = view.sort_values(sort_keys, ascending=ascending, na_position="last")
        config_col = "params"

    # Render configurations as readable JSON strings rather than opaque Python reprs.
    if config_col in view.columns:
        view[config_col] = view[config_col].map(
            lambda value: json.dumps(_parse_json_value(value), ensure_ascii=False, indent=2)
        )
    if task == "clustering":
        column_names = {
            "family": "Model family",
            "candidate": "Candidate",
            "cv_folds": "CV folds",
            "cv_silhouette_mean": "Mean CV Silhouette",
            "cv_silhouette_std": "CV Silhouette std",
            "cv_davies_bouldin_mean": "Mean CV Davies–Bouldin",
            "cv_calinski_harabasz_mean": "Mean CV Calinski–Harabasz",
            "cv_min_cluster_share_min": "Minimum cluster share",
            "cv_cluster_coverage_min": "Minimum cluster coverage",
            "fit_seconds_total": "Total fit time (s)",
            "parameters": "Tested parameters",
        }
    elif task == "regression":
        column_names = {
            "variant": "Model family",
            "sample_rows": "Training rows",
            "CV RMSE": "CV RMSE",
            "CV RMSE std": "CV RMSE std",
            "mean_fit_time": "Mean fit time (s)",
            "mean_score_time": "Mean scoring time (s)",
            "params": "Tested parameters",
        }
    else:
        column_names = {
            "variant": "Model family",
            "rank_test_score": "CV rank",
            "sample_rows": "Training rows",
            "mean_test_score": "Mean CV Macro F1",
            "std_test_score": "CV Macro F1 std",
            "mean_fit_time": "Mean fit time (s)",
            "mean_score_time": "Mean scoring time (s)",
            "family_best_cv_score": "Best family CV Macro F1",
            "family_best_validation_score": "Best family validation Macro F1",
            "params": "Tested parameters",
        }
    trial_table = view[columns].rename(columns=column_names)
    if task == "classification":
        trial_table = _format_percentage_columns(
            trial_table,
            [
                "Mean CV Macro F1",
                "CV Macro F1 std",
                "Best family CV Macro F1",
                "Best family validation Macro F1",
            ],
        )
    st.dataframe(trial_table, use_container_width=True, hide_index=True, height=470)

    st.markdown("#### Compare selected configurations")
    comparison_rows = view.reset_index(drop=True).copy()
    labels: list[str] = []
    for position, trial in comparison_rows.iterrows():
        family_name = str(trial.get(family_column, trial.get("family", "Model family")))
        if task == "clustering":
            score_value = _numeric(trial, "cv_silhouette_mean")
            score_text = f"CV Silhouette {score_value:.3f}" if score_value is not None else "CV score unavailable"
            candidate = trial.get("candidate", position + 1)
            label = f"{family_name} · candidate {candidate} · {score_text}"
        elif task == "regression":
            score_value = _numeric(trial, "CV RMSE")
            score_text = f"CV RMSE {score_value:.2f}" if score_value is not None else "CV score unavailable"
            label = f"{family_name} · trial {position + 1} · {score_text}"
        else:
            score_value = _numeric(trial, "mean_test_score")
            score_text = f"CV Macro F1 {score_value:.3f}" if score_value is not None else "CV score unavailable"
            rank = trial.get("rank_test_score", "—")
            label = f"{family_name} · rank {rank} · {score_text}"
        labels.append(label)

    seen_labels: dict[str, int] = {}
    unique_labels: list[str] = []
    for label in labels:
        seen_labels[label] = seen_labels.get(label, 0) + 1
        unique_labels.append(label if seen_labels[label] == 1 else f"{label} · #{seen_labels[label]}")
    lookup = {label: position for position, label in enumerate(unique_labels)}

    selected_labels = st.multiselect(
        "Select up to three tested configurations",
        options=unique_labels,
        default=unique_labels[:min(2, len(unique_labels))],
        max_selections=3,
        key=f"compare_parameter_trials_{str(trials.get('algorithm_id', pd.Series(['algo'])).iloc[0])}",
        help="Choose configurations from the currently selected model family filter.",
    )
    if selected_labels:
        comparison_columns = st.columns(len(selected_labels))
        for column, label in zip(comparison_columns, selected_labels):
            trial = comparison_rows.iloc[lookup[label]]
            with column:
                st.markdown(f"**{label}**")
                if task == "clustering":
                    score = _numeric(trial, "cv_silhouette_mean")
                    std = _numeric(trial, "cv_silhouette_std")
                    metric_label = "CV Silhouette"
                    metric_value = _fmt(score)
                    fit_seconds = _numeric(trial, "fit_seconds_total")
                    fit_label = "Total CV fit time"
                    params_value = _parse_json_value(trial.get("parameters"))
                elif task == "regression":
                    score = _numeric(trial, "CV RMSE")
                    std = _numeric(trial, "CV RMSE std")
                    metric_label = "CV RMSE"
                    metric_value = _fmt(score)
                    fit_seconds = _numeric(trial, "mean_fit_time")
                    fit_label = "Mean fit time"
                    params_value = _parse_json_value(trial.get("params"))
                else:
                    score = _numeric(trial, "mean_test_score")
                    std = _numeric(trial, "std_test_score")
                    metric_label = "CV Macro F1"
                    metric_value = _fmt(score, "percent")
                    fit_seconds = _numeric(trial, "mean_fit_time")
                    fit_label = "Mean fit time"
                    params_value = _parse_json_value(trial.get("params"))
                st.metric(metric_label, metric_value, delta=(f"± {_fmt(std)}" if std is not None else None))
                if fit_seconds is not None:
                    st.caption(f"{fit_label}: {fit_seconds:.3f} s")
                st.json(params_value if params_value else {"note": "No parameter dictionary exported."})

    used_parameters: dict[str, str] = {}
    for _, trial in comparison_rows.iterrows():
        parsed = _parse_json_value(trial.get(config_col))
        for parameter_name, _parameter_value in _flatten_parameter_items(parsed):
            description = _parameter_description(parameter_name)
            if description:
                used_parameters[parameter_name] = description
    if used_parameters:
        with st.expander("What do these hyperparameters control?", expanded=False):
            guide_frame = pd.DataFrame(
                [{"Parameter": key, "What it controls": value} for key, value in sorted(used_parameters.items())]
            )
            st.dataframe(guide_frame, use_container_width=True, hide_index=True)

    st.download_button(
        "Download filtered parameter trials",
        view.to_csv(index=False),
        file_name=f"{selected_family.lower().replace(' ', '_')}_parameter_trials.csv",
        mime="text/csv",
        key=f"download_trials_{selected_family}",
    )


def render_algorithm_workbench(metrics: pd.DataFrame, metrics_dir: Path) -> None:
    st.markdown(
        "<div class='kicker'>ALGORITHM DEEP DIVE</div>"
        "<h1>Algorithm Results</h1>"
        "<p class='muted'>Choose any of the seven algorithms to review its test results, compare the "
        "model variants that were evaluated, and inspect the selected and tested hyperparameters.</p>",
        unsafe_allow_html=True,
    )
    if metrics.empty or "algorithm_id" not in metrics.columns:
        st.error("The consolidated algorithm metrics are missing. Run Notebook 00 in Full mode first.")
        return

    order = [
        "decision_tree", "logistic_regression", "svm", "knn",
        "naive_bayes", "linear_regression", "kmeans",
    ]
    available_ids = [
        key for key in order
        if metrics["algorithm_id"].astype(str).eq(key).any()
    ]
    if not available_ids:
        st.warning("No recognized algorithm IDs were found in the benchmark file.")
        return
    labels = {key: ALGORITHM_CATALOG[key]["name"] for key in available_ids}
    chosen_name = st.selectbox(
        "Choose an algorithm",
        [labels[key] for key in available_ids],
        index=0,
        key="algorithm_workbench_selector",
    )
    algorithm_id = next(key for key in available_ids if labels[key] == chosen_name)
    meta = ALGORITHM_CATALOG[algorithm_id]
    row_frame = metrics[metrics["algorithm_id"].astype(str).eq(algorithm_id)]
    row_frame = row_frame[row_frame.get("benchmark_eligible", pd.Series(True, index=row_frame.index)).astype(str).str.lower().isin(["true", "1"])]
    if row_frame.empty:
        row_frame = metrics[metrics["algorithm_id"].astype(str).eq(algorithm_id)]
    row = row_frame.iloc[0]

    families, trials = _load_algorithm_data(metrics_dir, algorithm_id)
    params = _parse_json_value(row.get("best_params"))
    quality = str(row.get("quality_status", "not recorded"))
    st.markdown(
        f"<div class='algo-hero'><div><span class='algo-tag'>{TASK_LABELS[meta['task']]}</span>"
        f"<span class='algo-tag'>{meta['target']}</span>"
        f"<span class='algo-tag'>Quality: {quality}</span></div>"
        f"<h2>{meta['name']}</h2><p>{meta['summary']}</p>"
        f"<div class='algo-selected'><b>Selected winner:</b> {row.get('selected_variant', '—')}</div></div>",
        unsafe_allow_html=True,
    )

    _task_metric_cards(row, meta["task"])
    info_cols = st.columns(4)
    info_cols[0].metric("Training rows", _fmt(row.get("train_rows"), "rows"))
    info_cols[1].metric("Validation rows", _fmt(row.get("validation_rows"), "rows"))
    info_cols[2].metric("Test rows", _fmt(row.get("test_rows"), "rows"))
    info_cols[3].metric("CV folds", _fmt(row.get("cv_splits"), "rows"))
    st.caption(
        f"Run mode: {str(row.get('run_mode', 'unknown')).upper()} · "
        f"Benchmark status: {quality} · "
        f"Tuning time: {_fmt(row.get('tuning_seconds'), 'seconds')}"
    )

    tab_performance, tab_families, tab_params, tab_report = st.tabs(
        ["Performance", "Model families", "Parameter trials", "Model report"]
    )
    with tab_performance:
        if meta["task"] == "classification":
            low = _numeric(row, "test_f1_macro_bootstrap_ci_low")
            high = _numeric(row, "test_f1_macro_bootstrap_ci_high")
            if low is not None and high is not None:
                st.info(f"Macro F1 bootstrap 95% interval: **{low:.1%} – {high:.1%}**.")
            cols = [x for x in [
                "accuracy", "balanced_accuracy", "precision_macro", "recall_macro",
                "f1_macro", "f1_weighted", "roc_auc_ovr_macro", "average_precision_macro",
                "log_loss_multiclass", "brier_score_multiclass", "top_label_ece",
            ] if x in row.index]
            chart_data = pd.DataFrame({
                "Metric": ["Accuracy", "Balanced accuracy", "Macro F1", "Weighted F1"],
                "Score": [_numeric(row, k) for k in ["accuracy", "balanced_accuracy", "f1_macro", "f1_weighted"]],
            }).dropna()
            if not chart_data.empty:
                chart = px.bar(chart_data, x="Metric", y="Score", text="Score",
                               title="Held-out test performance", color="Metric")
                chart.update_traces(texttemplate="%{text:.1%}", textposition="outside", cliponaxis=False)
                chart.update_layout(showlegend=False, yaxis_tickformat=".0%", yaxis_range=[0, 1], height=330)
                st.plotly_chart(chart, use_container_width=True)
            performance_names = {
                "accuracy": "Accuracy",
                "balanced_accuracy": "Balanced accuracy",
                "precision_macro": "Macro precision",
                "recall_macro": "Macro recall",
                "f1_macro": "Macro F1",
                "f1_weighted": "Weighted F1",
                "roc_auc_ovr_macro": "ROC-AUC · OvR",
                "average_precision_macro": "Average precision · macro",
                "log_loss_multiclass": "Multiclass log loss",
                "brier_score_multiclass": "Multiclass Brier score",
                "top_label_ece": "Top-label calibration error",
            }
            performance_table = pd.DataFrame([row[cols].to_dict()]).rename(columns=performance_names)
            performance_table = _format_percentage_columns(
                performance_table,
                [
                    "Accuracy", "Balanced accuracy", "Macro precision", "Macro recall",
                    "Macro F1", "Weighted F1", "ROC-AUC · OvR", "Average precision · macro",
                    "Top-label calibration error",
                ],
            )
            st.dataframe(performance_table, use_container_width=True, hide_index=True)
        elif meta["task"] == "regression":
            chart_data = pd.DataFrame({
                "Metric": ["MAE", "RMSE", "Baseline RMSE"],
                "Value": [_numeric(row, "MAE"), _numeric(row, "RMSE"), _numeric(row, "baseline_test_rmse")],
            }).dropna()
            chart = px.bar(chart_data, x="Metric", y="Value", color="Metric",
                           title="Test error versus baseline")
            chart.update_layout(showlegend=False, height=330)
            st.plotly_chart(chart, use_container_width=True)
            st.metric("Test RMSE improvement vs baseline",
                      _fmt(_numeric(row, "test_rmse_improvement_vs_baseline_pct") / 100
                           if _numeric(row, "test_rmse_improvement_vs_baseline_pct") is not None else None,
                           "percent"))
        else:
            chart_data = pd.DataFrame({
                "Metric": ["Silhouette", "Stability ARI"],
                "Score": [_numeric(row, "silhouette"), _numeric(row, "stability_ari_mean")],
            }).dropna()
            chart = px.bar(chart_data, x="Metric", y="Score", color="Metric",
                           title="Cluster separation and stability")
            chart.update_layout(showlegend=False, height=330)
            st.plotly_chart(chart, use_container_width=True)
            st.info("External ARI/NMI use Cover_Type only as a diagnostic label; clustering remains unsupervised.")

    with tab_families:
        _render_family_comparison(families, trials, meta["task"])

    with tab_params:
        st.subheader("Final selected hyperparameters")
        if params:
            st.json(params)
        else:
            st.info("The final selected parameter dictionary was not included in the consolidated metrics.")
        st.divider()
        _render_parameter_trials(trials, meta["task"])

    with tab_report:
        card = _load_card(metrics_dir, f"{meta['prefix']}_model_card.json")
        if card:
            with st.expander("Model card · protocol and limitations", expanded=False):
                st.json(card)
        report_file = metrics_dir / f"{meta['prefix']}_class_report.csv"
        if meta["task"] == "classification" and report_file.is_file():
            st.subheader("Per-class test performance")
            report = _load_export(metrics_dir, report_file.name)
            if not report.empty:
                numeric_cols = [c for c in ["precision", "recall", "f1-score"] if c in report]
                report_display = _format_percentage_columns(report, numeric_cols)
                st.dataframe(report_display, use_container_width=True, hide_index=True)
                label_col = report.columns[0]
                if numeric_cols:
                    melted = report[report[label_col].astype(str).str.match(r"^[1-7]$")].melt(
                        id_vars=[label_col], value_vars=numeric_cols,
                        var_name="Metric", value_name="Score",
                    )
                    if not melted.empty:
                        chart = px.bar(melted, x=label_col, y="Score", color="Metric",
                                       barmode="group", title="Metrics by Cover_Type class")
                        chart.update_layout(xaxis_title="Cover_Type class", yaxis_tickformat=".0%", height=350)
                        st.plotly_chart(chart, use_container_width=True)
        importance_file = metrics_dir / f"{meta['prefix']}_feature_importance.csv"
        if importance_file.is_file():
            importance = _load_export(metrics_dir, importance_file.name)
            if not importance.empty:
                st.subheader("Feature importance")
                st.dataframe(importance.head(20), use_container_width=True, hide_index=True)
        st.download_button(
            "Download algorithm metrics",
            pd.DataFrame([row]).to_csv(index=False),
            file_name=f"{algorithm_id}_metrics.csv",
            mime="text/csv",
            key=f"download_algorithm_metrics_{algorithm_id}",
        )


def render_cross_algorithm_benchmark(metrics: pd.DataFrame, metrics_dir: Path) -> None:
    st.markdown(
        "<div class='kicker'>MODEL COMPARISON</div>"
        "<h1>All Algorithms Comparison</h1>"
        "<p class='muted'>Compare the algorithms using metrics that match each task. Classification, "
        "regression and clustering stay in separate leaderboards so unlike scores are never mixed.</p>",
        unsafe_allow_html=True,
    )
    if metrics.empty:
        st.error("No consolidated results found. Execute Notebook 09 after a successful Full run.")
        return

    task_label = st.selectbox(
        "Benchmark task",
        ["Classification", "Regression", "Clustering"],
        index=0,
        key="cross_algorithm_task",
    )
    task = {v: k for k, v in TASK_LABELS.items()}[task_label]
    view = metrics[metrics["task"].astype(str).str.lower().eq(task)].copy()
    if "run_mode" in view:
        view = view[view["run_mode"].astype(str).str.lower().eq("full")]
    if "benchmark_eligible" in view:
        eligible = view["benchmark_eligible"].astype(str).str.lower().isin(["true", "1"])
        view = view[eligible].copy()

    if view.empty:
        st.warning(f"No eligible Full-mode {task_label.lower()} results are available.")
        return

    sort_specs: dict[str, tuple[str, bool, str]] = {
        "classification": {
            "Macro F1": ("f1_macro", False, "Higher is better"),
            "Accuracy": ("accuracy", False, "Higher is better"),
            "Balanced accuracy": ("balanced_accuracy", False, "Higher is better"),
            "Macro precision": ("precision_macro", False, "Higher is better"),
            "Macro recall": ("recall_macro", False, "Higher is better"),
            "ROC-AUC · OvR": ("roc_auc_ovr_macro", False, "Higher is better"),
        },
        "regression": {
            "RMSE": ("RMSE", True, "Lower is better"),
            "MAE": ("MAE", True, "Lower is better"),
            "R²": ("R2", False, "Higher is better"),
        },
        "clustering": {
            "Silhouette": ("silhouette", False, "Higher is better"),
            "Davies–Bouldin": ("davies_bouldin", True, "Lower is better"),
            "Calinski–Harabasz": ("calinski_harabasz", False, "Higher is better"),
            "Stability ARI": ("stability_ari_mean", False, "Higher is better"),
        },
    }
    choices = sort_specs[task]
    metric_label = st.selectbox("Primary comparison metric", list(choices), key=f"benchmark_metric_{task}")
    metric_col, ascending, direction_text = choices[metric_label]
    if metric_col not in view:
        st.warning(f"The selected metric {metric_col} is not available.")
        return
    view[metric_col] = pd.to_numeric(view[metric_col], errors="coerce")
    view = view.dropna(subset=[metric_col]).sort_values(metric_col, ascending=ascending).reset_index(drop=True)
    if view.empty:
        st.warning("No finite values are available for this metric.")
        return

    if task == "classification":
        direct_latency = pd.to_numeric(
            view.get("prediction_ms_per_row", pd.Series(np.nan, index=view.index)),
            errors="coerce",
        )
        prediction_seconds = pd.to_numeric(
            view.get("prediction_seconds", pd.Series(np.nan, index=view.index)),
            errors="coerce",
        )
        scored_rows = pd.to_numeric(
            view.get("test_rows", pd.Series(np.nan, index=view.index)),
            errors="coerce",
        )
        derived_latency = 1000.0 * prediction_seconds / scored_rows.replace(0, np.nan)
        view["inference_ms_per_row"] = direct_latency.where(direct_latency.notna(), derived_latency)

    winner = view.iloc[0]
    label_cols = st.columns(4)
    label_cols[0].metric("Top algorithm family", str(winner["algorithm"]))
    label_cols[1].metric(metric_label, _fmt(winner[metric_col], "percent" if task == "classification" else "number"))
    label_cols[2].metric("Eligible algorithms", f"{len(view)} / {len(metrics[metrics['task'].astype(str).str.lower().eq(task)])}")
    label_cols[3].metric("Evaluation mode", "FULL")
    st.caption(
        f"Ranking direction: {direction_text}. Only benchmark-eligible Full-mode records are shown. "
        f"Selected family variant: {winner.get('selected_variant', 'not recorded')}."
    )

    chart_data = view[["algorithm", metric_col]].copy()
    chart_data[metric_col] = pd.to_numeric(chart_data[metric_col], errors="coerce")
    chart = px.bar(
        chart_data.sort_values(metric_col, ascending=ascending),
        x=metric_col, y="algorithm", orientation="h", color="algorithm",
        text=metric_col, title=f"{task_label} leaderboard · {metric_label}",
    )
    if task == "classification":
        chart.update_traces(texttemplate="%{text:.1%}", textposition="outside", cliponaxis=False)
        chart.update_layout(xaxis_tickformat=".0%", xaxis_range=[0, 1.08])
    else:
        chart.update_traces(texttemplate="%{text:.4f}", textposition="outside", cliponaxis=False)
    chart.update_layout(showlegend=False, xaxis_title=metric_label, yaxis_title="",
                        height=max(340, 78 * len(chart_data)), margin=dict(l=10, r=60, t=55, b=20))
    st.plotly_chart(chart, use_container_width=True)

    if task == "classification":
        table_cols = [c for c in [
            "algorithm", "selected_variant", "accuracy", "balanced_accuracy",
            "precision_macro", "recall_macro", "f1_macro", "f1_weighted",
            "roc_auc_ovr_macro", "train_rows", "test_rows",
            "test_f1_macro_bootstrap_ci_low", "test_f1_macro_bootstrap_ci_high",
            "inference_ms_per_row", "artifact_size_mb", "tuning_seconds",
        ] if c in view.columns]
    elif task == "regression":
        table_cols = [c for c in [
            "algorithm", "selected_variant", "MAE", "RMSE", "R2",
            "cv_rmse", "validation_rmse", "train_rows", "test_rows",
        ] if c in view.columns]
    else:
        table_cols = [c for c in [
            "algorithm", "selected_variant", "n_clusters", "silhouette",
            "silhouette_ci_95_low", "silhouette_ci_95_high",
            "davies_bouldin", "calinski_harabasz", "stability_ari_mean",
            "train_rows", "test_rows",
        ] if c in view.columns]
    st.subheader("Benchmark leaderboard")
    benchmark_names = {
        "algorithm": "Algorithm",
        "selected_variant": "Selected model",
        "accuracy": "Accuracy",
        "balanced_accuracy": "Balanced accuracy",
        "precision_macro": "Macro precision",
        "recall_macro": "Macro recall",
        "f1_macro": "Macro F1",
        "f1_weighted": "Weighted F1",
        "roc_auc_ovr_macro": "ROC-AUC · OvR",
        "train_rows": "Training rows",
        "test_rows": "Test rows",
        "test_f1_macro_bootstrap_ci_low": "Macro F1 CI · lower",
        "test_f1_macro_bootstrap_ci_high": "Macro F1 CI · upper",
        "inference_ms_per_row": "Inference ms / row",
        "artifact_size_mb": "Model size (MB)",
        "tuning_seconds": "Tuning time (s)",
        "MAE": "MAE",
        "RMSE": "RMSE",
        "R2": "R²",
        "cv_rmse": "CV RMSE",
        "validation_rmse": "Validation RMSE",
        "n_clusters": "Clusters",
        "silhouette": "Silhouette",
        "silhouette_ci_95_low": "Silhouette CI · lower",
        "silhouette_ci_95_high": "Silhouette CI · upper",
        "davies_bouldin": "Davies–Bouldin",
        "calinski_harabasz": "Calinski–Harabasz",
        "stability_ari_mean": "Stability ARI",
    }
    leaderboard_table = view[table_cols].rename(columns=benchmark_names)
    if task == "classification":
        leaderboard_table = _format_percentage_columns(
            leaderboard_table,
            [
                "Accuracy", "Balanced accuracy", "Macro precision", "Macro recall",
                "Macro F1", "Weighted F1", "ROC-AUC · OvR",
                "Macro F1 CI · lower", "Macro F1 CI · upper",
            ],
        )
    st.dataframe(leaderboard_table, use_container_width=True, hide_index=True)

    with st.expander("Selected hyperparameter comparison", expanded=False):
        parameter_records: list[dict[str, str]] = []
        full_configurations: list[tuple[str, str, Any]] = []
        for _, model_row in view.iterrows():
            algorithm_name = str(model_row.get("algorithm", "Algorithm"))
            selected_name = str(model_row.get("selected_variant", "Not recorded"))
            parameter_records.append({
                "Parameter": "Selected model family",
                "Algorithm": algorithm_name,
                "Value": selected_name,
            })
            parsed_params = _parse_json_value(model_row.get("best_params"))
            full_configurations.append((algorithm_name, selected_name, parsed_params))
            flattened_params = _flatten_parameter_items(parsed_params)
            for parameter_name, parameter_value in flattened_params:
                display_value = (
                    json.dumps(parameter_value, ensure_ascii=False, sort_keys=True)
                    if isinstance(parameter_value, (dict, list))
                    else str(parameter_value)
                )
                display_value = display_value.replace("\n", " ")
                if len(display_value) > 100:
                    display_value = display_value[:97] + "..."
                parameter_records.append({
                    "Parameter": parameter_name,
                    "Algorithm": algorithm_name,
                    "Value": display_value,
                })

        if parameter_records:
            parameter_long = pd.DataFrame(parameter_records)
            parameter_matrix = (
                parameter_long.pivot_table(
                    index="Parameter",
                    columns="Algorithm",
                    values="Value",
                    aggfunc="first",
                    sort=True,
                )
                .reset_index()
                .fillna("—")
            )
            st.caption(
                "Each column is the selected configuration for one algorithm. A dash means the "
                "parameter was not part of that model's configuration. Parameter meanings can "
                "differ between estimator families even when the key name is the same."
            )
            st.dataframe(parameter_matrix, use_container_width=True, hide_index=True)
            st.download_button(
                "Download selected configurations",
                parameter_matrix.to_csv(index=False),
                file_name=f"{task}_selected_hyperparameters.csv",
                mime="text/csv",
                key=f"download_hyperparameters_{task}",
            )
            st.markdown("**Full parameter dictionaries**")
            for algorithm_name, selected_name, configuration in full_configurations:
                st.markdown(f"**{algorithm_name} · {selected_name}**")
                st.json(
                    configuration
                    if configuration
                    else {"note": "No parameter dictionary was exported."}
                )
        else:
            st.info("No selected hyperparameter configurations were exported for this task.")

    st.download_button(
        "Download leaderboard CSV",
        view[table_cols].to_csv(index=False),
        file_name=f"{task}_algorithm_leaderboard.csv",
        mime="text/csv",
        key=f"download_benchmark_{task}",
    )

    if task == "classification":
        st.markdown("### Quality versus inference cost")
        efficiency = view.copy()
        efficiency["_macro_f1"] = pd.to_numeric(efficiency["f1_macro"], errors="coerce")
        efficiency["_latency_ms"] = pd.to_numeric(
            efficiency.get("inference_ms_per_row", pd.Series(np.nan, index=efficiency.index)),
            errors="coerce",
        )
        efficiency = efficiency.dropna(subset=["_macro_f1", "_latency_ms"])
        if not efficiency.empty:
            hover_columns = [
                c for c in ["train_rows", "test_rows", "artifact_size_mb", "tuning_seconds"]
                if c in efficiency.columns
            ]
            scatter = px.scatter(
                efficiency,
                x="_latency_ms",
                y="_macro_f1",
                color="algorithm",
                text="algorithm",
                hover_data=hover_columns,
                title="Held-out Macro F1 versus measured prediction latency",
                labels={
                    "_latency_ms": "Inference latency (ms / row) · lower is better",
                    "_macro_f1": "Held-out Macro F1 · higher is better",
                },
            )
            scatter.update_traces(textposition="top center")
            scatter.update_layout(
                xaxis_title="Inference latency (ms / row) · lower is better",
                yaxis_title="Held-out Macro F1 · higher is better",
                yaxis_tickformat=".0%",
                height=440,
            )
            st.plotly_chart(scatter, use_container_width=True)
            st.caption(
                "Where a per-row latency was not exported, it is calculated as prediction_seconds / test_rows. "
                "Measurements come from the recorded run and are hardware-dependent; they are not cloud-serving SLAs."
            )

        metric_help = {
            "Macro F1": "Unweighted average of the per-class F1 scores. It gives each Cover_Type class equal importance.",
            "Balanced accuracy": "Average recall across classes. Useful when class frequencies are uneven.",
            "Accuracy": "Fraction of all predictions that are correct. It can hide weak minority-class performance.",
            "ROC-AUC · OvR": "One-vs-rest ranking ability averaged across classes; it is not the same as a decision threshold's accuracy.",
            "Prediction latency": "Recorded inference time divided by the scored test-row count when a direct per-row measurement is absent.",
        }
        with st.expander("How to interpret classification quality and speed", expanded=False):
            st.dataframe(
                pd.DataFrame([{"Measure": key, "Interpretation": value} for key, value in metric_help.items()]),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("### Paired head-to-head tests")
        st.caption(
            "Every classifier below uses the same 10,000 held-out observations. "
            "Bootstrap intervals compare Macro F1; McNemar tests compare paired accuracy."
        )
        paired = _load_export(metrics_dir, "all_algorithms_paired_pairwise_tests.csv")
        paired_manifest = _load_card(metrics_dir, "all_algorithms_paired_comparison_manifest.json")
        expected_pairs = int(paired_manifest.get("pairwise_comparisons", -1) or -1)
        expected_rows = int(paired_manifest.get("shared_test_rows", -1) or -1)
        paired_status = str(paired_manifest.get("status", "missing")).lower()
        expected_algorithms = paired_manifest.get("algorithms", [])
        expected_pair_set = {
            frozenset((str(expected_algorithms[i]), str(expected_algorithms[j])))
            for i in range(len(expected_algorithms))
            for j in range(i + 1, len(expected_algorithms))
        } if isinstance(expected_algorithms, list) else set()
        observed_pair_set = (
            {
                frozenset((str(row["algorithm_a"]), str(row["algorithm_b"])))
                for _, row in paired.iterrows()
                if "algorithm_a" in paired.columns and "algorithm_b" in paired.columns
            }
            if not paired.empty else set()
        )
        expected_row_hash = str(paired_manifest.get("shared_test_row_id_sha256", ""))
        metric_row_hashes = (
            set(view["test_row_id_sha256"].dropna().astype(str))
            if "test_row_id_sha256" in view else set()
        )
        metric_test_sizes = (
            set(pd.to_numeric(view["test_rows"], errors="coerce").dropna().astype(int))
            if "test_rows" in view else set()
        )
        paired_is_valid = (
            paired_status == "passed"
            and not paired.empty
            and expected_pairs == len(paired)
            and expected_pairs == len(expected_pair_set)
            and observed_pair_set == expected_pair_set
            and expected_rows > 0
            and metric_test_sizes == {expected_rows}
            and len(metric_row_hashes) == 1
            and expected_row_hash in metric_row_hashes
        )
        if paired_is_valid:
            st.success(
                f"Paired-test manifest passed · {len(paired)} comparisons · "
                f"{expected_rows:,} shared test rows · "
                f"{int(paired_manifest.get('bootstrap_replicates', 0) or 0):,} bootstrap replicates."
            )
        elif paired.empty:
            st.info("Paired comparison results were not exported.")
        else:
            st.warning(
                "The paired-comparison manifest is missing, failed, or does not match the pairwise table. "
                "The leaderboard remains available, but paired significance results are hidden."
            )
        if paired_is_valid:
            paired_view = paired.copy()
            ci_low = pd.to_numeric(paired_view.get("paired_bootstrap_ci_low"), errors="coerce")
            ci_high = pd.to_numeric(paired_view.get("paired_bootstrap_ci_high"), errors="coerce")
            paired_view["Bootstrap evidence"] = np.where(
                (ci_low > 0) | (ci_high < 0),
                "95% CI excludes zero",
                "95% CI includes zero",
            )
            paired_view["McNemar evidence"] = np.where(
                paired_view.get("mcnemar_significant_holm_0_05", False).astype(str).str.lower().isin(["true", "1"]),
                "Significant after Holm",
                "Not significant after Holm",
            )
            paired_names = {
                "algorithm_a": "Algorithm A",
                "algorithm_b": "Algorithm B",
                "macro_f1_a": "Macro F1 · A",
                "macro_f1_b": "Macro F1 · B",
                "delta_macro_f1_a_minus_b": "Δ Macro F1 · A − B",
                "paired_bootstrap_ci_low": "Δ Macro F1 CI · lower",
                "paired_bootstrap_ci_high": "Δ Macro F1 CI · upper",
                "mcnemar_exact_p_value_accuracy": "McNemar exact p",
                "mcnemar_holm_adjusted_p_value": "Holm-adjusted p",
                "test_rows": "Paired test rows",
            }
            paired_cols = [
                c for c in [
                    "algorithm_a", "algorithm_b", "macro_f1_a", "macro_f1_b",
                    "delta_macro_f1_a_minus_b", "paired_bootstrap_ci_low",
                    "paired_bootstrap_ci_high", "Bootstrap evidence",
                    "mcnemar_exact_p_value_accuracy", "mcnemar_holm_adjusted_p_value",
                    "McNemar evidence", "test_rows",
                ] if c in paired_view.columns
            ]
            st.caption(
                "The bootstrap interval is for Macro F1 difference (Algorithm A minus Algorithm B). "
                "McNemar tests paired accuracy discordances; only its p-values receive Holm-Bonferroni correction."
            )
            paired_table = paired_view[paired_cols].rename(columns=paired_names)
            paired_table = _format_percentage_columns(
                paired_table,
                [
                    "Macro F1 · A", "Macro F1 · B", "Δ Macro F1 · A − B",
                    "Δ Macro F1 CI · lower", "Δ Macro F1 CI · upper",
                ],
            )
            for p_column in ["McNemar exact p", "Holm-adjusted p"]:
                if p_column in paired_table:
                    numeric_p = pd.to_numeric(paired_table[p_column], errors="coerce")
                    paired_table[p_column] = numeric_p.map(
                        lambda value: f"{value:.2e}" if pd.notna(value) else "—"
                    )
            st.dataframe(paired_table, use_container_width=True, hide_index=True)
            st.download_button(
                "Download paired tests",
                paired_view.to_csv(index=False),
                "classification_paired_comparisons.csv",
                "text/csv",
                key="download_paired_comparisons",
            )
        st.info(
            "Training caps and search spaces differ between algorithms. "
            "The held-out row IDs are identical, but training sample sizes are not. "
            "Bootstrap confidence intervals are nominal 95% and are not family-wise adjusted; McNemar p-values are Holm-Bonferroni adjusted."
        )
    elif len(view) == 1:
        st.info(
            "This task currently has one algorithm family in the project. "
            "Its metrics are reported independently; there is no cross-algorithm ranking to infer."
        )

    metric_guides = {
        "regression": [
            ("RMSE", "Penalizes large errors more strongly; lower is better."),
            ("MAE", "Average absolute error in the target's original unit (metres); lower is better."),
            ("R²", "Explained variance relative to a mean-prediction baseline; higher is better, but can be negative."),
        ],
        "clustering": [
            ("Silhouette", "Measures separation and cohesion; higher is better. Values near zero indicate overlapping clusters."),
            ("Davies–Bouldin", "Measures similarity between clusters; lower is better."),
            ("Calinski–Harabasz", "Ratio of between-cluster to within-cluster dispersion; higher is generally better for the same data."),
            ("Stability ARI", "Agreement between repeated clusterings; higher suggests more reproducible assignments."),
        ],
    }
    if task in metric_guides:
        with st.expander("Metric guide and interpretation", expanded=False):
            st.dataframe(
                pd.DataFrame(
                    [{"Metric": name, "How to read it": description} for name, description in metric_guides[task]]
                ),
                use_container_width=True,
                hide_index=True,
            )
            if task == "clustering":
                st.caption(
                    "K-Means uses the same input sample protocol within its own notebook. "
                    "External ARI/NMI against Cover_Type are diagnostic only and were not used for model selection."
                )

    audit = _load_export(metrics_dir, "all_algorithms_quality_audit.csv")
    if not audit.empty:
        with st.expander("Benchmark quality and provenance audit", expanded=False):
            audit_view = audit[audit["task"].astype(str).str.lower().eq(task)] if "task" in audit else audit
            st.dataframe(audit_view, use_container_width=True, hide_index=True)
            st.caption("Smoke-mode, stale, incomplete or non-finite records are excluded from this leaderboard.")


def render_overview_benchmark_brief(metrics: pd.DataFrame, metrics_dir: Path) -> None:
    """Show an evidence-led executive snapshot from the latest verified Notebook 09 export."""
    st.markdown("---")
    st.markdown("<div class='kicker'>EXPERIMENT INTELLIGENCE</div>", unsafe_allow_html=True)
    st.header("Benchmark Executive Brief")
    if metrics.empty:
        st.warning("Benchmark results are not available yet. Run Notebook 00 in Full mode.")
        return

    manifest = _load_card(metrics_dir, "all_algorithms_benchmark_manifest.json")
    eligible_frame = metrics.copy()
    if "run_mode" in eligible_frame:
        eligible_frame = eligible_frame[
            eligible_frame["run_mode"].astype(str).str.lower().eq("full")
        ]
    if "benchmark_eligible" in eligible_frame:
        eligible_frame = eligible_frame[
            eligible_frame["benchmark_eligible"].astype(str).str.lower().isin(["true", "1"])
        ]

    classification = eligible_frame[
        eligible_frame.get("task", pd.Series(index=eligible_frame.index, dtype=str))
        .astype(str).str.lower().eq("classification")
    ].copy()
    regression = eligible_frame[
        eligible_frame.get("task", pd.Series(index=eligible_frame.index, dtype=str))
        .astype(str).str.lower().eq("regression")
    ].copy()
    clustering = eligible_frame[
        eligible_frame.get("task", pd.Series(index=eligible_frame.index, dtype=str))
        .astype(str).str.lower().eq("clustering")
    ].copy()

    family_count = manifest.get("family_rows", "—")
    trial_count = manifest.get("parameter_trial_rows", "—")
    generated = str(manifest.get("generated_utc", "Timestamp not recorded"))
    manifest_verified = _canonical_export_matches_source_manifest(metrics_dir)
    run_modes = (
        set(eligible_frame["run_mode"].astype(str).str.lower())
        if "run_mode" in eligible_frame else set()
    )
    report_status = "FULL · VERIFIED" if manifest_verified and run_modes == {"full"} else "CHECK EXPORT"

    kpis = st.columns(4)
    kpis[0].metric("Eligible Full-run models", f"{len(eligible_frame)} / 7")
    kpis[1].metric("Compared model families", str(family_count))
    kpis[2].metric("Recorded tuning trials", str(trial_count))
    kpis[3].metric("Export integrity", report_status)
    st.caption(f"Notebook 09 benchmark report generated (UTC): {generated}")

    if not classification.empty:
        classification["_macro_f1"] = pd.to_numeric(classification.get("f1_macro"), errors="coerce")
        classification["_balanced"] = pd.to_numeric(classification.get("balanced_accuracy"), errors="coerce")
        classification["_accuracy"] = pd.to_numeric(classification.get("accuracy"), errors="coerce")
        classification["_latency_ms"] = pd.to_numeric(
            classification.get("prediction_ms_per_row", pd.Series(np.nan, index=classification.index)),
            errors="coerce",
        )
        prediction_seconds = pd.to_numeric(
            classification.get("prediction_seconds", pd.Series(np.nan, index=classification.index)),
            errors="coerce",
        )
        test_rows = pd.to_numeric(
            classification.get("test_rows", pd.Series(np.nan, index=classification.index)),
            errors="coerce",
        )
        derived = 1000.0 * prediction_seconds / test_rows.replace(0, np.nan)
        classification["_latency_ms"] = classification["_latency_ms"].where(
            classification["_latency_ms"].notna(), derived
        )

        strongest = classification.dropna(subset=["_macro_f1"]).sort_values("_macro_f1", ascending=False)
        most_balanced = classification.dropna(subset=["_balanced"]).sort_values("_balanced", ascending=False)
        fastest = classification.dropna(subset=["_latency_ms"]).sort_values("_latency_ms")
        smallest = classification.dropna(subset=["artifact_size_mb"]).sort_values("artifact_size_mb")

        st.subheader("Classification: different winners for different priorities")
        cards = st.columns(4)
        if not strongest.empty:
            row = strongest.iloc[0]
            cards[0].metric(
                "Best Macro F1 model",
                str(row.get("selected_variant", row["algorithm"])),
                f"{row['algorithm']} family · {row['_macro_f1']:.1%}",
                delta_color="off",
            )
        if not most_balanced.empty:
            row = most_balanced.iloc[0]
            cards[1].metric(
                "Best balanced-accuracy model",
                str(row.get("selected_variant", row["algorithm"])),
                f"{row['algorithm']} family · {row['_balanced']:.1%}",
                delta_color="off",
            )
        if not fastest.empty:
            row = fastest.iloc[0]
            cards[2].metric("Fastest inference", str(row["algorithm"]), f"{row['_latency_ms']:.3f} ms / row", delta_color="off")
        if not smallest.empty:
            row = smallest.iloc[0]
            cards[3].metric("Smallest artifact", str(row["algorithm"]), f"{float(row['artifact_size_mb']):.3f} MB", delta_color="off")

        st.caption(
            "The model with the strongest Macro F1 is not automatically the best deployment choice. "
            "Balance predictive quality with minority-class recall, latency, artifact size and operating constraints."
        )
        display_cols = [
            c for c in [
                "algorithm", "selected_variant", "accuracy", "balanced_accuracy",
                "f1_macro", "precision_macro", "recall_macro", "roc_auc_ovr_macro",
                "train_rows", "test_rows", "prediction_ms_per_row",
                "prediction_seconds", "artifact_size_mb", "tuning_seconds",
            ] if c in classification.columns
        ]
        display = classification.copy()
        display["prediction_ms_per_row"] = display["_latency_ms"]
        names = {
            "algorithm": "Algorithm",
            "selected_variant": "Selected model",
            "accuracy": "Accuracy",
            "balanced_accuracy": "Balanced accuracy",
            "f1_macro": "Macro F1",
            "precision_macro": "Macro precision",
            "recall_macro": "Macro recall",
            "roc_auc_ovr_macro": "ROC-AUC · OvR",
            "train_rows": "Training rows",
            "test_rows": "Test rows",
            "prediction_ms_per_row": "Inference ms / row",
            "prediction_seconds": "Prediction time (s)",
            "artifact_size_mb": "Model size (MB)",
            "tuning_seconds": "Tuning time (s)",
        }
        executive_table = display.sort_values("_macro_f1", ascending=False)[display_cols].rename(columns=names)
        executive_table = _format_percentage_columns(
            executive_table,
            ["Accuracy", "Balanced accuracy", "Macro F1", "Macro precision", "Macro recall", "ROC-AUC · OvR"],
        )
        st.dataframe(executive_table, use_container_width=True, hide_index=True)

    task_columns = st.columns(2)
    with task_columns[0]:
        st.markdown("#### Regression")
        if not regression.empty:
            row = regression.iloc[0]
            a, b, c = st.columns(3)
            a.metric("RMSE", _fmt(row.get("RMSE")))
            b.metric("MAE", _fmt(row.get("MAE")))
            c.metric("R²", _fmt(row.get("R2")))
            improvement = _numeric(row, "test_rmse_improvement_vs_baseline_pct")
            if improvement is not None:
                st.success(f"Test RMSE improved {improvement:.1f}% versus the mean baseline.")
            st.caption("One regression family is currently included; these are not cross-algorithm regression rankings.")
        else:
            st.info("No eligible regression result is available.")
    with task_columns[1]:
        st.markdown("#### Clustering")
        if not clustering.empty:
            row = clustering.iloc[0]
            a, b, c = st.columns(3)
            a.metric("Silhouette", _fmt(row.get("silhouette")))
            b.metric("Davies–Bouldin", _fmt(row.get("davies_bouldin")))
            c.metric("Stability ARI", _fmt(row.get("stability_ari_mean")))
            low = _numeric(row, "silhouette_ci_95_low")
            high = _numeric(row, "silhouette_ci_95_high")
            if low is not None and high is not None:
                st.caption(f"Silhouette 95% interval: {low:.3f}–{high:.3f}.")
            st.caption("Cover_Type was excluded from clustering inputs and selection.")
        else:
            st.info("No eligible clustering result is available.")

    with st.expander("Benchmark protocol and comparability notes", expanded=False):
        st.markdown(
            "- The five Cover_Type classifiers use the same 10,000 held-out test rows.\n"
            "- Training sample caps, training durations and hyperparameter search budgets differ by algorithm.\n"
            "- Macro F1 and balanced accuracy are important because class frequencies are uneven.\n"
            "- Regression predicts Elevation; its error metrics are in metres.\n"
            "- Clustering is unsupervised; external ARI/NMI are diagnostics only and are not selection metrics.\n"
            "- Inference latency and artifact size are local run measurements, not cloud deployment guarantees."
        )
