from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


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
        st.dataframe(
            view[display_columns].rename(columns=family_display_names),
            use_container_width=True,
            hide_index=True,
        )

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

    if not trials.empty and "variant" in trials.columns:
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
                if "cv_rmse_from_neg_score" in chart_data.columns:
                    score_col = "cv_rmse_from_neg_score"
                    chart_data[score_col] = pd.to_numeric(chart_data[score_col], errors="coerce")
                    title = "Cross-validation RMSE by tested configuration · lower is better"
                else:
                    chart_data[score_col] = -chart_data[score_col]
                    title = "Cross-validation RMSE proxy · lower is better"
            else:
                title = "Cross-validation score by tested configuration"
            chart = px.strip(
                chart_data,
                x="variant",
                y=score_col,
                color="variant",
                hover_data=[x for x in ["rank_test_score", "trial_rank_within_algorithm", "sample_rows"] if x in chart_data],
                title=title,
            )
            chart.update_layout(showlegend=False, xaxis_title="", yaxis_title=score_col, height=350)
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
    st.dataframe(
        view[columns].rename(columns=column_names),
        use_container_width=True,
        hide_index=True,
        height=470,
    )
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
        "<h1>Algorithm Workbench</h1>"
        "<p class='muted'>Inspect every algorithm, compare its model families, and review the "
        "hyperparameter configurations evaluated during the latest full experiment.</p>",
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
                st.info(f"Macro F1 bootstrap 95% interval: **{low:.3f} – {high:.3f}**.")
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
            st.dataframe(pd.DataFrame([row[cols].to_dict()]), use_container_width=True, hide_index=True)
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
                st.dataframe(report, use_container_width=True, hide_index=True)
                numeric_cols = [c for c in ["precision", "recall", "f1-score"] if c in report]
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
        "<h1>Cross-Algorithm Benchmark</h1>"
        "<p class='muted'>A task-aware leaderboard comparing all algorithms on their own "
        "evaluation objective, with quality gates and paired classification statistics.</p>",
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

    winner = view.iloc[0]
    label_cols = st.columns(4)
    label_cols[0].metric("Top algorithm", str(winner["algorithm"]))
    label_cols[1].metric(metric_label, _fmt(winner[metric_col], "percent" if task == "classification" else "number"))
    label_cols[2].metric("Eligible algorithms", f"{len(view)} / {len(metrics[metrics['task'].astype(str).str.lower().eq(task)])}")
    label_cols[3].metric("Evaluation mode", "FULL")
    st.caption(f"Ranking direction: {direction_text}. Only benchmark-eligible Full-mode records are shown.")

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
    st.dataframe(
        view[table_cols].rename(columns=benchmark_names),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download leaderboard CSV",
        view[table_cols].to_csv(index=False),
        file_name=f"{task}_algorithm_leaderboard.csv",
        mime="text/csv",
        key=f"download_benchmark_{task}",
    )

    if task == "classification":
        st.markdown("### Paired head-to-head tests")
        st.caption(
            "Every classifier below uses the same 10,000 held-out observations. "
            "Bootstrap intervals compare Macro F1; McNemar tests compare paired accuracy."
        )
        paired = _load_export(metrics_dir, "all_algorithms_paired_pairwise_tests.csv")
        if paired.empty:
            st.info("Paired comparison results were not exported.")
        else:
            st.dataframe(paired, use_container_width=True, hide_index=True)
            st.download_button(
                "Download paired tests",
                paired.to_csv(index=False),
                "classification_paired_comparisons.csv",
                "text/csv",
                key="download_paired_comparisons",
            )
        st.info(
            "Training caps and search spaces differ between algorithms. "
            "The held-out row IDs are identical, but training sample sizes are not. "
            "Confidence intervals shown are nominal 95% intervals and are not family-wise adjusted."
        )
    elif len(view) == 1:
        st.info(
            "This task currently has one algorithm family in the project. "
            "Its metrics are reported independently; there is no cross-algorithm ranking to infer."
        )

    audit = _load_export(metrics_dir, "all_algorithms_quality_audit.csv")
    if not audit.empty:
        with st.expander("Benchmark quality and provenance audit", expanded=False):
            audit_view = audit[audit["task"].astype(str).str.lower().eq(task)] if "task" in audit else audit
            st.dataframe(audit_view, use_container_width=True, hide_index=True)
            st.caption("Smoke-mode, stale, incomplete or non-finite records are excluded from this leaderboard.")
