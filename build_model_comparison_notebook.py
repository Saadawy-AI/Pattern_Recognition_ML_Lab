"""Build the canonical task-aware benchmark and comparison notebook."""
from __future__ import annotations

import hashlib
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "notebooks" / "09_Model_Comparison.ipynb"


CELL_COUNTER = 0


def new_cell_id(cell_type: str, source: str) -> str:
    global CELL_COUNTER
    CELL_COUNTER += 1
    payload = f"{CELL_COUNTER}|{cell_type}|{source}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:8]


def md(source: str):
    source = source.strip()
    return nbformat.v4.new_markdown_cell(source, id=new_cell_id("markdown", source))


def code(source: str):
    source = source.strip()
    return nbformat.v4.new_code_cell(source, id=new_cell_id("code", source))


cells = [
md(r"""
# 09 — Model Comparison, Benchmark Quality & Experiment Report

This notebook consolidates the final outputs from algorithm notebooks 02–08. It deliberately keeps **classification, regression and clustering separate**: their metrics measure different objectives and must never be combined into one global ranking.

The report checks source freshness and metric completeness, shows task-specific leaderboards, compares each method with its own baseline where available, reviews family winners and sampled parameter trials, and writes reproducible consolidated exports plus a benchmark manifest.

**Interpretation rule:** a higher score is not automatically proof that one algorithm is better. Training caps, sample sizes, search budgets and test-row identity must be considered. Matching test-row counts alone does not prove that two algorithms were scored on identical observations.
"""),
md(r"""
## 1. Benchmark scope and comparison protocol

| Learning task | Primary held-out metric | Supporting metrics | Direction |
|---|---|---|---|
| Classification | Macro F1 | Balanced accuracy, accuracy, weighted F1, ROC-AUC, Average Precision | Higher is better |
| Regression | RMSE | MAE, MSE, R² | Lower RMSE/MAE is better; higher R² is better |
| Clustering | Silhouette | Davies–Bouldin, Calinski–Harabasz, cluster coverage, stability ARI | Higher Silhouette/CH and lower DB are preferred |

The comparison protocol is:

1. Read one final metrics row per algorithm from its dedicated file. Do not read consolidated exports back into the input set.
2. Validate required columns, numeric values, learning-task labels, file freshness and available run metadata.
3. Exclude smoke-mode rows from benchmark leaderboards; keep them visible in the audit table.
4. Rank only within the same learning task and on its primary metric.
5. Keep estimator-family and hyperparameter comparisons within their originating algorithm; search spaces differ.
6. Preserve baseline references, confidence intervals, robustness outputs, model complexity and source-file metadata.
7. Export enough provenance to reproduce exactly which metric files contributed to the report.

A source row with missing run-mode metadata may inherit it from its matching model card; the source of that metadata is recorded. A source older than the freshness threshold is flagged for review. Neither matching sample sizes nor a recent file timestamp alone proves that two models used the same test observations.
"""),
code(r"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import platform

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

CURRENT_DIR = Path.cwd().resolve()
ROOT = next(
    (candidate for candidate in (CURRENT_DIR, *CURRENT_DIR.parents)
     if (candidate / "notebooks").is_dir() and (candidate / "artifacts").is_dir()),
    None,
)
if ROOT is None:
    raise FileNotFoundError("Could not find project root containing notebooks/ and artifacts/.")

os.chdir(ROOT)
FAST_DEMO = os.getenv("FORESTIQ_NOTEBOOK_SMOKE", "0").strip() == "1"
ARTIFACT_DIR = ROOT / ("artifacts_smoke" if FAST_DEMO else "artifacts")
METRICS = ARTIFACT_DIR / "metrics"
if not METRICS.is_dir():
    raise FileNotFoundError("Run notebooks 02–08 first; algorithm metric exports are missing.")

FRESHNESS_WARNING_DAYS = 7
AGGREGATE_FILES = {"all_algorithms_metrics.csv", "all_model_metrics.csv"}
EXPECTED_TASKS = {"classification", "regression", "clustering"}

print("Project root:", ROOT)
print("Artifact directory:", ARTIFACT_DIR)
print("Run context:", "SMOKE" if FAST_DEMO else "FULL / normal")
print("Python:", platform.python_version())
print("Pandas:", pd.__version__)
print("Report generated (UTC):", datetime.now(timezone.utc).isoformat())
"""),
md(r"""
## 2. Discover and load per-algorithm outputs

Only files matching the dedicated per-algorithm suffixes are used as source inputs. The canonical consolidated file and legacy snapshot are excluded to prevent recursive aggregation and duplicate algorithm rows.

The loader attaches the source filename, algorithm ID, UTC modification timestamp, age and SHA-256 digest to each source row. Empty, malformed and multi-row files are recorded as audit issues rather than silently treated as a valid one-row benchmark record.
"""),
code(r"""
def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


metric_files = sorted(
    path for path in METRICS.glob("*_metrics.csv")
    if path.name.casefold() not in AGGREGATE_FILES
)
variant_files = sorted(METRICS.glob("*_variants.csv"))
trial_files = sorted(METRICS.glob("*_cv_trials.csv"))

source_audit_rows = []
load_issues = []


def load_group(files: list[Path], kind: str) -> pd.DataFrame:
    frames = []
    for path in files:
        try:
            frame = pd.read_csv(path)
        except (OSError, UnicodeError, pd.errors.ParserError, ValueError) as exc:
            load_issues.append({
                "file": path.name, "kind": kind, "issue": f"read_error: {type(exc).__name__}: {exc}"
            })
            continue

        if frame.empty:
            load_issues.append({"file": path.name, "kind": kind, "issue": "empty_file"})
            continue

        if frame.columns.duplicated().any():
            load_issues.append({"file": path.name, "kind": kind, "issue": "duplicate_column_names"})
            continue

        if kind == "metrics" and len(frame) != 1:
            load_issues.append({
                "file": path.name, "kind": kind,
                "issue": f"expected_one_metrics_row_found_{len(frame)}",
            })
            continue

        run_mode_source = "metrics_csv" if kind == "metrics" else "not_applicable"
        if kind == "metrics" and (
            "run_mode" not in frame.columns or frame["run_mode"].isna().all()
        ):
            model_card_path = METRICS / f"{path.stem.removesuffix('_metrics')}_model_card.json"
            if model_card_path.is_file():
                try:
                    model_card = json.loads(model_card_path.read_text(encoding="utf-8"))
                    card_run_mode = str(model_card.get("run_mode", "")).strip().casefold()
                    if card_run_mode in {"full", "smoke"}:
                        frame["run_mode"] = card_run_mode
                        run_mode_source = model_card_path.name
                except (OSError, UnicodeError, json.JSONDecodeError):
                    run_mode_source = "missing_or_invalid_model_card"
            else:
                run_mode_source = "missing_model_card"

        stat = path.stat()
        modified_utc = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
        age_days = max(0.0, (datetime.now(timezone.utc) - modified_utc).total_seconds() / 86400.0)
        algorithm_id = path.stem.removesuffix(f"_{kind}")

        frame["source_file"] = path.name
        frame["algorithm_id"] = algorithm_id
        frame["source_modified_utc"] = modified_utc.isoformat()
        frame["source_age_days"] = age_days
        file_sha256 = sha256_file(path)
        frame["source_sha256"] = file_sha256

        source_audit_rows.append({
            "file": path.name,
            "kind": kind,
            "algorithm_id": algorithm_id,
            "rows": int(len(frame)),
            "columns": int(frame.shape[1]),
            "modified_utc": modified_utc.isoformat(),
            "age_days": float(age_days),
            "size_bytes": int(stat.st_size),
            "sha256": file_sha256,
            "load_status": "loaded",
            "run_mode_metadata_source": run_mode_source,
        })
        frames.append(frame)

    return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()


metrics = load_group(metric_files, "metrics")
variants = load_group(variant_files, "variants")
trials = load_group(trial_files, "cv_trials")
source_audit = pd.DataFrame(source_audit_rows)
issues = pd.DataFrame(load_issues, columns=["file", "kind", "issue"])

if metrics.empty:
    raise RuntimeError("No valid per-algorithm metrics rows were loaded.")

print(
    "Metric rows:", len(metrics),
    "| algorithms:", metrics["algorithm_id"].nunique(),
    "| family rows:", len(variants),
    "| parameter trials:", len(trials),
)
display(source_audit.sort_values(["kind", "algorithm_id"]).reset_index(drop=True))
if not issues.empty:
    display(issues)
"""),
md(r"""
## 3. Metrics quality, freshness and benchmark eligibility

A model is eligible for a leaderboard only when its primary task metric and required supporting fields are present and finite, it has a positive held-out test count, and it is not marked as smoke mode. This is a reporting eligibility check, not proof of equal experimental conditions.

Rows without explicit run-mode metadata remain usable only with a visible metadata warning. Old files are flagged using the seven-day review threshold; the notebook does not silently delete or relabel them.
"""),
code(r"""
if metrics["algorithm_id"].duplicated().any():
    duplicates = metrics.loc[
        metrics["algorithm_id"].duplicated(keep=False),
        ["algorithm_id", "source_file", "algorithm"],
    ]
    display(duplicates)
    raise ValueError("More than one dedicated metrics file maps to an algorithm ID.")

if "task" not in metrics.columns:
    raise ValueError("Every algorithm metrics file must declare its learning task.")

metrics["task"] = metrics["task"].astype(str).str.strip().str.casefold()
unknown_tasks = sorted(set(metrics["task"]) - EXPECTED_TASKS)
if unknown_tasks:
    raise ValueError(f"Unsupported task labels: {unknown_tasks}")

CORE_METRICS = {
    "classification": ["f1_macro", "balanced_accuracy", "accuracy", "test_rows"],
    "regression": ["RMSE", "MAE", "R2", "test_rows"],
    "clustering": ["silhouette", "davies_bouldin", "calinski_harabasz", "test_rows"],
}

quality_rows = []
for _, row in metrics.iterrows():
    task = row["task"]
    required = CORE_METRICS[task]
    missing = [column for column in required if column not in metrics.columns or pd.isna(row.get(column))]
    numeric_failures = []
    for column in required:
        if column in ("algorithm", "test_rows") or column not in metrics.columns:
            continue
        try:
            value = float(row[column])
        except (TypeError, ValueError):
            numeric_failures.append(column)
            continue
        if not np.isfinite(value):
            numeric_failures.append(column)

    test_rows_value = pd.to_numeric(pd.Series([row.get("test_rows")]), errors="coerce").iloc[0]
    valid_test_size = bool(pd.notna(test_rows_value) and test_rows_value > 0)
    run_mode_value = str(row.get("run_mode", "")).strip().casefold()
    run_mode_known = run_mode_value in {"full", "smoke"}
    smoke_row = run_mode_value == "smoke"
    age_days = float(row.get("source_age_days", np.nan))
    stale_row = bool(pd.notna(age_days) and age_days > FRESHNESS_WARNING_DAYS)
    selection_value = row.get("selection_eligible", True)
    selection_is_eligible = (
        True if pd.isna(selection_value) else
        selection_value.strip().casefold() in {"true", "1", "yes"} if isinstance(selection_value, str) else
        bool(selection_value)
    )
    complete = not missing and not numeric_failures and valid_test_size
    eligible = bool(complete and not smoke_row and not stale_row and selection_is_eligible)

    quality_rows.append({
        "algorithm_id": row["algorithm_id"],
        "algorithm": row.get("algorithm", row["algorithm_id"]),
        "task": task,
        "source_file": row["source_file"],
        "run_mode": run_mode_value if run_mode_known else "unspecified",
        "run_mode_metadata_present": run_mode_known,
        "source_age_days": age_days,
        "freshness_warning": stale_row,
        "missing_core_metrics": ", ".join(missing),
        "non_numeric_or_non_finite_metrics": ", ".join(numeric_failures),
        "test_rows_valid": valid_test_size,
        "selection_eligible": selection_is_eligible,
        "core_metrics_complete": complete,
        "benchmark_eligible": eligible,
        "quality_status": (
            "smoke_only" if smoke_row else
            "incomplete_metrics" if not complete else
            "freshness_review" if stale_row else
            "selection_ineligible" if not selection_is_eligible else
            "metadata_incomplete" if not run_mode_known else
            "eligible"
        ),
    })

quality_audit = pd.DataFrame(quality_rows)
metrics = metrics.drop(columns=["run_mode"], errors="ignore").merge(
    quality_audit[
        ["algorithm_id", "run_mode", "run_mode_metadata_present",
         "freshness_warning", "benchmark_eligible", "quality_status"]
    ],
    on="algorithm_id",
    how="left",
    validate="one_to_one",
)

display(quality_audit.sort_values(["task", "algorithm_id"]).reset_index(drop=True))
print("Eligible rows:", int(quality_audit["benchmark_eligible"].sum()))
print("Rows needing provenance/freshness review:", int(
    quality_audit["quality_status"].isin(["metadata_incomplete", "freshness_review"]).sum()
))
"""),
md(r"""
## 4. Classification leaderboard

Classification algorithms are ranked by held-out **macro F1**, which gives each class equal weight. Balanced accuracy, accuracy, weighted F1 and ranking metrics are supporting context. Do not compare these values with regression or clustering scores.

Confidence intervals are shown where the source algorithm notebook exported them. Overlapping intervals should not be interpreted as proof of equivalence; this notebook does not perform a paired statistical test because common test-row identities are not exported for every classifier.
"""),
code(r"""
classification = metrics.loc[
    (metrics["task"] == "classification") & metrics["benchmark_eligible"]
].copy()

classification_columns = [
    "algorithm", "selected_variant", "run_mode", "train_rows", "test_rows",
    "cv_splits", "cv_f1_macro", "validation_f1_macro", "accuracy",
    "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro",
    "test_f1_macro_bootstrap_ci_low", "test_f1_macro_bootstrap_ci_high",
    "f1_weighted", "roc_auc_ovr_macro", "average_precision_macro",
    "tuning_seconds_all_families", "tuning_seconds", "artifact_size_mb",
]
classification_columns = [column for column in classification_columns if column in classification]
if classification.empty:
    print("No benchmark-eligible classification rows are available.")
else:
    classification["rank_macro_f1"] = classification["f1_macro"].rank(
        ascending=False, method="min"
    ).astype(int)
    classification = classification.sort_values(
        ["f1_macro", "balanced_accuracy"], ascending=[False, False]
    ).reset_index(drop=True)
    display(classification[["rank_macro_f1"] + classification_columns])

    ax = classification.sort_values("f1_macro").plot(
        x="algorithm",
        y=[column for column in ("f1_macro", "balanced_accuracy", "accuracy")
           if column in classification.columns],
        kind="bar",
        figsize=(12, 5),
        title="Classification — held-out test metrics (task-local comparison)",
    )
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.show()

    if {"f1_macro", "test_f1_macro_bootstrap_ci_low",
        "test_f1_macro_bootstrap_ci_high"}.issubset(classification.columns):
        ci_frame = classification.dropna(
            subset=["test_f1_macro_bootstrap_ci_low", "test_f1_macro_bootstrap_ci_high"]
        ).sort_values("f1_macro")
        if not ci_frame.empty:
            yerr = np.vstack([
                ci_frame["f1_macro"] - ci_frame["test_f1_macro_bootstrap_ci_low"],
                ci_frame["test_f1_macro_bootstrap_ci_high"] - ci_frame["f1_macro"],
            ])
            plt.figure(figsize=(10, 4))
            plt.errorbar(ci_frame["algorithm"], ci_frame["f1_macro"], yerr=yerr, fmt="o", capsize=4)
            plt.title("Classification — macro F1 and exported 95% bootstrap intervals")
            plt.ylabel("Macro F1")
            plt.xticks(rotation=25, ha="right")
            plt.tight_layout()
            plt.show()
"""),
md(r"""
## 5. Regression leaderboard

Regression models are ranked only by held-out RMSE, with MAE and R² displayed alongside it. Lower errors are better; higher R² is better. A baseline RMSE comparison is shown when the algorithm exported one.
"""),
code(r"""
regression = metrics.loc[
    (metrics["task"] == "regression") & metrics["benchmark_eligible"]
].copy()

regression_columns = [
    "algorithm", "selected_variant", "run_mode", "train_rows", "test_rows",
    "cv_rmse", "validation_rmse", "MAE", "RMSE", "R2",
    "baseline_test_rmse", "validation_test_rmse_gap",
    "tuning_seconds_all_families", "tuning_seconds", "fit_seconds",
    "prediction_seconds", "artifact_size_mb",
]
regression_columns = [column for column in regression_columns if column in regression]
if regression.empty:
    print("No benchmark-eligible regression rows are available.")
else:
    regression["rank_rmse"] = regression["RMSE"].rank(
        ascending=True, method="min"
    ).astype(int)
    regression = regression.sort_values(["RMSE", "MAE"]).reset_index(drop=True)
    display(regression[["rank_rmse"] + regression_columns])
    if len(regression) == 1:
        print("Only one eligible regression algorithm is available; this is a single-model reference, not a cross-algorithm ranking.")

    if {"algorithm", "RMSE", "MAE"}.issubset(regression.columns):
        ax = regression.plot(
            x="algorithm", y=["RMSE", "MAE"], kind="bar",
            figsize=(9, 4), title="Regression — held-out error",
        )
        ax.set_ylabel("Error (target units)")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.show()

    if "baseline_test_rmse" in regression.columns:
        baseline_view = regression[[
            column for column in ["algorithm", "baseline_test_rmse", "RMSE"]
            if column in regression.columns
        ]].copy()
        if {"baseline_test_rmse", "RMSE"}.issubset(baseline_view.columns):
            baseline_view["rmse_improvement_pct"] = (
                (baseline_view["baseline_test_rmse"] - baseline_view["RMSE"])
                / baseline_view["baseline_test_rmse"].replace(0, np.nan) * 100
            )
            display(baseline_view)
"""),
md(r"""
## 6. Clustering comparison

Clustering is evaluated with internal geometric metrics. Silhouette is maximised; Davies–Bouldin is minimised; Calinski–Harabasz is maximised. External ARI/NMI are shown only as post-hoc diagnostics against Cover_Type, not as optimisation targets.

A single clustering row supports a baseline comparison, not a meaningful cross-algorithm ranking. Rows flagged as non-eligible by the algorithm's cluster-viability guard remain visible for diagnosis but are not promoted as benchmark winners.
"""),
code(r"""
clustering_all = metrics.loc[metrics["task"] == "clustering"].copy()
clustering = clustering_all.loc[clustering_all["benchmark_eligible"]].copy()

clustering_columns = [
    "algorithm", "selected_variant", "run_mode", "train_rows", "validation_rows",
    "test_rows", "test_metric_rows_scored", "n_clusters", "selection_eligible", "validation_min_cluster_share",
    "test_min_cluster_share", "validation_silhouette", "silhouette",
    "silhouette_ci_95_low", "silhouette_ci_95_high",
    "baseline_test_silhouette", "silhouette_delta_vs_baseline_test",
    "davies_bouldin", "calinski_harabasz",
    "external_ari_diagnostic_only", "external_nmi_diagnostic_only",
    "stability_ari_mean", "fit_seconds", "artifact_size_mb",
]
clustering_columns = [column for column in clustering_columns if column in clustering]
if not clustering_all.empty:
    if "selection_eligible" in clustering_all.columns:
        display(clustering_all[[
            column for column in ["algorithm", "selected_variant", "selection_eligible",
                                  "validation_min_cluster_share", "validation_silhouette",
                                  "silhouette", "external_ari_diagnostic_only",
                                  "external_nmi_diagnostic_only"]
            if column in clustering_all.columns
        ]])
if clustering.empty:
    print("No benchmark-eligible clustering rows are available.")
else:
    clustering["rank_silhouette"] = clustering["silhouette"].rank(
        ascending=False, method="min"
    ).astype(int)
    clustering = clustering.sort_values(
        ["silhouette", "davies_bouldin"], ascending=[False, True]
    ).reset_index(drop=True)
    display(clustering[["rank_silhouette"] + clustering_columns])

    if len(clustering) == 1:
        print("Only one eligible clustering algorithm is available: compare it with its own K-Means baseline, not with supervised models.")
    if "silhouette" in clustering.columns:
        ax = clustering.plot(
            x="algorithm", y="silhouette", kind="bar", figsize=(8, 4),
            title="Clustering — held-out Silhouette",
        )
        ax.set_ylabel("Silhouette")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.show()

    if {"baseline_test_silhouette", "silhouette"}.issubset(clustering.columns):
        display(clustering[[
            column for column in ["algorithm", "baseline_test_silhouette",
                                  "silhouette", "silhouette_delta_vs_baseline_test",
                                  "silhouette_ci_95_low", "silhouette_ci_95_high"]
            if column in clustering.columns
        ]])
"""),
md(r"""
## 7. Baseline improvement and generalisation gaps

The following views compare each algorithm against its own baseline only. Baselines from different tasks or evaluation protocols are not comparable with one another.

Validation-to-test gaps are descriptive diagnostics. A small gap does not guarantee generalisation; a large gap can reflect overfitting, distribution shift, finite-sample variation or different scoring definitions.
"""),
code(r"""
baseline_columns = [
    "baseline_test_accuracy", "baseline_test_balanced_accuracy",
    "baseline_test_f1_macro", "f1_macro_gain_vs_baseline",
    "baseline_test_rmse", "baseline_test_silhouette",
    "silhouette_delta_vs_baseline_test",
]
present_baseline_columns = [column for column in baseline_columns if column in metrics.columns]
baseline_report_columns = [
    column for column in ["algorithm", "task", "selected_variant", "run_mode",
                          "benchmark_eligible"] + present_baseline_columns
    if column in metrics.columns
]
baseline_report = metrics[baseline_report_columns].copy()
display(baseline_report)

gap_rows = []
for _, row in metrics.iterrows():
    record = {"algorithm": row.get("algorithm"), "task": row.get("task")}
    pairs = {
        "cv_validation_gap": ("cv_f1_macro", "validation_f1_macro"),
        "validation_test_gap": ("validation_f1_macro", "f1_macro"),
        "cv_validation_rmse_gap": ("cv_rmse", "validation_rmse"),
        "validation_test_rmse_gap": ("validation_rmse", "RMSE"),
        "validation_test_silhouette_gap": ("validation_silhouette", "silhouette"),
    }
    for output_name, (left, right) in pairs.items():
        if left in metrics.columns and right in metrics.columns:
            a, b = pd.to_numeric(pd.Series([row.get(left)]), errors="coerce").iloc[0], pd.to_numeric(pd.Series([row.get(right)]), errors="coerce").iloc[0]
            record[output_name] = float(a - b) if pd.notna(a) and pd.notna(b) else np.nan
    gap_rows.append(record)

generalisation_gaps = pd.DataFrame(gap_rows)
display(generalisation_gaps)
"""),
md(r"""
## 8. Estimator-family winners

Family comparison is performed only inside the source algorithm. Validation metrics, eligibility flags and CV dispersion are retained. Do not rank a Decision Tree family directly against a KNN family by comparing their raw search scores: the splits, estimators and search spaces may differ.
"""),
code(r"""
if not variants.empty:
    variants["task"] = variants["algorithm_id"].map(
        metrics.set_index("algorithm_id")["task"].to_dict()
    )
    if "selection_eligible" in variants.columns:
        variants["selection_eligible"] = variants["selection_eligible"].map(
            lambda value: True if pd.isna(value) else
            value.strip().casefold() in {"true", "1", "yes"} if isinstance(value, str) else bool(value)
        ).astype(bool)
    variants.to_csv(METRICS / "all_algorithms_family_comparison.csv", index=False)

    family_views = []
    for algorithm_id, group in variants.groupby("algorithm_id", dropna=False):
        task_values = group["task"].dropna().unique().tolist()
        task = task_values[0] if task_values else "unknown"
        primary = {
            "classification": "validation_f1_macro",
            "regression": "validation_rmse",
            "clustering": "validation_silhouette",
        }.get(task)
        view = group.copy()
        if "selection_eligible" in view.columns:
            eligible_group = view.loc[view["selection_eligible"]]
            if not eligible_group.empty:
                view = eligible_group
        if primary in view.columns:
            view["family_rank_within_algorithm"] = view[primary].rank(
                ascending=(task == "regression"), method="min"
            )
        family_views.append(view)

    family_leaderboard = pd.concat(family_views, ignore_index=True, sort=False)
    display(family_leaderboard)
else:
    family_leaderboard = pd.DataFrame()
    print("No per-algorithm family comparison files were found.")
"""),
md(r"""
## 9. Hyperparameter trials

All sampled parameter trials are retained. Ranking is task-specific and scoped to the originating algorithm. CV scores are useful for understanding what the search tried; they are not directly comparable across algorithms with different CV sample sizes, feature spaces, fold sizes or objective functions.
"""),
code(r"""
if not trials.empty:
    trials["task"] = trials["algorithm_id"].map(
        metrics.set_index("algorithm_id")["task"].to_dict()
    )
    trial_primary_by_task = {
        "classification": ("cv_f1_macro", False),
        "regression": ("cv_rmse", True),
        "clustering": ("cv_silhouette_mean", False),
    }
    ranked_trial_frames = []
    for algorithm_id, group in trials.groupby("algorithm_id", dropna=False):
        task_values = group["task"].dropna().unique().tolist()
        task = task_values[0] if task_values else "unknown"
        primary, ascending = trial_primary_by_task.get(task, (None, False))
        trial_group = group.copy()
        if task == "regression" and primary not in trial_group.columns and "mean_test_score" in trial_group.columns:
            # Linear-regression CV exports sklearn's negative-RMSE score.
            trial_group["cv_rmse_from_neg_score"] = -pd.to_numeric(
                trial_group["mean_test_score"], errors="coerce"
            )
            primary, ascending = "cv_rmse_from_neg_score", True
        if primary in trial_group.columns:
            trial_group["trial_rank_within_algorithm"] = trial_group[primary].rank(
                ascending=ascending, method="min"
            )
        ranked_trial_frames.append(trial_group)

    parameter_trials = pd.concat(ranked_trial_frames, ignore_index=True, sort=False)
    parameter_trials.to_csv(METRICS / "all_algorithms_parameter_trials.csv", index=False)
    display(parameter_trials.sort_values(
        ["algorithm_id", "trial_rank_within_algorithm"],
        na_position="last",
    ))
else:
    parameter_trials = pd.DataFrame()
    print("No per-algorithm CV trial files were found.")
"""),
md(r"""
## 10. Runtime, sample sizes and artifact footprint

Runtime values are reported as supplied by each algorithm notebook. Some algorithms export total tuning time, others export selected-family fit time or final fit time. These fields are not interchangeable; the report keeps the metric name visible instead of manufacturing one universal speed score.

Training sample size, validation/test row counts, number of CV splits and artifact size are essential context when interpreting scores.
"""),
code(r"""
runtime_columns = [
    "algorithm", "task", "run_mode", "train_rows", "train_pool_rows",
    "fitted_sample_rows", "validation_rows", "test_rows", "test_pool_rows",
    "cv_splits", "tuning_seconds_all_families", "tuning_seconds",
    "selected_family_tuning_seconds", "fit_seconds", "prediction_seconds",
    "prediction_ms_per_row", "prediction_rows_per_second", "artifact_size_mb",
]
runtime_columns = [column for column in runtime_columns if column in metrics.columns]
runtime_report = metrics[runtime_columns].sort_values(["task", "algorithm"]).reset_index(drop=True)
display(runtime_report)

sample_comparability = metrics[[
    column for column in ["algorithm", "task", "train_rows", "validation_rows",
                          "test_rows", "test_pool_rows", "source_file"]
    if column in metrics.columns
]].copy()
sample_comparability["test_row_count_matches_modal"] = False
if "test_rows" in sample_comparability.columns and sample_comparability["test_rows"].notna().any():
    modal_test_rows = sample_comparability["test_rows"].mode(dropna=True)
    if not modal_test_rows.empty:
        sample_comparability["test_row_count_matches_modal"] = (
            sample_comparability["test_rows"] == modal_test_rows.iloc[0]
        )
display(sample_comparability)
print(
    "Important: identical test row counts do not prove identical test observations. "
    "A strict head-to-head comparison requires shared held-out row IDs or a common evaluation harness."
)
"""),
md(r"""
## 11. Per-class and model-complexity diagnostics

When available, per-class reports help reveal minority-class weaknesses hidden by aggregate accuracy. Complexity files help explain model size and inference costs. Missing diagnostic files are acceptable and are recorded as absent rather than fabricated.
"""),
code(r"""
class_report_files = sorted(METRICS.glob("*_class_report.csv"))
complexity_files = sorted(METRICS.glob("*_complexity.csv"))
noise_files = sorted(METRICS.glob("*_noise_robustness.csv"))

class_reports = load_group(class_report_files, "class_report") if class_report_files else pd.DataFrame()
complexity = load_group(complexity_files, "complexity") if complexity_files else pd.DataFrame()
noise_robustness = load_group(noise_files, "noise_robustness") if noise_files else pd.DataFrame()

if not class_reports.empty:
    display(class_reports)
    class_reports.to_csv(METRICS / "all_algorithms_class_reports.csv", index=False)
else:
    print("No per-class reports were exported.")

if not complexity.empty:
    display(complexity)
    complexity.to_csv(METRICS / "all_algorithms_complexity.csv", index=False)
else:
    print("No model complexity reports were exported.")

if not noise_robustness.empty:
    display(noise_robustness)
    noise_robustness.to_csv(METRICS / "all_algorithms_noise_robustness.csv", index=False)
else:
    print("No input-noise robustness tables were exported.")
"""),
md(r"""
## 12. Benchmark quality summary and warnings

The warnings below are designed to be actionable. A metric can be valid for its own notebook yet unsuitable for a strict head-to-head comparison because its run metadata, test-row identity, sample cap or evaluation protocol is not shared.
"""),
code(r"""
warnings = []

if not issues.empty:
    warnings.append(f"{len(issues)} source-file loading issue(s) were found.")
if quality_audit["freshness_warning"].any():
    stale_names = quality_audit.loc[quality_audit["freshness_warning"], "source_file"].tolist()
    warnings.append(f"Source file(s) older than {FRESHNESS_WARNING_DAYS} days: {stale_names}")
if (~quality_audit["run_mode_metadata_present"]).any():
    missing_mode_names = quality_audit.loc[~quality_audit["run_mode_metadata_present"], "source_file"].tolist()
    warnings.append(f"Run mode is unspecified in: {missing_mode_names}")
if (quality_audit["quality_status"] == "smoke_only").any():
    warnings.append("Smoke-mode rows were excluded from benchmark leaderboards.")
if metrics["algorithm_id"].duplicated().any():
    warnings.append("Duplicate algorithm identifiers exist.")
if "test_rows" in metrics.columns and metrics["test_rows"].dropna().nunique() > 1:
    warnings.append("Algorithms were evaluated on different numbers of test rows.")
if "test_pool_rows" in metrics.columns and metrics["test_pool_rows"].dropna().nunique() > 1:
    warnings.append("Algorithms declare different test-pool sizes.")
warnings.append(
    "common held-out row identifiers are not exported for every algorithm; test-row identities are not exported to support paired tests; "
    "leaderboards are descriptive, not paired statistical comparisons."
)
warnings.append(
    "Training caps, feature transformations, parameter-search spaces and runtime measures differ by algorithm."
)

task_summary = (
    metrics.groupby("task", dropna=False)
    .agg(
        algorithms=("algorithm_id", "nunique"),
        eligible=("benchmark_eligible", "sum"),
        full_runs=("run_mode", lambda values: int((values.astype(str).str.casefold() == "full").sum())),
        smoke_runs=("run_mode", lambda values: int((values.astype(str).str.casefold() == "smoke").sum())),
    )
    .reset_index()
)
display(task_summary)
display(pd.DataFrame({"benchmark_warning": warnings}))
"""),
md(r"""
## 13. Consolidated exports and reproducibility manifest

The exports are written to the selected artifact directory. The manifest records the exact source filenames, hashes, timestamps, report mode, eligible algorithms, task-local primary metrics and interpretation caveats.

The manifest is a provenance record for this report run; it does not certify that all algorithms used identical test observations.
"""),
code(r"""
# Re-export consolidated tables after the eligibility and provenance columns were attached.
metrics.to_csv(METRICS / "all_algorithms_metrics.csv", index=False)
if not variants.empty:
    variants.to_csv(METRICS / "all_algorithms_family_comparison.csv", index=False)
if not trials.empty:
    parameter_trials.to_csv(METRICS / "all_algorithms_parameter_trials.csv", index=False)
if not source_audit.empty:
    source_audit.to_csv(METRICS / "all_algorithms_source_audit.csv", index=False)
if not quality_audit.empty:
    quality_audit.to_csv(METRICS / "all_algorithms_quality_audit.csv", index=False)
if not issues.empty:
    issues.to_csv(METRICS / "all_algorithms_load_issues.csv", index=False)

task_leaderboard_summary = {}
for task_name, task_frame, best_column in (
    ("classification", classification, "f1_macro"),
    ("regression", regression, "RMSE"),
    ("clustering", clustering, "silhouette"),
):
    if not task_frame.empty:
        task_leaderboard_summary[task_name] = {
            "top_by_primary_metric": str(task_frame.iloc[0]["algorithm"]),
            "candidate_count": int(len(task_frame)),
            "status": (
                "provisional_task_local_ranking"
                if len(task_frame) > 1 else
                "single_candidate_no_cross_algorithm_ranking"
            ),
            "primary_metric": best_column,
        }

manifest = {
    "report_name": "ForestIQ task-aware algorithm comparison",
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "project_root_relative": ".",
    "artifact_directory": str(ARTIFACT_DIR.relative_to(ROOT)),
    "run_context": "smoke" if FAST_DEMO else "normal",
    "freshness_warning_days": FRESHNESS_WARNING_DAYS,
    "source_algorithm_count": int(metrics["algorithm_id"].nunique()),
    "source_metrics_rows": int(len(metrics)),
    "family_rows": int(len(variants)),
    "parameter_trial_rows": int(len(trials)),
    "eligible_algorithms": quality_audit.loc[
        quality_audit["benchmark_eligible"], "algorithm_id"
    ].tolist(),
    "quality_status_counts": quality_audit["quality_status"].value_counts().to_dict(),
    "task_leaderboard_summary": task_leaderboard_summary,
    "primary_metrics_by_task": {
        "classification": "f1_macro (higher is better)",
        "regression": "RMSE (lower is better)",
        "clustering": "silhouette (higher is better)",
    },
    "source_files": source_audit.to_dict(orient="records"),
    "load_issues": load_issues,
    "warnings": warnings,
    "methodology": [
        "Classification, regression and clustering are ranked independently.",
        "Smoke-mode records are not included in benchmark leaderboards.",
        "Core metric completeness and finite numeric values are checked before eligibility.",
        "Run-mode metadata is read from a matching model card when absent from the metrics CSV, and its source is recorded.",
        "Matching test-row counts do not imply matching test observations.",
        "Search spaces, training caps and runtime definitions differ across algorithms.",
        "External Cover_Type clustering metrics are diagnostic only.",
    ],
    "exports": [
        "all_algorithms_metrics.csv",
        "all_algorithms_family_comparison.csv",
        "all_algorithms_parameter_trials.csv",
        "all_algorithms_source_audit.csv",
        "all_algorithms_quality_audit.csv",
        "all_algorithms_benchmark_manifest.json",
    ],
}
manifest_path = METRICS / "all_algorithms_benchmark_manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

print("Saved consolidated benchmark tables to:", METRICS)
print("Task-local leaderboard summary:", task_leaderboard_summary)
print("Manifest:", manifest_path)
"""),
md(r"""
## 14. Final interpretation

- Read each leaderboard only within its learning task and primary metric.
- Use CV and validation results to understand model selection; held-out test results are the final reported evaluation.
- Consider confidence intervals, sample sizes, training caps, family search budgets and run metadata.
- Treat external ARI/NMI as clustering diagnostics, never as supervised labels used to tune K-Means.
- Do not conclude that two models are statistically different from point estimates alone. A controlled paired comparison needs shared held-out row identifiers and an appropriate statistical procedure.
- Re-run notebooks 02–08 in full mode before publishing a final benchmark. Then execute this notebook to refresh all consolidated exports.
"""),
]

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
            raise RuntimeError("Empty code cell generated.")
nbformat.validate(nb)
nbformat.write(nb, NOTEBOOK_PATH)
print(
    f"Built {NOTEBOOK_PATH.name}: {len(nb.cells)} cells, "
    f"{sum(cell.cell_type == 'code' for cell in nb.cells)} code cells."
)
