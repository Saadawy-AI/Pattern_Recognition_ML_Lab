"""Idempotent final quality pass for the canonical K-Means notebook."""
from __future__ import annotations

import json
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "notebooks" / "08_KMeans.ipynb"
MARKER = "# KMEANS_FINALIZER_V1"


def text(cell):
    return "".join(cell.get("source", []))


def set_text(cell, value):
    cell["source"] = value.splitlines(keepends=True)


def find_cell(cells, token, cell_type="code"):
    hits = [
        cell for cell in cells
        if cell["cell_type"] == cell_type and token in text(cell)
    ]
    if len(hits) != 1:
        raise RuntimeError(
            f"Expected one {cell_type} cell containing {token!r}; found {len(hits)}."
        )
    return hits[0]


def replace_once(source, old, new, label):
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one anchor; found {count}.")
    return source.replace(old, new, 1)


def main():
    if not NOTEBOOK_PATH.is_file():
        raise FileNotFoundError(NOTEBOOK_PATH)

    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cells = notebook["cells"]

    # Keep the internal validation metrics and their bootstrap interval aligned
    # on the same deterministic held-out scoring sample.
    imports = find_cell(cells, "adjusted_rand_score, calinski_harabasz_score")
    source = text(imports)
    if "silhouette_samples" not in source:
        source = replace_once(
            source,
            "normalized_mutual_info_score, silhouette_score,",
            "normalized_mutual_info_score, silhouette_score, silhouette_samples,",
            "silhouette_samples import",
        )
        set_text(imports, source)

    # Correct the lifecycle description: feature selection is unsupervised
    # VarianceThreshold, not supervised SelectKBest.
    for cell in cells:
        if cell["cell_type"] == "markdown":
            source = text(cell)
            source = source.replace(
                "optional SelectKBest / VarianceThreshold",
                "fold-fitted unsupervised VarianceThreshold",
            )
            source = source.replace(
                "optional SelectKBest / VarianceThreshold fitted on the training fold",
                "VarianceThreshold fitted on the training fold",
            )
            source = source.replace(
                "Feature Selection | Use unsupervised variance filtering",
                "Feature Selection | Use unsupervised VarianceThreshold filtering",
            )
            set_text(cell, source)

    # Add an apples-to-apples baseline comparison on the same untouched test
    # scoring sample, plus a bootstrap interval for mean silhouette.
    evaluation = find_cell(cells, "# Final refit uses train+validation only")
    source = text(evaluation)
    if MARKER not in source:
        anchor = (
            "test_metrics = safe_internal_metrics(\n"
            "    final_model, X_test,\n"
            "    max_rows=HOLDOUT_SCORE_ROWS, seed=RANDOM_STATE + 99,\n"
            ")\n"
        )
        addition = r'''
# KMEANS_FINALIZER_V1
# Fair test-slice baseline: same train+validation rows, same raw test rows,
# and the same deterministic scoring sample as the selected candidate.
baseline_test_model = build_cluster_pipeline(KMeans)
baseline_test_model.set_params(
    model__n_clusters=7,
    model__init="k-means++",
    model__n_init=10,
    model__max_iter=200,
    model__algorithm="lloyd",
)
baseline_test_model.fit(X_train_validation)
baseline_test_metrics = safe_internal_metrics(
    baseline_test_model, X_test,
    max_rows=HOLDOUT_SCORE_ROWS, seed=RANDOM_STATE + 99,
)

# Bootstrap the per-row silhouette contributions on precisely the same
# held-out scoring rows used by safe_internal_metrics above.
test_score_rows = min(HOLDOUT_SCORE_ROWS, len(X_test))
X_test_scored = X_test.sample(
    n=test_score_rows, random_state=RANDOM_STATE + 99
)
test_scored_transformed = final_model.named_steps["scaler"].transform(X_test_scored)
test_scored_labels = final_model.named_steps["model"].predict(test_scored_transformed)
test_silhouette_values = silhouette_samples(
    test_scored_transformed, test_scored_labels
)
bootstrap_rng = np.random.default_rng(RANDOM_STATE + 2026)
bootstrap_replicates = 300 if FAST_DEMO else 1_000
bootstrap_indices = bootstrap_rng.integers(
    0, len(test_silhouette_values),
    size=(bootstrap_replicates, len(test_silhouette_values)),
)
bootstrap_silhouette_means = test_silhouette_values[bootstrap_indices].mean(axis=1)
silhouette_ci_95_low, silhouette_ci_95_high = np.percentile(
    bootstrap_silhouette_means, [2.5, 97.5]
)
'''
        source = replace_once(
            source, anchor, anchor + addition, "test baseline and silhouette CI"
        )

        metrics_anchor = (
            '    "silhouette": float(test_metrics["silhouette"]),\n'
            '    "davies_bouldin": float(test_metrics["davies_bouldin"]),\n'
        )
        metrics_addition = (
            '    "silhouette": float(test_metrics["silhouette"]),\n'
            '    "test_metric_rows_scored": int(test_metrics["rows_scored"]),\n'
            '    "silhouette_ci_95_low": float(silhouette_ci_95_low),\n'
            '    "silhouette_ci_95_high": float(silhouette_ci_95_high),\n'
            '    "baseline_test_silhouette": float(baseline_test_metrics["silhouette"]),\n'
            '    "silhouette_delta_vs_baseline_test": float(\n'
            '        test_metrics["silhouette"] - baseline_test_metrics["silhouette"]\n'
            '    ),\n'
            '    "baseline_test_davies_bouldin": float(baseline_test_metrics["davies_bouldin"]),\n'
            '    "baseline_test_calinski_harabasz": float(baseline_test_metrics["calinski_harabasz"]),\n'
            '    "davies_bouldin": float(test_metrics["davies_bouldin"]),\n'
        )
        source = replace_once(
            source, metrics_anchor, metrics_addition, "test metrics fields"
        )

        export_anchor = (
            'cv_trials.to_csv(METRICS_DIR / "kmeans_cv_trials.csv", index=False)\n'
        )
        export_addition = (
            'baseline_export.update({\n'
            '    "baseline_test_silhouette": float(baseline_test_metrics["silhouette"]),\n'
            '    "baseline_test_davies_bouldin": float(baseline_test_metrics["davies_bouldin"]),\n'
            '    "baseline_test_calinski_harabasz": float(baseline_test_metrics["calinski_harabasz"]),\n'
            '    "test_metric_rows_scored": int(baseline_test_metrics["rows_scored"]),\n'
            '})\n'
            'pd.DataFrame([baseline_export]).to_csv(\n'
            '    METRICS_DIR / "kmeans_baseline_reference.csv", index=False\n'
            ')\n'
            'pd.DataFrame([{\n'
            '    "metric": "mean_test_silhouette",\n'
            '    "estimate": float(test_metrics["silhouette"]),\n'
            '    "bootstrap_ci_95_low": float(silhouette_ci_95_low),\n'
            '    "bootstrap_ci_95_high": float(silhouette_ci_95_high),\n'
            '    "scored_rows": int(test_metric_rows := len(test_silhouette_values)),\n'
            '    "bootstrap_replicates": int(bootstrap_replicates),\n'
            '}]).to_csv(METRICS_DIR / "kmeans_silhouette_confidence_interval.csv", index=False)\n'
            'pd.DataFrame({"bootstrap_mean_silhouette": bootstrap_silhouette_means}).to_csv(\n'
            '    METRICS_DIR / "kmeans_silhouette_bootstrap.csv", index=False\n'
            ')\n'
            + export_anchor
        )
        source = replace_once(
            source, export_anchor, export_addition, "baseline and confidence exports"
        )
        set_text(evaluation, source)

    # Screen out pathological solutions with missing/tiny clusters where feasible.
    config = find_cell(cells, "HOLDOUT_SCORE_ROWS =")
    config_source = text(config)
    if "MIN_CLUSTER_SHARE = 0.005" not in config_source:
        config_source = replace_once(
            config_source,
            "HOLDOUT_SCORE_ROWS = 1_200 if FAST_DEMO else 3_000\n",
            "HOLDOUT_SCORE_ROWS = 1_200 if FAST_DEMO else 3_000\n"
            "MIN_CLUSTER_SHARE = 0.005  # CV/validation viability screen; not based on Cover_Type\n",
            "minimum cluster share setting",
        )
        set_text(config, config_source)

    search = find_cell(cells, "parameter_spaces = make_parameter_spaces()")
    search_source = text(search)
    if "KMEANS_SELECTION_GUARD_V1" not in search_source:
        search_source = replace_once(
            search_source,
            "        fold_cluster_counts = []\n",
            "        fold_cluster_counts = []\n"
            "        fold_min_cluster_shares = []\n"
            "        fold_cluster_coverages = []\n",
            "fold viability collectors",
        )
        search_source = replace_once(
            search_source,
            """            fold_cluster_counts.append(fold_metrics["clusters_found"])
""",
            """            fold_cluster_counts.append(fold_metrics["clusters_found"])
            fold_sizes = np.asarray(list(fold_metrics["cluster_sizes"].values()), dtype=float)
            fold_min_cluster_shares.append(float(fold_sizes.min() / fold_sizes.sum()))
            fold_cluster_coverages.append(
                float(fold_metrics["clusters_found"] / params["model__n_clusters"])
            )
""",
            "fold viability metrics",
        )
        search_source = replace_once(
            search_source,
            """            "mean_clusters_found": float(np.mean(fold_cluster_counts)),
""",
            """            "mean_clusters_found": float(np.mean(fold_cluster_counts)),
            "cv_min_cluster_share_mean": float(np.mean(fold_min_cluster_shares)),
            "cv_min_cluster_share_min": float(np.min(fold_min_cluster_shares)),
            "cv_cluster_coverage_mean": float(np.mean(fold_cluster_coverages)),
            "cv_cluster_coverage_min": float(np.min(fold_cluster_coverages)),
""",
            "CV viability result columns",
        )
        search_source = replace_once(
            search_source,
            "    family_cv_winner = max(valid_trials, key=lambda item: item[0])\n",
            """    eligible_trials = [
        item for item in valid_trials
        if item[2]["cv_cluster_coverage_min"] >= 0.999
        and item[2]["cv_min_cluster_share_min"] >= MIN_CLUSTER_SHARE
    ]
    selection_pool = eligible_trials if eligible_trials else valid_trials
    if not eligible_trials:
        print(
            f"Warning: {spec['family']} has no CV candidate meeting the cluster-viability "
            "guard; use the highest-Silhouette candidate and flag validation eligibility."
        )
    family_cv_winner = max(selection_pool, key=lambda item: item[0])
""",
            "CV viability selection",
        )
        search_source = replace_once(
            search_source,
            """    family_winners.append({
        "variant": spec["family"],
""",
            """    validation_sizes = np.asarray(
        list(validation_metrics["cluster_sizes"].values()), dtype=float
    )
    validation_min_share = float(validation_sizes.min() / validation_sizes.sum())
    validation_cluster_coverage = float(
        validation_metrics["clusters_found"] / family_cv_winner[1]["model__n_clusters"]
    )
    validation_selection_eligible = bool(
        validation_min_share >= MIN_CLUSTER_SHARE
        and validation_cluster_coverage >= 0.999
    )
    family_winners.append({
        "variant": spec["family"],
        "selection_eligible": validation_selection_eligible,
        "validation_min_cluster_share": validation_min_share,
        "validation_cluster_coverage": validation_cluster_coverage,
""",
            "validation viability metadata",
        )
        search_source = replace_once(
            search_source,
            """    ["validation_silhouette", "validation_davies_bouldin"],
    ascending=[False, True],
""",
            """    ["selection_eligible", "validation_silhouette", "validation_davies_bouldin"],
    ascending=[False, False, True],
""",
            "family selection ordering",
        )
        search_source = replace_once(
            search_source,
            'print("Selected family by independent validation silhouette:", selected_variant)',
            'print("Selected family by validation Silhouette with a cluster-viability guard:", selected_variant)\n'
            'print("Selection-eligible family:", bool(selected_row["selection_eligible"]))\n'
            'print("Minimum cluster-share rule:", MIN_CLUSTER_SHARE)\n',
            "selection audit trail",
        )
        search_source += "\n# KMEANS_SELECTION_GUARD_V1\n"
        set_text(search, search_source)

    evaluation = find_cell(cells, "# Final refit uses train+validation only")
    evaluation_source = text(evaluation)
    if '"test_cluster_coverage"' not in evaluation_source:
        evaluation_source = replace_once(
            evaluation_source,
            '    "validation_silhouette": float(selected_row["validation_silhouette"]),\n',
            '    "validation_silhouette": float(selected_row["validation_silhouette"]),\n'
            '    "validation_min_cluster_share": float(selected_row["validation_min_cluster_share"]),\n'
            '    "validation_cluster_coverage": float(selected_row["validation_cluster_coverage"]),\n'
            '    "selection_eligible": bool(selected_row["selection_eligible"]),\n'
            '    "minimum_cluster_share_rule": float(MIN_CLUSTER_SHARE),\n'
            '    "test_min_cluster_share": float(test_cluster_counts.min() / test_cluster_counts.sum()),\n'
            '    "test_cluster_coverage": float(len(test_cluster_counts) / final_model.named_steps["model"].n_clusters),\n',
            "final cluster viability metrics",
        )
        set_text(evaluation, evaluation_source)

    for cell in cells:
        if cell["cell_type"] == "markdown":
            value = text(cell)
            value = value.replace(
                "Each family is represented by its best mean CV Silhouette; the separate validation partition then compares those family winners.",
                "Each family is represented by its best mean CV Silhouette among candidates that retain every requested cluster and at least 0.5% minimum cluster share on each CV scoring fold. If none meet the guard, the best Silhouette candidate is retained but flagged. The separate validation partition compares family winners and applies the same viability check.",
            )
            set_text(cell, value)

    # Version the bundle and persist a concise, honest model card. Dashboard keys
    # "scaler", "model" and "feature_names" stay backward compatible.
    bundle_cell = find_cell(cells, "# Save an inference-ready bundle")
    source = text(bundle_cell)
    if '"bundle_version": 2' not in source:
        source = source.replace(
            '    "scaler": preprocessor,\\n'
            '    "model": cluster_estimator,\\n'
            '    "pipeline": final_model,\\n',
            '    "bundle_version": 2,\\n'
            '    "algorithm": "K-Means clustering",\\n'
            '    "task": "unsupervised_clustering",\\n'
            '    "estimator_class": cluster_estimator.__class__.__name__,\\n'
            '    "sklearn_version": __import__("sklearn").__version__,\\n'
            '    "python_version": platform.python_version(),\\n'
            '    "run_mode": "smoke" if FAST_DEMO else "full",\\n'
            '    "scaler": preprocessor,\\n'
            '    "model": cluster_estimator,\\n'
            '    "pipeline": final_model,\\n',
            1,
        )
    if '"excluded_input_columns": ["Cover_Type", "Elevation"]' not in source:
        source = source.replace(
            '    "feature_names": raw_feature_names,\\n',
            '    "feature_names": raw_feature_names,\\n'
            '    "excluded_input_columns": ["Cover_Type", "Elevation"],\\n'
            '    "n_clusters": int(cluster_estimator.n_clusters),\\n'
            '    "training_rows": int(len(X_train_validation)),\\n'
            '    "primary_selection_metric": "validation silhouette",\\n'
            '    "external_label_metrics_are_diagnostic_only": True,\\n',
            1,
        )
    if "kmeans_model_card.json" not in source:
        source += r'''

model_card = {
    "model_name": "Forest CoverType K-Means clustering",
    "task": "unsupervised clustering",
    "selected_family": selected_variant,
    "estimator_class": cluster_estimator.__class__.__name__,
    "run_mode": "smoke" if FAST_DEMO else "full",
    "dataset": "Canonical data/processed/covertype_preprocessed.parquet",
    "input_feature_count": len(raw_feature_names),
    "excluded_input_columns": ["Cover_Type", "Elevation"],
    "training_rows": int(len(X_train_validation)),
    "validation_rows": int(len(X_validation)),
    "test_rows": int(len(X_test)),
    "n_clusters": int(cluster_estimator.n_clusters),
    "selection_protocol": "Unsupervised five-fold KFold; family winner chosen on separate validation Silhouette.",
    "test_metrics": metrics,
    "external_metrics_note": "ARI/NMI use Cover_Type only as post-selection test diagnostics; they are not training or selection targets.",
    "deployment_contract": "scaler.transform(raw_feature_frame) -> model.predict(transformed_frame)",
    "limitations": [
        "Euclidean K-Means favours compact, roughly spherical groups.",
        "Cluster IDs are arbitrary and are not Cover_Type predictions.",
        "Internal metrics measure geometric separation, not semantic correctness.",
        "Full benchmark metrics must not be inferred from smoke-mode results.",
    ],
}
(METRICS_DIR / "kmeans_model_card.json").write_text(
    json.dumps(model_card, indent=2, default=str), encoding="utf-8"
)
'''
    set_text(bundle_cell, source)

    # Harden the serving boundary while preserving the dashboard's scaler/model
    # interface and explicitly testing reordered columns, missing and duplicate names.
    deploy = find_cell(cells, "def deployed_assign_cluster")
    deploy_source = r'''# Model Deployment: strict schema and numeric validation around the dashboard-compatible bundle.
import time as _time
deploy_bundle = joblib.load(MODEL_DIR / "kmeans_bundle.joblib")
deploy_features = list(deploy_bundle["feature_names"])

def deployed_assign_cluster(frame):
    """Validate raw schema and finite numeric values before assigning a cluster."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if frame.empty:
        raise ValueError("Input batch must contain at least one row.")
    if not frame.columns.is_unique:
        raise ValueError("Input contains duplicate column names.")
    missing = [name for name in deploy_features if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    ordered = frame.loc[:, deploy_features].copy()
    try:
        ordered = ordered.apply(pd.to_numeric, errors="raise").astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("All required clustering inputs must be numeric.") from exc
    if not np.isfinite(ordered.to_numpy(dtype=float)).all():
        raise ValueError("Input contains missing or non-finite values.")
    assignments = deploy_bundle["model"].predict(
        deploy_bundle["scaler"].transform(ordered)
    )
    return pd.DataFrame({"cluster": assignments}, index=frame.index)

deploy_sample = X_test.head(5).sample(
    frac=1.0, axis=1, random_state=RANDOM_STATE
)  # shuffled columns on purpose
deploy_result = deployed_assign_cluster(deploy_sample)
display(deploy_result)
np.testing.assert_array_equal(
    deploy_result["cluster"].to_numpy(), final_model.predict(X_test.head(5))
)
print("Deployment parity with the in-notebook model: PASS")

try:
    deployed_assign_cluster(deploy_sample.drop(columns=[deploy_features[0]]))
except ValueError as exc:
    print("Missing-column validation: PASS |", exc)

duplicate_input = deploy_sample.copy()
duplicate_input.columns = list(duplicate_input.columns[:-1]) + [duplicate_input.columns[0]]
try:
    deployed_assign_cluster(duplicate_input)
except ValueError as exc:
    print("Duplicate-column validation: PASS |", exc)

non_numeric_input = deploy_sample.copy()
non_numeric_input.iloc[:, 0] = non_numeric_input.iloc[:, 0].astype(object)
non_numeric_input.iloc[0, 0] = "not-a-number"
try:
    deployed_assign_cluster(non_numeric_input)
except ValueError as exc:
    print("Non-numeric validation: PASS |", exc)

deploy_started = _time.perf_counter()
deployed_assign_cluster(X_test.head(200))
deploy_latency_ms = (_time.perf_counter() - deploy_started) / 200 * 1000
print("Serving latency: %.3f ms/row (200-row batch)" % deploy_latency_ms)
'''
    set_text(deploy, deploy_source)

    # Make monitoring actionable: compare feature and cluster-distribution drift,
    # report absent clusters and persist the actual reference/current shares.
    monitor = find_cell(cells, "feature_drift_report(")
    monitor_source = r'''# Model Monitoring: feature drift, cluster-share drift and serving latency.
import sys as _sys, json as _json
_src_root = Path.cwd()
while not (_src_root / "src").is_dir() and _src_root != _src_root.parent:
    _src_root = _src_root.parent
if str(_src_root) not in _sys.path:
    _sys.path.insert(0, str(_src_root))
from src.monitoring import feature_drift_report, categorical_prediction_drift

monitor_reference = X_train.sample(
    n=min(5_000, len(X_train)), random_state=RANDOM_STATE
)
feature_drift = feature_drift_report(monitor_reference, X_test)
print(
    "Features with high / moderate drift:",
    int((feature_drift["drift_level"] == "High").sum()), "/",
    int((feature_drift["drift_level"] == "Moderate").sum()),
)
display(feature_drift.head(10))
feature_drift.to_csv(METRICS_DIR / "kmeans_feature_drift.csv", index=False)

reference_assignment = final_model.predict(monitor_reference)
current_assignment = final_model.predict(X_test)
cluster_psi, cluster_shares = categorical_prediction_drift(
    reference_assignment, current_assignment
)
cluster_shares["share_delta"] = (
    cluster_shares["current_share"] - cluster_shares["reference_share"]
)
display(cluster_shares)
cluster_shares.to_csv(METRICS_DIR / "kmeans_cluster_drift.csv", index=False)

expected_cluster_ids = set(range(int(final_model.named_steps["model"].n_clusters)))
observed_cluster_ids = set(np.asarray(current_assignment, dtype=int).tolist())
missing_test_clusters = sorted(expected_cluster_ids - observed_cluster_ids)
minimum_test_share = float(cluster_shares["current_share"].min())
print("Cluster-proportion PSI (train reference vs test): %.5f" % cluster_psi)
print("Clusters absent from the test batch:", missing_test_clusters)
print("Smallest test cluster share: %.5f" % minimum_test_share)

monitor_started = time.perf_counter()
final_model.predict(X_test.head(200))
latency_ms = (time.perf_counter() - monitor_started) / 200 * 1000
monitoring_baseline = {
    "algorithm": "K-Means",
    "model_file": "kmeans_bundle.joblib",
    "selected_variant": selected_variant,
    "reference_partition": "training sample",
    "current_partition": "held-out test",
    "reference_rows": int(len(monitor_reference)),
    "current_rows": int(len(X_test)),
    "max_feature_psi": float(feature_drift["psi"].max()),
    "features_high_drift": int((feature_drift["drift_level"] == "High").sum()),
    "features_moderate_drift": int((feature_drift["drift_level"] == "Moderate").sum()),
    "cluster_psi": float(cluster_psi),
    "reference_cluster_share": {
        str(k): float(v) for k, v in zip(
            cluster_shares["prediction"], cluster_shares["reference_share"]
        )
    },
    "current_cluster_share": {
        str(k): float(v) for k, v in zip(
            cluster_shares["prediction"], cluster_shares["current_share"]
        )
    },
    "clusters_absent_from_test": missing_test_clusters,
    "minimum_test_cluster_share": minimum_test_share,
    "latency_ms_per_row": float(latency_ms),
    "alert_rules": {
        "feature_psi_high": 0.20,
        "cluster_psi_high": 0.20,
        "min_cluster_share": 0.01,
    },
}
(METRICS_DIR / "kmeans_monitoring_baseline.json").write_text(
    _json.dumps(monitoring_baseline, indent=2), encoding="utf-8"
)
print("Saved monitoring baseline, feature drift and cluster drift reports.")
'''
    set_text(monitor, monitor_source)

    # Improve the stage 15 wording to match the actual resampling calculation.
    for cell in cells:
        if cell["cell_type"] == "markdown":
            value = text(cell)
            value = value.replace(
                "Beyond the single held-out score: confidence intervals and a controlled input-noise stress test show how stable the selected model is when data is resampled or perturbed.",
                "Beyond the single held-out score: a row-level bootstrap percentile interval for mean test Silhouette and a controlled input-noise stress test quantify sampling and assignment sensitivity.",
            )
            set_text(cell, value)

    # Ensure clean, unexecuted cells and valid notebook structure.
    for cell in cells:
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
            if not text(cell).strip():
                raise RuntimeError("Empty code cell found.")
    nbformat.validate(nbformat.from_dict(notebook))
    NOTEBOOK_PATH.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    # A compact contract check catches accidental regressions in future rebuilds.
    saved = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code = "\n".join(text(c) for c in saved["cells"] if c["cell_type"] == "code")
    required = [
        "covertype_preprocessed.parquet",
        "KMeans", "MiniBatchKMeans", "BisectingKMeans",
        "KFold(n_splits=CV_SPLITS", "ParameterSampler(",
        "silhouette_samples(", "silhouette_ci_95_low",
        "silhouette_delta_vs_baseline_test",
        "kmeans_model_card.json", "bundle_version",
        "duplicate column names", "feature_drift_report(",
        "kmeans_cluster_drift.csv", "np.testing.assert_array_equal",
        "def deployed_assign_cluster",
    ]
    missing = [token for token in required if token not in code]
    if missing:
        raise RuntimeError(f"Final K-Means notebook is missing capabilities: {missing}")
    if "fetch_covtype(" in code:
        raise RuntimeError("K-Means notebook must load the shared Parquet artifact only.")

    print(
        f"Finalised {NOTEBOOK_PATH.name}: {len(saved['cells'])} cells, "
        f"{sum(c['cell_type'] == 'code' for c in saved['cells'])} code cells."
    )


if __name__ == "__main__":
    main()
