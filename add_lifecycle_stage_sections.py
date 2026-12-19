"""Add explicit, executable lifecycle-stage sections to algorithm notebooks 02-08.

Run AFTER the notebook generators / restructure_notebooks.py (generate_algorithm_notebooks.py
calls this automatically). The script is idempotent: notebooks that already carry the marker
are skipped, so it is safe to run repeatedly.

Stages (in the order requested for the lab):
EDA, Data Preprocessing, Data Splitting, Feature Engineering, Feature Extraction,
Feature Selection, Dimensionality Reduction, Handling Imbalanced Data, Baseline Modeling,
Model Selection, Model Training, Cross-Validation, Hyperparameter Optimization,
Model Evaluation, Model Validation & Robustness, Model Saving & Serialization,
Model Deployment, Model Monitoring.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB = ROOT / "notebooks"
MARKER = "<!-- lifecycle-stages-v1 -->"

# file -> (display name, artifact stem, task)
CONFIG = {
    "02_Linear_Regression.ipynb": ("Linear Regression", "linear_regression", "regression"),
    "03_Logistic_Regression.ipynb": ("Logistic Regression", "logistic_regression", "classification"),
    "04_SVM.ipynb": ("SVM", "svm", "classification"),
    "05_KNN.ipynb": ("KNN", "knn", "classification"),
    "06_Naive_Bayes.ipynb": ("Naive Bayes", "naive_bayes", "classification"),
    "07_Decision_Tree.ipynb": ("Decision Tree", "decision_tree", "classification"),
    "08_KMeans.ipynb": ("K-Means", "kmeans", "clustering"),
}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "id": uuid.uuid4().hex[:8], "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "id": uuid.uuid4().hex[:8], "source": text.splitlines(True)}


def src(cell):
    return "".join(cell.get("source", []))


def find_code(cells, *needles, any_of=False):
    for i, c in enumerate(cells):
        if c["cell_type"] != "code":
            continue
        s = src(c)
        hit = [n in s for n in needles]
        if (any(hit) if any_of else all(hit)):
            return i
    return None


def section_start(cells, idx):
    """Insert before the explanatory markdown that introduces a code cell, if any."""
    if idx is not None and idx > 0 and cells[idx - 1]["cell_type"] == "markdown":
        return idx - 1
    return idx


# ----------------------------------------------------------------------------------------
# Markdown for the stage headings
# ----------------------------------------------------------------------------------------
def stage_md(number, title, body):
    return md(f"## Lifecycle Stage {number} — {title}\n\n{body}")


def headings(name, task):
    unit = {"regression": "regressor", "classification": "classifier", "clustering": "clusterer"}[task]
    imbalance = {
        "classification": (
            "Cover_Type is imbalanced. Imbalance is handled **inside each candidate Pipeline** through "
            "`class_weight` (None vs balanced) where the estimator supports it, and by choosing Macro-F1 / "
            "balanced accuracy as the headline metrics. No resampling touches validation or test rows."),
        "regression": (
            "Not applicable: Elevation is a continuous target, so there are no classes to rebalance. "
            "The equivalent concern (skewed targets/outliers) is reviewed in the residual diagnostics."),
        "clustering": (
            "Not applicable to the clustering fit: Cover_Type is never used as an input. Its class balance is "
            "shown only as external context, and cluster-size balance is monitored instead."),
    }[task]
    selection_note = {
        "regression": "family choice uses validation RMSE (lower is better)",
        "classification": "family choice uses validation Macro-F1",
        "clustering": "family choice uses validation Silhouette",
    }[task]
    return {
        "eda": stage_md(1, "EDA",
            f"Data-quality audit and compact EDA for **{name}**: dimensions, dtypes, missing/non-finite cells, "
            "duplicates, constants, target distribution and the main numeric feature distributions."),
        "prep": stage_md(2, "Data Preprocessing",
            "The shared artifact from notebook 01 is already cleaned. This stage re-verifies the contract "
            "(numeric, finite, valid binary indicators, target present). **Learned** preprocessing "
            "(scaling, imputation-style steps) stays inside each model Pipeline and is fitted on training folds only."),
        "split": stage_md(3, "Data Splitting",
            "Reproducible train / validation / test partitions (`random_state=42`). "
            + ("Splits are stratified on Cover_Type." if task == "classification"
               else "Splits are random; the target is not used for partitioning." if task == "clustering"
               else "Splits are random (continuous target).")
            + " The test pool stays untouched until model selection is finished."),
        "baseline": stage_md(9, "Baseline Modeling",
            "A trivial reference model sets the floor every real candidate must beat; "
            "improvements are only meaningful relative to it."),
        "stages_4_8": stage_md("4–8", "Feature Engineering · Feature Extraction · Feature Selection · "
            "Dimensionality Reduction · Handling Imbalanced Data",
            "All five stages are **pipeline steps or searched hyper-parameters**, so they are re-fitted inside every "
            "cross-validation fold and can never leak validation/test information:\n\n"
            "| Stage | Where it lives |\n|---|---|\n"
            "| Feature Engineering | `ForestFeatureEngineer` (hydrology distance, aspect sin/cos, hillshade summaries, counts) |\n"
            "| Feature Extraction | optional `PCA(n_components=0.95)` fitted on the training fold |\n"
            "| Feature Selection | optional `SelectKBest` / `VarianceThreshold` fitted on the training fold |\n"
            "| Dimensionality Reduction | PCA-vs-selection-vs-passthrough is a searched hyper-parameter |\n"
            f"| Handling Imbalanced Data | {imbalance} |\n\n"
            + ("" if task == "clustering" else "The table printed below is generated from the real candidate pipelines, so it always matches the code.")),
        "stages_10_13": stage_md("10–13", "Model Selection · Model Training · Cross-Validation · Hyperparameter Optimization",
            f"Each estimator family is tuned independently with randomised search over its own parameter space "
            f"(**Hyperparameter Optimization**), scored with k-fold **Cross-Validation** on a training-only sample "
            f"(**Model Training**), and then the winning {unit} per family is compared on a separate validation "
            f"set (**Model Selection**: {selection_note}). The test set is never seen here."),
        "evaluation": stage_md(14, "Model Evaluation",
            "The selected model is evaluated exactly once on the untouched test slice. "
            "Metrics, per-class / residual diagnostics and exports follow."),
        "robust": stage_md(15, "Model Validation & Robustness",
            "Beyond the single held-out score: confidence intervals and a controlled input-noise stress test "
            "show how stable the selected model is when data is resampled or perturbed."),
        "saving": stage_md(16, "Model Saving & Serialization",
            "Inventory of everything this notebook persisted (model bundle, metrics, trials, predictions) "
            "and a reload check on the serialized bundle."),
        "deploy": stage_md(17, "Model Deployment",
            "Deployment here means a **serving contract**: load the saved bundle from disk and expose a validated "
            "`predict` function (schema check, column re-ordering, finite-value check). "
            "It is the same call pattern the ForestIQ dashboard uses. No live endpoint is created."),
        "monitor": stage_md(18, "Model Monitoring",
            "Offline monitoring baseline: feature drift (PSI + KS), prediction/cluster drift, inference latency. "
            "Reference = training/validation data; current = held-out test data. "
            "PSI < 0.10 low · 0.10–0.20 moderate · ≥ 0.20 high drift. A JSON baseline is saved for production comparison."),
    }


# ----------------------------------------------------------------------------------------
# Code cells
# ----------------------------------------------------------------------------------------
PREP_CHECK = r'''# Data Preprocessing contract check on the shared preprocessed artifact.
prep_sample = df.sample(n=min(len(df), 100_000), random_state=RANDOM_STATE)
prep_binary = [c for c in df.columns if str(c).startswith(("Wilderness_Area", "Soil_Type"))]
preprocessing_checks = {
    "no_missing_values": bool(df.notna().all().all()),
    "all_columns_numeric": bool(all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes)),
    "all_values_finite": bool(np.isfinite(prep_sample.to_numpy(dtype=float)).all()),
    "binary_indicators_are_0_or_1": bool(all(set(df[c].unique()) <= {0, 1} for c in prep_binary)),
    "target_column_present": "Cover_Type" in df.columns,
}
display(pd.Series(preprocessing_checks, name="passed").to_frame())
assert all(preprocessing_checks.values()), "Shared preprocessed data violates the preprocessing contract."
'''

INVENTORY = r'''# Stage inventory generated from the real candidate pipelines (Feature Engineering ... Imbalance).
stage_rows = []
for stage_spec in specifications:
    stage_estimator = stage_spec["estimator"]
    stage_steps = [step_name for step_name, _ in getattr(stage_estimator, "steps", [("model", stage_estimator)])]
    stage_params = stage_spec["parameters"]
    stage_text = repr(stage_estimator) + repr(stage_params)
    stage_rows.append({
        "family": stage_spec["name"],
        "pipeline_steps": " -> ".join(stage_steps),
        "feature_engineering": "ForestFeatureEngineer" in stage_text,
        "feature_extraction_pca": "PCA" in stage_text,
        "feature_selection": ("SelectKBest" in stage_text) or ("VarianceThreshold" in stage_text),
        "imbalance_handling": @@IMBALANCE@@,
        "tuned_parameters": len(stage_params),
        "training_cap_rows": stage_spec.get("sample_size"),
        "search_draws": stage_spec.get("n_iter"),
    })
stage_inventory = pd.DataFrame(stage_rows)
display(stage_inventory)
'''

ROBUST_CLASSIFICATION = r'''# Model Validation & Robustness: relative input-noise stress test on the held-out test slice.
from sklearn.metrics import accuracy_score as _acc, f1_score as _f1, balanced_accuracy_score as _bacc
robust_rng = np.random.default_rng(RANDOM_STATE)
robust_continuous = [c for c in X_test.columns if X_test[c].nunique() > 2]
robust_rows = []
for noise_level in (0.0, 0.01, 0.05, 0.10):
    noisy_frame = X_test.copy()
    for column in robust_continuous:
        column_std = float(noisy_frame[column].astype(float).std())
        noisy_frame[column] = noisy_frame[column].astype(float) + robust_rng.normal(
            0.0, noise_level * column_std, size=len(noisy_frame))
    try:
        noisy_prediction = best_model.predict(noisy_frame)
        robust_rows.append({
            "relative_noise_std": noise_level,
            "accuracy": float(_acc(y_test, noisy_prediction)),
            "balanced_accuracy": float(_bacc(y_test, noisy_prediction)),
            "f1_macro": float(_f1(y_test, noisy_prediction, average="macro", zero_division=0)),
        })
    except Exception as exc:  # e.g. radius-neighbour models with no neighbour inside the radius
        robust_rows.append({"relative_noise_std": noise_level, "error": str(exc)[:120]})
robust_table = pd.DataFrame(robust_rows)
if "f1_macro" in robust_table and robust_table["f1_macro"].notna().any():
    robust_table["f1_macro_drop_vs_clean"] = robust_table["f1_macro"].iloc[0] - robust_table["f1_macro"]
display(robust_table)
robust_table.to_csv(METRICS_DIR / "@@STEM@@_noise_robustness.csv", index=False)
print("Perturbed columns:", len(robust_continuous), "(binary indicators untouched)")
'''

ROBUST_REGRESSION = r'''# Model Validation & Robustness: bootstrap interval + relative input-noise stress test.
from sklearn.metrics import mean_squared_error as _mse, mean_absolute_error as _mae, r2_score as _r2
robust_rng = np.random.default_rng(RANDOM_STATE)
actual_array = np.asarray(y_test, dtype=float)
predicted_array = np.asarray(test_prediction, dtype=float)
boot_rmse = []
for _ in range(200):
    boot_idx = robust_rng.integers(0, len(actual_array), len(actual_array))
    boot_rmse.append(float(np.sqrt(_mse(actual_array[boot_idx], predicted_array[boot_idx]))))
print("Test RMSE bootstrap 95%% interval: [%.3f, %.3f]" % tuple(np.percentile(boot_rmse, [2.5, 97.5])))

robust_continuous = [c for c in X_test.columns if X_test[c].nunique() > 2]
robust_rows = []
for noise_level in (0.0, 0.01, 0.05, 0.10):
    noisy_frame = X_test.copy()
    for column in robust_continuous:
        column_std = float(noisy_frame[column].astype(float).std())
        noisy_frame[column] = noisy_frame[column].astype(float) + robust_rng.normal(
            0.0, noise_level * column_std, size=len(noisy_frame))
    noisy_prediction = np.asarray(best_model.predict(noisy_frame), dtype=float)
    robust_rows.append({
        "relative_noise_std": noise_level,
        "MAE": float(_mae(actual_array, noisy_prediction)),
        "RMSE": float(np.sqrt(_mse(actual_array, noisy_prediction))),
        "R2": float(_r2(actual_array, noisy_prediction)),
    })
robust_table = pd.DataFrame(robust_rows)
robust_table["RMSE_increase_vs_clean"] = robust_table["RMSE"] - robust_table["RMSE"].iloc[0]
display(robust_table)
robust_table.to_csv(METRICS_DIR / "@@STEM@@_noise_robustness.csv", index=False)
'''

ROBUST_CLUSTERING = r'''# Model Validation & Robustness: assignment stability under relative input noise (label-invariant ARI).
from sklearn.metrics import adjusted_rand_score as _ari
robust_rng = np.random.default_rng(RANDOM_STATE)
clean_assignment = final_model.predict(X_test)
robust_continuous = [c for c in X_test.columns if X_test[c].nunique() > 2]
robust_rows = []
for noise_level in (0.0, 0.01, 0.05, 0.10):
    noisy_frame = X_test.copy()
    for column in robust_continuous:
        column_std = float(noisy_frame[column].astype(float).std())
        noisy_frame[column] = noisy_frame[column].astype(float) + robust_rng.normal(
            0.0, noise_level * column_std, size=len(noisy_frame))
    noisy_assignment = final_model.predict(noisy_frame)
    robust_rows.append({
        "relative_noise_std": noise_level,
        "ari_vs_clean_assignment": float(_ari(clean_assignment, noisy_assignment)),
        "share_rows_reassigned": float(np.mean(clean_assignment != noisy_assignment)),
    })
robust_table = pd.DataFrame(robust_rows)
display(robust_table)
robust_table.to_csv(METRICS_DIR / "@@STEM@@_noise_robustness.csv", index=False)
'''

SAVING = r'''# Model Saving & Serialization: inventory of persisted artifacts + reload check.
import joblib as _joblib
saving_dirs = [MODEL_DIR, METRICS_DIR, Path(MODEL_DIR).parent / "predictions"]
saved_files = [p for folder in saving_dirs if Path(folder).is_dir() for p in sorted(Path(folder).glob("@@STEM@@*"))]
saving_inventory = pd.DataFrame({
    "file": [str(p) for p in saved_files],
    "size_kb": [round(p.stat().st_size / 1024, 1) for p in saved_files],
})
display(saving_inventory)
saved_bundle_path = MODEL_DIR / "@@BUNDLE@@"
saved_bundle = _joblib.load(saved_bundle_path)
print("Bundle keys:", sorted(saved_bundle.keys()))
print("Bundle size (MB):", round(saved_bundle_path.stat().st_size / 1024 ** 2, 2))
'''

DEPLOY_SUPERVISED = r'''# Model Deployment: serving contract around the serialized bundle.
import time as _time
deploy_bundle = joblib.load(MODEL_DIR / "@@STEM@@.joblib")
deploy_features = list(deploy_bundle.get("feature_names", X_train.columns))

def deployed_predict(frame):
    """Validate schema, re-order columns, reject non-finite values, then predict."""
    missing = [c for c in deploy_features if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    ordered = frame.loc[:, deploy_features]
    if not np.isfinite(ordered.to_numpy(dtype=float)).all():
        raise ValueError("Input contains missing or non-finite values.")
    return pd.DataFrame({"@@OUTPUT@@": deploy_bundle["model"].predict(ordered)}, index=frame.index)

deploy_sample = X_test.head(5).sample(frac=1.0, axis=1, random_state=RANDOM_STATE)  # shuffled columns on purpose
deploy_result = deployed_predict(deploy_sample)
display(deploy_result)
@@PARITY@@
try:
    deployed_predict(deploy_sample.drop(columns=[deploy_features[0]]))
except ValueError as exc:
    print("Schema validation works:", exc)
deploy_started = _time.perf_counter()
deployed_predict(X_test.head(200))
print("Serving latency: %.2f ms/row (200-row batch)" % ((_time.perf_counter() - deploy_started) / 200 * 1000))
'''

PARITY_CLASS = 'np.testing.assert_array_equal(deploy_result["@@OUTPUT@@"].to_numpy(), np.asarray(test_prediction[:5]))\nprint("Deployment parity with the in-notebook model: passed")'
PARITY_REG = 'np.testing.assert_allclose(deploy_result["@@OUTPUT@@"].to_numpy(), np.asarray(test_prediction[:5], dtype=float), rtol=1e-7, atol=1e-7)\nprint("Deployment parity with the in-notebook model: passed")'

DEPLOY_CLUSTER = r'''# Model Deployment: serving contract around the serialized clustering bundle (dashboard-compatible).
import time as _time
deploy_bundle = joblib.load(MODEL_DIR / "kmeans_bundle.joblib")
deploy_features = list(deploy_bundle["feature_names"])

def deployed_assign_cluster(frame):
    """Validate schema, re-order columns, reject non-finite values, then assign clusters."""
    missing = [c for c in deploy_features if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    ordered = frame.loc[:, deploy_features]
    if not np.isfinite(ordered.to_numpy(dtype=float)).all():
        raise ValueError("Input contains missing or non-finite values.")
    return pd.DataFrame({"cluster": deploy_bundle["model"].predict(deploy_bundle["scaler"].transform(ordered))},
                        index=frame.index)

deploy_sample = X_test.head(5).sample(frac=1.0, axis=1, random_state=RANDOM_STATE)  # shuffled columns on purpose
deploy_result = deployed_assign_cluster(deploy_sample)
display(deploy_result)
np.testing.assert_array_equal(deploy_result["cluster"].to_numpy(), final_model.predict(X_test.head(5)))
print("Deployment parity with the in-notebook model: passed")
try:
    deployed_assign_cluster(deploy_sample.drop(columns=[deploy_features[0]]))
except ValueError as exc:
    print("Schema validation works:", exc)
deploy_started = _time.perf_counter()
deployed_assign_cluster(X_test.head(200))
print("Serving latency: %.2f ms/row (200-row batch)" % ((_time.perf_counter() - deploy_started) / 200 * 1000))
'''

MONITOR_COMMON_HEAD = r'''# Model Monitoring: offline drift baseline (reference = train data, current = held-out test data).
import sys as _sys, json as _json
_src_root = Path.cwd()
while not (_src_root / "src").is_dir() and _src_root != _src_root.parent:
    _src_root = _src_root.parent
if str(_src_root) not in _sys.path:
    _sys.path.insert(0, str(_src_root))
from src.monitoring import feature_drift_report, categorical_prediction_drift, numeric_prediction_drift

monitor_reference = X_train.sample(n=min(5_000, len(X_train)), random_state=RANDOM_STATE)
feature_drift = feature_drift_report(monitor_reference, X_test)
print("Features with high / moderate drift:",
      int((feature_drift["drift_level"] == "High").sum()), "/", int((feature_drift["drift_level"] == "Moderate").sum()))
display(feature_drift.head(10))
'''

MONITOR_CLASSIFICATION = MONITOR_COMMON_HEAD + r'''reference_prediction = best_model.predict(X_validation)
prediction_psi, prediction_shares = categorical_prediction_drift(reference_prediction, test_prediction)
display(prediction_shares)
print("Prediction-distribution PSI (validation vs test): %.4f" % prediction_psi)
monitor_started = time.perf_counter()
best_model.predict(X_test.head(200))
latency_ms = (time.perf_counter() - monitor_started) / 200 * 1000
monitoring_baseline = {
    "algorithm": "@@NAME@@", "model_file": "@@STEM@@.joblib",
    "reference_rows": int(len(monitor_reference)), "current_rows": int(len(X_test)),
    "max_feature_psi": float(feature_drift["psi"].max()),
    "features_high_drift": int((feature_drift["drift_level"] == "High").sum()),
    "prediction_psi": float(prediction_psi),
    "reference_class_share": {str(k): float(v) for k, v in zip(prediction_shares["prediction"], prediction_shares["reference_share"])},
    "latency_ms_per_row": float(latency_ms),
    "alert_rules": {"feature_psi_high": 0.20, "prediction_psi_high": 0.20, "retrain_if_macro_f1_drops_by": 0.05},
}
(METRICS_DIR / "@@STEM@@_monitoring_baseline.json").write_text(_json.dumps(monitoring_baseline, indent=2), encoding="utf-8")
feature_drift.to_csv(METRICS_DIR / "@@STEM@@_feature_drift.csv", index=False)
print("Saved monitoring baseline and feature-drift report.")
'''

MONITOR_REGRESSION = MONITOR_COMMON_HEAD + r'''reference_prediction = best_model.predict(X_validation)
prediction_drift = numeric_prediction_drift(reference_prediction, test_prediction)
print("Prediction-distribution drift (validation vs test):", {k: round(v, 4) for k, v in prediction_drift.items()})
monitor_started = time.perf_counter()
best_model.predict(X_test.head(200))
latency_ms = (time.perf_counter() - monitor_started) / 200 * 1000
monitoring_baseline = {
    "algorithm": "@@NAME@@", "model_file": "@@STEM@@.joblib",
    "reference_rows": int(len(monitor_reference)), "current_rows": int(len(X_test)),
    "max_feature_psi": float(feature_drift["psi"].max()),
    "features_high_drift": int((feature_drift["drift_level"] == "High").sum()),
    "prediction_drift": {k: float(v) for k, v in prediction_drift.items()},
    "reference_rmse": float(metrics.get("RMSE", float("nan"))) if "metrics" in globals() else None,
    "latency_ms_per_row": float(latency_ms),
    "alert_rules": {"feature_psi_high": 0.20, "prediction_psi_high": 0.20, "retrain_if_rmse_rises_by_pct": 10},
}
(METRICS_DIR / "@@STEM@@_monitoring_baseline.json").write_text(_json.dumps(monitoring_baseline, indent=2), encoding="utf-8")
feature_drift.to_csv(METRICS_DIR / "@@STEM@@_feature_drift.csv", index=False)
print("Saved monitoring baseline and feature-drift report.")
'''

MONITOR_CLUSTERING = MONITOR_COMMON_HEAD + r'''reference_assignment = final_model.predict(monitor_reference)
current_assignment = final_model.predict(X_test)
cluster_psi, cluster_shares = categorical_prediction_drift(reference_assignment, current_assignment)
display(cluster_shares)
print("Cluster-proportion PSI (train vs test): %.4f" % cluster_psi)
print("Smallest cluster share on test: %.4f" % float(cluster_shares["current_share"].min()))
monitor_started = time.perf_counter()
final_model.predict(X_test.head(200))
latency_ms = (time.perf_counter() - monitor_started) / 200 * 1000
monitoring_baseline = {
    "algorithm": "@@NAME@@", "model_file": "kmeans_bundle.joblib",
    "reference_rows": int(len(monitor_reference)), "current_rows": int(len(X_test)),
    "max_feature_psi": float(feature_drift["psi"].max()),
    "features_high_drift": int((feature_drift["drift_level"] == "High").sum()),
    "cluster_psi": float(cluster_psi),
    "reference_cluster_share": {str(k): float(v) for k, v in zip(cluster_shares["prediction"], cluster_shares["reference_share"])},
    "latency_ms_per_row": float(latency_ms),
    "alert_rules": {"feature_psi_high": 0.20, "cluster_psi_high": 0.20, "min_cluster_share": 0.01},
}
(METRICS_DIR / "kmeans_monitoring_baseline.json").write_text(_json.dumps(monitoring_baseline, indent=2), encoding="utf-8")
feature_drift.to_csv(METRICS_DIR / "kmeans_feature_drift.csv", index=False)
print("Saved monitoring baseline and feature-drift report.")
'''


def fill(text, name, stem, bundle, output="prediction", imbalance="False"):
    return (text.replace("@@STEM@@", stem).replace("@@NAME@@", name).replace("@@BUNDLE@@", bundle)
            .replace("@@OUTPUT@@", output).replace("@@IMBALANCE@@", imbalance))


def process(filename):
    path = NB / filename
    if not path.exists():
        print("SKIP (missing):", filename)
        return
    name, stem, task = CONFIG[filename]
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    if any(c["cell_type"] == "markdown" and MARKER in src(c) for c in cells):
        print("SKIP (already staged):", filename)
        return

    h = headings(name, task)
    h["eda"]["source"] = (h["eda"]["source"][:] + ["\n\n", MARKER, "\n"])  # marker lives in the first heading

    bundle = "kmeans_bundle.joblib" if task == "clustering" else f"{stem}.joblib"
    output = {"regression": "predicted_elevation", "classification": "predicted_cover_type",
              "clustering": "cluster"}[task]
    imbalance_expr = {
        "classification": '("class_weight" in stage_text) or ("RandomOver" in stage_text)',
        "regression": '"not applicable (continuous target)"',
        "clustering": '"not applicable (unsupervised)"',
    }[task]

    # --- locate anchors in the ORIGINAL cell list ---------------------------------------------
    i_quality = find_code(cells, "Data quality audit:")
    i_split = find_code(cells, "train_test_split(", "X_temp")
    i_baseline = find_code(cells, "baseline_model =", "baseline_kmeans =", any_of=True)
    if task == "clustering":
        i_specs = find_code(cells, "def build_preprocessor")
        i_search = find_code(cells, "parameter_spaces = make_parameter_spaces()")
        i_final = find_code(cells, "Final refit")
    else:
        i_specs = find_code(cells, "specifications = [")
        i_search = find_code(cells, "run_supervised_variants(")
        i_final = find_code(cells, "classification_holdout_metrics(", "regression_holdout_metrics(", any_of=True)

    inserts = []  # (original index to insert BEFORE, sequence, [cells])
    skip = set()

    def add(idx, new_cells, exact=False):
        if idx is None:
            return
        pos = idx if (exact or cells[idx]["cell_type"] != "code") else section_start(cells, idx)
        inserts.append((pos, len(inserts), new_cells))

    add(i_quality, [h["eda"]])
    add(i_split, [h["prep"], code(PREP_CHECK), h["split"]])
    add(i_specs, [h["stages_4_8"]])
    if task != "clustering" and i_specs is not None:
        # stage inventory goes right AFTER the specifications cell
        add(i_specs + 1, [code(fill(INVENTORY, name, stem, bundle, output, imbalance_expr))], exact=True)
    if i_baseline is not None and i_baseline == i_specs:
        # baseline is defined in the same cell as the candidate pipelines (K-Means): announce it before the search
        h["baseline"]["source"] = h["baseline"]["source"] + [
            "\n\nThe baseline (default K-Means, no tuning) is fitted in the pipeline-definition cell above; "
            "its metrics are exported as the baseline CSV and compared with the tuned winner."]
        add(i_search, [h["baseline"]])
    elif i_baseline is not None:
        if i_specs is not None and i_baseline < i_specs:
            # move the baseline after the feature/pipeline stages so stages read in lifecycle order
            skip.add(i_baseline)
            add(i_specs + 1, [h["baseline"], cells[i_baseline]], exact=True)
        else:
            add(i_baseline, [h["baseline"]])
    add(i_search, [h["stages_10_13"]])
    add(i_final, [h["evaluation"]])

    # --- tail: stages 15-18 go before the closing markdown (or at the very end) -----------------
    robust = {"classification": ROBUST_CLASSIFICATION, "regression": ROBUST_REGRESSION,
              "clustering": ROBUST_CLUSTERING}[task]
    deploy = DEPLOY_CLUSTER if task == "clustering" else DEPLOY_SUPERVISED.replace(
        "@@PARITY@@", PARITY_REG if task == "regression" else PARITY_CLASS)
    monitor = {"classification": MONITOR_CLASSIFICATION, "regression": MONITOR_REGRESSION,
               "clustering": MONITOR_CLUSTERING}[task]
    tail = [
        h["robust"], code(fill(robust, name, stem, bundle, output)),
        h["saving"], code(fill(SAVING, name, stem, bundle, output)),
        h["deploy"], code(fill(deploy, name, stem, bundle, output)),
        h["monitor"], code(fill(monitor, name, stem, bundle, output)),
    ]
    last = cells[-1]
    tail_index = len(cells) - 1 if (last["cell_type"] == "markdown" and src(last).lstrip().startswith("## ")
                                    and "Interpretation" in src(last)) else len(cells)
    inserts.append((tail_index, len(inserts), tail))

    # --- rebuild the cell list in one forward pass (inserts at equal positions keep sequence order)
    rebuilt = []
    for position in range(len(cells) + 1):
        for _, _, new_cells in sorted((t for t in inserts if t[0] == position), key=lambda t: t[1]):
            rebuilt.extend(new_cells)
        if position < len(cells) and position not in skip:
            rebuilt.append(cells[position])
    cells = rebuilt

    notebook["cells"] = cells
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Staged {filename}: {len(cells)} cells")


if __name__ == "__main__":
    for file_name in CONFIG:
        process(file_name)
