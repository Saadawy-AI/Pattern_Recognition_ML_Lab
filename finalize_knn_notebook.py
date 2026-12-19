"""Final quality pass for the generated KNN notebook."""
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "notebooks" / "05_KNN.ipynb"
nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
cells = nb.cells
assert len(cells) == 35, f"Unexpected KNN notebook structure: {len(cells)} cells"

cells[0].source = cells[0].source.replace("# 04 —", "# 05 —")
cells[1].source = cells[1].source.replace(
    "Load the official UCI Covertype benchmark through scikit-learn; use the cached dataset in full mode and a reproducible sample in smoke mode.",
    "Load the canonical data/processed/covertype_preprocessed.parquet artifact produced by notebook 01; use a reproducible row sample in smoke mode."
)

# Canonical data contract: no independent download or mismatched preprocessing.
cells[3].source = cells[3].source.replace(
    "from sklearn.preprocessing import StandardScaler, label_binarize",
    "from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, label_binarize",
).replace("from scipy.stats import loguniform\n", "")
cells[3].source = cells[3].source.replace(
    'print("Loaded shared preprocessed dataset:", df.shape)\ndisplay(df.dtypes.astype(str).rename("dtype").to_frame())',
    '''print("Loaded shared preprocessed dataset:", df.shape)
assert set(df["Cover_Type"].astype(int).unique()) == set(range(1, 8)), "Expected Cover_Type labels 1..7."
display(df.dtypes.astype(str).rename("dtype").to_frame())'''
)

# Validate expected target classes, binary indicator values and one-hot groups.
cells[5].source = cells[5].source.replace(
    'assert df.drop(columns=["Cover_Type"]).notna().all().all(), "Feature values contain missing cells."',
    '''assert df.drop(columns=["Cover_Type"]).notna().all().all(), "Feature values contain missing cells."
assert set(df["Cover_Type"].astype(int).unique()) == set(range(1, 8)), "Cover_Type must contain labels 1..7."
for prefix, expected_count in (("Wilderness_Area_", 4), ("Soil_Type_", 40)):
    group = [column for column in df.columns if column.startswith(prefix)]
    assert len(group) == expected_count, f"Expected {expected_count} {prefix} indicators; found {len(group)}."
    assert df[group].isin([0, 1]).all().all(), f"{prefix} indicators must be binary."
    assert df[group].sum(axis=1).eq(1).all(), f"Each row must have exactly one active {prefix} indicator."'''
)

# Keep EDA descriptive before the split; do not inspect feature distributions by target label.
cells[6].source = cells[6].source.replace(
    'data=eda_sample, x=feature, hue="Cover_Type",\n            bins=35, element="step", stat="density",\n            common_norm=False, legend=False,',
    'data=eda_sample, x=feature,\n            bins=35, element="step", stat="density",'
).replace(
    'plt.title(f"{feature} distribution by Cover_Type (sample)")',
    'plt.title(f"{feature} distribution (univariate sample)")'
)

cells[8].source = cells[8].source.replace(
    '"target_column_present": "Cover_Type" in df.columns,',
    '''"target_column_present": "Cover_Type" in df.columns,
    "target_labels_are_1_to_7": set(df["Cover_Type"].astype(int).unique()) == set(range(1, 8)),
    "wilderness_one_hot_valid": bool(
        len([c for c in prep_binary if c.startswith("Wilderness_Area")]) == 4
        and df[[c for c in prep_binary if c.startswith("Wilderness_Area")]].sum(axis=1).eq(1).all()
    ),
    "soil_one_hot_valid": bool(
        len([c for c in prep_binary if c.startswith("Soil_Type")]) == 40
        and df[[c for c in prep_binary if c.startswith("Soil_Type")]].sum(axis=1).eq(1).all()
    ),'''
)

cells[12].source = '''## Lifecycle Stage 4–8 — Feature Engineering · Feature Extraction · Feature Selection · Dimensionality Reduction · Handling Imbalanced Data

All learned transformations are pipeline steps or searched hyper-parameters, so they are re-fitted inside every cross-validation fold and cannot learn from validation/test data.

| Stage | Where it lives |
|---|---|
| Feature Engineering | ForestFeatureEngineer adds hydrology distances, aspect sine/cosine, hillshade summaries, road/fire ratio and categorical counts. |
| Feature Extraction | Optional PCA retaining 95% variance, fitted on each training fold. |
| Feature Selection | Optional VarianceThreshold + SelectKBest(f_classif, k=30), fitted on each training fold. |
| Dimensionality Reduction | Search compares original engineered features, selected features and PCA. |
| Handling Imbalanced Data | KNN has no class_weight or sample_weight fit parameter. We use stratified splits/CV and stratified training samples, compare uniform vs distance voting, select by Macro-F1, and report balanced accuracy plus per-class recall. No resampling is applied to validation or test rows. |
| Scaling | Search compares StandardScaler, MinMaxScaler and RobustScaler inside each Pipeline. |
'''

# KNN distance search should compare scaling choices inside each CV pipeline.
if "SCALER_OPTIONS =" not in cells[14].source:
    cells[14].source = cells[14].source.replace(
        "REDUCTION_OPTIONS = [",
        """SCALER_OPTIONS = [
    StandardScaler(),
    MinMaxScaler(),
    RobustScaler(),
]

REDUCTION_OPTIONS = ["""
    ).replace(
        '("scale", StandardScaler()),',
        '("scale", "passthrough"),'
    )
cells[14].source = cells[14].source.replace(
    '"parameters": {\\n            "reduce": REDUCTION_OPTIONS,',
    '"parameters": {\\n            "scale": SCALER_OPTIONS,\\n            "reduce": REDUCTION_OPTIONS,'
)
cells[15].source = cells[15].source.replace(
    '"imbalance_handling": ("class_weight" in stage_text) or ("RandomOver" in stage_text),',
    '"imbalance_handling": "Stratified sampling/CV + Macro-F1/Balanced Accuracy + uniform/distance voting; no KNN class_weight",\n        "scaling_options": len(stage_params.get("scale", [])),'
)
cells[17].source = cells[17].source.replace(
    'baseline_table.to_csv(METRICS_DIR / "knn_baseline_metrics.csv", index_label="baseline")',
    '# The baseline reference is exported once with the final evaluation; avoid a *_metrics.csv collision.'
)
cells[19].source = cells[19].source.replace(
    "Each family is tuned independently using RandomizedSearchCV with macro F1. Full mode uses five-fold StratifiedKFold and four sampled configurations per family; smoke mode reduces the training sample and uses two folds but still runs at least two configurations per family.",
    "Each family is tuned independently using RandomizedSearchCV with macro F1. Full mode uses five-fold StratifiedKFold and four sampled configurations per family; smoke mode reduces the training sample and uses two folds but still runs at least two configurations per family. Every fold fits feature engineering, scaling, selection and PCA using only that fold's training portion."
)

# Full held-out evaluation, test baseline comparison, selective prediction and model card.
cells[23].source = r'''started = time.perf_counter()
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
test_metrics["score_source"] = str(test_metrics.get("score_source", "unavailable"))

class_labels = np.asarray(class_labels)
assert set(class_labels.tolist()) == set(y.unique()), "The selected estimator is missing one or more target classes."

# Baseline is also measured on held-out test, but is never used for model selection.
baseline_test_prediction = baseline_model.predict(X_test)
baseline_test_metrics = {
    "accuracy": float(accuracy_score(y_test, baseline_test_prediction)),
    "balanced_accuracy": float(balanced_accuracy_score(y_test, baseline_test_prediction)),
    "f1_macro": float(f1_score(y_test, baseline_test_prediction, average="macro", zero_division=0)),
}

# KNN probabilities are neighbor-vote proportions; no post-hoc calibration is fitted.
confidence = None
if score_matrix is not None and np.asarray(score_matrix).ndim == 2:
    score_matrix = np.asarray(score_matrix)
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
        confidence = score_matrix.max(axis=1)

selected_row = family_summary.loc[
    family_summary["variant"] == selected_variant
].iloc[0]

# Fixed-label bootstrap interval is descriptive uncertainty, not another tuning set.
rng = np.random.default_rng(RANDOM_STATE)
y_test_array = y_test.to_numpy()
prediction_array = np.asarray(test_prediction)
bootstrap_f1 = []
for _ in range(200):
    indices = rng.integers(0, len(y_test_array), size=len(y_test_array))
    bootstrap_f1.append(f1_score(
        y_test_array[indices], prediction_array[indices],
        labels=class_labels, average="macro", zero_division=0,
    ))
bootstrap_ci = np.quantile(bootstrap_f1, [0.025, 0.975])

metrics = {
    "algorithm": "KNN",
    "task": "classification",
    "target": "Cover_Type",
    "selected_variant": selected_variant,
    "train_rows": int(selected_row["sample_rows"]),
    "train_pool_rows": int(len(X_train)),
    "validation_rows": int(len(X_validation)),
    "test_rows": int(len(X_test)),
    "test_pool_rows": int(len(X_test_pool)),
    "cv_f1_macro": float(selected_row["cv_best_score"]),
    "validation_f1_macro": float(selected_row["validation_f1_macro"]),
    "baseline_validation_f1_macro": float(baseline_metrics["f1_macro"]),
    "baseline_test_accuracy": baseline_test_metrics["accuracy"],
    "baseline_test_balanced_accuracy": baseline_test_metrics["balanced_accuracy"],
    "baseline_test_f1_macro": baseline_test_metrics["f1_macro"],
    "f1_macro_gain_vs_baseline": float(test_metrics["f1_macro"] - baseline_test_metrics["f1_macro"]),
    "tuning_seconds": float(family_summary["tuning_seconds"].sum()),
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
class_report.to_csv(METRICS_DIR / "knn_class_report.csv")
family_summary.to_csv(METRICS_DIR / "knn_variants.csv", index=False)
cv_trials.to_csv(METRICS_DIR / "knn_cv_trials.csv", index=False)
scaling_effect = cv_trials.copy()
scaling_effect["scaler"] = scaling_effect["params"].astype(str).str.extract(r'"scale": "([^"]+)"')
scaling_effect.to_csv(METRICS_DIR / "knn_effect_scaling.csv", index=False)
family_complexity = family_summary[[
    "variant", "sample_rows", "cv_splits", "cv_best_score",
    "validation_score", "tuning_seconds",
]].copy()
family_complexity.to_csv(METRICS_DIR / "knn_complexity.csv", index=False)

# This reference filename does not end in _metrics.csv, so notebook 09 will not
# count the baseline as a separate algorithm.
pd.DataFrame([{
    "algorithm": "KNN baseline",
    "validation": baseline_metrics,
    "test": baseline_test_metrics,
}]).to_csv(METRICS_DIR / "knn_baseline_reference.csv", index=False)

prediction_export = pd.DataFrame({
    "actual": y_test_array,
    "predicted": prediction_array,
    "correct": y_test_array == prediction_array,
})
if confidence is not None:
    prediction_export["predicted_class_confidence"] = confidence
prediction_export.to_csv(PREDICTION_DIR / "knn_test_predictions.csv", index=False)

# Confidence/coverage analysis is descriptive; thresholds do not tune the model.
selective_rows = []
if confidence is not None:
    for threshold in (0.35, 0.45, 0.55, 0.65, 0.75, 0.85):
        accepted = confidence >= threshold
        selective_rows.append({
            "confidence_threshold": threshold,
            "accepted_rows": int(accepted.sum()),
            "coverage": float(accepted.mean()),
            "accuracy_on_accepted": (
                float(accuracy_score(y_test_array[accepted], prediction_array[accepted]))
                if accepted.any() else float("nan")
            ),
            "macro_f1_on_accepted": (
                float(f1_score(
                    y_test_array[accepted], prediction_array[accepted],
                    labels=class_labels, average="macro", zero_division=0,
                )) if accepted.any() else float("nan")
            ),
        })
selective_table = pd.DataFrame(selective_rows)
selective_table.to_csv(METRICS_DIR / "knn_selective_prediction.csv", index=False)

# Save the exact raw schema expected by the fitted Pipeline and ForestIQ dashboard.
model_bundle = {
    "model": best_model,
    "feature_names": list(X_train.columns),
    "algorithm": "KNN",
    "selected_variant": selected_variant,
    "best_params": str(selected_row["best_params"]),
    "class_labels": [int(label) for label in class_labels],
    "target": "Cover_Type",
    "metrics": metrics,
    "run_mode": "smoke" if FAST_DEMO else "full",
}
model_path = MODEL_DIR / "knn.joblib"
joblib.dump(model_bundle, model_path)
artifact_size_mb = model_path.stat().st_size / (1024 ** 2)
metrics["artifact_size_mb"] = float(artifact_size_mb)
model_bundle["metrics"] = metrics
joblib.dump(model_bundle, model_path)

# Reload and verify label and probability parity.
reloaded_bundle = joblib.load(model_path)
assert reloaded_bundle["feature_names"] == list(X_train.columns)
reloaded_prediction = reloaded_bundle["model"].predict(X_test.head(20))
np.testing.assert_array_equal(reloaded_prediction, prediction_array[:20])
if confidence is not None:
    reloaded_probabilities = reloaded_bundle["model"].predict_proba(X_test.head(20))
    np.testing.assert_allclose(
        np.asarray(reloaded_probabilities).max(axis=1),
        confidence[:20],
        rtol=1e-10, atol=1e-12,
    )

pd.DataFrame([metrics]).to_csv(METRICS_DIR / "knn_metrics.csv", index=False)
model_card = {
    "algorithm": "K-Nearest Neighbors",
    "target": "Cover_Type",
    "classes": [int(label) for label in class_labels],
    "run_mode": "smoke" if FAST_DEMO else "full",
    "primary_selection_metric": "validation_macro_f1",
    "dataset_artifact": "data/processed/covertype_preprocessed.parquet",
    "excluded_predictor": "Elevation",
    "training_pool_rows": int(len(X_train)),
    "fitted_reference_rows": int(selected_row["sample_rows"]),
    "validation_rows": int(len(X_validation)),
    "test_rows": int(len(X_test)),
    "selected_variant": selected_variant,
    "best_params": str(selected_row["best_params"]),
    "test_metrics": {
        key: float(metrics[key]) for key in (
            "accuracy", "balanced_accuracy", "precision_macro",
            "recall_macro", "f1_macro", "f1_weighted",
            "roc_auc_ovr_macro", "average_precision_macro",
        ) if key in metrics and pd.notna(metrics[key])
    },
    "test_macro_f1_bootstrap_95_ci": [float(bootstrap_ci[0]), float(bootstrap_ci[1])],
    "prediction_ms_per_row": float(metrics["prediction_ms_per_row"]),
    "artifact_size_mb": float(artifact_size_mb),
    "limitations": [
        "KNN has no built-in class_weight or sample_weight fit parameter.",
        "Macro-F1, stratified sampling/CV and per-class metrics are used for imbalance-aware selection.",
        "The fitted neighbor reference set is capped to bound latency and artifact size.",
        "Smoke-mode measurements are execution checks, not reportable benchmark results.",
    ],
}
(METRICS_DIR / "knn_model_card.json").write_text(
    json.dumps(model_card, indent=2), encoding="utf-8"
)

print("Test macro-F1 bootstrap 95% interval:", f"[{bootstrap_ci[0]:.4f}, {bootstrap_ci[1]:.4f}]")
print(f"Serialized model size: {artifact_size_mb:.3f} MB")
print("Saved and reloaded:", model_path)
print("Prediction/probability parity: passed")
'''

# Strict and dashboard-compatible serving contract.
cells[31].source = r'''# Model Deployment: strict input validation and dashboard-compatible inference contract.
import time as _time
deploy_bundle = joblib.load(MODEL_DIR / "knn.joblib")
deploy_features = list(deploy_bundle["feature_names"])

def deployed_predict(frame):
    """Validate a raw DataFrame, align schema, and return labels with optional confidence."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if frame.empty:
        raise ValueError("Input DataFrame must contain at least one row.")
    if not frame.columns.is_unique:
        raise ValueError("Input contains duplicate column names.")
    missing = [column for column in deploy_features if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Missing required input columns: {missing[:5]}"
            f"{'...' if len(missing) > 5 else ''}"
        )
    ordered = frame.loc[:, deploy_features].copy()
    try:
        numeric_values = ordered.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("All model input columns must be numeric.") from exc
    if not np.isfinite(numeric_values).all():
        raise ValueError("Input contains missing or non-finite values.")

    result = pd.DataFrame({
        "predicted_cover_type": deploy_bundle["model"].predict(ordered)
    }, index=frame.index)
    if hasattr(deploy_bundle["model"], "predict_proba"):
        try:
            probabilities = np.asarray(deploy_bundle["model"].predict_proba(ordered))
            result["predicted_class_confidence"] = probabilities.max(axis=1)
        except (ValueError, FloatingPointError):
            pass
    return result

deploy_sample = X_test.head(5).sample(frac=1.0, axis=1, random_state=RANDOM_STATE)
deploy_result = deployed_predict(deploy_sample)
display(deploy_result)
np.testing.assert_array_equal(
    deploy_result["predicted_cover_type"].to_numpy(),
    np.asarray(test_prediction[:5]),
)
print("Deployment parity with the in-notebook model: passed")
try:
    deployed_predict(deploy_sample.drop(columns=[deploy_features[0]]))
except ValueError as exc:
    print("Schema validation works:", exc)
try:
    deployed_predict(deploy_sample.assign(**{deploy_features[0]: np.nan}))
except ValueError as exc:
    print("Non-finite validation works:", exc)
deploy_started = _time.perf_counter()
deployed_predict(X_test.head(200))
print(
    "Serving latency: %.2f ms/row (200-row batch)"
    % ((_time.perf_counter() - deploy_started) / 200 * 1000)
)'''

cells[33].source = cells[33].source.replace(
    '"latency_ms_per_row": float(latency_ms),',
    '''"latency_ms_per_row": float(latency_ms),
    "heldout_macro_f1": float(metrics["f1_macro"]),
    "heldout_balanced_accuracy": float(metrics["balanced_accuracy"]),
    "fitted_reference_rows": int(selected_row["sample_rows"]),'''
).replace(
    'print("Saved monitoring baseline and feature-drift report.")',
    '''print("Saved monitoring baseline and feature-drift report.")
print("Held-out macro F1 reference:", round(metrics["f1_macro"], 4))
print("Monitor KNN reference-set size and latency together; both grow with stored observations.")'''
)

cells[34].source = cells[34].source.replace(
    "**Limitations:** KNN performance depends on scaling, distance concentration, feature representation, training sample size and the chosen neighborhood settings.",
    "**Imbalance note:** KNN has no built-in class_weight; this workflow uses stratification, Macro-F1/Balanced Accuracy, uniform-vs-distance voting and per-class reporting instead of claiming class reweighting.\n\n**Limitations:** KNN performance depends on scaling, distance concentration, feature representation, training sample size and the chosen neighborhood settings."
)


# Remove duplicate data-contract and monitoring blocks from older finalizer revisions.
target_quality_block = """assert set(df["Cover_Type"].astype(int).unique()) == set(range(1, 8)), "Cover_Type must contain labels 1..7."
for prefix, expected_count in (("Wilderness_Area_", 4), ("Soil_Type_", 40)):
    group = [column for column in df.columns if column.startswith(prefix)]
    assert len(group) == expected_count, f"Expected {expected_count} {prefix} indicators; found {len(group)}."
    assert df[group].isin([0, 1]).all().all(), f"{prefix} indicators must be binary."
    assert df[group].sum(axis=1).eq(1).all(), f"Each row must have exactly one active {prefix} indicator."
"""
while cells[5].source.count(target_quality_block) > 1:
    idx = cells[5].source.rfind(target_quality_block)
    cells[5].source = cells[5].source[:idx] + cells[5].source[idx + len(target_quality_block):]

prep_contract_block = """    "target_labels_are_1_to_7": set(df["Cover_Type"].astype(int).unique()) == set(range(1, 8)),
    "wilderness_one_hot_valid": bool(
        len([c for c in prep_binary if c.startswith("Wilderness_Area")]) == 4
        and df[[c for c in prep_binary if c.startswith("Wilderness_Area")]].sum(axis=1).eq(1).all()
    ),
    "soil_one_hot_valid": bool(
        len([c for c in prep_binary if c.startswith("Soil_Type")]) == 40
        and df[[c for c in prep_binary if c.startswith("Soil_Type")]].sum(axis=1).eq(1).all()
    ),
"""
while cells[8].source.count(prep_contract_block) > 1:
    idx = cells[8].source.rfind(prep_contract_block)
    cells[8].source = cells[8].source[:idx] + cells[8].source[idx + len(prep_contract_block):]

monitor_values_block = """    "heldout_macro_f1": float(metrics["f1_macro"]),
    "heldout_balanced_accuracy": float(metrics["balanced_accuracy"]),
    "fitted_reference_rows": int(selected_row["sample_rows"]),
"""
while cells[33].source.count(monitor_values_block) > 1:
    idx = cells[33].source.rfind(monitor_values_block)
    cells[33].source = cells[33].source[:idx] + cells[33].source[idx + len(monitor_values_block):]

monitor_print_block = """print("Held-out macro F1 reference:", round(metrics["f1_macro"], 4))
print("Monitor KNN reference-set size and latency together; both grow with stored observations.")
"""
while cells[33].source.count(monitor_print_block) > 1:
    idx = cells[33].source.rfind(monitor_print_block)
    cells[33].source = cells[33].source[:idx] + cells[33].source[idx + len(monitor_print_block):]

# Normalize changes so repeated executions are idempotent.
scale_block = "Every fold fits feature engineering, scaling, selection and PCA using only that fold's training portion."
cells[19].source = cells[19].source.replace(scale_block + " " + scale_block, scale_block)
if cells[34].source.count("**Imbalance note:**") > 1:
    note = "**Imbalance note:** KNN has no built-in class_weight; this workflow uses stratification, Macro-F1/Balanced Accuracy, uniform-vs-distance voting and per-class reporting instead of claiming class reweighting.\n\n"
    cells[34].source = cells[34].source.replace(note + note, note)

# Normalize cell content to make this finalizer safe to rerun.
scaler_block = """SCALER_OPTIONS = [
    StandardScaler(),
    MinMaxScaler(),
    RobustScaler(),
]
"""
while cells[14].source.count(scaler_block) > 1:
    second = cells[14].source.find(scaler_block, cells[14].source.find(scaler_block) + len(scaler_block))
    cells[14].source = cells[14].source[:second] + cells[14].source[second + len(scaler_block):]
assert cells[14].source.count("SCALER_OPTIONS =") == 1

fold_sentence = "Every fold fits feature engineering, scaling, selection and PCA using only that fold's training portion."
while cells[19].source.count(fold_sentence) > 1:
    last = cells[19].source.rfind(fold_sentence)
    cells[19].source = cells[19].source[:last] + cells[19].source[last + len(fold_sentence):]

imbalance_note = "**Imbalance note:** KNN has no built-in class_weight; this workflow uses stratification, Macro-F1/Balanced Accuracy, uniform-vs-distance voting and per-class reporting instead of claiming class reweighting.\n\n"
while cells[34].source.count("**Imbalance note:**") > 1:
    last = cells[34].source.rfind(imbalance_note)
    if last < 0:
        break
    cells[34].source = cells[34].source[:last] + cells[34].source[last + len(imbalance_note):]

# Validate and keep source notebooks clean and deterministic.
for cell in cells:
    if cell.cell_type == "code":
        cell.execution_count = None
        cell.outputs = []
        if not cell.source.strip():
            raise RuntimeError("Empty code cell.")
nbformat.validate(nb)
nbformat.write(nb, NOTEBOOK_PATH)
print(f"Finalized {NOTEBOOK_PATH.name}: {len(cells)} cells.")
