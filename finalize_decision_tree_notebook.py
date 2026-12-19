"""Idempotent final quality pass for the canonical Decision Tree notebook."""
from __future__ import annotations
import json
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "notebooks" / "07_Decision_Tree.ipynb"

def find_code(nb, marker: str):
    matches = [c for c in nb.cells if c.cell_type == "code" and marker in c.source]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one code cell containing {marker!r}; found {len(matches)}.")
    return matches[0]

def main():
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)

    setup_cell = find_code(nb, "import json, os, time, platform, sys")
    setup_cell.source = setup_cell.source.replace(
        "import os, time, platform, sys", "import json, os, time, platform, sys"
    )

    candidate_cell = find_code(nb, "REDUCTION_OPTIONS =")
    candidate_cell.source = r'''
SELECTOR_OPTIONS = [
    "passthrough",
    Pipeline([
        ("remove_constant", VarianceThreshold()),
        ("select_kbest", SelectKBest(score_func=f_classif, k=30)),
    ]),
    Pipeline([
        ("remove_constant", VarianceThreshold()),
        ("select_kbest", SelectKBest(score_func=f_classif, k=45)),
    ]),
]
REDUCTION_OPTIONS = [
    *SELECTOR_OPTIONS,
    Pipeline([
        ("scale_for_pca", StandardScaler()),
        ("pca", PCA(n_components=0.95, svd_solver="full")),
    ]),
]
FEATURE_OPTIONS = [None, "sqrt", "log2"]
CLASS_WEIGHTS = [None, "balanced"]
SAMPLE_ROWS = min(100_000, len(X_train))

def make_tree_pipeline(estimator):
    return Pipeline([
        ("feature_engineering", ForestFeatureEngineer()),
        ("reduce", "passthrough"),
        ("model", estimator),
    ])

TREE_COMMON_SPACE = {
    "reduce": REDUCTION_OPTIONS,
    "model__criterion": ["gini", "entropy", "log_loss"],
    "model__max_depth": [None, 8, 12, 20, 30, 45, 60],
    "model__min_samples_split": [2, 5, 10, 20, 40],
    "model__min_samples_leaf": [1, 2, 5, 10, 20, 40],
    "model__max_features": FEATURE_OPTIONS,
    "model__class_weight": CLASS_WEIGHTS,
    "model__ccp_alpha": [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
    "model__max_leaf_nodes": [None, 32, 64, 128, 256],
    "model__min_impurity_decrease": [0.0, 1e-5, 1e-4, 1e-3],
}

specifications = [
    {
        "name": "CART Decision Tree",
        "estimator": make_tree_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE)),
        "parameters": {
            **TREE_COMMON_SPACE,
            "model__splitter": ["best", "random"],
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 6,
    },
    {
        "name": "Extremely Randomized Tree",
        "estimator": make_tree_pipeline(ExtraTreeClassifier(random_state=RANDOM_STATE)),
        "parameters": {
            **TREE_COMMON_SPACE,
            "model__splitter": ["random"],
        },
        "sample_size": SAMPLE_ROWS, "n_iter": 6,
    },
]

for spec in specifications:
    print(
        f"{spec['name']} | training cap={spec['sample_size']:,} | "
        f"full-mode configurations={spec['n_iter']}"
    )
print("Split criteria: gini / entropy / log_loss")
print("Complexity controls: max_depth, max_leaf_nodes, minimum leaf/split sizes.")
print("Pruning search: ccp_alpha in [0, 1e-2]")
print("Class-weight candidates:", CLASS_WEIGHTS)
print("Representations: passthrough, SelectKBest(k=30/45), PCA(95%).")
'''

    inventory_cell = find_code(nb, "# Inventory generated from the actual estimators")
    inventory_cell.source = r'''
# Inventory generated from the actual estimators and parameter spaces.
stage_rows = []
for stage_spec in specifications:
    stage_estimator = stage_spec["estimator"]
    stage_steps = [
        name for name, _ in getattr(stage_estimator, "steps", [("model", stage_estimator)])
    ]
    stage_params = stage_spec["parameters"]
    stage_text = repr(stage_estimator) + repr(stage_params)
    stage_rows.append({
        "family": stage_spec["name"],
        "pipeline_steps": " -> ".join(stage_steps),
        "feature_engineering": "ForestFeatureEngineer" in stage_text,
        "feature_extraction_pca": "PCA" in stage_text,
        "feature_selection": "SelectKBest" in stage_text or "VarianceThreshold" in stage_text,
        "dimensionality_reduction": "PCA" in stage_text,
        "imbalance_handling": "model__class_weight" in stage_params,
        "imbalance_strategy": "None vs balanced class_weight",
        "tuned_parameters": len(stage_params),
        "training_cap_rows": stage_spec.get("sample_size"),
        "search_draws": stage_spec.get("n_iter"),
    })
stage_inventory = pd.DataFrame(stage_rows)
display(stage_inventory)
'''

    quality_cell = find_code(nb, "# Data quality audit:")
    if "decision_tree_data_quality_report.csv" not in quality_cell.source:
        quality_cell.source += r'''

quality_report.rename("value").to_frame().to_csv(
    METRICS_DIR / "decision_tree_data_quality_report.csv"
)
assert set(df["Cover_Type"].astype(int).unique()) == set(range(1, 8)), (
    "Expected all seven Cover_Type labels (1..7)."
)
indicator_columns = [
    name for name in df.columns
    if name.startswith(("Wilderness_Area_", "Soil_Type_"))
]
for column in indicator_columns:
    assert set(df[column].unique()).issubset({0, 1}), (
        f"{column} contains values other than 0/1."
    )
'''

    evaluation_cell = find_code(nb, "classification_holdout_metrics(")
    evaluation_cell.source = r'''
started = time.perf_counter()
test_metrics, test_prediction, score_matrix, class_labels = classification_holdout_metrics(
    best_model, X_test, y_test
)
prediction_seconds = time.perf_counter() - started
test_metrics.pop("ranking_metrics_note", None)
test_metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_test, test_prediction))
test_metrics["f1_weighted"] = float(
    f1_score(y_test, test_prediction, average="weighted", zero_division=0)
)

class_labels = np.asarray(class_labels)
prediction_array = np.asarray(test_prediction)
y_test_array = y_test.to_numpy()
if score_matrix is None or np.asarray(score_matrix).ndim != 2:
    raise RuntimeError("The selected decision tree must expose predict_proba().")
score_matrix = np.asarray(score_matrix, dtype=float)
if score_matrix.shape != (len(y_test), len(class_labels)):
    raise RuntimeError(
        f"Probability matrix shape {score_matrix.shape} is inconsistent with "
        f"{len(y_test)} test rows and {len(class_labels)} classes."
    )
if not np.isfinite(score_matrix).all():
    raise RuntimeError("The selected model produced non-finite probabilities.")
if not np.allclose(score_matrix.sum(axis=1), 1.0, atol=1e-6):
    raise RuntimeError("Predicted class probabilities do not sum to one.")

from sklearn.metrics import log_loss
y_binary = label_binarize(y_test, classes=class_labels)
test_metrics["roc_auc_ovr_macro"] = float(np.mean([
    roc_auc_score(y_binary[:, i], score_matrix[:, i])
    for i in range(len(class_labels))
]))
test_metrics["average_precision_macro"] = float(np.mean([
    average_precision_score(y_binary[:, i], score_matrix[:, i])
    for i in range(len(class_labels))
]))

one_hot = np.eye(len(class_labels), dtype=float)[np.searchsorted(class_labels, y_test_array)]
confidence = score_matrix.max(axis=1)
predicted_from_proba = class_labels[np.argmax(score_matrix, axis=1)]
correct = predicted_from_proba == y_test_array
test_metrics["log_loss_multiclass"] = float(
    log_loss(y_test_array, score_matrix, labels=class_labels)
)
test_metrics["brier_score_multiclass"] = float(
    np.mean(np.sum((score_matrix - one_hot) ** 2, axis=1))
)
test_metrics["mean_predicted_confidence"] = float(confidence.mean())

calibration_rows = []
calibration_edges = np.linspace(0.0, 1.0, 11)
for bin_index, (lower, upper) in enumerate(zip(calibration_edges[:-1], calibration_edges[1:])):
    in_bin = (
        (confidence >= lower)
        & ((confidence <= upper) if bin_index == 9 else (confidence < upper))
    )
    count = int(in_bin.sum())
    calibration_rows.append({
        "bin_lower": float(lower),
        "bin_upper": float(upper),
        "count": count,
        "mean_confidence": float(confidence[in_bin].mean()) if count else np.nan,
        "empirical_accuracy": float(correct[in_bin].mean()) if count else np.nan,
    })
calibration_table = pd.DataFrame(calibration_rows)
valid_calibration = calibration_table["count"] > 0
test_metrics["top_label_ece"] = float(np.sum(
    calibration_table.loc[valid_calibration, "count"].to_numpy() / len(confidence)
    * np.abs(
        calibration_table.loc[valid_calibration, "mean_confidence"].to_numpy()
        - calibration_table.loc[valid_calibration, "empirical_accuracy"].to_numpy()
    )
))

selected_row = family_summary.loc[
    family_summary["variant"] == selected_variant
].iloc[0]
selected_tree = best_model.named_steps["model"]
tree_depth = int(selected_tree.get_depth())
tree_leaves = int(selected_tree.get_n_leaves())
tree_nodes = int(selected_tree.tree_.node_count)

rng = np.random.default_rng(RANDOM_STATE)
bootstrap_f1 = []
for _ in range(300 if FAST_DEMO else 1_000):
    indices = rng.integers(0, len(y_test_array), size=len(y_test_array))
    bootstrap_f1.append(f1_score(
        y_test_array[indices], prediction_array[indices],
        labels=class_labels, average="macro", zero_division=0,
    ))
bootstrap_ci = np.quantile(bootstrap_f1, [0.025, 0.975])

baseline_test_prediction = baseline_model.predict(X_test)
baseline_test_metrics = {
    "accuracy": float(accuracy_score(y_test, baseline_test_prediction)),
    "balanced_accuracy": float(balanced_accuracy_score(y_test, baseline_test_prediction)),
    "f1_macro": float(f1_score(
        y_test, baseline_test_prediction, average="macro", zero_division=0
    )),
}

selective_rows = []
for threshold in (0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95):
    accepted = confidence >= threshold
    selective_rows.append({
        "confidence_threshold": threshold,
        "accepted_rows": int(accepted.sum()),
        "coverage": float(accepted.mean()),
        "accuracy_on_accepted": (
            float(accuracy_score(y_test_array[accepted], prediction_array[accepted]))
            if accepted.any() else np.nan
        ),
        "macro_f1_on_accepted": (
            float(f1_score(
                y_test_array[accepted], prediction_array[accepted],
                labels=class_labels, average="macro", zero_division=0,
            )) if accepted.any() else np.nan
        ),
    })
selective_table = pd.DataFrame(selective_rows)

metrics = {
    "algorithm": "Decision Tree",
    "task": "classification",
    "target": "Cover_Type",
    "selected_variant": selected_variant,
    "run_mode": "smoke" if FAST_DEMO else "full",
    "train_rows": int(selected_row["sample_rows"]),
    "train_pool_rows": int(len(X_train)),
    "fitted_sample_rows": int(selected_row["sample_rows"]),
    "validation_rows": int(len(X_validation)),
    "test_rows": int(len(X_test)),
    "test_pool_rows": int(len(X_test_pool)),
    "cv_splits": int(selected_row["cv_splits"]),
    "cv_f1_macro": float(selected_row["cv_best_score"]),
    "validation_f1_macro": float(selected_row["validation_f1_macro"]),
    "baseline_validation_f1_macro": float(baseline_metrics["f1_macro"]),
    "baseline_test_accuracy": baseline_test_metrics["accuracy"],
    "baseline_test_balanced_accuracy": baseline_test_metrics["balanced_accuracy"],
    "baseline_test_f1_macro": baseline_test_metrics["f1_macro"],
    "f1_macro_gain_vs_baseline": float(
        test_metrics["f1_macro"] - baseline_test_metrics["f1_macro"]
    ),
    "tuning_seconds": float(family_summary["tuning_seconds"].sum()),
    "tuning_seconds_all_families": float(family_summary["tuning_seconds"].sum()),
    "selected_family_tuning_seconds": float(selected_row["tuning_seconds"]),
    "prediction_seconds": float(prediction_seconds),
    "prediction_ms_per_row": float(1000 * prediction_seconds / max(1, len(X_test))),
    "tree_depth": tree_depth,
    "tree_leaf_count": tree_leaves,
    "tree_node_count": tree_nodes,
    "test_f1_macro_bootstrap_ci_low": float(bootstrap_ci[0]),
    "test_f1_macro_bootstrap_ci_high": float(bootstrap_ci[1]),
    "best_params": str(selected_row["best_params"]),
    **test_metrics,
}

display(pd.DataFrame([metrics]).T.rename(columns={0: "value"}))
print(classification_report(y_test, prediction_array, zero_division=0))

class_report = pd.DataFrame(classification_report(
    y_test, prediction_array, output_dict=True, zero_division=0
)).T
class_report.to_csv(METRICS_DIR / "decision_tree_class_report.csv")
family_summary.to_csv(METRICS_DIR / "decision_tree_variants.csv", index=False)
cv_trials.to_csv(METRICS_DIR / "decision_tree_cv_trials.csv", index=False)
calibration_table.to_csv(METRICS_DIR / "decision_tree_calibration.csv", index=False)
selective_table.to_csv(METRICS_DIR / "decision_tree_selective_prediction.csv", index=False)

# The baseline export deliberately avoids the *_metrics.csv pattern used by notebook 09.
pd.DataFrame([{
    "algorithm": "Decision Tree baseline",
    "validation": json.dumps(baseline_metrics, sort_keys=True),
    "test": json.dumps(baseline_test_metrics, sort_keys=True),
}]).to_csv(METRICS_DIR / "decision_tree_baseline_reference.csv", index=False)

prediction_export = pd.DataFrame({
    "actual": y_test_array,
    "predicted": prediction_array,
    "correct": correct,
    "predicted_class_confidence": confidence,
})
for index, label in enumerate(class_labels):
    prediction_export[f"probability_class_{int(label)}"] = score_matrix[:, index]
prediction_export.to_csv(
    PREDICTION_DIR / "decision_tree_test_predictions.csv", index=False
)

complexity = pd.DataFrame([{
    "selected_variant": selected_variant,
    "tree_depth": tree_depth,
    "leaf_count": tree_leaves,
    "node_count": tree_nodes,
    "max_depth_setting": selected_tree.get_params().get("max_depth"),
    "max_leaf_nodes_setting": selected_tree.get_params().get("max_leaf_nodes"),
    "min_samples_split": selected_tree.get_params().get("min_samples_split"),
    "min_samples_leaf": selected_tree.get_params().get("min_samples_leaf"),
    "min_impurity_decrease": selected_tree.get_params().get("min_impurity_decrease"),
    "ccp_alpha": selected_tree.get_params().get("ccp_alpha"),
    "criterion": selected_tree.get_params().get("criterion"),
    "splitter": selected_tree.get_params().get("splitter"),
    "class_weight": str(selected_tree.get_params().get("class_weight")),
}])
complexity.to_csv(METRICS_DIR / "decision_tree_complexity.csv", index=False)

model_bundle = {
    "model": best_model,
    "feature_names": list(X_train.columns),
    "algorithm": "Decision Tree",
    "selected_variant": selected_variant,
    "best_params": str(selected_row["best_params"]),
    "class_labels": [int(label) for label in class_labels],
    "target": "Cover_Type",
    "run_mode": "smoke" if FAST_DEMO else "full",
    "metrics": metrics,
}
model_path = MODEL_DIR / "decision_tree.joblib"
joblib.dump(model_bundle, model_path)
artifact_size_mb = model_path.stat().st_size / (1024 ** 2)
metrics["artifact_size_mb"] = float(artifact_size_mb)
model_bundle["metrics"] = metrics
joblib.dump(model_bundle, model_path)

reloaded_bundle = joblib.load(model_path)
assert reloaded_bundle["feature_names"] == list(X_train.columns)
reloaded_prediction = reloaded_bundle["model"].predict(X_test.head(50))
np.testing.assert_array_equal(reloaded_prediction, prediction_array[:50])
reloaded_probabilities = reloaded_bundle["model"].predict_proba(X_test.head(50))
np.testing.assert_allclose(
    reloaded_probabilities, score_matrix[:50], rtol=1e-10, atol=1e-12
)

pd.DataFrame([metrics]).to_csv(METRICS_DIR / "decision_tree_metrics.csv", index=False)

model_card = {
    "algorithm": "Decision Tree",
    "target": "Cover_Type",
    "classes": [int(label) for label in class_labels],
    "run_mode": "smoke" if FAST_DEMO else "full",
    "dataset_artifact": "data/processed/covertype_preprocessed.parquet",
    "excluded_predictor": "Elevation",
    "selection_metric": "validation_macro_f1",
    "selected_variant": selected_variant,
    "best_params": str(selected_row["best_params"]),
    "training_pool_rows": int(len(X_train)),
    "fitted_sample_rows": int(selected_row["sample_rows"]),
    "validation_rows": int(len(X_validation)),
    "test_rows": int(len(X_test)),
    "tree_depth": tree_depth,
    "tree_leaf_count": tree_leaves,
    "tree_node_count": tree_nodes,
    "test_metrics": {
        key: float(metrics[key]) for key in (
            "accuracy", "balanced_accuracy", "precision_macro", "recall_macro",
            "f1_macro", "f1_weighted", "roc_auc_ovr_macro",
            "average_precision_macro", "log_loss_multiclass",
            "brier_score_multiclass", "top_label_ece",
        ) if key in metrics and np.isfinite(metrics[key])
    },
    "baseline_test": baseline_test_metrics,
    "macro_f1_bootstrap_95_ci": [float(bootstrap_ci[0]), float(bootstrap_ci[1])],
    "prediction_ms_per_row": float(metrics["prediction_ms_per_row"]),
    "artifact_size_mb": float(artifact_size_mb),
    "limitations": [
        "A single decision tree can have high variance and unstable splits.",
        "Pruning, minimum leaf sizes and max_leaf_nodes constrain complexity but do not guarantee robustness.",
        "PCA changes the split representation and reduces direct feature-level interpretability.",
        "Smoke-mode measurements are execution checks, not benchmark results.",
    ],
}
(METRICS_DIR / "decision_tree_model_card.json").write_text(
    json.dumps(model_card, indent=2), encoding="utf-8"
)

print(
    "Test macro-F1 bootstrap 95% interval: "
    f"[{bootstrap_ci[0]:.4f}, {bootstrap_ci[1]:.4f}]"
)
print(
    "Baseline test Macro-F1:",
    f"{baseline_test_metrics['f1_macro']:.4f}",
    "| gain:",
    f"{metrics['f1_macro_gain_vs_baseline']:.4f}",
)
print(f"Serialized model size: {artifact_size_mb:.3f} MB")
print(f"Selected tree: depth={tree_depth}, leaves={tree_leaves}, nodes={tree_nodes}")
print("Saved model card, metrics, class reports, calibration and selective-prediction tables.")
print("Prediction/probability reload parity: passed")
'''

    diagnostic_cell = find_code(nb, "ConfusionMatrixDisplay.from_predictions")
    diagnostic_cell.source = r'''
fig, ax = plt.subplots(figsize=(8, 7))
ConfusionMatrixDisplay.from_predictions(
    y_test, test_prediction, normalize="true",
    xticks_rotation="vertical", values_format=".2f",
    cmap="Blues", ax=ax,
)
ax.set_title(f"{selected_variant} — normalised confusion matrix")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for index, label in enumerate(class_labels):
    fpr, tpr, _ = roc_curve(y_binary[:, index], score_matrix[:, index])
    precision, recall, _ = precision_recall_curve(
        y_binary[:, index], score_matrix[:, index]
    )
    axes[0].plot(fpr, tpr, label=f"Class {label}")
    axes[1].plot(recall, precision, label=f"Class {label}")
axes[0].plot([0, 1], [0, 1], "--", color="gray")
axes[0].set(title="One-vs-Rest ROC", xlabel="False Positive Rate", ylabel="True Positive Rate")
axes[1].set(title="One-vs-Rest Precision–Recall", xlabel="Recall", ylabel="Precision")
axes[0].legend(fontsize=8)
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

valid_bins = calibration_table.loc[calibration_table["count"] > 0]
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
ax.plot(
    valid_bins["mean_confidence"], valid_bins["empirical_accuracy"],
    marker="o", label="Decision Tree",
)
ax.set(
    title=f"Top-label calibration (ECE={metrics['top_label_ece']:.3f})",
    xlabel="Mean predicted confidence",
    ylabel="Observed accuracy",
    xlim=(0, 1), ylim=(0, 1),
)
ax.legend()
plt.tight_layout()
plt.show()

display(selective_table)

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
importance_table.to_csv(METRICS_DIR / "decision_tree_feature_importance.csv", index=False)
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
'''

    robustness_cell = find_code(nb, "# Model Validation & Robustness: bounded input-noise stress test")
    robustness_cell.source = r'''
# Model Validation & Robustness: bounded input-noise stress test on held-out rows.
from sklearn.metrics import accuracy_score as _acc, f1_score as _f1
from sklearn.metrics import balanced_accuracy_score as _bacc

robust_rng = np.random.default_rng(RANDOM_STATE)
robust_continuous = [
    c for c in X_test.columns
    if not c.startswith(("Wilderness_Area", "Soil_Type"))
    and X_test[c].nunique() > 2
]
robust_rows = []
for noise_level in (0.0, 0.01, 0.05, 0.10):
    noisy_frame = X_test.copy()
    if noise_level > 0:
        for column in robust_continuous:
            values = noisy_frame[column].astype(float)
            noisy_frame[column] = values + robust_rng.normal(
                0.0, noise_level * float(values.std()), size=len(values)
            )
        for column in noisy_frame.columns:
            if "Distance" in column:
                noisy_frame[column] = noisy_frame[column].clip(lower=0)
            elif column == "Slope":
                noisy_frame[column] = noisy_frame[column].clip(0, 90)
            elif column == "Aspect":
                noisy_frame[column] = noisy_frame[column].clip(0, 360)
            elif column.startswith("Hillshade"):
                noisy_frame[column] = noisy_frame[column].clip(0, 255)

    noisy_prediction = best_model.predict(noisy_frame)
    robust_rows.append({
        "relative_noise_std": noise_level,
        "accuracy": float(_acc(y_test, noisy_prediction)),
        "balanced_accuracy": float(_bacc(y_test, noisy_prediction)),
        "f1_macro": float(_f1(y_test, noisy_prediction, average="macro", zero_division=0)),
    })

robust_table = pd.DataFrame(robust_rows)
robust_table["f1_macro_drop_vs_clean"] = (
    robust_table["f1_macro"].iloc[0] - robust_table["f1_macro"]
)
display(robust_table)
robust_table.to_csv(METRICS_DIR / "decision_tree_noise_robustness.csv", index=False)
print("Perturbed continuous columns:", len(robust_continuous))
print("Binary Wilderness_Area / Soil_Type indicators were preserved.")
'''

    deployment_cell = find_code(nb, "# Model Deployment: strict schema-safe serving contract")
    deployment_cell.source = r'''
# Model Deployment: strict schema-safe serving contract around the saved bundle.
import time as _time

deploy_bundle = joblib.load(MODEL_DIR / "decision_tree.joblib")
deploy_features = list(deploy_bundle["feature_names"])
deploy_classes = np.asarray(deploy_bundle["class_labels"], dtype=int)

def _validated_deployment_input(frame):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Serving input must be a pandas DataFrame.")
    if not frame.columns.is_unique:
        raise ValueError("Serving input contains duplicate column names.")
    missing = [name for name in deploy_features if name not in frame.columns]
    if missing:
        raise ValueError(
            f"Missing required input columns: {missing[:5]}"
            f"{'...' if len(missing) > 5 else ''}"
        )
    ordered = frame.loc[:, deploy_features].copy()
    non_numeric = [
        name for name in deploy_features
        if not pd.api.types.is_numeric_dtype(ordered[name])
    ]
    if non_numeric:
        raise TypeError(f"Non-numeric input columns: {non_numeric[:5]}")
    if not np.isfinite(ordered.to_numpy(dtype=float)).all():
        raise ValueError("Input contains missing or non-finite values.")
    return ordered

def deployed_predict_proba(frame):
    """Return class probabilities in the model's saved class order."""
    ordered = _validated_deployment_input(frame)
    probabilities = deploy_bundle["model"].predict_proba(ordered)
    return pd.DataFrame(
        probabilities,
        columns=[f"probability_class_{int(label)}" for label in deploy_classes],
        index=frame.index,
    )

def deployed_predict(frame):
    """Return the predicted class and confidence after schema validation."""
    ordered = _validated_deployment_input(frame)
    probabilities = deploy_bundle["model"].predict_proba(ordered)
    prediction = deploy_bundle["model"].predict(ordered)
    return pd.DataFrame({
        "predicted_cover_type": prediction,
        "confidence": probabilities.max(axis=1),
    }, index=frame.index)

deploy_sample = X_test.head(5).sample(frac=1.0, axis=1, random_state=RANDOM_STATE)
deploy_result = deployed_predict(deploy_sample)
deploy_probabilities = deployed_predict_proba(deploy_sample)
display(deploy_result)
np.testing.assert_array_equal(
    deploy_result["predicted_cover_type"].to_numpy(), prediction_array[:5]
)
np.testing.assert_allclose(
    deploy_probabilities.to_numpy(), score_matrix[:5], rtol=1e-10, atol=1e-12
)
print("Shuffled-column deployment and probability parity: passed")

try:
    deployed_predict(deploy_sample.drop(columns=[deploy_features[0]]))
except ValueError as exc:
    print("Missing-column validation works:", exc)
else:
    raise AssertionError("Missing input columns were not rejected.")

try:
    duplicated = pd.concat([deploy_sample, deploy_sample.iloc[:, [0]]], axis=1)
    deployed_predict(duplicated)
except ValueError as exc:
    print("Duplicate-column validation works:", exc)
else:
    raise AssertionError("Duplicate input columns were not rejected.")

try:
    invalid = deploy_sample.copy()
    invalid.iloc[0, 0] = np.nan
    deployed_predict(invalid)
except ValueError as exc:
    print("Non-finite-value validation works:", exc)
else:
    raise AssertionError("Non-finite input values were not rejected.")

deploy_started = _time.perf_counter()
deployed_predict(X_test.head(200))
print(
    "Serving latency: %.2f ms/row (200-row batch)"
    % ((_time.perf_counter() - deploy_started) / 200 * 1000)
)
'''

    monitoring_cell = find_code(nb, "# Model Monitoring: feature, prediction-share and confidence drift baseline")
    monitoring_cell.source = r'''
# Model Monitoring: feature, prediction-share and confidence drift baseline.
import sys as _sys, json as _json

_src_root = Path.cwd()
while not (_src_root / "src").is_dir() and _src_root != _src_root.parent:
    _src_root = _src_root.parent
if str(_src_root) not in _sys.path:
    _sys.path.insert(0, str(_src_root))

from src.monitoring import (
    feature_drift_report, categorical_prediction_drift, numeric_prediction_drift,
)

monitor_reference = X_train.sample(n=min(5_000, len(X_train)), random_state=RANDOM_STATE)
feature_drift = feature_drift_report(monitor_reference, X_test)
print(
    "Features with high / moderate drift:",
    int((feature_drift["drift_level"] == "High").sum()),
    "/",
    int((feature_drift["drift_level"] == "Moderate").sum()),
)
display(feature_drift.head(10))

reference_prediction = best_model.predict(X_validation)
prediction_psi, prediction_shares = categorical_prediction_drift(
    reference_prediction, test_prediction
)
display(prediction_shares)

reference_confidence = best_model.predict_proba(X_validation).max(axis=1)
current_confidence = score_matrix.max(axis=1)
confidence_drift = numeric_prediction_drift(reference_confidence, current_confidence)
print("Prediction-distribution PSI (validation vs test): %.4f" % prediction_psi)
print("Confidence PSI (validation vs test): %.4f" % confidence_drift["psi"])

monitor_started = time.perf_counter()
best_model.predict(X_test.head(200))
latency_ms = (
    time.perf_counter() - monitor_started
) / max(1, min(200, len(X_test))) * 1000

if feature_drift.empty:
    max_feature_psi = float("nan")
    high_feature_count = 0
else:
    max_feature_psi = float(feature_drift["psi"].max())
    high_feature_count = int((feature_drift["drift_level"] == "High").sum())

monitoring_baseline = {
    "algorithm": "Decision Tree",
    "model_file": "decision_tree.joblib",
    "run_mode": "smoke" if FAST_DEMO else "full",
    "reference_rows": int(len(monitor_reference)),
    "current_rows": int(len(X_test)),
    "max_feature_psi": max_feature_psi,
    "features_high_drift": high_feature_count,
    "prediction_psi": float(prediction_psi),
    "confidence_drift": {key: float(value) for key, value in confidence_drift.items()},
    "reference_mean_confidence": float(reference_confidence.mean()),
    "current_mean_confidence": float(current_confidence.mean()),
    "reference_class_share": {
        str(k): float(v) for k, v in zip(
            prediction_shares["prediction"], prediction_shares["reference_share"]
        )
    },
    "current_class_share": {
        str(k): float(v) for k, v in zip(
            prediction_shares["prediction"], prediction_shares["current_share"]
        )
    },
    "latency_ms_per_row": float(latency_ms),
    "tree_depth": int(tree_depth),
    "tree_leaf_count": int(tree_leaves),
    "alert_rules": {
        "feature_psi_high": 0.20,
        "prediction_psi_high": 0.20,
        "confidence_psi_high": 0.20,
        "retrain_if_macro_f1_drops_by": 0.05,
    },
}
(METRICS_DIR / "decision_tree_monitoring_baseline.json").write_text(
    _json.dumps(monitoring_baseline, indent=2), encoding="utf-8"
)
feature_drift.to_csv(METRICS_DIR / "decision_tree_feature_drift.csv", index=False)
print("Saved feature-drift, class-share, confidence and complexity monitoring baselines.")
'''

    for cell in nb.cells:
        if cell.cell_type == "markdown" and "Handling Imbalanced Data" in cell.source:
            cell.source = cell.source.replace(
                "Cover_Type is imbalanced. Imbalance is handled **inside each candidate Pipeline** through class_weight (None vs balanced) where the estimator supports it, and by choosing Macro-F1 / balanced accuracy as the headline metrics. No resampling touches validation or test rows.",
                "Cover_Type is imbalanced. Each tree family searches class_weight=None versus balanced; macro F1, balanced accuracy and class-level recall remain the selection/reporting metrics. No resampling touches validation or test rows."
            )

    for cell in nb.cells:
        if cell.cell_type == "markdown" and cell.source.startswith(
            "## 7. Interpretation, deployment hand-off and monitoring"
        ):
            cell.source = r'''
## 7. Interpretation, deployment hand-off and monitoring

Interpret the CV and validation scores alongside held-out macro F1, balanced accuracy, weighted F1, per-class recall, ROC-AUC/AP, multiclass log loss, Brier score, top-label calibration error, bootstrap interval, confidence coverage, tree depth, leaf count, prediction latency and artifact size. Use the calibration plot and selective-prediction table to understand probability confidence; neither changes the selected model.

**Deployment hand-off:** artifacts/models/decision_tree.joblib stores the fitted feature-engineering, optional selection/PCA and tree steps. The bundle exposes model, feature_names, class_labels and run_mode. deployed_predict and deployed_predict_proba reject duplicate, missing, non-numeric and non-finite inputs, then align the original feature schema. No online endpoint is claimed.

**Monitoring checklist:** monitor schema, feature PSI/KS, predicted class proportions, confidence/probability drift, inference latency and tree complexity. Once labels arrive, monitor macro F1, balanced accuracy and per-class recall; retraining should be investigated when performance or drift thresholds are breached.

**Limitations:** a single tree has high variance and may be unstable under modest data changes. Pruning, minimum leaf sizes and max_leaf_nodes constrain complexity but do not guarantee generalisation. PCA changes split representation and reduces direct feature-level interpretability. Smoke mode is an execution check, not a reportable benchmark.
'''

    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.execution_count = None
            cell.outputs = []

    nbformat.validate(nb)
    nbformat.write(nb, NOTEBOOK_PATH)
    print(
        f"Finalized {NOTEBOOK_PATH.name}: {len(nb.cells)} cells; CART/ExtraTree search, "
        "complexity controls, probability diagnostics, baseline isolation, model card, "
        "robust deployment and monitoring."
    )

if __name__ == "__main__":
    main()
