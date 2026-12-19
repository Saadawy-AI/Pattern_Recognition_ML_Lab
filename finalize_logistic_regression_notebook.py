"""Complete notebooks/03_Logistic_Regression.ipynb (fixes stale text, closes lifecycle gaps).

Run AFTER add_lifecycle_stage_sections.py (generate_algorithm_notebooks.py calls it automatically).
Idempotent: guarded by MARKER.

What it adds / fixes
* Stale text: data now comes from the shared notebook-01 artifact (not fetch_covtype).
* Data Understanding (class names, feature groups, provenance), classification EDA (ANOVA F / mutual
  information, class-conditional profiles, redundancy), engineered-feature audit (constant columns).
* Split-leakage / overlap / stratification assertions.
* Reference points (chance-level dummy, untuned default logistic regression).
* Family comparison (CV vs validation vs baselines, train-vs-CV gap, trial spread) + solver convergence.
* Baseline-relative test metrics, `class_names` in the dashboard bundle.
* Per-class report, top confusions, calibration (log loss, Brier, ECE), per-class coefficients.
* Serving contract with confidence + selective prediction; final summary, acceptance checks, model card.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PATH = ROOT / "notebooks" / "03_Logistic_Regression.ipynb"
MARKER = "<!-- logistic-regression-complete-v1 -->"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "id": uuid.uuid4().hex[:8],
            "source": text.strip().splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "id": uuid.uuid4().hex[:8], "source": text.strip().splitlines(True)}


def src(cell):
    return "".join(cell.get("source", []))


def set_src(cell, text):
    cell["source"] = text.splitlines(True)


def find(cells, kind, *needles):
    for i, c in enumerate(cells):
        if c["cell_type"] == kind and all(n in src(c) for n in needles):
            return i
    raise LookupError(f"Anchor not found ({kind}): {needles}")


def replace_in(cell, old, new):
    text = src(cell)
    if old not in text:
        raise LookupError(f"Text not found: {old[:70]!r}")
    set_src(cell, text.replace(old, new, 1))


# ------------------------------------------------------------------------------------------------
DATA_UNDERSTANDING_MD = f"""
## Data Understanding

{MARKER}

Document the classes and predictors before modelling: human-readable class names, feature groups, the excluded columns and the provenance of the shared artifact written by notebook 01.
"""

DATA_UNDERSTANDING = r'''
# Data Understanding: class names, feature groups, excluded columns and artifact provenance.
import json as _json
CLASS_NAMES = {1: "Spruce/Fir", 2: "Lodgepole Pine", 3: "Ponderosa Pine", 4: "Cottonwood/Willow",
               5: "Aspen", 6: "Douglas-fir", 7: "Krummholz"}
predictor_columns = [c for c in df.columns if c not in ("Cover_Type", "Elevation")]
wilderness_cols = [c for c in predictor_columns if c.startswith("Wilderness_Area")]
soil_cols = [c for c in predictor_columns if c.startswith("Soil_Type")]
continuous_cols = [c for c in predictor_columns if c not in wilderness_cols + soil_cols]
feature_groups = pd.DataFrame([
    {"group": "Continuous terrain / hydrology / roads / fire / illumination", "columns": len(continuous_cols),
     "role": "numeric predictors (scaled inside the Pipeline)"},
    {"group": "Wilderness_Area one-hot", "columns": len(wilderness_cols), "role": "binary predictors"},
    {"group": "Soil_Type one-hot", "columns": len(soil_cols), "role": "binary predictors"},
    {"group": "Elevation", "columns": 1, "role": "EXCLUDED by project design (regression target in notebook 02)"},
    {"group": "Cover_Type", "columns": 1, "role": "CLASSIFICATION TARGET (7 classes)"},
])
display(feature_groups)
class_table = df["Cover_Type"].value_counts().sort_index().rename("rows").to_frame()
class_table.insert(0, "class_name", [CLASS_NAMES[int(c)] for c in class_table.index])
class_table["share_pct"] = (100 * class_table["rows"] / len(df)).round(3)
display(class_table)

manifest_path = PROJECT_ROOT / "data" / "processed" / "covertype_manifest.json"
if manifest_path.is_file():
    manifest_info = _json.loads(manifest_path.read_text(encoding="utf-8"))
    print("Artifact provenance -> rows:", manifest_info.get("rows"), "| sha256:", str(manifest_info.get("sha256", "n/a"))[:12])
    expected_columns = set(manifest_info.get("predictor_columns", []))
    if expected_columns:
        assert expected_columns == set(df.columns) - {"Cover_Type"}, "Loaded columns differ from the manifest schema."
    if not FAST_DEMO:
        assert len(df) == manifest_info.get("rows", len(df)), "Row count differs from the manifest."
'''

CLASS_EDA_MD = """
### Classification EDA: separability, class profiles and redundancy

Which predictors separate the seven cover types (ANOVA F and mutual information on a reproducible sample), how each class differs from the average (z-scored class means) and which continuous predictors are redundant. Elevation is excluded by design, so its separating power is printed only for context.
"""

CLASS_EDA = r'''
# Classification EDA: feature-class separability, class-conditional profiles and redundancy.
from sklearn.feature_selection import mutual_info_classif
eda_features = eda_sample.drop(columns=["Cover_Type", "Elevation"], errors="ignore")
eda_target = eda_sample["Cover_Type"].astype(int)
separability_rows = min(10_000, len(eda_features))
separability_sample = eda_features.sample(n=separability_rows, random_state=RANDOM_STATE)
separability_target = eda_target.loc[separability_sample.index]
f_scores, _ = f_classif(separability_sample, separability_target)
mi_scores = mutual_info_classif(
    separability_sample, separability_target,
    discrete_features=np.array([c in wilderness_cols + soil_cols for c in separability_sample.columns]),
    random_state=RANDOM_STATE,
)
separability = pd.DataFrame({"anova_f": np.nan_to_num(f_scores), "mutual_information": mi_scores},
                            index=separability_sample.columns).sort_values("mutual_information", ascending=False)
display(separability.head(15).round(4))
if "Elevation" in eda_sample:
    elevation_f = float(f_classif(eda_sample[["Elevation"]], eda_target)[0][0])
    print("Context only - Elevation (excluded) ANOVA F: %.0f vs best retained predictor: %.0f" % (elevation_f, separability["anova_f"].max()))

class_profile = eda_sample.groupby("Cover_Type")[continuous_cols].mean()
class_profile_z = (class_profile - eda_sample[continuous_cols].mean()) / eda_sample[continuous_cols].std()
class_profile_z.index = [CLASS_NAMES[int(c)] for c in class_profile_z.index]
fig, axes = plt.subplots(1, 2, figsize=(17, 5))
sns.heatmap(class_profile_z, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0], cbar_kws={"shrink": .8})
axes[0].set_title("Class mean of each continuous predictor (z-score vs overall mean)")
separability["mutual_information"].head(15)[::-1].plot(kind="barh", ax=axes[1], color="seagreen")
axes[1].set_title("Top-15 predictors by mutual information with Cover_Type")
plt.tight_layout(); plt.show()

continuous_corr = eda_sample[continuous_cols].corr()
redundant_pairs = (continuous_corr.where(np.triu(np.ones(continuous_corr.shape, dtype=bool), k=1)).stack()
                   .rename("correlation").reset_index().rename(columns={"level_0": "feature_a", "level_1": "feature_b"}))
redundant_pairs = redundant_pairs[redundant_pairs["correlation"].abs() >= 0.5].sort_values("correlation", key=np.abs, ascending=False)
print("Continuous predictor pairs with |r| >= 0.5 (regularisation / PCA candidates):")
display(redundant_pairs.round(3))
'''

SPLIT_EXTRA = r'''
assert "Elevation" not in X.columns and "Cover_Type" not in X.columns, "Target/regression-target leakage into predictors."
assert not (set(X_train.index) & set(X_validation_pool.index)), "Train/validation overlap."
assert not (set(X_train.index) & set(X_test_pool.index)), "Train/test overlap."
assert not (set(X_validation_pool.index) & set(X_test_pool.index)), "Validation/test overlap."
split_shares = 100 * pd.DataFrame({
    "train": y_train.value_counts(normalize=True), "validation slice": y_validation.value_counts(normalize=True),
    "test slice": y_test.value_counts(normalize=True),
}).sort_index()
split_shares["spread_pct_points"] = split_shares.max(axis=1) - split_shares.min(axis=1)
display(split_shares.round(3))
assert split_shares["spread_pct_points"].max() < 1.5, "Stratification failed: class shares differ across splits."'''

AUDIT_MD = """
### Engineered-feature audit

`ForestFeatureEngineer` adds 11 columns. Check on a training sample which of them carry information and which are constant or near-duplicates, so the pipeline's feature stages (scaling, selection, PCA) are justified rather than assumed.
"""

AUDIT = r'''
# Engineered-feature audit on a training-only sample (no validation/test rows involved).
audit_sample = X_train.sample(n=min(20_000, len(X_train)), random_state=RANDOM_STATE)
audit_engineer = ForestFeatureEngineer().fit(audit_sample)
engineered_frame = audit_engineer.transform(audit_sample)
engineered_names = [n for n in audit_engineer.get_feature_names_out() if n not in list(X_train.columns)]
audit_target = y_train.loc[audit_sample.index]
with np.errstate(all="ignore"):
    f_engineered, _ = f_classif(engineered_frame[engineered_names], audit_target)
    corr_abs = engineered_frame.corr().abs()
audit_rows = []
for position, name in enumerate(engineered_names):
    partners = corr_abs[name].drop(name).dropna()
    audit_rows.append({
        "engineered_feature": name, "std": float(engineered_frame[name].std()),
        "n_unique": int(engineered_frame[name].nunique()), "anova_f": float(np.nan_to_num(f_engineered[position])),
        "most_correlated_with": partners.idxmax() if len(partners) else None,
        "max_abs_corr": float(partners.max()) if len(partners) else np.nan,
    })
engineered_audit = pd.DataFrame(audit_rows)
engineered_audit["status"] = np.where(engineered_audit["std"] == 0, "constant (no information)",
                              np.where(engineered_audit["max_abs_corr"] > 0.95, "near-duplicate", "informative"))
display(engineered_audit.round(4))
constant_engineered = engineered_audit.loc[engineered_audit["status"].str.startswith("constant"), "engineered_feature"].tolist()
print("Constant engineered columns:", constant_engineered or "none")
if constant_engineered:
    print("These are neutralised by StandardScaler (zero variance) and removed on the VarianceThreshold path; they cannot hurt, but they add no signal.")
'''

REFERENCE_MD = """
### Reference points beyond the majority-class baseline

The majority-class dummy is the *floor*. Two extra references make the gain interpretable: a **stratified random** guesser (chance level for macro-F1 ~ 1/7) and an **untuned default logistic regression** on the raw features (what you get without feature engineering, regularisation search, class weights or reduction).
"""

REFERENCE = r'''
# Reference models: chance-level dummy and untuned default logistic regression (validation data only).
import warnings as _warnings
from sklearn.exceptions import ConvergenceWarning
chance_model = DummyClassifier(strategy="stratified", random_state=RANDOM_STATE).fit(X_train, y_train)
chance_prediction = chance_model.predict(X_validation)

reference_rows = min(SAMPLE_ROWS, 1_200 if FAST_DEMO else 20_000)
X_reference, _, y_reference, _ = train_test_split(
    X_train, y_train, train_size=reference_rows, random_state=RANDOM_STATE, stratify=y_train)
untuned_reference = Pipeline([("scale", StandardScaler()),
                              ("model", LogisticRegression(max_iter=500, tol=1e-3, random_state=RANDOM_STATE))])
with _warnings.catch_warnings():
    _warnings.simplefilter("ignore", ConvergenceWarning)
    untuned_reference.fit(X_reference, y_reference)
untuned_prediction = untuned_reference.predict(X_validation)
untuned_converged = bool(int(np.max(untuned_reference.named_steps["model"].n_iter_)) < 500)

def _validation_scores(prediction):
    return {"accuracy": float(accuracy_score(y_validation, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(y_validation, prediction)),
            "f1_macro": float(f1_score(y_validation, prediction, average="macro", zero_division=0))}

reference_metrics = pd.DataFrame({
    "majority class (floor)": baseline_metrics,
    "stratified random (chance)": _validation_scores(chance_prediction),
    "untuned default LR (raw features)": _validation_scores(untuned_prediction),
}).T
display(reference_metrics.round(4))
untuned_validation_f1 = float(reference_metrics.loc["untuned default LR (raw features)", "f1_macro"])
print("Untuned reference trained on %d rows | converged within 500 iterations: %s" % (reference_rows, untuned_converged))
'''

FAMILY_MD = """
### Family comparison, over-fitting check and solver convergence

Compare each family's CV and validation macro-F1 with the references, inspect the train-vs-CV gap of its best trial (over-fitting signal), the spread of all sampled configurations and whether each iterative solver stopped before its iteration limit.
"""

FAMILY = r'''
# Family comparison: CV vs validation macro-F1 vs references, train-vs-CV gap, trial spread, convergence.
family_plot = family_summary.sort_values("validation_f1_macro", ascending=False).reset_index(drop=True)
family_plot["cv_f1_macro"] = family_plot["cv_best_score"]
best_trials = cv_trials.loc[cv_trials["rank_test_score"] == 1].drop_duplicates("variant").set_index("variant")
family_plot["train_f1_best_trial"] = family_plot["variant"].map(best_trials["mean_train_score"])
family_plot["train_to_cv_gap"] = family_plot["train_f1_best_trial"] - family_plot["cv_f1_macro"]
family_plot["gain_vs_majority_baseline"] = family_plot["validation_f1_macro"] - baseline_metrics["f1_macro"]
family_plot["gain_vs_untuned_reference"] = family_plot["validation_f1_macro"] - untuned_validation_f1
family_plot["short_name"] = (family_plot["variant"].str.replace("Logistic Regression — ", "LR ", regex=False)
                             .str.replace("SGD Logistic Classifier — ", "SGD ", regex=False))

fig, axes = plt.subplots(1, 3, figsize=(20, 4.8))
x_pos, width = np.arange(len(family_plot)), 0.38
axes[0].bar(x_pos - width / 2, family_plot["cv_f1_macro"], width, label="CV macro-F1 (best trial)")
axes[0].bar(x_pos + width / 2, family_plot["validation_f1_macro"], width, label="Validation macro-F1")
axes[0].axhline(baseline_metrics["f1_macro"], color="crimson", linestyle="--", label="Majority baseline")
axes[0].axhline(untuned_validation_f1, color="darkorange", linestyle=":", label="Untuned default LR")
axes[0].set_xticks(x_pos); axes[0].set_xticklabels(family_plot["short_name"], rotation=25, ha="right")
axes[0].set(title="CV vs validation macro-F1", ylabel="macro-F1"); axes[0].legend(fontsize=7)
axes[1].bar(x_pos - width / 2, family_plot["train_f1_best_trial"], width, label="Train macro-F1")
axes[1].bar(x_pos + width / 2, family_plot["cv_f1_macro"], width, label="CV macro-F1")
axes[1].set_xticks(x_pos); axes[1].set_xticklabels(family_plot["short_name"], rotation=25, ha="right")
axes[1].set(title="Train vs CV macro-F1 (over-fitting check)"); axes[1].legend(fontsize=8)
trial_view = cv_trials.assign(cv_f1=cv_trials["mean_test_score"],
                              family=cv_trials["variant"].str.replace("Logistic Regression — ", "LR ", regex=False)
                                                         .str.replace("SGD Logistic Classifier — ", "SGD ", regex=False))
sns.stripplot(data=trial_view, y="family", x="cv_f1", ax=axes[2], size=7, color="darkgreen")
axes[2].set(title="CV macro-F1 of every sampled configuration", xlabel="CV macro-F1", ylabel="")
plt.tight_layout(); plt.show()

display(family_plot[["variant", "cv_f1_macro", "validation_f1_macro", "validation_accuracy", "train_f1_best_trial",
                     "train_to_cv_gap", "gain_vs_majority_baseline", "gain_vs_untuned_reference",
                     "sample_rows", "tuning_seconds"]].round(4))
if len(family_plot) > 1:
    margin = float(family_plot.loc[0, "validation_f1_macro"] - family_plot.loc[1, "validation_f1_macro"])
    print("Selected: %s | validation macro-F1 margin over runner-up (%s): %.4f" % (
        family_plot.loc[0, "variant"], family_plot.loc[1, "variant"], margin))
    print("A margin near zero means the families are practically equivalent; prefer the cheaper / simpler one.")

convergence_rows = []
for family_name, fitted_family in fitted_families.items():
    family_estimator = fitted_family.named_steps["model"]
    iterations_used = int(np.max(family_estimator.n_iter_)); iteration_limit = int(family_estimator.max_iter)
    convergence_rows.append({"family": family_name, "n_iter_used": iterations_used, "max_iter": iteration_limit,
                             "hit_iteration_limit": iterations_used >= iteration_limit})
convergence_table = pd.DataFrame(convergence_rows)
display(convergence_table)
if convergence_table["hit_iteration_limit"].any():
    print("WARNING: at least one winning solver stopped at max_iter; its coefficients may be under-converged (SAGA uses a loose tol by design for run-time).")
'''

DIAGNOSTICS_MD = """
### Per-class performance, confusions, calibration and coefficients

Macro-F1 hides *which* classes fail. Inspect per-class precision/recall/F1 with support, the most frequent confusions, probability calibration (log loss, multiclass Brier score, expected calibration error) and the per-class coefficients of the selected linear model (back-projected through PCA / feature selection when those were chosen).
"""

DIAGNOSTICS = r'''
# Per-class performance, top confusions, calibration and per-class coefficients.
from sklearn.metrics import confusion_matrix, log_loss
labels_int = [int(label) for label in class_labels]
per_class = class_report.loc[[str(label) for label in labels_int], ["precision", "recall", "f1-score", "support"]].copy()
per_class.insert(0, "class_name", [CLASS_NAMES[label] for label in labels_int])
display(per_class.round(3))
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
per_class.set_index("class_name")[["precision", "recall", "f1-score"]].plot(kind="bar", ax=axes[0])
axes[0].set(title="Per-class precision / recall / F1 (test)", ylim=(0, 1.02)); axes[0].tick_params(axis="x", rotation=25)
axes[1].bar(per_class["class_name"], per_class["support"], color="gray"); axes[1].set_yscale("log")
axes[1].set(title="Test support per class (log scale)"); axes[1].tick_params(axis="x", rotation=25)
plt.tight_layout(); plt.show()

confusion_counts = confusion_matrix(y_test, test_prediction, labels=labels_int)
confusion_pairs = []
for i, true_label in enumerate(labels_int):
    for j, predicted_label in enumerate(labels_int):
        if i != j:
            row_total = confusion_counts[i].sum()
            confusion_pairs.append({"true_class": CLASS_NAMES[true_label], "predicted_as": CLASS_NAMES[predicted_label],
                                    "rows": int(confusion_counts[i, j]),
                                    "share_of_true_class": float(confusion_counts[i, j] / row_total) if row_total else 0.0})
top_confusions = pd.DataFrame(confusion_pairs).sort_values("rows", ascending=False).head(8)
display(top_confusions.round(3))

calibration_summary = {}
if test_metrics.get("score_source") == "predict_proba" and score_matrix is not None:
    probabilities = np.asarray(score_matrix, dtype=float)
    label_array = np.asarray(class_labels)
    one_hot = (y_test.to_numpy()[:, None] == label_array[None, :]).astype(float)
    top_confidence = probabilities.max(axis=1)
    top_correct = (label_array[probabilities.argmax(axis=1)] == y_test.to_numpy()).astype(float)
    bin_edges = np.linspace(0.0, 1.0, 11)
    bin_rows, ece = [], 0.0
    for low, high in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (top_confidence > low) & (top_confidence <= high)
        if in_bin.any():
            gap = abs(top_correct[in_bin].mean() - top_confidence[in_bin].mean())
            ece += in_bin.mean() * gap
            bin_rows.append({"confidence_bin": f"({low:.1f}, {high:.1f}]", "rows": int(in_bin.sum()),
                             "mean_confidence": float(top_confidence[in_bin].mean()), "accuracy": float(top_correct[in_bin].mean())})
    reliability = pd.DataFrame(bin_rows)
    calibration_summary = {
        "log_loss": float(log_loss(y_test, probabilities, labels=list(class_labels))),
        "brier_multiclass": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "expected_calibration_error": float(ece),
        "mean_top_confidence": float(top_confidence.mean()), "top_label_accuracy": float(top_correct.mean()),
    }
    display(reliability.round(3)); display(pd.Series(calibration_summary, name="value").round(4).to_frame())
    plt.figure(figsize=(5.5, 5)); plt.plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    plt.plot(reliability["mean_confidence"], reliability["accuracy"], "o-", label="model")
    plt.xlabel("Mean predicted confidence"); plt.ylabel("Observed accuracy"); plt.title("Reliability diagram (top label)")
    plt.legend(); plt.tight_layout(); plt.show()
    pd.Series(calibration_summary, name="value").to_frame().to_csv(METRICS_DIR / "logistic_regression_calibration.csv")
else:
    print("Calibration skipped: the selected model exposes no predict_proba.")

pipeline_steps = best_model.named_steps
final_estimator = pipeline_steps["model"]
base_names = np.asarray(pipeline_steps["feature_engineering"].get_feature_names_out())
reducer = pipeline_steps["reduce"]
coefficient_matrix = np.atleast_2d(np.asarray(final_estimator.coef_, dtype=float))
if isinstance(reducer, str):
    coefficient_names = base_names
elif isinstance(reducer, PCA):
    coefficient_matrix = coefficient_matrix @ reducer.components_
    coefficient_names = base_names
    print("PCA(%d comps, %.3f variance) back-projected to the %d scaled features." % (
        reducer.n_components_, float(reducer.explained_variance_ratio_.sum()), len(base_names)))
else:
    kept = np.flatnonzero(reducer.named_steps["remove_constant"].get_support())
    kept = kept[reducer.named_steps["select_kbest"].get_support()]
    coefficient_names = base_names[kept]
coefficient_table = pd.DataFrame(coefficient_matrix, index=[CLASS_NAMES[label] for label in labels_int], columns=coefficient_names)
coefficient_table.T.to_csv(METRICS_DIR / "logistic_regression_coefficients.csv")
top_features = coefficient_table.abs().mean(axis=0).sort_values(ascending=False).head(15).index
plt.figure(figsize=(13, 4.8))
sns.heatmap(coefficient_table[top_features], annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Per-class standardised coefficients (log-odds per +1 SD), top-15 features by mean |coefficient|")
plt.tight_layout(); plt.show()
print("Zero coefficients: %.1f%% of %d" % (100 * float(np.mean(coefficient_matrix == 0)), coefficient_matrix.size))
'''

SERVING_MD = """
### Serving contract with confidence and selective prediction

A deployed classifier should report **how sure it is**. This cell extends the validated `deployed_predict` with confidence scores, a low-confidence flag and a coverage-vs-accuracy table that shows what accuracy to expect if low-confidence rows are routed to manual review.
"""

SERVING = r'''
# Serving extension: confidence scores, low-confidence flag and selective-prediction (coverage vs accuracy).
def deployed_predict_with_confidence(frame, low_confidence_threshold=0.50):
    """Schema-validated prediction plus top-class confidence and a review flag."""
    base = deployed_predict(frame)                       # schema, ordering and finite-value checks
    model = deploy_bundle["model"]
    if not hasattr(model, "predict_proba"):
        raise AttributeError("The deployed model exposes no predict_proba.")
    probabilities = model.predict_proba(frame.loc[:, deploy_features])
    labels = np.asarray(deploy_bundle["class_labels"])
    result = base.copy()
    result["class_name"] = [CLASS_NAMES[int(label)] for label in result["predicted_cover_type"]]
    result["confidence"] = probabilities.max(axis=1)
    result["needs_review"] = result["confidence"] < low_confidence_threshold
    np.testing.assert_array_equal(labels[probabilities.argmax(axis=1)], result["predicted_cover_type"].to_numpy())
    return result

serving_preview = deployed_predict_with_confidence(deploy_sample)
display(serving_preview.round(3))
print("Probability argmax matches predict(): passed")

if test_metrics.get("score_source") == "predict_proba" and score_matrix is not None:
    selective_rows = []
    probabilities_test = np.asarray(score_matrix, dtype=float)
    confidence_test = probabilities_test.max(axis=1)
    correct_test = (np.asarray(class_labels)[probabilities_test.argmax(axis=1)] == y_test.to_numpy())
    for threshold in (0.0, 0.5, 0.7, 0.9):
        kept_mask = confidence_test >= threshold
        selective_rows.append({"min_confidence": threshold, "coverage": float(kept_mask.mean()),
                               "accuracy_on_covered": float(correct_test[kept_mask].mean()) if kept_mask.any() else np.nan})
    selective_table = pd.DataFrame(selective_rows)
    display(selective_table.round(4))
    selective_table.to_csv(METRICS_DIR / "logistic_regression_selective_prediction.csv", index=False)
'''

SUMMARY_MD = """
## Final results summary and acceptance checks

One executable summary of the whole experiment: majority baseline and untuned reference vs the tuned model across CV, validation and held-out test, automatic acceptance checks and an exported model card.
"""

SUMMARY = r'''
# Final summary, acceptance checks and exported model card.
import json as _json
summary_table = pd.DataFrame([
    {"stage": "Majority-class baseline - validation", **baseline_metrics},
    {"stage": "Untuned default LR - validation", **reference_metrics.loc["untuned default LR (raw features)"].to_dict()},
    {"stage": f"{selected_variant} - CV (best trial)", "accuracy": np.nan, "balanced_accuracy": np.nan, "f1_macro": metrics["cv_f1_macro"]},
    {"stage": f"{selected_variant} - validation", "accuracy": float(selected_row["validation_accuracy"]), "balanced_accuracy": np.nan, "f1_macro": metrics["validation_f1_macro"]},
    {"stage": "Majority-class baseline - test", "accuracy": metrics["baseline_test_accuracy"], "balanced_accuracy": metrics["baseline_test_balanced_accuracy"], "f1_macro": metrics["baseline_test_f1_macro"]},
    {"stage": f"{selected_variant} - held-out test", "accuracy": metrics["accuracy"], "balanced_accuracy": metrics["balanced_accuracy"], "f1_macro": metrics["f1_macro"]},
])
display(summary_table.round(4))

acceptance = {
    "beats_majority_baseline_macro_f1_on_test": bool(metrics["f1_macro"] > metrics["baseline_test_f1_macro"]),
    "beats_majority_baseline_balanced_accuracy": bool(metrics["balanced_accuracy"] > metrics["baseline_test_balanced_accuracy"]),
    "bundle_has_dashboard_keys": bool({"model", "feature_names", "class_labels"} <= set(reloaded_bundle)),
    "validation_beats_untuned_reference": bool(metrics["validation_f1_macro"] >= untuned_validation_f1),
    "validation_test_macro_f1_gap_below_0.05": bool(abs(metrics["validation_f1_macro"] - metrics["f1_macro"]) <= 0.05),
    "cv_validation_macro_f1_gap_below_0.10": bool(abs(metrics["cv_f1_macro"] - metrics["validation_f1_macro"]) <= 0.10),
    "every_class_has_nonzero_test_recall": bool((per_class.loc[per_class["support"] >= (20 if FAST_DEMO else 1), "recall"] > 0).all()),  # smoke slices are tiny: only classes with >= 20 test rows are judged
}
display(pd.Series(acceptance, name="passed").to_frame())
assert acceptance["beats_majority_baseline_macro_f1_on_test"] and acceptance["beats_majority_baseline_balanced_accuracy"] and acceptance["bundle_has_dashboard_keys"]
if not all(acceptance.values()):
    print("REVIEW: failed checks ->", [name for name, passed in acceptance.items() if not passed])
    print("Soft checks can fail in smoke mode (tiny samples, rare classes with few test rows); re-check in full mode.")

model_card = {
    "model": "Logistic Regression family (LBFGS / SAGA / Liblinear / SGD log-loss)", "selected_variant": selected_variant,
    "target": "Cover_Type (7 classes)", "best_params": str(selected_row["best_params"]),
    "data": {"source": "data/processed/covertype_preprocessed.parquet", "train_pool_rows": int(len(X_train)),
             "training_cap_rows": int(selected_row["sample_rows"]), "validation_rows": int(len(X_validation)), "test_rows": int(len(X_test))},
    "metrics": {k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v)) for k, v in metrics.items()},
    "per_class_recall": {CLASS_NAMES[int(label)]: float(value) for label, value in zip(per_class.index.astype(int), per_class["recall"])},
    "calibration": calibration_summary, "acceptance_checks": acceptance, "run_mode": "smoke" if FAST_DEMO else "full",
    "limitations": ["i.i.d. rows assumed (spatial autocorrelation ignored)", "Elevation deliberately excluded from predictors",
                    "single fixed split and per-family training cap", "linear decision boundaries - compare with tree/KNN notebooks"],
}
(METRICS_DIR / "logistic_regression_model_card.json").write_text(_json.dumps(model_card, indent=2, default=str), encoding="utf-8")
print("Saved model card:", METRICS_DIR / "logistic_regression_model_card.json")
'''

EVAL_EXTRA = r'''baseline_test_prediction = baseline_model.predict(X_test)
metrics["baseline_test_accuracy"] = float(accuracy_score(y_test, baseline_test_prediction))
metrics["baseline_test_balanced_accuracy"] = float(balanced_accuracy_score(y_test, baseline_test_prediction))
metrics["baseline_test_f1_macro"] = float(f1_score(y_test, baseline_test_prediction, average="macro", zero_division=0))
metrics["f1_macro_gain_vs_baseline"] = float(metrics["f1_macro"] - metrics["baseline_test_f1_macro"])
metrics["validation_f1_macro_gain_vs_untuned_reference"] = float(metrics["validation_f1_macro"] - untuned_validation_f1)
display(pd.DataFrame([metrics]).T.rename(columns={0: "value"}))'''


def main():
    notebook = json.loads(PATH.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    if any(c["cell_type"] == "markdown" and MARKER in src(c) for c in cells):
        print("SKIP (already completed):", PATH.name)
        return

    # ---- 1. stale-text / gap fixes in existing cells -------------------------------------------
    lifecycle = cells[find(cells, "markdown", "## End-to-End ML Lifecycle")]
    replace_in(lifecycle,
               "Load the official UCI Covertype data through fetch_covtype; the dataset is cached by scikit-learn.",
               "Read the shared preprocessed Parquet artifact written by notebook 01 (the only notebook that downloads UCI Covertype).")
    replace_in(lifecycle,
               "Review full class frequencies and proportions, numeric summaries, selected feature distributions and class imbalance.",
               "Review class frequencies and imbalance, numeric summaries, feature-class separability (ANOVA F, mutual information), class-conditional profiles and feature redundancy.")
    replace_in(lifecycle,
               "terrain/categorical interaction summaries using predictor columns only.",
               "terrain/categorical interaction summaries using predictor columns only. An audit cell flags constant or near-duplicate engineered columns.")
    replace_in(lifecycle,
               "is evaluated on validation using accuracy, balanced accuracy and macro F1.",
               "is evaluated on validation using accuracy, balanced accuracy and macro F1, next to a chance-level stratified dummy and an untuned default logistic regression.")
    replace_in(lifecycle,
               "inspect per-class errors and a bootstrap confidence interval for test macro F1.",
               "inspect per-class errors, top confusions, calibration (log loss, Brier, ECE), a bootstrap interval for test macro F1, solver convergence and an input-noise stress test.")
    replace_in(lifecycle,
               "and verify reload/inference parity. A live endpoint is not deployed by this notebook.",
               "plus class_names, verify reload/inference parity and provide a validated predict function with confidence scores and a coverage-vs-accuracy table. A live endpoint is not deployed by this notebook.")

    split_cell = cells[find(cells, "code", "train_test_split(", "EVAL_SIZE")]
    replace_in(split_cell, 'assert set(y_test.unique()) == set(y.unique()), "A target class is missing from test."',
               'assert set(y_test.unique()) == set(y.unique()), "A target class is missing from test."' + SPLIT_EXTRA)

    eval_cell = cells[find(cells, "code", "model_bundle = {")]
    replace_in(eval_cell, 'display(pd.DataFrame([metrics]).T.rename(columns={0: "value"}))', EVAL_EXTRA)
    replace_in(eval_cell, '    "class_labels": list(class_labels),',
               '    "class_labels": list(class_labels),\n    "class_names": {int(k): CLASS_NAMES[int(k)] for k in class_labels},')

    # ---- 2. new cells (indices computed on the ORIGINAL list, applied back-to-front) -----------
    inserts = [
        (find(cells, "markdown", "Lifecycle Stage 1 — EDA"), [md(DATA_UNDERSTANDING_MD), code(DATA_UNDERSTANDING)]),
        (find(cells, "code", "# Compact EDA:") + 1, [md(CLASS_EDA_MD), code(CLASS_EDA)]),
        (find(cells, "code", "stage_inventory = pd.DataFrame(stage_rows)") + 1, [md(AUDIT_MD), code(AUDIT)]),
        (find(cells, "code", "baseline_model = DummyClassifier") + 1, [md(REFERENCE_MD), code(REFERENCE)]),
        (find(cells, "code", "run_supervised_variants(") + 1, [md(FAMILY_MD), code(FAMILY)]),
        (find(cells, "code", "permutation_importance(") + 1, [md(DIAGNOSTICS_MD), code(DIAGNOSTICS)]),
        (find(cells, "code", "def deployed_predict(frame)") + 1, [md(SERVING_MD), code(SERVING)]),
        (find(cells, "markdown", "## 7. Interpretation"), [md(SUMMARY_MD), code(SUMMARY)]),
    ]
    for position, new_cells in sorted(inserts, key=lambda item: item[0], reverse=True):
        cells[position:position] = new_cells

    notebook["cells"] = cells
    PATH.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Completed {PATH.name}: {len(cells)} cells")


if __name__ == "__main__":
    main()
