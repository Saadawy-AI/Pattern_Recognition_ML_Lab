"""Complete notebooks/02_Linear_Regression.ipynb (fixes stale text, closes lifecycle gaps).

Run AFTER generate_algorithm_notebooks.py / restructure_notebooks.py / add_lifecycle_stage_sections.py
(generate_algorithm_notebooks.py calls it automatically). Idempotent: guarded by MARKER.

What it adds / fixes
* Stale text: data now comes from the shared notebook-01 artifact; stage table names the real
  transformers (HydrologyFeatureEngineer, PCA(40), SelectKBest(k=30)); inventory detection bug.
* Data Understanding (feature groups, units, provenance), linear-assumption EDA (VIF, target skew,
  linearity gain), leakage/overlap assertions and split-balance table.
* Family comparison (CV vs validation vs baseline, train-vs-CV gap, trial spread).
* Baseline-relative metrics, dashboard-compatible bundle key `feature_names`.
* Extended diagnostics (Q-Q, heteroscedasticity, error by Elevation band, coefficients).
* Final executable summary with acceptance checks and an exported model card.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PATH = ROOT / "notebooks" / "02_Linear_Regression.ipynb"
MARKER = "<!-- linear-regression-complete-v1 -->"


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

Document what the predictors are before modelling: feature groups, units, the regression target and the provenance of the shared artifact written by notebook 01.
"""

DATA_UNDERSTANDING = r'''
# Data Understanding: feature groups, units, target profile and provenance of the shared artifact.
import json as _json
target_column = "Elevation"
predictor_columns = [c for c in df.columns if c not in ("Cover_Type", target_column)]
wilderness_cols = [c for c in predictor_columns if c.startswith("Wilderness_Area")]
soil_cols = [c for c in predictor_columns if c.startswith("Soil_Type")]
continuous_cols = [c for c in predictor_columns if c not in wilderness_cols + soil_cols]
unit_hint = {"Aspect": "degrees", "Slope": "degrees"}
feature_groups = pd.DataFrame([
    {"group": "Continuous terrain / hydrology / roads / fire / illumination", "columns": len(continuous_cols),
     "role": "numeric predictors (scaled inside the Pipeline)"},
    {"group": "Wilderness_Area one-hot", "columns": len(wilderness_cols), "role": "binary predictors"},
    {"group": "Soil_Type one-hot", "columns": len(soil_cols), "role": "binary predictors"},
    {"group": "Elevation (metres)", "columns": 1, "role": "REGRESSION TARGET - never a predictor"},
    {"group": "Cover_Type", "columns": 1, "role": "classification label - excluded (leakage)"},
])
display(feature_groups)
display(pd.DataFrame({
    "unit": [unit_hint.get(c, "metres / index") for c in continuous_cols],
    "min": df[continuous_cols].min().to_numpy(), "max": df[continuous_cols].max().to_numpy(),
    "n_unique": df[continuous_cols].nunique().to_numpy(),
}, index=continuous_cols))
print("Target Elevation range (m): %.0f to %.0f | mean %.1f | std %.1f" % (
    df[target_column].min(), df[target_column].max(), df[target_column].mean(), df[target_column].std()))

manifest_path = PROJECT_ROOT / "data" / "processed" / "covertype_manifest.json"
if manifest_path.is_file():
    manifest_info = _json.loads(manifest_path.read_text(encoding="utf-8"))
    print("Artifact provenance -> rows:", manifest_info.get("rows"), "| sha256:", str(manifest_info.get("sha256", "n/a"))[:12])
    expected_predictors = set(manifest_info.get("predictor_columns", []))
    if expected_predictors:
        assert expected_predictors == set(df.columns) - {"Cover_Type"}, "Loaded columns differ from the manifest schema."
    if not FAST_DEMO:
        assert len(df) == manifest_info.get("rows", len(df)), "Row count differs from the manifest."
'''

ASSUMPTION_MD = """
### Linear-model assumption checks (EDA)

Linear models are sensitive to **multicollinearity** (inflated coefficient variance), **target skew/outliers** and **non-linear relationships**. The checks below use the reproducible EDA sample and justify the regularised families (Ridge/Lasso/Elastic Net), scaling and the optional PCA/SelectKBest steps.
"""

ASSUMPTION = r'''
# Linear-model assumption EDA: multicollinearity (VIF), target skew/outliers and linearity gain.
from scipy import stats
corr_cols = continuous_cols + ["Elevation"]
corr_matrix = eda_sample[corr_cols].astype(float).corr()
predictor_corr = corr_matrix.loc[continuous_cols, continuous_cols]
vif = pd.Series(np.diag(np.linalg.pinv(predictor_corr.to_numpy())), index=continuous_cols, name="VIF").sort_values(ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(17, 6))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=axes[0], cbar_kws={"shrink": .8})
axes[0].set_title("Continuous predictors and Elevation - correlation")
vif.plot(kind="barh", ax=axes[1], color="steelblue")
axes[1].axvline(10, color="crimson", linestyle="--", label="VIF = 10")
axes[1].invert_yaxis(); axes[1].legend(); axes[1].set_title("Variance inflation factor (continuous predictors)")
plt.tight_layout(); plt.show()
print("Predictors with VIF > 10 (strong multicollinearity):", list(vif[vif > 10].index) or "none")

elev = eda_sample["Elevation"].astype(float).to_numpy()
q1, q3 = np.percentile(elev, [25, 75]); spread = q3 - q1
target_profile = pd.Series({
    "skewness": float(stats.skew(elev)), "excess_kurtosis": float(stats.kurtosis(elev)),
    "iqr_outlier_share_pct": float(100 * np.mean((elev < q1 - 1.5 * spread) | (elev > q3 + 1.5 * spread))),
}, name="Elevation target profile")
display(target_profile.to_frame())

linearity_rows = []
total_ss = float(((elev - elev.mean()) ** 2).sum())
for column in continuous_cols:
    values = eda_sample[column].astype(float).to_numpy()
    if values.std() == 0:
        continue
    values = (values - values.mean()) / values.std()
    r2 = {}
    for degree in (1, 2):
        fitted = np.polyval(np.polyfit(values, elev, degree), values)
        r2[degree] = 1 - float(((elev - fitted) ** 2).sum()) / total_ss
    linearity_rows.append({"feature": column, "r2_linear": r2[1], "r2_quadratic": r2[2], "nonlinearity_gain": r2[2] - r2[1]})
linearity = pd.DataFrame(linearity_rows).sort_values("nonlinearity_gain", ascending=False)
display(linearity.round(4))
print("Largest univariate curvature gain: %.4f -> linear models may under-fit non-linear structure; compare with tree/KNN notebooks." % linearity["nonlinearity_gain"].max())
'''

SPLIT_EXTRA = r'''
assert "Elevation" not in X.columns and "Cover_Type" not in X.columns, "Target/label leakage into predictors."
assert not (set(X_train.index) & set(X_validation_pool.index)), "Train/validation overlap."
assert not (set(X_train.index) & set(X_test_pool.index)), "Train/test overlap."
assert not (set(X_validation_pool.index) & set(X_test_pool.index)), "Validation/test overlap."
split_summary = pd.DataFrame({
    "train": y_train.describe(), "validation slice": y_validation.describe(), "test slice": y_test.describe(),
}).T[["count", "mean", "std", "min", "50%", "max"]]
display(split_summary.round(2))'''

FAMILY_MD = """
### Family comparison, over-fitting check and trial spread

Compare each family's CV RMSE and validation RMSE against the mean baseline, inspect the train-vs-CV gap of its best trial (over-fitting signal) and the spread of all sampled configurations.
"""

FAMILY = r'''
# Family comparison: CV vs validation RMSE vs baseline, train-vs-CV gap and trial spread.
family_plot = family_summary.assign(cv_rmse=-family_summary["cv_best_score"]).sort_values("validation_rmse").reset_index(drop=True)
best_trials = cv_trials.loc[cv_trials["rank_test_score"] == 1].drop_duplicates("variant").set_index("variant")
family_plot["train_rmse_best_trial"] = family_plot["variant"].map(-best_trials["mean_train_score"])
family_plot["train_to_cv_gap"] = family_plot["cv_rmse"] - family_plot["train_rmse_best_trial"]
family_plot["gain_vs_baseline_pct"] = 100 * (baseline_rmse - family_plot["validation_rmse"]) / baseline_rmse

fig, axes = plt.subplots(1, 3, figsize=(19, 4.8))
x_pos, width = np.arange(len(family_plot)), 0.38
axes[0].bar(x_pos - width / 2, family_plot["cv_rmse"], width, label="CV RMSE (best trial)")
axes[0].bar(x_pos + width / 2, family_plot["validation_rmse"], width, label="Validation RMSE")
axes[0].axhline(baseline_rmse, color="crimson", linestyle="--", label="Mean baseline")
axes[0].set_xticks(x_pos); axes[0].set_xticklabels(family_plot["variant"], rotation=25, ha="right")
axes[0].set(title="CV vs validation RMSE", ylabel="RMSE (m)"); axes[0].legend(fontsize=8)
axes[1].bar(x_pos - width / 2, family_plot["train_rmse_best_trial"], width, label="Train RMSE")
axes[1].bar(x_pos + width / 2, family_plot["cv_rmse"], width, label="CV RMSE")
axes[1].set_xticks(x_pos); axes[1].set_xticklabels(family_plot["variant"], rotation=25, ha="right")
axes[1].set(title="Train vs CV RMSE (over-fitting check)", ylabel="RMSE (m)"); axes[1].legend(fontsize=8)
trial_view = cv_trials.assign(cv_rmse=-cv_trials["mean_test_score"])
sns.stripplot(data=trial_view, y="variant", x="cv_rmse", ax=axes[2], size=7, color="darkgreen")
axes[2].set(title="CV RMSE of every sampled configuration", xlabel="CV RMSE (m)", ylabel="")
plt.tight_layout(); plt.show()

display(family_plot[["variant", "cv_rmse", "validation_rmse", "validation_mae", "validation_r2",
                     "train_rmse_best_trial", "train_to_cv_gap", "gain_vs_baseline_pct", "sample_rows", "tuning_seconds"]].round(4))
if len(family_plot) > 1:
    margin = float(family_plot.loc[1, "validation_rmse"] - family_plot.loc[0, "validation_rmse"])
    print("Selected: %s | validation-RMSE margin over runner-up (%s): %.4f m" % (family_plot.loc[0, "variant"], family_plot.loc[1, "variant"], margin))
    print("A margin near zero means the families are practically equivalent; prefer the simpler / more regularised one.")
'''

EXTENDED_MD = """
### Extended residual diagnostics and coefficient interpretation

Checks of the OLS-style assumptions on held-out residuals (normality, heteroscedasticity, error by Elevation band) and, when the selected pipeline keeps the original feature space, standardised coefficients (metres of Elevation per +1 standard deviation).
"""

EXTENDED = r'''
# Extended diagnostics: residual normality, heteroscedasticity, error by Elevation band, coefficients.
from scipy import stats
actual_values = np.asarray(y_test, dtype=float)
predicted_values = np.asarray(test_prediction, dtype=float)
resid = actual_values - predicted_values
residual_stats = pd.Series({
    "mean_residual (bias)": resid.mean(), "std_residual": resid.std(ddof=1),
    "skewness": stats.skew(resid), "excess_kurtosis": stats.kurtosis(resid),
    "spearman(|residual|, prediction)": stats.spearmanr(np.abs(resid), predicted_values)[0],
    "p95_absolute_error": np.percentile(np.abs(resid), 95),
}, name="held-out residual diagnostics")
display(residual_stats.round(4).to_frame())
if abs(residual_stats["spearman(|residual|, prediction)"]) > 0.15:
    print("Heteroscedasticity signal: error magnitude changes with the predicted level.")

band = pd.qcut(pd.Series(actual_values), q=5, duplicates="drop")
band_report = (pd.DataFrame({"band": band, "resid": resid})
               .groupby("band", observed=True)["resid"]
               .agg(rows="size", bias="mean", MAE=lambda v: float(np.mean(np.abs(v))),
                    RMSE=lambda v: float(np.sqrt(np.mean(np.square(v))))).reset_index())
band_report["band"] = band_report["band"].astype(str)
display(band_report.round(3))

fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
stats.probplot(resid, dist="norm", plot=axes[0]); axes[0].set_title("Residual Q-Q plot")
axes[1].scatter(predicted_values, np.abs(resid), alpha=0.2, s=8)
axes[1].set(title="|Residual| vs predicted (heteroscedasticity)", xlabel="Predicted Elevation", ylabel="|Residual|")
axes[2].bar(range(len(band_report)), band_report["RMSE"], color="slateblue", label="RMSE")
axes[2].plot(range(len(band_report)), band_report["bias"], "o-", color="crimson", label="bias (mean residual)")
axes[2].set_xticks(range(len(band_report))); axes[2].set_xticklabels(band_report["band"], rotation=20, ha="right", fontsize=7)
axes[2].set(title="Error by actual-Elevation quintile"); axes[2].legend()
plt.tight_layout(); plt.show()

pipeline_steps = best_model.named_steps
final_estimator = pipeline_steps["model"]
reducer, selector = pipeline_steps["reduce"], pipeline_steps["select"]
if hasattr(final_estimator, "coef_"):
    base_names = np.asarray(pipeline_steps["feature_engineering"].get_feature_names_out(list(X_train.columns)))
    raw_coef = np.ravel(final_estimator.coef_)
    if isinstance(reducer, str):
        coefficient_names = base_names if isinstance(selector, str) else base_names[selector.get_support()]
        coefficients = pd.Series(raw_coef, index=coefficient_names, name="standardised_coefficient")
    else:
        # PCA -> (optional SelectKBest on components) -> model: back-project to the scaled original feature space.
        component_coef = np.zeros(reducer.n_components_)
        if isinstance(selector, str):
            component_coef[:] = raw_coef
        else:
            component_coef[selector.get_support()] = raw_coef
        coefficients = pd.Series(reducer.components_.T @ component_coef, index=base_names, name="standardised_coefficient")
        print("PCA(%d comps, %.3f variance) back-projected to the %d original scaled features." % (
            reducer.n_components_, float(reducer.explained_variance_ratio_.sum()), len(base_names)))
    coefficient_table = coefficients.reindex(coefficients.abs().sort_values(ascending=False).index).to_frame()
    coefficient_table.to_csv(METRICS_DIR / "linear_regression_coefficients.csv")
    display(coefficient_table.head(15).round(3))
    print("Non-zero coefficients: %d of %d | intercept: %.2f m" % ((coefficients != 0).sum(), len(coefficients), float(np.ravel(final_estimator.intercept_)[0])))
    coefficient_table.head(15)[::-1].plot(kind="barh", figsize=(8, 5.5), legend=False, title="Top standardised coefficients (m per +1 SD)")
    plt.tight_layout(); plt.show()
else:
    print("Coefficient table skipped: the selected estimator exposes no coef_.")
'''

SUMMARY_MD = """
## Final results summary and acceptance checks

One executable summary of the whole experiment: mean-baseline vs tuned model across CV, validation and held-out test, automatic acceptance checks, and an exported model card.
"""

SUMMARY = r'''
# Final summary, acceptance checks and exported model card.
import json as _json
summary_table = pd.DataFrame([
    {"stage": "Baseline (training mean) - validation", "RMSE": baseline_metrics["RMSE"], "MAE": baseline_metrics["MAE"], "R2": baseline_metrics["R2"]},
    {"stage": "Baseline (training mean) - test", "RMSE": metrics["baseline_test_rmse"], "MAE": np.nan, "R2": np.nan},
    {"stage": f"{selected_variant} - CV (best trial)", "RMSE": metrics["cv_rmse"], "MAE": np.nan, "R2": np.nan},
    {"stage": f"{selected_variant} - validation", "RMSE": metrics["validation_rmse"], "MAE": float(selected_row["validation_mae"]), "R2": float(selected_row["validation_r2"])},
    {"stage": f"{selected_variant} - held-out test", "RMSE": metrics["RMSE"], "MAE": metrics["MAE"], "R2": metrics["R2"]},
])
display(summary_table.round(4))

acceptance = {
    "beats_mean_baseline_on_test": bool(metrics["RMSE"] < metrics["baseline_test_rmse"]),
    "positive_test_r2": bool(metrics["R2"] > 0),
    "bundle_has_dashboard_schema_key": bool("feature_names" in reloaded_bundle),
    "validation_test_gap_within_10pct": bool(metrics["validation_test_rmse_gap"] <= 0.10 * metrics["RMSE"]),
    "cv_validation_within_15pct": bool(abs(metrics["cv_rmse"] - metrics["validation_rmse"]) <= 0.15 * metrics["validation_rmse"]),
}
display(pd.Series(acceptance, name="passed").to_frame())
assert acceptance["beats_mean_baseline_on_test"] and acceptance["positive_test_r2"] and acceptance["bundle_has_dashboard_schema_key"]
if not (acceptance["validation_test_gap_within_10pct"] and acceptance["cv_validation_within_15pct"]):
    print("WARNING: CV/validation/test disagree by more than the tolerance - inspect the split, sample size and drift tables.")

model_card = {
    "model": "Linear Regression family (OLS / Ridge / Lasso / Elastic Net / SGD)", "selected_variant": selected_variant,
    "target": "Elevation (metres)", "best_params": str(selected_row["best_params"]),
    "data": {"source": "data/processed/covertype_preprocessed.parquet", "train_pool_rows": int(len(X_train)),
             "training_cap_rows": int(selected_row["sample_rows"]), "validation_rows": int(len(X_validation)), "test_rows": int(len(X_test))},
    "metrics": {k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v)) for k, v in metrics.items()},
    "acceptance_checks": acceptance, "run_mode": "smoke" if FAST_DEMO else "full",
    "limitations": ["i.i.d. rows assumed (spatial autocorrelation ignored)", "single fixed split and training cap",
                    "linear structure only - see tree/KNN notebooks for non-linear comparison"],
}
(METRICS_DIR / "linear_regression_model_card.json").write_text(_json.dumps(model_card, indent=2, default=str), encoding="utf-8")
print("Saved model card:", METRICS_DIR / "linear_regression_model_card.json")
'''


def main():
    notebook = json.loads(PATH.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    if any(c["cell_type"] == "markdown" and MARKER in src(c) for c in cells):
        print("SKIP (already completed):", PATH.name)
        return

    # ---- 1. stale-text / bug fixes in existing cells -------------------------------------------
    lifecycle = cells[find(cells, "markdown", "## End-to-End ML Lifecycle")]
    replace_in(lifecycle,
               "Load the UCI Covertype benchmark through scikit-learn and use its local dataset cache.",
               "Read the shared preprocessed Parquet artifact written by notebook 01 (the only notebook that downloads UCI Covertype).")
    replace_in(lifecycle,
               "Examine Elevation distribution, numeric summaries and strongest predictor/target correlations.",
               "Examine Elevation distribution, numeric summaries, predictor/target correlations, multicollinearity (VIF), target skew/outliers and linearity gain.")
    replace_in(lifecycle,
               "Compare CV and validation/test RMSE, inspect residual diagnostics and calculate held-out permutation importance.",
               "Compare CV/validation/test RMSE, bootstrap interval, input-noise stress test, Q-Q/heteroscedasticity checks, standardised coefficients and permutation importance.")

    stages = cells[find(cells, "markdown", "Lifecycle Stage 4–8")]
    replace_in(stages, "| Feature Engineering | `ForestFeatureEngineer` (hydrology distance, aspect sin/cos, hillshade summaries, counts) |",
               "| Feature Engineering | `HydrologyFeatureEngineer` (Euclidean distance to hydrology from the horizontal and vertical distances) |")
    replace_in(stages, "optional `PCA(n_components=0.95)` fitted on the training fold",
               "optional `PCA(n_components=40)` fitted on the training fold")
    replace_in(stages, "optional `SelectKBest` / `VarianceThreshold` fitted on the training fold",
               "optional `SelectKBest(f_regression, k=30)` fitted on the training fold")

    replace_in(cells[find(cells, "code", "stage_inventory = pd.DataFrame(stage_rows)")],
               '"ForestFeatureEngineer" in stage_text', '"FeatureEngineer" in stage_text')

    split_cell = cells[find(cells, "code", "train_test_split(", "EVAL_SIZE")]
    replace_in(split_cell, 'print("Target range:", float(y_train.min()), "to", float(y_train.max()))',
               'print("Target range:", float(y_train.min()), "to", float(y_train.max()))' + SPLIT_EXTRA)

    eval_cell = cells[find(cells, "code", "model_bundle = {")]
    replace_in(eval_cell, '    "input_feature_names": list(X_train.columns),',
               '    "feature_names": list(X_train.columns),\n    "input_feature_names": list(X_train.columns),')
    replace_in(eval_cell, 'display(pd.DataFrame([metrics]).T.rename(columns={0: "value"}))',
               'metrics["baseline_test_rmse"] = float(np.sqrt(mean_squared_error(y_test, baseline_model.predict(X_test))))\n'
               'metrics["validation_rmse_improvement_vs_baseline_pct"] = float(100 * (baseline_rmse - metrics["validation_rmse"]) / baseline_rmse)\n'
               'metrics["test_rmse_improvement_vs_baseline_pct"] = float(100 * (metrics["baseline_test_rmse"] - metrics["RMSE"]) / metrics["baseline_test_rmse"])\n'
               'display(pd.DataFrame([metrics]).T.rename(columns={0: "value"}))')

    # ---- 2. new cells (indices computed on the ORIGINAL list, applied back-to-front) -----------
    inserts = [
        (find(cells, "markdown", "Lifecycle Stage 1 — EDA"), [md(DATA_UNDERSTANDING_MD), code(DATA_UNDERSTANDING)]),
        (find(cells, "code", "# Compact EDA:") + 1, [md(ASSUMPTION_MD), code(ASSUMPTION)]),
        (find(cells, "code", "run_supervised_variants(") + 1, [md(FAMILY_MD), code(FAMILY)]),
        (find(cells, "code", "permutation_importance(") + 1, [md(EXTENDED_MD), code(EXTENDED)]),
        (find(cells, "markdown", "## 7. Interpretation"), [md(SUMMARY_MD), code(SUMMARY)]),
    ]
    for position, new_cells in sorted(inserts, key=lambda item: item[0], reverse=True):
        cells[position:position] = new_cells

    notebook["cells"] = cells
    PATH.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Completed {PATH.name}: {len(cells)} cells")


if __name__ == "__main__":
    main()
