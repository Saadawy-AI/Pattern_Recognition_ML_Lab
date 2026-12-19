"""Rebuild the K-Means notebook with leakage-safe unsupervised model selection."""
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "notebooks" / "07_KMeans.ipynb"
cells = []

def md(source):
    cells.append(nbformat.v4.new_markdown_cell(source.strip()))

def code(source):
    cells.append(nbformat.v4.new_code_cell(source.strip()))

md("""
# 07 — K-Means Clustering: Full-Batch, Mini-Batch and Bisecting

**Objective:** discover structure in the UCI Forest CoverType feature space without using Cover_Type or Elevation as clustering inputs. This experiment compares three K-Means estimator families and multiple initialisation, cluster-count, convergence, batch and preprocessing configurations.

The primary selection criterion is validation Silhouette, supported by Davies–Bouldin and Calinski–Harabasz. Cross-validation is implemented as unsupervised K-Fold resampling: each fold fits a clusterer on its fit partition and evaluates internal separation on the held-out fold. A separate validation partition selects the family; a final untouched test partition evaluates the selected approach.

Cover_Type is retained only for descriptive EDA and post-selection external diagnostics (ARI/NMI). It never enters preprocessing, cross-validation, parameter search, model selection or cluster fitting.
""")

md("""
## End-to-End ML Lifecycle

| Stage | Implementation in this notebook |
|---|---|
| **Problem Definition** | Unsupervised discovery of terrain/wilderness groups. Validation Silhouette is primary; Davies–Bouldin, Calinski–Harabasz, cluster sizes, stability and test-only ARI/NMI provide context. |
| **Data Collection** | Load the canonical preprocessed Parquet artifact created by notebook 01, then sample deterministically. |
| **Data Integration** | One already-integrated benchmark source is used; no synthetic joins or artificial source integration. |
| **Data Understanding** | Inspect schema, source row count, feature groups, target distribution and numeric ranges. |
| **Exploratory Data Analysis (EDA)** | Summarise terrain predictors and display Cover_Type balance as external context only. |
| **Data Quality Assessment** | Audit duplicate columns, missing values, non-finite numeric values, duplicate rows and constant predictors. |
| **Data Cleaning** | Validate source values; preserve exact repeated observations unless domain evidence justifies removal. |
| **Data Preprocessing** | Fit feature engineering, variance filtering, scaling and optional PCA separately within each CV fold. |
| **Data Splitting** | Random train/validation/test partitions without stratifying on Cover_Type; external labels remain outside the clustering workflow. |
| **Feature Engineering** | Generate terrain/hydrology/aspect/hillshade summaries using ForestFeatureEngineer. |
| **Feature Extraction** | Compare engineered feature space with an optional PCA representation learned within the fold. |
| **Feature Selection** | Use unsupervised variance filtering; no supervised selector or Cover_Type-derived feature scores are used. |
| **Dimensionality Reduction** | Search passthrough versus standardised PCA retaining 95% explained variance. |
| **Handling Imbalanced Data** | Class imbalance is not corrected in unsupervised fitting. Report external class proportions and cluster-size imbalance; never use labels to balance clusters. |
| **Baseline Modeling** | Fit a documented KMeans baseline with k=7 on training data; evaluate its validation silhouette. |
| **Model Selection** | Tune each estimator family with unsupervised K-Fold validation, then select among family winners using the separate validation partition. |
| **Model Training** | Refit candidate pipelines on training folds and the selected final configuration on train+validation only. |
| **Cross-Validation** | Use shuffled KFold (five folds in full mode); evaluate held-out-fold internal metrics rather than supervised stratified CV. |
| **Hyperparameter Optimization** | Sample several settings per family: k, init, n_init, iterations, algorithm, batch size, reassignment and bisecting strategy. |
| **Model Evaluation** | Evaluate internal metrics on the untouched test partition; compute external ARI/NMI against Cover_Type only after selection. |
| **Model Validation & Robustness** | Compare fold dispersion, validation/test separation, cluster sizes and agreement across independent random seeds. |
| **Model Saving & Serialization** | Save preprocessing transformer, fitted cluster estimator, raw schema, selected family/parameters, metrics, trials, profiles and assignments. |
| **Model Deployment** | Export scaler and model keys expected by ForestIQ Clustering Studio; validate raw-input prediction parity after reload. |
| **Model Monitoring** | Track schema, feature drift, cluster proportions, unseen/empty clusters, inference latency and periodic internal/external quality when labels arrive. |
""")

md("""
## 1. Clustering assumptions and estimator families

K-Means minimises within-cluster squared Euclidean distance. It is sensitive to feature scale, initialisation, outliers and the requested number of clusters. The notebook therefore tests StandardScaler versus RobustScaler, variance filtering and optional PCA as part of each candidate Pipeline.

Three distinct algorithms are compared:

1. **KMeans:** full-batch Lloyd or Elkan optimisation.
2. **MiniBatchKMeans:** incremental centroid updates using configurable batch sizes and reassignment.
3. **BisectingKMeans:** divisive clustering that recursively splits the largest cluster or the cluster with the largest inertia.

Internal metrics assess geometry, not semantic correctness. Silhouette is maximised; Davies–Bouldin is minimised; Calinski–Harabasz is maximised. Inertia is reported but should only be compared at the same k and representation. ARI and NMI against Cover_Type are post-selection external diagnostics—not optimisation targets.
""")

code(r"""
import json, os, platform, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display

from sklearn.base import clone
from sklearn.cluster import KMeans, MiniBatchKMeans, BisectingKMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (
    adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
    normalized_mutual_info_score, silhouette_score,
)
from sklearn.model_selection import KFold, ParameterSampler, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

CURRENT_DIR = Path.cwd().resolve()
PROJECT_ROOT = next(
    (candidate for candidate in (CURRENT_DIR, *CURRENT_DIR.parents)
     if (candidate / "src").is_dir() and (candidate / "notebooks").is_dir()),
    None,
)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Could not locate the project root containing src/ and notebooks/.")
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engineering import ForestFeatureEngineer

RANDOM_STATE = 42
FAST_DEMO = os.getenv("FORESTIQ_NOTEBOOK_SMOKE", "0").strip() == "1"
CV_SPLITS = 3 if FAST_DEMO else 5
SEARCH_ITERATIONS = max(
    2, int(os.getenv("FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS", "2"))
) if FAST_DEMO else 5
SAMPLE_ROWS = 10_000 if FAST_DEMO else 80_000
CV_SCORE_ROWS = 900 if FAST_DEMO else 1_500
HOLDOUT_SCORE_ROWS = 1_200 if FAST_DEMO else 3_000

ARTIFACT_ROOT = Path("artifacts_smoke") if FAST_DEMO else Path("artifacts")
MODEL_DIR = ARTIFACT_ROOT / "models"
METRICS_DIR = ARTIFACT_ROOT / "metrics"
PREDICTION_DIR = ARTIFACT_ROOT / "predictions"
for folder in (MODEL_DIR, METRICS_DIR, PREDICTION_DIR):
    folder.mkdir(parents=True, exist_ok=True)

print("Python:", platform.python_version())
print("scikit-learn:", __import__("sklearn").__version__)
print("Smoke mode:", FAST_DEMO, "| CV folds:", CV_SPLITS)
print("Parameter draws per family:", SEARCH_ITERATIONS)
""")

code(r"""
# Data collection: use the one canonical preprocessed artifact built by notebook 01.
processed_path = PROJECT_ROOT / "data" / "processed" / "covertype_preprocessed.parquet"
if not processed_path.is_file():
    raise FileNotFoundError(
        f"Missing {processed_path}. Run 01_Data_Preparation.ipynb before K-Means."
    )
shared_df = pd.read_parquet(processed_path)
required_columns = {"Cover_Type", "Elevation"}
missing_columns = sorted(required_columns - set(shared_df.columns))
if missing_columns:
    raise ValueError(f"Shared Covertype artifact is missing columns: {missing_columns}")
source_rows = int(len(shared_df))
sample_rows = min(SAMPLE_ROWS, source_rows)
sample_positions = np.random.RandomState(RANDOM_STATE).choice(
    source_rows, size=sample_rows, replace=False
)
df = shared_df.iloc[sample_positions].copy()
del shared_df, sample_positions

# Keep Cover_Type only as an aligned post-hoc diagnostic label. Both labels
# are excluded from the clustering predictor matrix below.
y_external = df["Cover_Type"].astype(int).copy()
X_collected = df.drop(columns=["Cover_Type", "Elevation"], errors="ignore").copy()

print("Canonical preprocessed source rows:", f"{source_rows:,}")
print("Working clustering sample:", X_collected.shape)
print("Input feature groups:")
display(pd.Series({
    "terrain_numeric": len([
        c for c in X_collected.columns
        if not c.startswith(("Wilderness_Area_", "Soil_Type_"))
    ]),
    "wilderness_indicators": sum(c.startswith("Wilderness_Area_") for c in X_collected.columns),
    "soil_indicators": sum(c.startswith("Soil_Type_") for c in X_collected.columns),
}).rename("feature_count").to_frame())
display(df.head())
""")

code(r"""
# Data quality audit: inspect features and the external label column separately.
numeric = df.select_dtypes(include=[np.number])
quality_report = pd.Series({
    "rows": len(df),
    "columns_including_external_label": df.shape[1],
    "missing_cells": int(df.isna().sum().sum()),
    "duplicate_rows_including_external_label": int(df.duplicated().sum()),
    "non_finite_numeric_values": int((~np.isfinite(numeric.to_numpy())).sum()),
    "constant_input_features": int((X_collected.nunique(dropna=False) <= 1).sum()),
})
display(quality_report.rename("value").to_frame())

assert X_collected.columns.is_unique, "Duplicate input feature names detected."
assert X_collected.notna().all().all(), "Missing input feature values detected."
assert np.isfinite(X_collected.to_numpy()).all(), "Non-finite input feature values detected."
assert y_external.notna().all(), "External Cover_Type labels contain missing values."

constant_columns = X_collected.columns[X_collected.nunique(dropna=False) <= 1].tolist()
print("Constant input columns:", constant_columns)
print(
    "Cleaning decision: preserve repeated terrain rows and all valid observations. "
    "Constant-feature filtering is learned inside each preprocessing fold."
)

# Compact EDA: Cover_Type distribution is contextual only, not a clustering target.
external_counts = y_external.value_counts().sort_index()
external_summary = pd.DataFrame({
    "observations": external_counts,
    "proportion": external_counts / len(y_external),
})
external_summary["proportion_pct"] = 100 * external_summary["proportion"]
display(external_summary)

eda_sample = X_collected.sample(
    n=min(20_000 if FAST_DEMO else 40_000, len(X_collected)),
    random_state=RANDOM_STATE,
)
display(
    eda_sample.describe().T[["mean", "std", "min", "50%", "max"]].head(20)
)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
external_summary["observations"].plot(
    kind="bar", ax=axes[0], title="Cover_Type counts (external context)"
)
axes[0].set(xlabel="Cover_Type", ylabel="Rows")
axes[1].bar(
    external_summary.index.astype(str), external_summary["proportion_pct"]
)
axes[1].set(
    title="External class proportions",
    xlabel="Cover_Type",
    ylabel="Percent of rows",
)
plt.tight_layout()
plt.show()

for feature in (
    "Horizontal_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Slope",
):
    if feature in eda_sample:
        plt.figure(figsize=(8, 4))
        sns.histplot(eda_sample[feature], bins=40, kde=False)
        plt.title(f"{feature} distribution")
        plt.tight_layout()
        plt.show()
""")

md("""
## 2. Target-free feature matrix and independent data partitions

The clusterer receives terrain and wilderness predictors only. Both Cover_Type and Elevation are excluded. Splitting is random—not stratified using the external class labels—so even the partitioning process does not depend on target information.

The train partition is used for K-Fold configuration search. Validation selects the family winner. The final test partition is not consulted until all family/parameter choices are fixed.
""")

code(r"""
X = X_collected.drop(columns=["Cover_Type", "Elevation"], errors="ignore").copy()
external_labels = y_external.reindex(X.index).copy()

X_train, X_temporary = train_test_split(
    X, test_size=0.30, random_state=RANDOM_STATE, shuffle=True
)
X_validation, X_test = train_test_split(
    X_temporary, test_size=0.50, random_state=RANDOM_STATE, shuffle=True
)
y_test_external = external_labels.loc[X_test.index]

print("Training rows:", f"{len(X_train):,}")
print("Validation rows:", f"{len(X_validation):,}")
print("Untouched test rows:", f"{len(X_test):,}")
print("Predictor count:", X.shape[1])
assert "Cover_Type" not in X.columns and "Elevation" not in X.columns
assert set(X_train.index).isdisjoint(X_validation.index)
assert set(X_train.index).isdisjoint(X_test.index)
assert set(X_validation.index).isdisjoint(X_test.index)
""")

code(r"""
def build_preprocessor():
    # Return a fold-local, unsupervised feature preparation pipeline.
    return Pipeline([
        ("feature_engineering", ForestFeatureEngineer()),
        ("selection", VarianceThreshold(threshold=0.0)),
        ("scaler", StandardScaler()),
        ("reduction", "passthrough"),
    ])

def build_cluster_pipeline(estimator):
    return Pipeline([
        ("scaler", build_preprocessor()),
        ("model", estimator(random_state=RANDOM_STATE)),
    ])

def safe_internal_metrics(pipeline, X_eval, *, max_rows, seed):
    # Score predicted cluster assignments in the fitted transformed feature space.
    if len(X_eval) > max_rows:
        X_score = X_eval.sample(n=max_rows, random_state=seed)
    else:
        X_score = X_eval

    prepared = pipeline.named_steps["scaler"].transform(X_score)
    labels = pipeline.named_steps["model"].predict(prepared)
    unique_clusters = np.unique(labels)
    result = {
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
        "clusters_found": int(len(unique_clusters)),
        "rows_scored": int(len(X_score)),
        "cluster_sizes": pd.Series(labels).value_counts().sort_index().to_dict(),
    }
    if 1 < len(unique_clusters) < len(labels):
        result["silhouette"] = float(silhouette_score(prepared, labels))
        result["davies_bouldin"] = float(davies_bouldin_score(prepared, labels))
        result["calinski_harabasz"] = float(calinski_harabasz_score(prepared, labels))
    return result

def serializable_params(params):
    # Keep sampled preprocessing objects readable in CSV/JSON outputs.
    cleaned = {}
    for key, value in params.items():
        if hasattr(value, "get_params"):
            cleaned[key] = {
                "estimator": value.__class__.__name__,
                "parameters": value.get_params(deep=False),
            }
        else:
            cleaned[key] = value
    return json.dumps(cleaned, sort_keys=True, default=str)

def make_parameter_spaces():
    variance_options = [
        VarianceThreshold(threshold=0.0),
        VarianceThreshold(threshold=0.001),
        VarianceThreshold(threshold=0.01),
    ]
    scaler_options = [
        StandardScaler(),
        RobustScaler(quantile_range=(10.0, 90.0)),
    ]
    reduction_options = [
        "passthrough",
        PCA(n_components=0.95, svd_solver="full"),
    ]
    shared = {
        "scaler__selection": variance_options,
        "scaler__scaler": scaler_options,
        "scaler__reduction": reduction_options,
    }
    return [
        {
            "family": "KMeans",
            "pipeline": build_cluster_pipeline(KMeans),
            "parameters": {
                **shared,
                "model__n_clusters": [6, 7, 8, 9, 10],
                "model__init": ["k-means++", "random"],
                "model__n_init": [10, 20],
                "model__max_iter": [150, 300],
                "model__algorithm": ["lloyd", "elkan"],
                "model__tol": [1e-4, 1e-3],
            },
        },
        {
            "family": "MiniBatchKMeans",
            "pipeline": build_cluster_pipeline(MiniBatchKMeans),
            "parameters": {
                **shared,
                "model__n_clusters": [6, 7, 8, 9, 10],
                "model__init": ["k-means++", "random"],
                "model__n_init": [5, 10, 20],
                "model__batch_size": [256, 512, 1024, 2048],
                "model__max_iter": [100, 200, 300],
                "model__reassignment_ratio": [0.01, 0.05],
            },
        },
        {
            "family": "BisectingKMeans",
            "pipeline": build_cluster_pipeline(BisectingKMeans),
            "parameters": {
                **shared,
                "model__n_clusters": [6, 7, 8, 9, 10],
                "model__init": ["k-means++", "random"],
                "model__n_init": [5, 10],
                "model__bisecting_strategy": [
                    "biggest_inertia", "largest_cluster"
                ],
                "model__max_iter": [150, 300],
                "model__algorithm": ["lloyd", "elkan"],
            },
        },
    ]

print("Fold-local preprocessor: ForestFeatureEngineer -> variance filter -> scaler -> optional PCA.")
print("Feature selection uses variance only; Cover_Type is never used to rank predictors.")

# Baseline: fixed k=7 KMeans, trained without external labels.
baseline_kmeans = build_cluster_pipeline(KMeans)
baseline_kmeans.set_params(
    model__n_clusters=7,
    model__init="k-means++",
    model__n_init=10,
    model__max_iter=200,
    model__algorithm="lloyd",
)
baseline_kmeans.fit(X_train)
baseline_validation = safe_internal_metrics(
    baseline_kmeans, X_validation,
    max_rows=HOLDOUT_SCORE_ROWS, seed=RANDOM_STATE,
)
display(pd.DataFrame([baseline_validation], index=["KMeans k=7 baseline"]).drop(
    columns=["cluster_sizes"]
))
baseline_export = {
    key: value for key, value in baseline_validation.items()
    if key != "cluster_sizes"
}
baseline_export.update({"family": "KMeans", "baseline_n_clusters": 7})
pd.DataFrame([baseline_export]).to_csv(
    METRICS_DIR / "kmeans_baseline_metrics.csv", index=False
)
""")

md("""
## 3. Unsupervised cross-validation and multi-family parameter search

Each sampled configuration is evaluated using shuffled KFold splits of the training data. In every fold, preprocessing and clustering are fitted only on that fold's training rows; internal metrics are computed on its held-out fold.

Full mode samples five configurations per family and uses five folds. Smoke mode samples at least two per family and uses three folds. Search dimensions include k, initialisation, number of starts, convergence iterations, Lloyd/Elkan, MiniBatch size/reassignment, Bisecting strategy, scaler, variance threshold and PCA representation.

This is unsupervised cross-validation: there are no target labels, no stratification and no supervised scoring. Each family is represented by its best mean CV Silhouette; the separate validation partition then compares those family winners.
""")

code(r"""
parameter_spaces = make_parameter_spaces()
kf = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
trial_rows = []
family_winners = []

for family_index, spec in enumerate(parameter_spaces):
    sampled = list(ParameterSampler(
        spec["parameters"],
        n_iter=SEARCH_ITERATIONS,
        random_state=RANDOM_STATE + family_index,
    ))
    family_trials = []

    for candidate_index, params in enumerate(sampled, start=1):
        fold_silhouettes = []
        fold_davies = []
        fold_calinski = []
        fold_fit_seconds = []
        fold_cluster_counts = []

        for fold_index, (fit_positions, score_positions) in enumerate(kf.split(X_train), start=1):
            X_fit_fold = X_train.iloc[fit_positions]
            X_score_fold = X_train.iloc[score_positions]

            candidate = clone(spec["pipeline"])
            candidate.set_params(**params)

            fit_started = time.perf_counter()
            candidate.fit(X_fit_fold)
            fold_fit_seconds.append(time.perf_counter() - fit_started)

            fold_metrics = safe_internal_metrics(
                candidate, X_score_fold,
                max_rows=CV_SCORE_ROWS,
                seed=RANDOM_STATE + fold_index,
            )
            fold_silhouettes.append(fold_metrics["silhouette"])
            fold_davies.append(fold_metrics["davies_bouldin"])
            fold_calinski.append(fold_metrics["calinski_harabasz"])
            fold_cluster_counts.append(fold_metrics["clusters_found"])

        valid_silhouettes = [value for value in fold_silhouettes if np.isfinite(value)]
        if not valid_silhouettes:
            mean_silhouette = np.nan
            std_silhouette = np.nan
        else:
            mean_silhouette = float(np.mean(valid_silhouettes))
            std_silhouette = float(np.std(valid_silhouettes, ddof=1)) if len(valid_silhouettes) > 1 else 0.0

        result = {
            "family": spec["family"],
            "candidate": candidate_index,
            "parameters": serializable_params(params),
            "cv_folds": CV_SPLITS,
            "cv_silhouette_mean": mean_silhouette,
            "cv_silhouette_std": std_silhouette,
            "cv_davies_bouldin_mean": float(np.nanmean(fold_davies)),
            "cv_calinski_harabasz_mean": float(np.nanmean(fold_calinski)),
            "fit_seconds_total": float(np.sum(fold_fit_seconds)),
            "mean_clusters_found": float(np.mean(fold_cluster_counts)),
        }
        trial_rows.append(result)
        family_trials.append((mean_silhouette, params, result))
        print(
            f"{spec['family']} #{candidate_index}: "
            f"CV silhouette={mean_silhouette:.4f} +/- {std_silhouette:.4f}"
        )

    valid_trials = [item for item in family_trials if np.isfinite(item[0])]
    if not valid_trials:
        raise RuntimeError(f"No valid CV clustering configuration for {spec['family']}.")
    family_cv_winner = max(valid_trials, key=lambda item: item[0])

    # Refit the family's CV winner on the full training partition and score validation.
    validation_model = clone(spec["pipeline"])
    validation_model.set_params(**family_cv_winner[1])
    fit_started = time.perf_counter()
    validation_model.fit(X_train)
    family_fit_seconds = time.perf_counter() - fit_started
    validation_metrics = safe_internal_metrics(
        validation_model, X_validation,
        max_rows=HOLDOUT_SCORE_ROWS, seed=RANDOM_STATE,
    )

    family_winners.append({
        "variant": spec["family"],
        "best_cv_parameters": family_cv_winner[1],
        "cv_silhouette_mean": family_cv_winner[0],
        "cv_silhouette_std": family_cv_winner[2]["cv_silhouette_std"],
        "validation_silhouette": validation_metrics["silhouette"],
        "validation_davies_bouldin": validation_metrics["davies_bouldin"],
        "validation_calinski_harabasz": validation_metrics["calinski_harabasz"],
        "validation_clusters_found": validation_metrics["clusters_found"],
        "training_fit_seconds": family_fit_seconds,
        "validation_model": validation_model,
    })

cv_trials = pd.DataFrame(trial_rows).sort_values(
    ["family", "cv_silhouette_mean"], ascending=[True, False]
).reset_index(drop=True)

family_summary = pd.DataFrame([
    {key: value for key, value in row.items()
     if key not in ("validation_model", "best_cv_parameters")}
    | {"best_params": serializable_params(row["best_cv_parameters"])}
    for row in family_winners
]).sort_values(
    ["validation_silhouette", "validation_davies_bouldin"],
    ascending=[False, True],
).reset_index(drop=True)

display(cv_trials)
display(family_summary)
if FAST_DEMO:
    assert len(cv_trials) >= len(parameter_spaces) * 2, (
        "Smoke mode must run at least two parameter configurations per family."
    )

selected_variant = str(family_summary.iloc[0]["variant"])
selected_row = next(row for row in family_winners if row["variant"] == selected_variant)
best_validation_model = selected_row["validation_model"]
best_parameters = selected_row["best_cv_parameters"]
print("Selected family by independent validation silhouette:", selected_variant)
""")

md("""
## 4. Independent test evaluation, stability and external diagnostics

The chosen configuration is refitted on train+validation, then evaluated once on the untouched test partition. Internal test metrics are calculated in the fitted transformed feature space. Cluster stability is estimated by refitting the same configuration with independent random seeds and comparing test assignments using label-invariant ARI.

Only after model selection and test prediction are complete are Cover_Type labels joined to the test assignments to compute external ARI/NMI. These values are diagnostic, not optimisation targets, and are never used to choose k or a model family.
""")

code(r"""
# Final refit uses train+validation only; test is untouched until evaluation.
X_train_validation = pd.concat([X_train, X_validation], axis=0)
final_model = clone(best_validation_model)
final_fit_started = time.perf_counter()
final_model.fit(X_train_validation)
final_fit_seconds = time.perf_counter() - final_fit_started

test_metrics = safe_internal_metrics(
    final_model, X_test,
    max_rows=HOLDOUT_SCORE_ROWS, seed=RANDOM_STATE + 99,
)
prediction_started = time.perf_counter()
test_assignments = final_model.predict(X_test)
prediction_seconds = time.perf_counter() - prediction_started
y_test_aligned = external_labels.loc[X_test.index]

external_ari = adjusted_rand_score(y_test_aligned, test_assignments)
external_nmi = normalized_mutual_info_score(y_test_aligned, test_assignments)

# Refit the chosen configuration with independent seeds and compare assignments on the same test rows.
stability_predictions = []
for seed in (11, 42, 73):
    replica = clone(best_validation_model)
    replica.set_params(model__random_state=seed)
    replica.fit(X_train_validation)
    stability_predictions.append(replica.predict(X_test))

stability_ari = [
    adjusted_rand_score(stability_predictions[i], stability_predictions[j])
    for i in range(len(stability_predictions))
    for j in range(i + 1, len(stability_predictions))
]

test_cluster_counts = (
    pd.Series(test_assignments, name="cluster")
    .value_counts()
    .sort_index()
)
cluster_balance = {
    "smallest_cluster_rows": int(test_cluster_counts.min()),
    "largest_cluster_rows": int(test_cluster_counts.max()),
    "largest_to_smallest_cluster_ratio": float(
        test_cluster_counts.max() / max(1, test_cluster_counts.min())
    ),
}

metrics = {
    "algorithm": "K-Means Clustering",
    "task": "clustering",
    "selected_variant": selected_variant,
    "sample_rows": int(len(X_collected)),
    "train_rows": int(len(X_train)),
    "validation_rows": int(len(X_validation)),
    "train_validation_rows": int(len(X_train_validation)),
    "test_rows": int(len(X_test)),
    "n_clusters": int(final_model.named_steps["model"].n_clusters),
    "validation_silhouette": float(selected_row["validation_silhouette"]),
    "silhouette": float(test_metrics["silhouette"]),
    "davies_bouldin": float(test_metrics["davies_bouldin"]),
    "calinski_harabasz": float(test_metrics["calinski_harabasz"]),
    "inertia_train_validation": float(final_model.named_steps["model"].inertia_),
    "external_ari_diagnostic_only": float(external_ari),
    "external_nmi_diagnostic_only": float(external_nmi),
    "stability_ari_mean": float(np.mean(stability_ari)),
    "stability_ari_min": float(np.min(stability_ari)),
    "fit_seconds": float(final_fit_seconds),
    "prediction_seconds": float(prediction_seconds),
    "prediction_rows_per_second": float(len(X_test) / max(prediction_seconds, 1e-9)),
    **cluster_balance,
    "best_params": serializable_params(best_parameters),
}
display(pd.DataFrame([metrics]).T.rename(columns={0: "value"}))
test_cluster_size_table = test_cluster_counts.rename("rows").to_frame()
test_cluster_size_table["proportion"] = (
    test_cluster_size_table["rows"] / test_cluster_size_table["rows"].sum()
)
display(test_cluster_size_table)
test_cluster_size_table.to_csv(
    METRICS_DIR / "kmeans_test_cluster_sizes.csv"
)

cv_trials.to_csv(METRICS_DIR / "kmeans_cv_trials.csv", index=False)
family_summary.to_csv(METRICS_DIR / "kmeans_variants.csv", index=False)
pd.DataFrame([metrics]).to_csv(METRICS_DIR / "kmeans_metrics.csv", index=False)

assignment_frame = X_test.copy()
assignment_frame["cluster"] = test_assignments
assignment_frame["external_cover_type_diagnostic_only"] = y_test_aligned
assignment_frame.to_csv(
    PREDICTION_DIR / "kmeans_test_assignments.csv", index=True
)

# Training profiles are descriptive summaries of the fitted train+validation clusters.
train_cluster_ids = final_model.predict(X_train_validation)
cluster_profile_frame = X_train_validation.copy()
cluster_profile_frame["cluster"] = train_cluster_ids
cluster_profiles = cluster_profile_frame.groupby("cluster").mean(numeric_only=True)
cluster_sizes = cluster_profile_frame["cluster"].value_counts().sort_index()
cluster_profiles.insert(0, "cluster_rows", cluster_sizes)
cluster_profiles.to_csv(METRICS_DIR / "kmeans_cluster_profiles.csv")
display(cluster_profiles.iloc[:, :14])

print("External ARI/NMI were calculated only after the unsupervised selection was complete.")
print("Seed stability ARI values:", [round(value, 4) for value in stability_ari])
""")

md("""
## 5. Cluster diagnostics and PCA visualisation

The following charts describe the test assignments and the train+validation cluster profiles. PCA is refitted only for a two-dimensional visual projection; it does not alter the already-fitted clustering assignments. Cluster IDs are arbitrary identifiers and have no ordinal meaning.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
test_cluster_counts.plot(kind="bar", ax=axes[0], title="Held-out test cluster sizes")
axes[0].set(xlabel="Cluster ID", ylabel="Rows")
axes[1].bar(
    test_cluster_counts.index.astype(str),
    test_cluster_counts.to_numpy() / test_cluster_counts.sum() * 100,
)
axes[1].set(
    title="Held-out test cluster proportions",
    xlabel="Cluster ID",
    ylabel="Percent of test rows",
)
plt.tight_layout()
plt.show()

# Visual-only 2-D PCA, fitted on train+validation transformed features.
preprocessor = final_model.named_steps["scaler"]
X_fit_transformed = preprocessor.transform(X_train_validation)
X_test_transformed = preprocessor.transform(X_test)

visual_pca = PCA(n_components=2, random_state=RANDOM_STATE)
visual_pca.fit(X_fit_transformed)
test_projection = visual_pca.transform(X_test_transformed)

projection_frame = pd.DataFrame({
    "PC1": test_projection[:, 0],
    "PC2": test_projection[:, 1],
    "cluster": test_assignments.astype(str),
})
plt.figure(figsize=(9, 7))
sns.scatterplot(
    data=projection_frame.sample(
        n=min(3000, len(projection_frame)), random_state=RANDOM_STATE
    ),
    x="PC1", y="PC2", hue="cluster", palette="tab10",
    s=18, alpha=0.65,
)
plt.title("Held-out test clusters — visual-only PCA projection")
plt.tight_layout()
plt.show()

top_profile_features = [
    name for name in (
        "Horizontal_Distance_To_Hydrology",
        "Horizontal_Distance_To_Roadways",
        "Horizontal_Distance_To_Fire_Points",
        "Slope", "Aspect",
    ) if name in cluster_profiles.columns
]
if top_profile_features:
    display(cluster_profiles[top_profile_features])
""")

md("""
## 6. Deployment bundle, reload verification and monitoring

**Dashboard compatibility:** the saved artifacts/models/kmeans_bundle.joblib retains the existing ForestIQ Clustering Studio contract:
- feature_names: raw input columns expected by Clustering Studio.
- scaler: fitted preprocessing Pipeline (feature engineering, variance filter, scaling and optional PCA).
- model: fitted KMeans-family estimator, expecting transformed numeric rows.
- selected_variant, best_params, metrics and cluster_labels: experiment metadata.

This preserves the dashboard inference call: bundle["model"].predict(bundle["scaler"].transform(X)). A reload parity check verifies raw-input predictions before the artifact is considered complete.

**Monitoring:** check required columns and finite values before scoring; monitor feature drift, cluster proportions, empty/very small clusters, assignment stability, latency and periodic Silhouette/DB/CH. Compare ARI/NMI only when trustworthy reference labels become available.

**Limitations:** Euclidean K-Means favours compact, roughly spherical groups and is sensitive to scale and outliers. Internal metrics can prefer mathematically separated clusters that have limited real-world meaning. Cover_Type is not a ground-truth clustering target; external ARI/NMI only provide a post-hoc reference. Smoke results are execution checks, not reportable benchmarks.
""")

code(r"""
# Save an inference-ready bundle while preserving the existing dashboard interface.
raw_feature_names = list(X.columns)
preprocessor = final_model.named_steps["scaler"]
cluster_estimator = final_model.named_steps["model"]
cluster_labels = list(range(int(cluster_estimator.n_clusters)))

model_bundle = {
    "scaler": preprocessor,
    "model": cluster_estimator,
    "pipeline": final_model,
    "feature_names": raw_feature_names,
    "selected_variant": selected_variant,
    "best_params": serializable_params(best_parameters),
    "cluster_labels": cluster_labels,
    "metrics": metrics,
}
model_path = MODEL_DIR / "kmeans_bundle.joblib"
joblib.dump(model_bundle, model_path)
artifact_size_mb = model_path.stat().st_size / (1024 ** 2)

reloaded_bundle = joblib.load(model_path)
X_parity = X_test.head(25)
expected_predictions = final_model.predict(X_parity)
dashboard_predictions = reloaded_bundle["model"].predict(
    reloaded_bundle["scaler"].transform(X_parity)
)
np.testing.assert_array_equal(dashboard_predictions, expected_predictions)

metrics["artifact_size_mb"] = float(artifact_size_mb)
model_bundle["metrics"] = metrics
joblib.dump(model_bundle, model_path)
pd.DataFrame([metrics]).to_csv(METRICS_DIR / "kmeans_metrics.csv", index=False)

print("Saved:", model_path)
print(f"Artifact size: {artifact_size_mb:.3f} MB")
print("Dashboard contract: scaler.transform(raw_X) -> model.predict(transformed_X)")
print("Reloaded prediction parity: PASS")
""")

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
            raise RuntimeError("An empty code cell was produced.")
nbformat.validate(nb)
nbformat.write(nb, NOTEBOOK_PATH)
print(
    f"Refined {NOTEBOOK_PATH.name}: {len(nb.cells)} cells, "
    f"{sum(c.cell_type == 'code' for c in nb.cells)} code cells."
)
