"""Build the complete 01_Data_Preparation.ipynb (problem definition -> shared preprocessed artifact).

Idempotent: always rewrites notebooks/01_Data_Preparation.ipynb. Run after restructure_notebooks.py
(generate_algorithm_notebooks.py calls it automatically).
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB = ROOT / "notebooks"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "id": uuid.uuid4().hex[:8], "source": text.strip().splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "id": uuid.uuid4().hex[:8], "source": text.strip().splitlines(True)}


cells = []

# ------------------------------------------------------------------------------------------------
cells.append(md("""
# 01 — Data Preparation: Collection, Understanding, EDA, Cleaning & Preprocessing

**Objective:** build one trusted, reproducible dataset that every algorithm notebook (02–08) and the comparison notebook (09) reads. This is the **only** notebook that downloads the raw UCI source.

| Stage | Section |
|---|---|
| 1 | Problem Definition |
| 2 | Data Collection and Integration |
| 3 | Data Understanding (data dictionary, feature groups, class names) |
| 4 | EDA for Raw Data |
| 5 | Raw Data Quality Assessment |
| 6 | Data Cleaning |
| 7 | Data Preprocessing |
| 8 | EDA for Preprocessed Data |
| 9 | Save the shared Preprocessed Data (+ manifest, dictionary, quality report, checksum) |

**Design rule:** this notebook only performs *global, label-free, deterministic* preparation. Anything that is **learned from data** (scaling, imputation statistics for new data, PCA, feature selection, resampling, engineered features) is fitted **inside each model's training folds** in notebooks 02–08, so nothing leaks from validation/test rows.
"""))

cells.append(code(r'''
import os, sys, json, hashlib, platform, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display
import sklearn
from sklearn.datasets import fetch_covtype
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif, f_classif

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
sns.set_theme(style="whitegrid")

RANDOM_STATE = 42
TARGET = "Cover_Type"
PLOT_ROWS = 30_000          # reproducible sample for expensive plots only; statistics use all rows

ROOT = Path.cwd()
while not (ROOT / "data").is_dir() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
if not (ROOT / "data").is_dir():
    raise FileNotFoundError("Run this notebook from inside the project (the folder that contains data/).")
RAW_DIR, PROCESSED_DIR, CACHE_DIR = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "data" / "cache"
for folder in (RAW_DIR, PROCESSED_DIR, CACHE_DIR):
    folder.mkdir(parents=True, exist_ok=True)

def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()

print("Project root:", ROOT)
print("Python", platform.python_version(), "| pandas", pd.__version__, "| numpy", np.__version__, "| scikit-learn", sklearn.__version__)
'''))

# ------------------------------------------------------------------------------------------------
cells.append(md("""
## 1. Problem Definition

**Domain question:** which tree cover type grows in a 30 m × 30 m forest cell, given only cartographic variables (terrain, hydrology, roads, fire points, illumination, wilderness area and soil type)? The data come from the Roosevelt National Forest (Colorado) and were published by Blackard & Dean (1999).

The same prepared table supports three learning tasks, one per algorithm family:

* **Classification** – predict `Cover_Type` (7 classes). Headline metrics: **Macro-F1** and **balanced accuracy**, because the classes are heavily imbalanced; accuracy is secondary.
* **Regression** – predict `Elevation` (continuous, metres) from the remaining terrain predictors. Metrics: RMSE, MAE, R².
* **Clustering** – discover natural groups without labels. Metrics: Silhouette, Davies–Bouldin, Calinski–Harabasz; `Cover_Type` is only an *external diagnostic* (ARI/NMI).

**Leakage rules (enforced downstream):** `Cover_Type` is never a predictor for classification/regression/clustering; `Elevation` is excluded from the classification/clustering inputs (it is the regression target); every learned transformation lives inside a training-fold Pipeline.

**Assumptions & constraints:** rows are treated as i.i.d. cells (spatial autocorrelation is a known limitation); the full dataset has 581,012 rows, so notebooks cap training samples per estimator family for practical run-time; results are reproducible with `random_state=42`.
"""))

cells.append(code(r'''
task_table = pd.DataFrame([
    {"notebook": "02_Linear_Regression", "task": "Regression", "target": "Elevation",
     "predictors": "all except Cover_Type, Elevation", "primary_metrics": "RMSE, MAE, R2"},
    {"notebook": "03_Logistic_Regression", "task": "Classification", "target": TARGET,
     "predictors": "all except Cover_Type, Elevation", "primary_metrics": "Macro-F1, balanced accuracy"},
    {"notebook": "04_SVM", "task": "Classification", "target": TARGET,
     "predictors": "all except Cover_Type, Elevation", "primary_metrics": "Macro-F1, balanced accuracy"},
    {"notebook": "05_KNN", "task": "Classification", "target": TARGET,
     "predictors": "all except Cover_Type, Elevation", "primary_metrics": "Macro-F1, balanced accuracy"},
    {"notebook": "06_Naive_Bayes", "task": "Classification", "target": TARGET,
     "predictors": "all except Cover_Type, Elevation", "primary_metrics": "Macro-F1, balanced accuracy"},
    {"notebook": "07_Decision_Tree", "task": "Classification", "target": TARGET,
     "predictors": "all except Cover_Type, Elevation", "primary_metrics": "Macro-F1, balanced accuracy"},
    {"notebook": "08_KMeans", "task": "Clustering", "target": "none (Cover_Type = external diagnostic only)",
     "predictors": "all except Cover_Type, Elevation", "primary_metrics": "Silhouette, Davies-Bouldin, Calinski-Harabasz"},
])
display(task_table)
'''))

# ------------------------------------------------------------------------------------------------
cells.append(md("""
## 2. Data Collection and Integration

**Source:** UCI Machine Learning Repository — *Covertype* (Blackard & Dean, 1999), loaded with `sklearn.datasets.fetch_covtype`. The download is cached in `data/cache/`, and an **immutable raw snapshot** is written to `data/raw/covertype_raw.parquet` so the untouched source is always available for audit.

**Integration:** there is a single, already-integrated source table. No joins, key matching or schema reconciliation are needed; the integration step is therefore reduced to a **schema contract check** (54 predictors + 1 target, expected column groups present).
"""))

cells.append(code(r'''
dataset = fetch_covtype(as_frame=True, data_home=CACHE_DIR)
raw_df = dataset.frame.copy()

RAW_SNAPSHOT = RAW_DIR / "covertype_raw.parquet"
raw_df.to_parquet(RAW_SNAPSHOT, index=False, compression="snappy")

# Schema contract for the integrated source
assert TARGET in raw_df.columns, "Target column missing"
assert raw_df.shape[1] == 55, f"Expected 54 predictors + target, got {raw_df.shape[1]} columns"
assert sum(c.startswith("Wilderness_Area_") for c in raw_df.columns) == 4
assert sum(c.startswith("Soil_Type_") for c in raw_df.columns) == 40
assert raw_df.columns.is_unique

provenance = {
    "source": "UCI Machine Learning Repository - Covertype",
    "citation": "Blackard & Dean (1999), Computers and Electronics in Agriculture 24(3), 131-151",
    "loader": "sklearn.datasets.fetch_covtype(as_frame=True)",
    "rows": int(raw_df.shape[0]), "columns": int(raw_df.shape[1]),
    "raw_snapshot": str(RAW_SNAPSHOT.relative_to(ROOT)).replace("\\", "/"),
    "raw_snapshot_mb": round(RAW_SNAPSHOT.stat().st_size / 1024 ** 2, 2),
    "raw_snapshot_sha256": sha256_file(RAW_SNAPSHOT),
}
display(pd.Series(provenance, name="value").to_frame())
display(raw_df.head())
'''))

# ------------------------------------------------------------------------------------------------
cells.append(md("""
## 3. Data Understanding

Build a **data dictionary** that documents every column: feature group, unit, meaning, valid range and observed profile. The dictionary is reused for validation in the next sections and exported with the processed data.

* `Cover_Type`: 1 Spruce/Fir · 2 Lodgepole Pine · 3 Ponderosa Pine · 4 Cottonwood/Willow · 5 Aspen · 6 Douglas-fir · 7 Krummholz.
* `Wilderness_Area_0..3` are one-hot flags: Rawah, Neota, Comanche Peak, Cache la Poudre.
* `Soil_Type_0..39` are one-hot flags for 40 soil types (index *i* = USFS soil type *i + 1*).
"""))

cells.append(code(r'''
CLASS_NAMES = {1: "Spruce/Fir", 2: "Lodgepole Pine", 3: "Ponderosa Pine", 4: "Cottonwood/Willow",
               5: "Aspen", 6: "Douglas-fir", 7: "Krummholz"}
WILDERNESS_NAMES = {0: "Rawah", 1: "Neota", 2: "Comanche Peak", 3: "Cache la Poudre"}

# feature -> (group, unit, description, (expected_min, expected_max))  None = unbounded on that side
NUMERIC_META = {
    "Elevation": ("Terrain", "metres", "Elevation above sea level", (0, 5000)),
    "Aspect": ("Terrain", "degrees", "Azimuth the slope faces (0 = north)", (0, 360)),
    "Slope": ("Terrain", "degrees", "Slope steepness", (0, 90)),
    "Horizontal_Distance_To_Hydrology": ("Hydrology", "metres", "Horizontal distance to nearest surface water", (0, None)),
    "Vertical_Distance_To_Hydrology": ("Hydrology", "metres", "Vertical distance to nearest surface water (negative = below it)", (None, None)),
    "Horizontal_Distance_To_Roadways": ("Infrastructure", "metres", "Horizontal distance to nearest roadway", (0, None)),
    "Hillshade_9am": ("Illumination", "index 0-255", "Hillshade at 9am, summer solstice", (0, 255)),
    "Hillshade_Noon": ("Illumination", "index 0-255", "Hillshade at noon, summer solstice", (0, 255)),
    "Hillshade_3pm": ("Illumination", "index 0-255", "Hillshade at 3pm, summer solstice", (0, 255)),
    "Horizontal_Distance_To_Fire_Points": ("Fire history", "metres", "Horizontal distance to nearest wildfire ignition point", (0, None)),
}
CONT = list(NUMERIC_META)
WILD_COLS = [c for c in raw_df.columns if c.startswith("Wilderness_Area_")]
SOIL_COLS = [c for c in raw_df.columns if c.startswith("Soil_Type_")]
BINARY_COLS = WILD_COLS + SOIL_COLS
assert set(CONT + BINARY_COLS + [TARGET]) == set(raw_df.columns), "Unclassified columns present"

rows = []
for col in raw_df.columns:
    if col in NUMERIC_META:
        group, unit, desc, (lo, hi) = NUMERIC_META[col]
        kind = "continuous"
    elif col in WILD_COLS:
        idx = int(col.split("_")[-1])
        group, unit, kind, lo, hi = "Wilderness area (one-hot)", "0/1", "binary", 0, 1
        desc = f"1 if the cell lies in the {WILDERNESS_NAMES[idx]} wilderness area"
    elif col in SOIL_COLS:
        idx = int(col.split("_")[-1])
        group, unit, kind, lo, hi = "Soil type (one-hot)", "0/1", "binary", 0, 1
        desc = f"1 if the cell has soil type {idx + 1} (of 40)"
    else:
        group, unit, kind, lo, hi = "Target", "class 1-7", "categorical target", 1, 7
        desc = "Forest cover type: " + ", ".join(f"{k}={v}" for k, v in CLASS_NAMES.items())
    rows.append({"feature": col, "group": group, "kind": kind, "unit": unit, "description": desc,
                 "expected_min": lo, "expected_max": hi, "dtype": str(raw_df[col].dtype),
                 "n_unique": int(raw_df[col].nunique()), "n_missing": int(raw_df[col].isna().sum())})
data_dictionary = pd.DataFrame(rows)
display(data_dictionary.groupby("group").agg(columns=("feature", "count")).reset_index())
display(data_dictionary)
print("Memory (MB):", round(raw_df.memory_usage(deep=True).sum() / 1024 ** 2, 1))
'''))

# ------------------------------------------------------------------------------------------------
cells.append(md("""
## 4. EDA for Raw Data

Explore the **untouched** source: summary statistics, distribution shape (skewness / kurtosis), target imbalance, feature–class relationships, correlations and the one-hot groups. Heavy scatter/box plots use a fixed random sample (`PLOT_ROWS`); every table uses all rows.
"""))

cells.append(code(r'''
# 4.1 Structure, summary statistics and distribution shape
raw_df.info(memory_usage="deep")
summary = raw_df[CONT].describe().T
summary["skew"] = raw_df[CONT].skew()
summary["kurtosis"] = raw_df[CONT].kurtosis()
display(summary)

# 4.2 Target distribution and imbalance
raw_counts = raw_df[TARGET].value_counts().sort_index()
raw_class_table = pd.DataFrame({"class_name": [CLASS_NAMES[i] for i in raw_counts.index],
                                "rows": raw_counts, "share_pct": (100 * raw_counts / len(raw_df)).round(3)})
display(raw_class_table)
print(f"Imbalance ratio (largest / smallest class): {raw_counts.max() / raw_counts.min():.1f} : 1")
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.bar([CLASS_NAMES[i] for i in raw_counts.index], raw_counts.values, color=sns.color_palette("viridis", 7))
ax.set(title="Raw target distribution", ylabel="rows"); plt.xticks(rotation=25, ha="right"); plt.tight_layout(); plt.show()
'''))

cells.append(code(r'''
# 4.3 Distributions of every continuous feature
fig, axes = plt.subplots(2, 5, figsize=(20, 7))
for ax, col in zip(axes.ravel(), CONT):
    ax.hist(raw_df[col], bins=50, color="steelblue")
    ax.set_title(f"{col}\nskew={raw_df[col].skew():.2f}", fontsize=9)
plt.tight_layout(); plt.show()

# 4.4 Feature vs class (sampled): which features separate the cover types?
plot_sample = raw_df.sample(PLOT_ROWS, random_state=RANDOM_STATE)
fig, axes = plt.subplots(2, 3, figsize=(18, 8))
for ax, col in zip(axes.ravel(), ["Elevation", "Slope", "Horizontal_Distance_To_Roadways",
                                  "Horizontal_Distance_To_Fire_Points", "Horizontal_Distance_To_Hydrology", "Hillshade_Noon"]):
    sns.boxplot(data=plot_sample, x=TARGET, y=col, ax=ax, showfliers=False, palette="viridis")
    ax.set_title(f"{col} by Cover_Type")
plt.tight_layout(); plt.show()
'''))

cells.append(code(r'''
# 4.5 Correlation structure (continuous features + target)
corr_raw = raw_df[CONT + [TARGET]].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr_raw, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": .8})
plt.title("Raw data - correlation matrix"); plt.tight_layout(); plt.show()

# 4.6 One-hot groups: prevalence and relation to the target
wild_share = raw_df[WILD_COLS].mean()
wild_share.index = [WILDERNESS_NAMES[int(c.split("_")[-1])] for c in wild_share.index]
soil_share = raw_df[SOIL_COLS].mean()
fig, axes = plt.subplots(1, 2, figsize=(18, 4))
(100 * wild_share).plot(kind="bar", ax=axes[0], title="Wilderness area prevalence (% of rows)")
(100 * soil_share).plot(kind="bar", ax=axes[1], title="Soil type prevalence (% of rows)", color="seagreen")
plt.tight_layout(); plt.show()

wilderness_label = raw_df[WILD_COLS].idxmax(axis=1).map(lambda c: WILDERNESS_NAMES[int(c.split("_")[-1])])
wild_vs_class = pd.crosstab(wilderness_label, raw_df[TARGET], normalize="index")
plt.figure(figsize=(8, 3.5))
sns.heatmap(wild_vs_class, annot=True, fmt=".2f", cmap="YlGnBu")
plt.title("Share of each cover type within each wilderness area"); plt.tight_layout(); plt.show()
'''))

# ------------------------------------------------------------------------------------------------
cells.append(md("""
## 5. Raw Data Quality Assessment

A systematic audit **before** any repair: missing and non-finite values, exact duplicates, constant columns, out-of-range values (against the data dictionary), one-hot integrity, rare indicator columns and statistical outliers. Outliers are **reported, not removed** (see the cleaning rationale).
"""))

cells.append(code(r'''
# Data quality audit: raw source
numeric_values = raw_df.columns
inf_cells = int(sum(np.isinf(raw_df[c].to_numpy(dtype=float)).sum() for c in raw_df.columns))
audit_summary = {
    "rows": len(raw_df), "columns": raw_df.shape[1],
    "missing_cells": int(raw_df.isna().sum().sum()),
    "non_finite_cells": inf_cells,
    "duplicate_rows": int(raw_df.duplicated().sum()),
    "constant_columns": int((raw_df.nunique(dropna=False) <= 1).sum()),
    "duplicate_column_names": int(not raw_df.columns.is_unique),
    "invalid_target_values": int((~raw_df[TARGET].isin(CLASS_NAMES)).sum()),
}
display(pd.Series(audit_summary, name="value").to_frame())

# Out-of-range check against the data dictionary
range_rows = []
for col, (_, _, _, (lo, hi)) in NUMERIC_META.items():
    range_rows.append({
        "feature": col, "expected_min": lo, "expected_max": hi,
        "observed_min": raw_df[col].min(), "observed_max": raw_df[col].max(),
        "below_min": int((raw_df[col] < lo).sum()) if lo is not None else 0,
        "above_max": int((raw_df[col] > hi).sum()) if hi is not None else 0,
    })
range_report = pd.DataFrame(range_rows)
display(range_report)

# One-hot integrity: every row must have exactly one wilderness area and exactly one soil type
onehot_report = pd.DataFrame([
    {"group": "Wilderness_Area", "rows_exactly_one_active": float((raw_df[WILD_COLS].sum(axis=1) == 1).mean()),
     "non_binary_values": int((~raw_df[WILD_COLS].isin([0, 1])).sum().sum())},
    {"group": "Soil_Type", "rows_exactly_one_active": float((raw_df[SOIL_COLS].sum(axis=1) == 1).mean()),
     "non_binary_values": int((~raw_df[SOIL_COLS].isin([0, 1])).sum().sum())},
])
display(onehot_report)

# Rare indicator columns (little information, can destabilise some models)
soil_rows = raw_df[SOIL_COLS].sum().astype(int)
rare_soils = soil_rows[soil_rows < 1000].sort_values()
print(f"Soil indicators active in fewer than 1,000 rows: {len(rare_soils)}")
display(rare_soils.rename("active_rows").to_frame())
'''))

cells.append(code(r'''
# Outlier profile (IQR rule and |z| > 3). Reported only; terrain extremes are real observations.
q1, q3 = raw_df[CONT].quantile(0.25), raw_df[CONT].quantile(0.75)
iqr = q3 - q1
iqr_outliers = ((raw_df[CONT] < q1 - 1.5 * iqr) | (raw_df[CONT] > q3 + 1.5 * iqr)).sum()
z_outliers = ((raw_df[CONT] - raw_df[CONT].mean()).abs() / raw_df[CONT].std() > 3).sum()
outlier_report = pd.DataFrame({"iqr_outliers": iqr_outliers, "iqr_pct": (100 * iqr_outliers / len(raw_df)).round(2),
                               "abs_z_gt_3": z_outliers, "skew": raw_df[CONT].skew().round(2)})
display(outlier_report.sort_values("iqr_pct", ascending=False))

# Consolidated findings -> drives the cleaning plan
quality_findings = pd.DataFrame([
    {"check": "Missing values", "result": audit_summary["missing_cells"], "status": "OK" if audit_summary["missing_cells"] == 0 else "FIX",
     "planned_action": "median-impute predictors; drop rows with missing target"},
    {"check": "Non-finite values", "result": audit_summary["non_finite_cells"], "status": "OK" if audit_summary["non_finite_cells"] == 0 else "FIX",
     "planned_action": "convert to NaN, then impute"},
    {"check": "Exact duplicate rows", "result": audit_summary["duplicate_rows"], "status": "OK" if audit_summary["duplicate_rows"] == 0 else "FIX",
     "planned_action": "drop duplicates (keep first)"},
    {"check": "Out-of-range values", "result": int(range_report[["below_min", "above_max"]].sum().sum()),
     "status": "OK" if range_report[["below_min", "above_max"]].sum().sum() == 0 else "FIX", "planned_action": "drop invalid rows"},
    {"check": "Invalid target labels", "result": audit_summary["invalid_target_values"], "status": "OK" if audit_summary["invalid_target_values"] == 0 else "FIX",
     "planned_action": "drop rows"},
    {"check": "One-hot integrity", "result": float(onehot_report["rows_exactly_one_active"].min()),
     "status": "OK" if onehot_report["rows_exactly_one_active"].min() == 1.0 else "REVIEW", "planned_action": "none if 1.0"},
    {"check": "Constant columns", "result": audit_summary["constant_columns"], "status": "OK" if audit_summary["constant_columns"] == 0 else "REVIEW",
     "planned_action": "none (variance filtering happens inside model pipelines)"},
    {"check": "Statistical outliers", "result": int(iqr_outliers.sum()), "status": "KEEP",
     "planned_action": "retain: real terrain extremes; scalers/trees handled in model pipelines"},
    {"check": "Rare soil indicators (<1,000 rows)", "result": int(len(rare_soils)), "status": "KEEP",
     "planned_action": "retain; selection/variance filters decide inside folds"},
    {"check": "Class imbalance", "result": round(float(raw_counts.max() / raw_counts.min()), 1), "status": "HANDLE LATER",
     "planned_action": "class_weight + Macro-F1 inside model notebooks; never resample before the split"},
])
display(quality_findings)
'''))

# ------------------------------------------------------------------------------------------------
cells.append(md("""
## 6. Data Cleaning

The raw source stays **immutable**; all repairs are applied to a working copy and every step is logged (rows before/after, cells changed, rationale). Decisions:

* **Repair:** non-finite → NaN; rows with a missing/invalid target are dropped; missing predictors are median-imputed; rows violating the documented ranges are dropped; exact duplicates are dropped.
* **Keep:** statistical outliers and rare indicator columns — they are genuine observations, tree/linear models are handled by scalers and selectors fitted inside folds, and removing them would bias the class distribution.
* **Do not touch:** class balance — resampling before the split would leak information.
"""))

cells.append(code(r'''
clean_df = raw_df.copy()
feature_columns = [c for c in clean_df.columns if c != TARGET]
cleaning_log = []

def log_step(step, rows_before, rows_after, cells_changed, rationale):
    cleaning_log.append({"step": step, "rows_before": rows_before, "rows_after": rows_after,
                         "rows_removed": rows_before - rows_after, "cells_changed": cells_changed, "rationale": rationale})

# 1) non-finite -> NaN
n = len(clean_df)
inf_total = 0
for col in feature_columns:
    mask = np.isinf(clean_df[col].to_numpy(dtype=float))
    if mask.any():
        inf_total += int(mask.sum()); clean_df.loc[mask, col] = np.nan
log_step("non-finite values -> NaN", n, len(clean_df), inf_total, "inf is not a valid measurement")

# 2) missing / invalid target
n = len(clean_df)
clean_df = clean_df[clean_df[TARGET].notna() & clean_df[TARGET].isin(list(CLASS_NAMES))].copy()
log_step("drop rows with missing/invalid target", n, len(clean_df), 0, "unlabelled rows cannot be evaluated")

# 3) median imputation of missing predictors (no-op for this dataset; kept so the notebook is robust to refreshed data)
n = len(clean_df)
missing_before = int(clean_df[feature_columns].isna().sum().sum())
for col in feature_columns:
    if clean_df[col].isna().any():
        clean_df[col] = clean_df[col].fillna(clean_df[col].median())
log_step("median-impute missing predictors", n, len(clean_df), missing_before, "global median of a label-free column")

# 4) documented value ranges
n = len(clean_df)
valid = pd.Series(True, index=clean_df.index)
for col, (_, _, _, (lo, hi)) in NUMERIC_META.items():
    if lo is not None: valid &= clean_df[col] >= lo
    if hi is not None: valid &= clean_df[col] <= hi
valid &= clean_df[BINARY_COLS].isin([0, 1]).all(axis=1)
clean_df = clean_df[valid].copy()
log_step("drop rows violating documented ranges / non-binary flags", n, len(clean_df), 0, "physically impossible values")

# 5) exact duplicates
n = len(clean_df)
clean_df = clean_df.drop_duplicates().reset_index(drop=True)
log_step("drop exact duplicate rows", n, len(clean_df), 0, "duplicates inflate CV scores (leak across folds)")

cleaning_log = pd.DataFrame(cleaning_log)
display(cleaning_log)
print(f"Rows: {len(raw_df):,} -> {len(clean_df):,}  (removed {len(raw_df) - len(clean_df):,})")

assert clean_df.isna().sum().sum() == 0
assert all(np.isfinite(clean_df[c].to_numpy(dtype=float)).all() for c in feature_columns)
assert clean_df[TARGET].isin(list(CLASS_NAMES)).all()
assert not clean_df.duplicated().any()
'''))

# ------------------------------------------------------------------------------------------------
cells.append(md("""
## 7. Data Preprocessing

Global preprocessing is deliberately **minimal and label-free**: type enforcement, a fixed column order and schema validation. The decision table below records what is *intentionally deferred* to the model pipelines and why — this is what keeps cross-validation scores honest.
"""))

cells.append(code(r'''
# Type enforcement + fixed column order (features first, target last)
clean_df = clean_df[feature_columns + [TARGET]].copy()
for col in feature_columns:
    clean_df[col] = pd.to_numeric(clean_df[col], errors="raise")
clean_df[TARGET] = clean_df[TARGET].astype("int8")

# Schema validation
assert all(set(clean_df[c].unique()) <= {0, 1} for c in BINARY_COLS)
assert (clean_df[WILD_COLS].sum(axis=1) == 1).all() and (clean_df[SOIL_COLS].sum(axis=1) == 1).all()
assert list(clean_df.columns) == list(raw_df.columns)
print("Prepared schema:", len(feature_columns), "predictors + target |", clean_df.shape[0], "rows")

preprocessing_decisions = pd.DataFrame([
    {"transformation": "Scaling / standardisation", "applied_here": "No",
     "where": "StandardScaler / MinMaxScaler inside each Pipeline", "reason": "statistics must come from training folds only; trees and NB variants need different scalers"},
    {"transformation": "Skew handling (log / power)", "applied_here": "No",
     "where": "optional per-model step", "reason": "tree models are invariant; linear/SVM/KNN use scaling; keeps original units interpretable"},
    {"transformation": "Encoding of categoricals", "applied_here": "Already one-hot",
     "where": "-", "reason": "wilderness area and soil type arrive as 0/1 indicators"},
    {"transformation": "Feature engineering", "applied_here": "No",
     "where": "ForestFeatureEngineer in model pipelines", "reason": "deterministic but model-specific; keeps the shared artifact identical to the source schema"},
    {"transformation": "Feature selection / PCA", "applied_here": "No",
     "where": "SelectKBest / VarianceThreshold / PCA inside folds", "reason": "supervised selection on all rows would leak labels"},
    {"transformation": "Class imbalance handling", "applied_here": "No",
     "where": "class_weight + Macro-F1 in model notebooks", "reason": "resampling before the split contaminates validation/test"},
    {"transformation": "Train/validation/test split", "applied_here": "No",
     "where": "each model notebook (stratified, random_state=42)", "reason": "each notebook owns its protocol; test slice untouched until selection ends"},
])
display(preprocessing_decisions)

# Demonstration only (NOT saved): effect of standardisation on very differently scaled features
demo = clean_df.sample(20_000, random_state=RANDOM_STATE)[["Elevation", "Horizontal_Distance_To_Roadways", "Slope"]]
demo_scaled = pd.DataFrame(StandardScaler().fit_transform(demo), columns=demo.columns)
fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))
demo.plot(kind="box", ax=axes[0], title="Original units (why scaling is needed)")
demo_scaled.plot(kind="box", ax=axes[1], title="After StandardScaler (demo only, not stored)")
plt.tight_layout(); plt.show()
'''))

# ------------------------------------------------------------------------------------------------
cells.append(md("""
## 8. EDA for Preprocessed Data

Verify the prepared table before export: raw-vs-processed comparison, class distribution, multicollinearity (correlation + VIF) and a first look at which features carry signal (ANOVA F-score and mutual information on a fixed sample — exploratory only, **not** used to select features globally).
"""))

cells.append(code(r'''
# 8.1 Raw vs processed
comparison = pd.DataFrame({
    "raw": [len(raw_df), raw_df.shape[1], int(raw_df.isna().sum().sum()), int(raw_df.duplicated().sum())],
    "processed": [len(clean_df), clean_df.shape[1], int(clean_df.isna().sum().sum()), int(clean_df.duplicated().sum())],
}, index=["rows", "columns", "missing_cells", "duplicate_rows"])
display(comparison)
if len(clean_df) == len(raw_df):
    max_abs_diff = float(np.abs(clean_df[feature_columns].to_numpy() - raw_df[feature_columns].to_numpy()).max())
    print("Feature values identical to raw source:", max_abs_diff == 0.0, "(max abs diff =", max_abs_diff, ")")

display(clean_df[CONT].describe().T)

# 8.2 Class distribution, raw vs processed
proc_counts = clean_df[TARGET].value_counts().sort_index()
class_compare = pd.DataFrame({"class_name": [CLASS_NAMES[i] for i in proc_counts.index],
                              "raw_share_pct": (100 * raw_counts / raw_counts.sum()).round(3),
                              "processed_rows": proc_counts,
                              "processed_share_pct": (100 * proc_counts / proc_counts.sum()).round(3)})
display(class_compare)
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
class_compare["processed_share_pct"].plot(kind="bar", ax=axes[0], title="Processed target distribution (%)")
sns.boxplot(data=clean_df.sample(PLOT_ROWS, random_state=RANDOM_STATE), x=TARGET, y="Elevation", ax=axes[1],
            showfliers=False, palette="viridis")
axes[1].set_title("Elevation by Cover_Type (processed)")
plt.tight_layout(); plt.show()
'''))

cells.append(code(r'''
# 8.3 Multicollinearity among continuous predictors
corr_proc = clean_df[CONT].corr()
plt.figure(figsize=(9, 7))
sns.heatmap(corr_proc, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
plt.title("Processed data - correlation of continuous predictors"); plt.tight_layout(); plt.show()

pairs = (corr_proc.where(np.triu(np.ones(corr_proc.shape, dtype=bool), k=1)).stack()
         .rename("correlation").reset_index().rename(columns={"level_0": "feature_a", "level_1": "feature_b"}))
high_pairs = pairs[pairs["correlation"].abs() >= 0.5].sort_values("correlation", key=np.abs, ascending=False)
print("Feature pairs with |r| >= 0.5 (candidates for redundancy):")
display(high_pairs)

# VIF from the inverse correlation matrix (standardised-variable definition)
vif = pd.Series(np.diag(np.linalg.inv(corr_proc.to_numpy())), index=CONT, name="VIF").sort_values(ascending=False)
display(vif.round(2).to_frame())
print("VIF > 10 indicates strong multicollinearity - relevant for linear/logistic models:", list(vif[vif > 10].index))

# 8.4 Exploratory signal strength (fixed sample, exploratory only)
signal_sample = clean_df.sample(15_000, random_state=RANDOM_STATE)
X_signal, y_signal = signal_sample[feature_columns], signal_sample[TARGET]
f_scores, _ = f_classif(X_signal, y_signal)
mi_scores = mutual_info_classif(X_signal, y_signal, discrete_features=np.array([c in BINARY_COLS for c in feature_columns]),
                                random_state=RANDOM_STATE)
signal_table = pd.DataFrame({"anova_f": np.nan_to_num(f_scores), "mutual_information": mi_scores},
                            index=feature_columns).sort_values("mutual_information", ascending=False)
display(signal_table.head(15))
signal_table.head(15)["mutual_information"][::-1].plot(kind="barh", figsize=(8, 5), title="Top-15 features by mutual information with Cover_Type")
plt.tight_layout(); plt.show()
'''))

# ------------------------------------------------------------------------------------------------
cells.append(md("""
## 9. Save the shared Preprocessed Data

Every algorithm notebook reads this artifact. Besides the Parquet table, the notebook exports a **manifest** (schema, class names, cleaning summary, library versions, SHA-256 checksum), the **data dictionary** and a **quality report**, then reloads the Parquet file and verifies it matches the in-memory table exactly.
"""))

cells.append(code(r'''
output_path = PROCESSED_DIR / "covertype_preprocessed.parquet"
clean_df.to_parquet(output_path, index=False, compression="snappy")

dictionary_path = PROCESSED_DIR / "covertype_data_dictionary.csv"
data_dictionary.to_csv(dictionary_path, index=False)

def to_builtin(obj):
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, (np.bool_,)): return bool(obj)
    if isinstance(obj, (pd.Series, pd.DataFrame)): return obj.to_dict()
    return str(obj)

quality_report = {
    "raw_audit": audit_summary,
    "findings": quality_findings.to_dict(orient="records"),
    "out_of_range": range_report.to_dict(orient="records"),
    "outliers_reported_not_removed": outlier_report.to_dict(orient="index"),
    "cleaning_log": cleaning_log.to_dict(orient="records"),
    "class_distribution": class_compare.to_dict(orient="index"),
}
quality_path = PROCESSED_DIR / "covertype_quality_report.json"
quality_path.write_text(json.dumps(quality_report, indent=2, default=to_builtin), encoding="utf-8")

manifest = {
    "dataset": "UCI Forest CoverType",
    "file": "data/processed/covertype_preprocessed.parquet",
    "rows": int(len(clean_df)), "columns": int(clean_df.shape[1]),
    "predictor_columns": feature_columns,
    "target_column": TARGET,
    "target_classes": sorted(int(x) for x in clean_df[TARGET].unique()),
    "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
    "feature_groups": {
        "continuous": CONT, "wilderness_area": WILD_COLS, "soil_type": SOIL_COLS,
    },
    "random_state": RANDOM_STATE,
    "format": "parquet",
    "sha256": sha256_file(output_path),
    "raw_snapshot": provenance["raw_snapshot"],
    "raw_snapshot_sha256": provenance["raw_snapshot_sha256"],
    "rows_removed_by_cleaning": int(len(raw_df) - len(clean_df)),
    "data_dictionary_file": "data/processed/covertype_data_dictionary.csv",
    "quality_report_file": "data/processed/covertype_quality_report.json",
    "library_versions": {"python": platform.python_version(), "pandas": pd.__version__,
                         "numpy": np.__version__, "scikit-learn": sklearn.__version__},
    "note": "No global scaling, PCA or target-derived features; transformations belong inside model training folds.",
}
(PROCESSED_DIR / "covertype_manifest.json").write_text(json.dumps(manifest, indent=2, default=to_builtin), encoding="utf-8")

# Reload and verify the artifact
reloaded = pd.read_parquet(output_path)
assert reloaded.shape == clean_df.shape and list(reloaded.columns) == list(clean_df.columns)
pd.testing.assert_frame_equal(reloaded, clean_df, check_dtype=True)
assert sha256_file(output_path) == manifest["sha256"]
print("Saved:", output_path, "| MB:", round(output_path.stat().st_size / 1024 ** 2, 2))
print("Also saved:", dictionary_path.name, "|", quality_path.name, "| covertype_manifest.json")

readiness = pd.DataFrame([
    {"check": "no missing / non-finite values", "passed": bool(clean_df.isna().sum().sum() == 0)},
    {"check": "no duplicate rows", "passed": bool(not clean_df.duplicated().any())},
    {"check": "all 54 predictors + target present", "passed": bool(clean_df.shape[1] == 55)},
    {"check": "binary indicators valid, one-hot groups consistent", "passed": bool((clean_df[WILD_COLS].sum(axis=1) == 1).all() and (clean_df[SOIL_COLS].sum(axis=1) == 1).all())},
    {"check": "all 7 classes present", "passed": bool(clean_df[TARGET].nunique() == 7)},
    {"check": "parquet reload identical to in-memory table", "passed": True},
    {"check": "no scaling / PCA / target-derived columns (leakage-safe)", "passed": bool(list(clean_df.columns) == list(raw_df.columns))},
])
display(readiness)
assert readiness["passed"].all()
'''))

cells.append(md("""
## Handoff Contract

| Artifact | Purpose |
|---|---|
| `data/processed/covertype_preprocessed.parquet` | The table every model notebook loads (54 predictors + `Cover_Type`) |
| `data/processed/covertype_manifest.json` | Schema, class names, feature groups, checksum, versions |
| `data/processed/covertype_data_dictionary.csv` | Column documentation |
| `data/processed/covertype_quality_report.json` | Audit findings, cleaning log, outlier report |
| `data/raw/covertype_raw.parquet` | Immutable raw snapshot for audit |

* **Targets:** `Cover_Type` (classification), `Elevation` (regression, excluded from classification/clustering inputs), none for clustering.
* **Model notebooks must** split first, then fit scalers / feature engineering / selection / PCA / class weights on training folds only.
* **Imbalance:** the class distribution is intentionally preserved; handle it with `class_weight` and Macro-F1, never by resampling before the split.
* **Next:** run `02_Linear_Regression.ipynb` … `08_KMeans.ipynb`, then `09_Model_Comparison.ipynb`.
"""))

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}
path = NB / "01_Data_Preparation.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("Wrote", path.name, len(cells), "cells")
