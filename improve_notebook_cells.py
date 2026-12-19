from pathlib import Path
import nbformat

ROOT=Path(__file__).resolve().parent
for p in [ROOT/"notebooks"/name for name in ["01_Linear_Regression.ipynb","02_Logistic_Regression.ipynb","03_SVM.ipynb","04_KNN.ipynb","05_Naive_Bayes.ipynb","06_Decision_Tree.ipynb","07_KMeans.ipynb"]]:
    nb=nbformat.read(p,as_version=4)
    # Compact lifecycle guide into one readable table, rather than 24 repeated standalone cells.
    nb.cells=[c for c in nb.cells if not (
        c.cell_type=="markdown" and (
            c.source.startswith("## End-to-End ML Lifecycle") or
            any(c.source.startswith(f"## {i:02d}.") for i in range(1,25))
        )
    )]
    title=nb.cells[0]
    phases=[
    ("Problem Definition","Target, task, success metric and constraints are stated in the experiment introduction."),
    ("Data Collection","Load the canonical data/processed/covertype_preprocessed.parquet artifact created by notebook 01."),
    ("Data Integration","Single-source benchmark; no artificial joins are needed."),
    ("Data Understanding","Shape, schema, data types, feature groups and target distribution are inspected."),
    ("Exploratory Data Analysis (EDA)","Target balance, numeric summaries, missingness and selected distributions are inspected."),
    ("Data Quality Assessment","Nulls, non-finite values, duplicate records and constant columns are audited."),
    ("Data Cleaning","No unsupported row deletion; unexpected defects fail with an explicit diagnostic."),
    ("Data Preprocessing","Learned transforms are fitted inside sklearn Pipelines and CV folds."),
    ("Data Splitting","Reproducible train/validation/test split; stratification for classification."),
    ("Feature Engineering","Original benchmark features are the baseline; no target-derived feature is introduced."),
    ("Feature Extraction","Original predictors are used; any optional representation is learned on training data."),
    ("Feature Selection","SelectKBest is searched inside applicable model pipelines."),
    ("Dimensionality Reduction","PCA is searched only where supported; K-Means PCA is visual-only."),
    ("Handling Imbalanced Data","Macro metrics, per-class recall and supported class weights address imbalance."),
    ("Baseline Modeling","Dummy baseline is measured before candidate family comparison."),
    ("Model Selection","Validation score selects among separately tuned estimator families."),
    ("Model Training","Candidates fit on training rows; compute caps and timing are recorded."),
    ("Cross-Validation","Five-fold supervised CV in full mode; holdout/stability evaluation for K-Means."),
    ("Hyperparameter Optimization","Multiple randomized parameter configurations are searched per estimator family."),
    ("Model Evaluation","Untouched test set reports task-specific metrics and diagnostic plots."),
    ("Model Validation & Robustness","CV/validation/test agreement, errors, importance and seed stability are inspected."),
    ("Model Saving & Serialization","Fitted pipeline, schema, parameters, metrics, trials and predictions are exported."),
    ("Model Deployment","Saved model bundle is compatible with the dashboard inference contract."),
    ("Model Monitoring","Production checklist covers schema, latency, drift, prediction distribution and delayed labels.")
    ]
    table="| Stage | How this notebook addresses it |\n|---|---|\n"+"\n".join(f"| **{a}** | {b} |" for a,b in phases)
    lifecycle=nbformat.v4.new_markdown_cell("## End-to-End ML Lifecycle\n\n"+table)
    nb.cells=[title,lifecycle]+nb.cells[1:]
    # Remove package-install magics from per-algorithm notebooks; dependencies belong in the master setup.
    for c in nb.cells:
        if c.cell_type=="code":
            c.source="\n".join(line for line in c.source.splitlines() if not line.strip().startswith("%pip"))
            c.execution_count=None
            c.outputs=[]
    # Add an executable quality audit and focused EDA after dataset loading.
    setup_i=next((i for i,c in enumerate(nb.cells) if c.cell_type=="code" and ("df = fetch_covtype(as_frame=True).frame.copy()" in c.source or "df = pd.read_parquet(processed_path)" in c.source or "# Data collection: sample deterministically" in c.source)), None)
    if setup_i is None: raise RuntimeError(f"Could not locate data collection cell in {p.name}")
    audit_present=any(c.cell_type=="code" and "Data quality audit:" in c.source for c in nb.cells)
    audit=nbformat.v4.new_code_cell('''# Data quality audit: report issues before any cleaning or model fitting.
numeric = df.select_dtypes(include=[np.number])
quality_report = pd.Series({
    "rows": len(df),
    "columns": df.shape[1],
    "missing_cells": int(df.isna().sum().sum()),
    "duplicate_rows": int(df.duplicated().sum()),
    "non_finite_numeric_values": int((~np.isfinite(numeric.to_numpy())).sum()),
    "constant_columns": int((df.nunique(dropna=False) <= 1).sum()),
})
display(quality_report.rename("value").to_frame())
assert df.columns.is_unique, "Duplicate column names detected."
assert quality_report["missing_cells"] == 0, "Unexpected missing values; define a documented cleaning policy."
assert quality_report["non_finite_numeric_values"] == 0, "Non-finite numeric values detected."
''')
    eda=nbformat.v4.new_code_cell('''# Compact EDA: class balance (classification/clustering) and numeric feature ranges.
display(df.describe().T[["mean", "std", "min", "50%", "max"]].head(20))
if "Cover_Type" in df.columns:
    class_counts = df["Cover_Type"].value_counts().sort_index()
    display(class_counts.rename("observations").to_frame())
    ax = class_counts.plot(kind="bar", title="Cover_Type distribution")
    ax.set_xlabel("Cover_Type")
    ax.set_ylabel("Observations")
    plt.tight_layout()
    plt.show()
''')
    if not audit_present:
        nb.cells[setup_i+1:setup_i+1]=[audit,eda]
    # Insert a real task-appropriate dummy baseline after the split and before tuning.
    split_i=next(i for i,c in enumerate(nb.cells) if c.cell_type=="code" and ("X_train, X_temporary" in c.source or "X_train, X_validation" in c.source))
    if "07_KMeans" in p.name:
        baseline=nbformat.v4.new_code_cell('''# Unsupervised baseline: fixed k=7 K-Means, scored on the held-out validation sample.
from sklearn.cluster import KMeans as BaselineKMeans
baseline_kmeans = BaselineKMeans(n_clusters=7, n_init=5, random_state=RANDOM_STATE)
baseline_kmeans.fit(X_train_scaled)
baseline_labels = baseline_kmeans.predict(X_validation_score)
baseline_silhouette = silhouette_score(X_validation_score, baseline_labels)
print(f"Baseline K-Means validation silhouette: {baseline_silhouette:.4f}")
''')
    elif "01_Linear_Regression" in p.name:
        baseline=nbformat.v4.new_code_cell('''# Regression baseline: predict the training-target mean for every validation row.
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error
baseline_model = DummyRegressor(strategy="mean")
baseline_model.fit(X_train, y_train)
baseline_rmse = mean_squared_error(y_validation, baseline_model.predict(X_validation)) ** 0.5
print(f"DummyRegressor validation RMSE: {baseline_rmse:.3f}")
''')
    else:
        baseline=nbformat.v4.new_code_cell('''# Imbalance-aware baseline: majority-class prediction on the validation partition.
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, accuracy_score
baseline_model = DummyClassifier(strategy="most_frequent")
baseline_model.fit(X_train, y_train)
baseline_prediction = baseline_model.predict(X_validation)
print(f"DummyClassifier validation accuracy: {accuracy_score(y_validation, baseline_prediction):.4f}")
print(f"DummyClassifier validation macro-F1: {f1_score(y_validation, baseline_prediction, average='macro'):.4f}")
''')
    baseline_present=any(c.cell_type=="code" and ("baseline_model = Dummy" in c.source or "baseline_kmeans =" in c.source) for c in nb.cells)
    if not baseline_present:
        nb.cells.insert(split_i+1,baseline)
    nbformat.validate(nb)
    nbformat.write(nb,p)
    print(p.name, "cells",len(nb.cells))
