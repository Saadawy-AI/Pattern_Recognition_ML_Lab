import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
NB=ROOT/"notebooks"

PHASES = [
("Problem Definition","Define the learning objective, target, prediction unit, success metric and constraints. This project uses the UCI Covertype records; supervised notebooks use Cover_Type except Linear Regression, which predicts Elevation. K-Means is unsupervised."),
("Data Collection","Load the canonical UCI Covertype dataset through scikit-learn. Record the source, retrieval method, row count, schema and reproducibility settings. The dataset is cached by scikit-learn after the first download."),
("Data Integration","The source is a single tabular dataset, so no multi-source join is required. If additional sources are introduced, define stable keys, grain, join cardinality and provenance before merging; never silently duplicate observations."),
("Data Understanding","Review dimensions, column names, dtypes, target definition, feature groups and class counts. Confirm the expected 54 predictors plus target are present."),
("Exploratory Data Analysis (EDA)","Inspect missingness, duplicates, distributions, target imbalance, feature ranges and pairwise relationships. Use sampled plots for large data to keep memory bounded."),
("Data Quality Assessment","Check nulls, infinities, duplicate rows, constant columns, impossible ranges and target validity. Keep a recorded quality summary rather than silently dropping records."),
("Data Cleaning","Apply only justified deterministic cleaning. This dataset is expected to be numeric and complete; report any unexpected null/non-finite values and fail loudly until a documented policy is chosen."),
("Data Preprocessing","Place learned transforms inside sklearn Pipelines so every CV fold fits its own scaler/selector. Do not scale the full dataset before splitting. K-Means scales from training rows only."),
("Data Splitting","Use a reproducible train/validation/test design. Classification uses stratification; regression uses a random split. Validation chooses the family; the untouched test split is used once for final reporting."),
("Feature Engineering","Add only domain-justified transformations. The current benchmark retains the original predictors; optional feature engineering should be evaluated against this baseline and recorded separately."),
("Feature Extraction","Use the original numeric predictors as the primary representation. SelectKBest and PCA options, where configured, are fitted inside the pipeline; K-Means PCA is for visualisation only."),
("Feature Selection","Compare passthrough with SelectKBest where supported. Feature selection is part of the pipeline and is therefore repeated within each CV fold, avoiding selection leakage."),
("Dimensionality Reduction","Compare original features with PCA where configured. PCA is fit inside the model pipeline for supervised comparisons; the K-Means display projection does not feed the clusterer."),
("Handling Imbalanced Data","Report per-class support, macro precision/recall/F1 and class-wise recall. Compare class_weight where supported. Do not apply SMOTE blindly to mixed binary/continuous terrain features; any resampling must occur inside an imbalanced-learn pipeline."),
("Baseline Modeling","Establish a simple reference: DummyClassifier/DummyRegressor and a simple default estimator. Compare tuned models against this baseline, not accuracy alone."),
("Model Selection","Compare distinct estimator families and choose using validation Macro-F1 for classification or RMSE for regression. For clustering, use validation silhouette and report internal metrics."),
("Model Training","Fit each candidate using the training partition only. Record fit duration, sample cap, random seed, estimator family and selected hyperparameters."),
("Cross-Validation","Use stratified five-fold CV for classification and five-fold CV for regression when computationally feasible. K-Means is unsupervised and uses repeated holdout validation rather than supervised CV."),
("Hyperparameter Optimization","Run RandomizedSearchCV separately for each supervised estimator family with multiple sampled parameter combinations. Export every CV trial and the best result per family. K-Means searches cluster count, initialisation and implementation parameters."),
("Model Evaluation","Evaluate the selected estimator on the untouched test set. Report task-appropriate metrics, confusion matrix/class report and ROC/PR where available; regression reports MAE/MSE/RMSE/R²."),
("Model Validation & Robustness","Inspect train/CV/validation/test agreement, class-wise errors, permutation importance and sensitivity to sample size/seed. For clustering, compare independent seeds with ARI and inspect silhouette stability."),
("Model Saving & Serialization","Save the complete fitted preprocessing-plus-estimator pipeline with joblib, feature schema, selected family, parameters and class labels. Save metrics, variant comparison, CV trials and predictions separately."),
("Model Deployment","Provide a reproducible inference contract: load the bundle, validate input columns and order, then call predict (and predict_proba when available). The dashboard consumes the canonical model bundle."),
("Model Monitoring","Track prediction volume, latency, missing/invalid inputs, class distribution and feature drift over time. Recompute quality and performance metrics when ground truth becomes available; define retraining thresholds before production.")
]

def md(s):
    return {"cell_type":"markdown","metadata":{},"source":s.splitlines(True)}
def code(s):
    return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":s.splitlines(True)}

for path in sorted(NB.glob("0[1-7]_*.ipynb")):
    nb=json.loads(path.read_text(encoding="utf-8"))
    title="".join(nb["cells"][0].get("source",[]))
    if any(c.get("cell_type")=="markdown" and "End-to-End Machine Learning Lifecycle" in "".join(c.get("source",[])) for c in nb["cells"]): 
        print(path.name,"lifecycle already present; skipping")
        continue
    is_kmeans="KMeans" in path.name or "K-Means" in title
    is_reg="Linear_Regression" in path.name
    task="clustering" if is_kmeans else ("regression" if is_reg else "classification")
    sections=[md("# End-to-End Machine Learning Lifecycle\n\nThis section maps the complete project workflow to a reproducible, executable checklist. The detailed experiment cells above remain the authoritative model-search and evaluation implementation.")]
    for i,(name,desc) in enumerate(PHASES,1):
        sections.append(md(f"## {i:02d}. {name}\n\n{desc}"))
        if name=="Data Understanding":
            sections.append(code("""print("Shape:", df.shape)\ndisplay(df.dtypes.astype(str).value_counts().rename("column_count").to_frame())\ndisplay(df.describe(include="all").T.head(60))\n"""))
        elif name=="Exploratory Data Analysis (EDA)":
            sections.append(code("""display(df.isna().sum().sort_values(ascending=False).head(15).to_frame("missing"))\ndisplay(df.nunique().sort_values().head(15).to_frame("unique_values"))\nif "Cover_Type" in df:\n    ax=df["Cover_Type"].value_counts().sort_index().plot(kind="bar",title="Cover_Type distribution")\n    ax.set_xlabel("Cover_Type"); ax.set_ylabel("Rows"); plt.tight_layout(); plt.show()\n"""))
        elif name=="Data Quality Assessment":
            sections.append(code("""quality = pd.Series({\n    "rows":len(df), "columns":df.shape[1], "duplicate_rows":int(df.duplicated().sum()),\n    "missing_cells":int(df.isna().sum().sum()),\n    "non_finite_numeric":int((~np.isfinite(df.select_dtypes(include=[np.number])).to_numpy()).sum()),\n})\ndisplay(quality.to_frame("value"))\n"""))
        elif name=="Data Cleaning":
            sections.append(code("""# Audit-first cleaning: preserve source records and stop on unexpected data defects.\nassert df.columns.is_unique, "Duplicate column names detected."\nassert df.select_dtypes(exclude=[np.number]).empty, "Unexpected non-numeric columns need an explicit encoding policy."\nassert df.isna().sum().sum()==0, "Unexpected missing values: define and document an imputation policy."\nassert np.isfinite(df.select_dtypes(include=[np.number]).to_numpy()).all(), "Non-finite numeric values detected."\n"""))
        elif name=="Feature Engineering":
            sections.append(code("""# Baseline uses the original feature schema. Add candidate engineered columns here,\n# then compare them using identical splits and CV folds; do not use target-derived features.\nENGINEERED_FEATURES = []\nprint("No additional engineered features in the canonical baseline.")\n"""))
        elif name=="Feature Extraction":
            sections.append(code("""FEATURE_SCHEMA = [c for c in df.columns if c not in {"Cover_Type","Elevation"}]\nprint("Input feature count:",len(FEATURE_SCHEMA))\nprint(FEATURE_SCHEMA)\n"""))
        elif name=="Feature Selection":
            sections.append(code("""# SelectKBest is included in applicable model pipelines; this summary is descriptive only.\nif "Cover_Type" in df:\n    display(df.drop(columns=["Cover_Type","Elevation"],errors="ignore").corr().abs().mean().sort_values(ascending=False).head(15).to_frame("mean_abs_correlation"))\n"""))
        elif name=="Dimensionality Reduction":
            sections.append(code("""# PCA is never fit on the complete dataset for supervised training.\n# Pipeline candidates fit PCA within each training fold; K-Means uses PCA only for plots.\nprint("Dimensionality reduction is evaluated inside model pipelines where configured.")\n"""))
        elif name=="Handling Imbalanced Data" and task=="classification":
            sections.append(code("""display(y_train.value_counts(normalize=True).sort_index().rename("train_fraction").to_frame())\nprint("Macro-F1 and per-class recall are the primary imbalance-aware diagnostics.")\n"""))
        elif name=="Baseline Modeling":
            if task=="classification":
                sections.append(code("""from sklearn.dummy import DummyClassifier\n_baseline=DummyClassifier(strategy="most_frequent")\n_baseline.fit(X_train,y_train)\nprint("Majority baseline accuracy:",_baseline.score(X_validation,y_validation))\n"""))
            elif task=="regression":
                sections.append(code("""from sklearn.dummy import DummyRegressor\nfrom sklearn.metrics import mean_squared_error\n_baseline=DummyRegressor(strategy="mean")\n_baseline.fit(X_train,y_train)\nprint("Mean baseline RMSE:",mean_squared_error(y_validation,_baseline.predict(X_validation))**0.5)\n"""))
            else:
                sections.append(code("""from sklearn.cluster import KMeans as _BaselineKMeans\n_baseline= _BaselineKMeans(n_clusters=7,n_init=5,random_state=RANDOM_STATE).fit(X_train_scaled)\nprint("Baseline KMeans inertia:",_baseline.inertia_)\n"""))
        elif name=="Cross-Validation" and task!="clustering":
            sections.append(code("""print(f"Configured CV folds: {CV_SPLITS}; full mode uses 5 folds.")\nprint("Every estimator family is searched independently; see *_cv_trials.csv.")\n"""))
        elif name=="Hyperparameter Optimization":
            sections.append(code("""print("Search draws per estimator family:",SEARCH_ITERATIONS)\nprint("Inspect the CV-trials export for every sampled parameter combination.")\n"""))
        elif name=="Model Evaluation":
            sections.append(code("""print("Final held-out metrics are generated in the model evaluation section above.")\n"""))
        elif name=="Model Saving & Serialization":
            sections.append(code("""print("Artifact root:",ARTIFACT_DIR if "ARTIFACT_DIR" in globals() else ARTIFACT_ROOT)\nprint("Model bundles preserve fitted preprocessing and the ordered feature schema.")\n"""))
        elif name=="Model Deployment":
            sections.append(code("""# Minimal inference contract example; use the saved selected bundle after training.\nprint("Deployment contract: ordered feature columns -> fitted pipeline -> prediction.")\n"""))
        elif name=="Model Monitoring":
            sections.append(code("""MONITORING_CHECKLIST = ["input_schema_errors","missing_or_non_finite_inputs",\n    "prediction_volume","prediction_latency","feature_drift","prediction_distribution",\n    "delayed_ground_truth_performance"]\nprint("Production monitoring signals:",MONITORING_CHECKLIST)\n"""))
    # Append full lifecycle section; existing detailed experiments are retained untouched.
    nb["cells"].extend(sections)
    nb["metadata"].setdefault("kernelspec",{"display_name":"Python 3","language":"python","name":"python3"})
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding="utf-8")
    print(path.name,"cells",len(nb["cells"]),"phases",len(PHASES))
print("Lifecycle sections added to all seven algorithm notebooks.")
