from __future__ import annotations
import json, re, uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parent
NB=ROOT/"notebooks"
def md(s): return {"cell_type":"markdown","metadata":{},"source":s.splitlines(True)}
def code(s): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":s.splitlines(True)}
def save(name,cells):
 p=NB/name
 p.write_text(json.dumps({"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"}},"nbformat":4,"nbformat_minor":5},ensure_ascii=False,indent=1),encoding="utf-8")
 print("Wrote",p.name,len(cells),"cells")

mapping=[
("01_Linear_Regression.ipynb","02_Linear_Regression.ipynb","02 —"),
("02_Logistic_Regression.ipynb","03_Logistic_Regression.ipynb","03 —"),
("03_SVM.ipynb","04_SVM.ipynb","04 —"),
("04_KNN.ipynb","05_KNN.ipynb","05 —"),
("05_Naive_Bayes.ipynb","06_Naive_Bayes.ipynb","06 —"),
("06_Decision_Tree.ipynb","07_Decision_Tree.ipynb","07 —"),
("07_KMeans.ipynb","08_KMeans.ipynb","08 —"),
]
for old,new,prefix in mapping:
 src=NB/old
 if not src.exists(): raise FileNotFoundError(src)
 n=json.loads(src.read_text(encoding="utf-8"))
 for c in n["cells"]:
  if c["cell_type"]=="markdown":
   t="".join(c.get("source",[])); t=re.sub(r"^#\s*0[1-7]\s*[—-]","# "+prefix,t,count=1); c["source"]=t.splitlines(True)
  if c["cell_type"]=="code":
   t="".join(c.get("source",[])).replace("from sklearn.datasets import fetch_covtype\n","")
   if new=="08_KMeans.ipynb" and "# Data collection: sample deterministically" in t:
    t='''# Load the canonical preprocessed dataset created by 01_Data_Preparation.ipynb.
PROJECT_ROOT = Path.cwd()
while not (PROJECT_ROOT / "data" / "processed").is_dir() and PROJECT_ROOT != PROJECT_ROOT.parent:
    PROJECT_ROOT = PROJECT_ROOT.parent
processed_path = PROJECT_ROOT / "data" / "processed" / "covertype_preprocessed.parquet"
if not processed_path.is_file():
    raise FileNotFoundError("Run 01_Data_Preparation.ipynb first.")
shared_df = pd.read_parquet(processed_path)
source_rows = len(shared_df)
sample_rows = min(SAMPLE_ROWS, source_rows)
sample_indices = np.random.RandomState(RANDOM_STATE).choice(source_rows, size=sample_rows, replace=False)
df = shared_df.iloc[sample_indices].copy()
source_index = df.index
source_feature_names = [c for c in df.columns if c != "Cover_Type"]
X_collected = df.drop(columns=["Cover_Type", "Elevation"], errors="ignore").copy()
y_external = df["Cover_Type"].astype(int).copy()
print("Loaded shared preprocessed rows:", source_rows, "| clustering sample:", X_collected.shape)
display(df.head())'''
   else:
    anchor=t.find('print("CV folds:')
    start=t.find("if FAST_DEMO:",anchor)
    end_marker='print("Dataset shape:", df.shape)'
    end=t.find(end_marker,start) if start>=0 else -1
    if start >= 0 and end >= 0:
     end += len(end_marker)
     loader='''PROJECT_ROOT = Path.cwd()
while not (PROJECT_ROOT / "data" / "processed").is_dir() and PROJECT_ROOT != PROJECT_ROOT.parent:
    PROJECT_ROOT = PROJECT_ROOT.parent
processed_path = PROJECT_ROOT / "data" / "processed" / "covertype_preprocessed.parquet"
if not processed_path.is_file():
    raise FileNotFoundError("Run 01_Data_Preparation.ipynb first; shared preprocessed data is missing.")
df = pd.read_parquet(processed_path)
if FAST_DEMO:
    df = df.sample(n=min(20_000, len(df)), random_state=RANDOM_STATE).copy()
print("Loaded shared preprocessed dataset:", df.shape)'''
     t=t[:start]+loader+t[end:]
    else:
     t=t.replace("df = fetch_covtype(as_frame=True).frame.copy()",'''PROJECT_ROOT = Path.cwd()
while not (PROJECT_ROOT / "data" / "processed").is_dir() and PROJECT_ROOT != PROJECT_ROOT.parent:
    PROJECT_ROOT = PROJECT_ROOT.parent
processed_path = PROJECT_ROOT / "data" / "processed" / "covertype_preprocessed.parquet"
if not processed_path.is_file():
    raise FileNotFoundError("Run 01_Data_Preparation.ipynb first; shared preprocessed data is missing.")
df = pd.read_parquet(processed_path)
print("Loaded shared preprocessed dataset:", df.shape)''')
   c["source"]=t.splitlines(True)
 (NB/new).write_text(json.dumps(n,ensure_ascii=False,indent=1),encoding="utf-8")
 src.unlink()
old=NB/"08_EDA.ipynb"
if old.exists(): old.unlink()

prep_intro="""# 01 — Data Collection, Understanding, Cleaning & Preprocessing

Objective: establish one trusted, reproducible dataset for every algorithm notebook. This is the only notebook that downloads the raw UCI source. All model notebooks read the exact saved artifact.

Problem definition: explore cartographic forest-cell observations and prepare predictors plus Cover_Type for regression, classification and clustering. Keep the original 54 source columns intact; algorithm-specific feature engineering, scaling, feature selection and dimensionality reduction remain inside model notebooks to prevent leakage.
"""
prep_load=r'''import os, json, platform
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display
from sklearn.datasets import fetch_covtype

RANDOM_STATE=42
ROOT=Path.cwd()
while not (ROOT/"data").is_dir() and ROOT!=ROOT.parent: ROOT=ROOT.parent
if not (ROOT/"data").is_dir(): raise FileNotFoundError("Run from project root.")
RAW_DIR=ROOT/"data"/"raw"; PROCESSED_DIR=ROOT/"data"/"processed"; CACHE_DIR=ROOT/"data"/"cache"
for folder in (RAW_DIR,PROCESSED_DIR,CACHE_DIR): folder.mkdir(parents=True,exist_ok=True)
dataset=fetch_covtype(as_frame=True,data_home=CACHE_DIR)
raw_df=dataset.frame.copy()
print("Python:",platform.python_version(),"| Raw shape:",raw_df.shape)
display(raw_df.head())
'''
raw_eda=r'''# EDA for Raw Data
raw_df.info()
display(raw_df.describe(include="all").T)
print("Predictors:",raw_df.shape[1]-1,"| Target: Cover_Type")
display(raw_df["Cover_Type"].value_counts().sort_index().rename("count").to_frame())
fig,axes=plt.subplots(1,3,figsize=(16,4))
raw_df["Cover_Type"].value_counts().sort_index().plot(kind="bar",ax=axes[0],title="Raw target distribution")
raw_df["Elevation"].plot(kind="hist",bins=50,ax=axes[1],title="Raw elevation distribution")
raw_df["Slope"].plot(kind="hist",bins=40,ax=axes[2],title="Raw slope distribution")
plt.tight_layout(); plt.show()
'''
audit=r'''# Data quality audit: raw source
numeric=raw_df.select_dtypes(include=np.number).columns
quality=pd.DataFrame({"dtype":raw_df.dtypes.astype(str),"missing":raw_df.isna().sum(),
 "unique":raw_df.nunique(dropna=False),"min":raw_df.min(numeric_only=True).reindex(raw_df.columns),
 "max":raw_df.max(numeric_only=True).reindex(raw_df.columns)})
audit_summary={"rows":len(raw_df),"columns":raw_df.shape[1],
 "missing_cells":int(raw_df.isna().sum().sum()),"duplicate_rows":int(raw_df.duplicated().sum()),
 "non_finite_numeric":int((~np.isfinite(raw_df[numeric].to_numpy())).sum()),
 "constant_columns":int((raw_df.nunique(dropna=False)<=1).sum())}
display(pd.Series(audit_summary,name="value").to_frame()); display(quality)
'''
clean=r'''# Cleaning: keep source immutable and create a clean working copy.
clean_df=raw_df.copy().replace([np.inf,-np.inf],np.nan)
before=len(clean_df); target="Cover_Type"
clean_df=clean_df.dropna(subset=[target]).copy()
predictors=[c for c in clean_df.columns if c!=target]
missing_before=int(clean_df[predictors].isna().sum().sum())
for col in predictors:
 if clean_df[col].isna().any(): clean_df[col]=clean_df[col].fillna(clean_df[col].median())
clean_df=clean_df.drop_duplicates().reset_index(drop=True)
print("Rows removed:",before-len(clean_df),"| imputed predictor cells:",missing_before)
assert clean_df.isna().sum().sum()==0
assert np.isfinite(clean_df.select_dtypes(include=np.number).to_numpy()).all()
assert clean_df[target].isin(range(1,8)).all()
'''
preprocess=r'''# Preprocessing and schema contract.
# Preserve original feature units and binary indicators. Scaling, selection and PCA
# are fitted inside algorithm pipelines after splitting, never globally here.
feature_columns=[c for c in clean_df.columns if c!=target]
for col in feature_columns: clean_df[col]=pd.to_numeric(clean_df[col],errors="raise")
clean_df[target]=clean_df[target].astype("int8")
binary_cols=[c for c in feature_columns if c.startswith("Wilderness_Area") or c.startswith("Soil_Type")]
assert all(set(clean_df[c].unique()).issubset({0,1}) for c in binary_cols)
assert clean_df["Elevation"].between(0,5000).all()
assert clean_df["Aspect"].between(0,360).all()
assert clean_df["Slope"].between(0,90).all()
print("Prepared schema:",len(feature_columns),"predictors + target")
display(clean_df.head())
'''
prep_eda=r'''# EDA for Preprocessed Data
display(clean_df.describe().T)
fig,axes=plt.subplots(1,2,figsize=(13,4))
clean_df["Cover_Type"].value_counts().sort_index().plot(kind="bar",ax=axes[0],title="Preprocessed target distribution")
sns.boxplot(data=clean_df.sample(min(15000,len(clean_df)),random_state=42),x="Cover_Type",y="Elevation",ax=axes[1])
plt.tight_layout(); plt.show()
class_dist=clean_df["Cover_Type"].value_counts().sort_index().rename("rows").to_frame()
class_dist["share_pct"]=100*class_dist["rows"]/len(clean_df)
display(class_dist)
'''
save_processed=r'''# Save the canonical shared dataset and its manifest.
output_path=PROCESSED_DIR/"covertype_preprocessed.parquet"
clean_df.to_parquet(output_path,index=False,compression="snappy")
manifest={"dataset":"UCI Forest CoverType","file":"data/processed/covertype_preprocessed.parquet",
 "rows":int(len(clean_df)),"columns":int(clean_df.shape[1]),"predictor_columns":feature_columns,
 "target_column":target,"target_classes":sorted(int(x) for x in clean_df[target].unique()),
 "random_state":42,"format":"parquet",
 "note":"No global scaling, PCA or target-derived features; transformations belong inside model training folds."}
(PROCESSED_DIR/"covertype_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
reloaded=pd.read_parquet(output_path)
assert reloaded.shape==clean_df.shape and list(reloaded.columns)==list(clean_df.columns)
pd.testing.assert_frame_equal(reloaded.head(25),clean_df.head(25),check_dtype=True)
print("Saved:",output_path,"| MB:",round(output_path.stat().st_size/1024**2,2))
'''
prep_cells=[
 md(prep_intro),
 md("## 1. Problem Definition\nDefine the learning tasks, targets, data scope and leakage constraints."),
 md("## 2. Data Collection and Integration\nSingle-source UCI Covertype dataset. No joins are required; validate the source schema."),
 code(prep_load),
 md("## 3. Data Understanding and EDA for Raw Data\nInspect dimensions, data types, summary statistics, target frequencies and raw feature distributions."),
 code(raw_eda),
 md("## 4. Raw Data Quality Assessment\nAudit missingness, duplicate records, invalid numeric values, constants and feature ranges."),
 code(audit),
 md("## 5. Data Cleaning\nPreserve raw data and apply documented, minimal repairs to a working copy."),
 code(clean),
 md("## 6. Data Preprocessing\nPreserve original units and source columns. Avoid global scaling and target leakage."),
 code(preprocess),
 md("## 7. EDA for Preprocessed Data\nVerify cleaned distributions and class proportions before exporting."),
 code(prep_eda),
 md("## 8. Save the shared Preprocessed Data\nEvery algorithm notebook reads this artifact; run this notebook first."),
 code(save_processed),
 md("## Handoff Contract\n- Artifact: data/processed/covertype_preprocessed.parquet\n- Manifest: data/processed/covertype_manifest.json\n- Target: Cover_Type. Elevation is a regression target and is excluded from predictors in classification/clustering.\n- Model notebooks fit scalers, selectors, PCA and engineered transformations on training folds only.")
]
save("01_Data_Preparation.ipynb",prep_cells)

# Ensure comparison text references the new canonical run order.
cmp=NB/"09_Model_Comparison.ipynb"
if cmp.exists():
 n=json.loads(cmp.read_text(encoding="utf-8"))
 for c in n["cells"]:
  if c["cell_type"]=="code":
   t="".join(c.get("source",[])).replace("Run the seven model notebooks first.","Run notebooks 01-08 first.")
   c["source"]=t.splitlines(True)
 cmp.write_text(json.dumps(n,ensure_ascii=False,indent=1),encoding="utf-8")

comparison_cells=[
 md("# 09 — Algorithms Comparison & Benchmark Report\n\nAggregate final test metrics, family winners and every sampled hyperparameter trial exported by notebooks 02–08. Comparisons are grouped by learning task because regression, classification and clustering metrics are not interchangeable."),
 md("## 1. Load consolidated benchmark artifacts"),
 code(r'''from pathlib import Path
import os, pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
ROOT=Path.cwd()
while not (ROOT/"notebooks").is_dir() and ROOT!=ROOT.parent: ROOT=ROOT.parent
ARTIFACT_DIR=ROOT/("artifacts_smoke" if os.getenv("FORESTIQ_NOTEBOOK_SMOKE","0")=="1" else "artifacts")
METRICS=ARTIFACT_DIR/"metrics"
if not METRICS.is_dir(): raise FileNotFoundError("Run notebooks 02–08 before comparison.")
metric_files=sorted(
 path for path in METRICS.glob("*_metrics.csv")
 if path.name.casefold() not in {"all_algorithms_metrics.csv", "all_model_metrics.csv"}
)
variant_files=sorted(METRICS.glob("*_variants.csv"))
trial_files=sorted(METRICS.glob("*_cv_trials.csv"))
if not metric_files: raise FileNotFoundError("No *_metrics.csv files found.")
def load_group(files,kind):
 frames=[]
 for path in files:
  frame=pd.read_csv(path); frame["source_file"]=path.name
  frame["algorithm_id"]=path.name.replace(f"_{kind}.csv","")
  frames.append(frame)
 return pd.concat(frames,ignore_index=True,sort=False) if frames else pd.DataFrame()
metrics=load_group(metric_files,"metrics")
variants=load_group(variant_files,"variants")
trials=load_group(trial_files,"cv_trials")
display(metrics)
print("Algorithms:",metrics.algorithm_id.nunique(),"| family rows:",len(variants),"| parameter trials:",len(trials))
'''),
 md("## 2. Classification comparison\nRank classification models only. Macro F1 and balanced accuracy are primary under class imbalance; accuracy is supporting context."),
 code(r'''classification=metrics.loc[metrics.get("task",pd.Series(index=metrics.index,dtype=str))=="classification"].copy()
if not classification.empty:
 cols=[c for c in ["algorithm","selected_variant","train_rows","cv_f1_macro","validation_f1_macro","accuracy","balanced_accuracy","precision_macro","recall_macro","f1_macro","f1_weighted","tuning_seconds","prediction_seconds"] if c in classification]
 display(classification.sort_values("f1_macro",ascending=False)[cols])
 plot_metrics=[name for name in ["f1_macro","balanced_accuracy","accuracy"] if name in classification.columns]
 if plot_metrics:
  ax=classification.sort_values("f1_macro").plot(x="algorithm",y=plot_metrics,kind="bar",figsize=(12,5),title="Classification — held-out test comparison")
  ax.set_ylabel("Score"); plt.xticks(rotation=25,ha="right"); plt.tight_layout(); plt.show()
'''),
 md("## 3. Regression comparison\nCompare regression models only; lower MAE/RMSE and higher R² are preferred."),
 code(r'''regression=metrics.loc[metrics.get("task",pd.Series(index=metrics.index,dtype=str))=="regression"].copy()
if not regression.empty:
 cols=[c for c in ["algorithm","selected_variant","train_rows","cv_rmse","validation_rmse","MAE","RMSE","R2","tuning_seconds","prediction_seconds"] if c in regression]
 display(regression.sort_values("RMSE")[cols])
 if {"algorithm","RMSE","MAE"}.issubset(regression.columns):
  ax=regression.plot(x="algorithm",y=["RMSE","MAE"],kind="bar",figsize=(9,4),title="Regression — held-out error")
  plt.xticks(rotation=20,ha="right"); plt.tight_layout(); plt.show()
'''),
 md("## 4. Clustering comparison\nPrefer higher Silhouette/Calinski–Harabasz and lower Davies–Bouldin. External ARI/NMI are diagnostics only."),
 code(r'''clustering=metrics.loc[metrics.get("task",pd.Series(index=metrics.index,dtype=str))=="clustering"].copy()
if not clustering.empty:
 cols=[c for c in ["algorithm","selected_variant","train_rows","validation_silhouette","silhouette","davies_bouldin","calinski_harabasz","external_ari_diagnostic_only","external_nmi_diagnostic_only","stability_ari_mean","fit_seconds"] if c in clustering]
 display(clustering[cols])
'''),
 md("## 5. Estimator families and parameter settings\nRetain every family winner and sampled CV configuration. Compare parameters within each algorithm; search spaces differ."),
 code(r'''if not variants.empty:
 display(variants); variants.to_csv(METRICS/"all_algorithms_family_comparison.csv",index=False)
if not trials.empty:
 display(trials); trials.to_csv(METRICS/"all_algorithms_parameter_trials.csv",index=False)
'''),
 md("## 6. Consolidated exports and interpretation"),
 code(r'''metrics.to_csv(METRICS/"all_algorithms_metrics.csv",index=False)
print("Saved consolidated metrics, family winners and all parameter trials in",METRICS)
print("- Supervised algorithms are ranked only within their learning task.")
print("- Training caps and search budgets differ; inspect train_rows and runtime.")
print("- Final test scores are valid only after all source notebooks completed.")
print("- Smoke-mode results are execution checks, not reportable benchmark results.")
'''),
]
save("09_Model_Comparison.ipynb",comparison_cells)

master_setup=r'''import os,sys,subprocess,shutil
from pathlib import Path
REPO_URL="https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab.git"
PROJECT=Path("/content/Pattern_Recognition_ML_Lab")
try:
 import google.colab
 IN_COLAB=True
except ImportError: IN_COLAB=False
if IN_COLAB:
 if not (PROJECT/".git").exists(): subprocess.run(["git","clone",REPO_URL,str(PROJECT)],check=True)
 else: subprocess.run(["git","-C",str(PROJECT),"pull","--ff-only"],check=True)
else:
 PROJECT=Path.cwd()
 while not (PROJECT/"notebooks").is_dir() and PROJECT!=PROJECT.parent: PROJECT=PROJECT.parent
if not (PROJECT/"notebooks").is_dir(): raise FileNotFoundError("Cannot locate project notebooks.")
os.chdir(PROJECT)
print("Project root:",PROJECT)
'''
master_run=r'''# Set smoke for a short execution check, or full for the full benchmark.
RUN_MODE="full"
subprocess.run([sys.executable,"-m","pip","install","-q","-r","requirements-notebooks.txt"],check=True)
os.environ["FORESTIQ_NOTEBOOK_SMOKE"]="1" if RUN_MODE=="smoke" else "0"
os.environ["FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS"]="1" if RUN_MODE=="smoke" else "4"
EXECUTED=PROJECT/"executed_notebooks"; EXECUTED.mkdir(exist_ok=True)
ordered=["01_Data_Preparation.ipynb","02_Linear_Regression.ipynb","03_Logistic_Regression.ipynb",
 "04_SVM.ipynb","05_KNN.ipynb","06_Naive_Bayes.ipynb","07_Decision_Tree.ipynb",
 "08_KMeans.ipynb","09_Model_Comparison.ipynb"]
for i,name in enumerate(ordered,1):
 source=PROJECT/"notebooks"/name
 if not source.exists(): raise FileNotFoundError(source)
 print(f"\\n[{i}/{len(ordered)}] Executing {name}",flush=True)
 subprocess.run([sys.executable,"-m","jupyter","nbconvert","--to","notebook","--execute",
  str(source),"--output",name,"--output-dir",str(EXECUTED),
  "--ExecutePreprocessor.timeout=1800"],cwd=PROJECT,check=True)
 print("Completed:",name,flush=True)
'''
master_finish=r'''from zipfile import ZipFile, ZIP_DEFLATED
archive=PROJECT/"Pattern_Recognition_ML_Lab_Results.zip"
artifact_folder="artifacts_smoke" if RUN_MODE=="smoke" else "artifacts"
with ZipFile(archive,"w",ZIP_DEFLATED) as zf:
 for folder in [artifact_folder,"data/processed","executed_notebooks"]:
  path=PROJECT/folder
  if path.exists():
   for file in path.rglob("*"):
    if file.is_file(): zf.write(file,file.relative_to(PROJECT))
print("Results archive:",archive)
try:
 from google.colab import files
 files.download(str(archive))
except Exception: print("Archive is ready in project root.")
'''
save("00_Run_All_Notebooks_Colab.ipynb",[
 md("# 00 — Google Colab Master Runner\n\nRun this notebook only. It prepares the shared data, executes every algorithm notebook in order, and runs the comparison last. Executed copies are kept separately from the clean source notebooks."),
 md("## 1. Clone or locate the project"),code(master_setup),
 md("## 2. Execute the full pipeline\n01 prepares the shared data; 02–08 train and compare algorithms; 09 compares their exported metrics."),
 code(master_run),md("## 3. Package outputs"),code(master_finish)
])
for name in [x[1] for x in mapping]:
 n=json.loads((NB/name).read_text(encoding="utf-8"))
 text="\n".join("".join(c.get("source",[])) for c in n["cells"] if c["cell_type"]=="code")
 if "covertype_preprocessed.parquet" not in text: raise RuntimeError(f"{name} does not read shared data")
 if "fetch_covtype(as_frame=True).frame.copy()" in text: raise RuntimeError(f"{name} still fetches raw data")
# Give every cell a stable-format unique ID required by nbformat v4.5+.
for notebook_path in sorted(NB.glob("*.ipynb")):
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    seen_ids = set()
    for cell in notebook.get("cells", []):
        cell_id = cell.get("id")
        if not isinstance(cell_id, str) or not cell_id or cell_id in seen_ids:
            cell_id = uuid.uuid4().hex[:8]
            while cell_id in seen_ids:
                cell_id = uuid.uuid4().hex[:8]
            cell["id"] = cell_id
        seen_ids.add(cell_id)
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("Canonical notebook sequence prepared; all notebook cells have unique IDs.")

# Replace the starter Colab cell set with the maintained, validated master runner.
import runpy
runpy.run_path(str(ROOT / "build_colab_master_notebook.py"), run_name="__main__")
