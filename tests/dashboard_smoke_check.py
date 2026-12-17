from pathlib import Path
import joblib
import pandas as pd
from sklearn.datasets import fetch_covtype

root = Path(__file__).resolve().parents[1]
data = fetch_covtype(data_home=str(root / "data" / "cache"), download_if_missing=True, as_frame=True)
X_all = data.data
models_dir = root / "artifacts" / "models"
model_files = ["linear_regression.joblib", "decision_tree.joblib", "logistic_regression.joblib", "svm.joblib", "knn.joblib", "naive_bayes.joblib"]
sample = X_all.sample(8, random_state=42)
for name in model_files:
    bundle = joblib.load(models_dir / name)
    X = sample[bundle["feature_names"]]
    pred = bundle["model"].predict(X)
    assert len(pred) == len(X), name
    print(name, "PASS", len(pred), "predictions")
bundle = joblib.load(models_dir / "kmeans_bundle.joblib")
X = sample[bundle["feature_names"]]
labels = bundle["model"].predict(bundle["scaler"].transform(X))
assert len(labels) == len(X)
print("kmeans_bundle.joblib PASS", len(labels), "cluster assignments")
metrics = pd.read_csv(root / "artifacts" / "metrics" / "ALL_MODEL_METRICS.csv")
assert len(metrics) == 7
print("metrics PASS", metrics.shape)
