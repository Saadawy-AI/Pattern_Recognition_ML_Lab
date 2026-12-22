"""Measure accuracy causes on the project's own 70/10/10/10 split (seed 42). Validation only."""
import time, pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_parquet("data/processed/covertype_preprocessed.parquet")
y = df.pop("Cover_Type").astype(int)
Xtr, Xtmp, ytr, ytmp = train_test_split(df, y, test_size=.30, random_state=42, stratify=y)
Xvc, _, yvc, _ = train_test_split(Xtmp, ytmp, test_size=1/3, random_state=42, stratify=ytmp)
Xval, _, yval, _ = train_test_split(Xvc, yvc, test_size=.5, random_state=42, stratify=yvc)
Xval, _, yval, _ = train_test_split(Xval, yval, train_size=10000, random_state=42, stratify=yval)

NUM = [c for c in df.columns if not c.startswith(("Soil_Type", "Wilderness"))]


def scaled(cols, weight=1.0):
    onehot = [c for c in cols if c not in NUM]
    num = [c for c in cols if c in NUM]
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("bin", FunctionTransformer(lambda a: np.asarray(a, dtype=np.float64) * weight), onehot)])


def run(name, model, n=None, elev=True):
    cols = [c for c in df.columns if elev or c != "Elevation"]
    A, b = Xtr[cols], ytr
    if n:
        A, _, b, _ = train_test_split(A, b, train_size=n, random_state=42, stratify=b)
    m = model(cols)
    t = time.time(); m.fit(A, b); p = m.predict(Xval[cols])
    print(f"{name:34s} elev={int(elev)} n={len(A):6d} acc={accuracy_score(yval,p):.4f} "
          f"f1={f1_score(yval,p,average='macro'):.4f} {time.time()-t:6.0f}s", flush=True)


dt = lambda c: DecisionTreeClassifier(random_state=42)
knn = lambda c: make_pipeline(scaled(c, 3.0), KNeighborsClassifier(3, weights="distance", p=1, n_jobs=6))
lr = lambda c: make_pipeline(scaled(c), LogisticRegression(max_iter=300))
for e in (False, True):
    run("DecisionTree default", dt, elev=e)
    run("Logistic default", lr, 40000, elev=e)
    run("KNN old cap", knn, 7000, elev=e)
run("KNN full train", knn)
run("GaussianNB", lambda c: make_pipeline(scaled(c), GaussianNB(var_smoothing=1e-3)))
for gamma in (.05, .15):
    run(f"Logistic+Nystroem1000 g={gamma}", lambda c: make_pipeline(
        scaled(c), Nystroem(gamma=gamma, n_components=1000, random_state=42),
        LogisticRegression(C=100, max_iter=300)), 100000)
for C, gamma in ((10, .2), (50, .2)):
    run(f"SVC rbf C={C} g={gamma}", lambda c: make_pipeline(
        scaled(c), SVC(C=C, gamma=gamma, cache_size=1500)), 50000)
run("HistGB", lambda c: HistGradientBoostingClassifier(
    max_iter=400, learning_rate=.1, max_leaf_nodes=127, l2_regularization=1.0,
    early_stopping=False, random_state=42))
run("ExtraTrees 100", lambda c: ExtraTreesClassifier(
    100, max_features=.5, n_jobs=6, random_state=42))
print("DONE")
