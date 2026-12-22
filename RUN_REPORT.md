# Pattern Recognition ML Lab — Accuracy-Boost Experiment Report

**Snapshot date:** 2026-12-22

**Working branch:** `accuracy-boost` (merged into `main` through [PR #1](https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab/pull/1))

**Base revision:** `ffb9258` (fast-forwarded to the latest fetched `origin/main` before final validation)

**Local validation environment:** Windows 11, Python 3.13.5, scikit-learn 1.6.1

**Cloud CI target:** Python 3.14, scikit-learn 1.8.0 (GitHub Actions post-merge run #70 completed successfully)

**Dataset:** UCI Forest CoverType — 581,012 rows, 54 predictors, 7 classes

> This report describes the refreshed experiment artifacts from `accuracy-boost`, merged into `main` on 2026-12-22 through PR #1. The results below are now the current repository benchmark snapshot.

## Refreshed held-out classification results

All five Cover_Type classifiers were compared on the same 10,000 held-out test rows. Notebook 09 checks row IDs and actual labels before producing the paired comparison exports.

| Algorithm | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Decision Tree / Histogram Gradient Boosting | 0.9670 | 0.9163 | 0.9303 |
| KNN | 0.9506 | 0.8754 | 0.8930 |
| Support Vector Machines | 0.8628 | 0.7516 | 0.7845 |
| Logistic Regression | 0.7271 | 0.5000 | 0.5117 |
| Naive Bayes | 0.6480 | 0.6018 | 0.5348 |

Because Cover_Type is imbalanced, accuracy should be read alongside Macro F1, balanced accuracy and per-class recall. Decision Tree/HGB currently leads by Macro F1, with KNN second.

## SVM refinement

Notebook `04_SVM.ipynb` was rerun with a focused exact RBF SVC search. The selected setting was:

| Setting | Value |
|---|---:|
| Kernel | RBF |
| C | 10 |
| Gamma | 0.2 |
| Class weight | None |
| Scaler | NumericScaler |
| Refit training rows | 50,000 |

Held-out results: **86.28% Accuracy**, **78.45% Macro F1**, **75.16% Balanced Accuracy**, **86.14% Weighted F1**, and **96.73% macro ROC AUC**.

Against the prior SVM result on the same held-out test rows (79.86% Accuracy, 72.39% Macro F1 and 67.43% Balanced Accuracy), this is an increase of 6.42, 6.06 and 7.73 percentage points, respectively.

The RBF scaling comparison reports a mean CV Macro F1 of 0.7788 for NumericScaler. The StandardScaler cell is blank because that scaler was not evaluated in this focused RBF search; blank means N/A, not zero. Other SVM families have their own recorded scaler comparisons.

## Regression and clustering

| Task | Model | Test results |
|---|---|---|
| Regression | Ridge Regression | RMSE 134.75; MAE 107.63; R² 0.7691 |
| Clustering | K-Means (9 clusters) | Silhouette 0.1709; stability ARI mean 0.9564; external ARI 0.0146 (diagnostic only) |

Regression and clustering use task-specific metrics and must not be ranked against classification models.

## Artifact and performance work

- The KNN model bundle was compressed from approximately 200.40 MB to **47.66 MB** using joblib compression level 3.
- The compressed KNN bundle was reloaded and its predictions and `predict_proba` outputs matched the uncompressed bundle on a 20-row parity check.
- `05_KNN.ipynb` now saves the bundle with `compress=3`, and the KNN metric/model-card artifact-size fields were updated.
- The land-cover feature interactions in `src/feature_engineering.py` are now built as one DataFrame and concatenated once, instead of inserting columns repeatedly. This avoids the observed Pandas DataFrame-fragmentation warning.
- A regression test constructs 88 categorical interaction columns and treats Pandas PerformanceWarnings as errors.

## Validation

| Check | Result |
|---|---|
| `04_SVM.ipynb` execution | Completed; 25 code cells executed; no cell errors |
| `09_Model_Comparison.ipynb` execution | Completed; 14 code cells executed; no cell errors |
| Root test suite after syncing latest `origin/main` and final source changes | **111 passed** |
| Dashboard model-artifact smoke test | All seven bundles loaded; eight sample predictions/assignments per model; consolidated metrics passed |
| Notebook JSON/nbformat validation | All 10 canonical notebooks passed JSON validation |
| KNN compressed artifact parity | Passed on 20 rows |
| `git diff --check` | Clean after adding `.gitattributes` to mark joblib/parquet/zip artifacts as binary |
| Streamlit AppTest | All 16 dashboard pages rendered without application errors. Permutation importance, local sensitivity, anomaly detection, batch/manual prediction, clustering assignment and performance benchmark interactions passed. Live stream page rendering and Streamlit Cloud entry point passed; live playback scoring remains covered by unit tests. |
| Live Streamlit HTTP smoke | Health endpoint and entry page both returned HTTP 200; server shut down cleanly. |
| Artifact compatibility tests | Supervised and K-Means legacy bundles passed verified prediction/assignment parity checks after the updated compatibility tests. |
| GitHub Actions PR validation | Run #69 completed successfully; compile, unit/notebook tests, artifact smoke, Streamlit AppTest and live HTTP smoke all passed. |
| GitHub Actions post-merge validation | Run #70 on `main` completed successfully; all workflow steps passed. |

The warning emitted by joblib on this Windows environment concerns physical-core detection and did not fail the test suite. Earlier notebook runs also emitted a Proactor event-loop warning from Jupyter/ZeroMQ; it did not prevent notebook execution. Streamlit AppTest also emits its standard missing-ScriptRunContext warnings when running outside the Streamlit server.

## Reproducibility and interpretation notes

- Training caps and search budgets differ by estimator family for computational practicality. Interpret model quality together with the training-row counts and runtime.
- The held-out test set is shared across the five classifiers; do not compare a validation score with a test score as if they were the same measure.
- The SVM CV scaling table includes only combinations that were actually evaluated. Empty cells are N/A.
- The compressed KNN model was not retrained during compression. The existing trained model was serialized with compression and checked for inference parity.
- The feature-engineering optimization changes how interaction columns are assembled, not their mathematical definitions. The regression test protects this behavior.
- Machine-specific fit time, prediction latency and artifact sizes are not production-service SLAs.

## Repository state

The experiment changes were committed as `d5be051` and merged into `main` through PR #1 using squash commit `c52ea33`. The documentation and repository-polish updates were committed on `main` afterward. GitHub Actions PR validation (run #69), post-merge validation (run #70), documentation validation (run #72), and repository-polish validation (run #73) all completed successfully. The local working copy is synchronized to `origin/main` with a clean working tree. The merged `accuracy-boost` branch was removed from both the local clone and GitHub after the squash merge. Generated smoke outputs, duplicate notebook execution folders, old test logs and results ZIP archives were removed from the local project; the reusable processed dataset and the external pre-refinement SVM backup were preserved. The backup remains outside the repository at `D:\Projects\Pattern_Recognition_ML_Lab_Starter\artifacts_backup_before_boost_saved`.


## Public Streamlit Community Cloud verification — 2026-12-22

A fresh anonymous HTTP session (empty cookie jar; no pre-existing browser login) successfully reached `https://patternrecognitionmllab.streamlit.app/`. The Streamlit authentication/session handoff completed in three redirects and the app entry point returned **HTTP 200**. The `/_stcore/health` and `/_stcore/host-config` endpoints also returned **HTTP 200**. The cookies used for this smoke check were deleted afterward. This confirms that the deployed app shell and runtime health endpoints are publicly reachable; it is not a substitute for a full browser/WebSocket interaction test. The earlier curl redirect loop was caused by not retaining the session cookies across redirects, not evidence that the app was private.
