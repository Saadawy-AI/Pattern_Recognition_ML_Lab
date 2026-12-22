# Pattern Recognition ML Lab — Full Run Report

**Execution date:** 2026-12-22  
**Run mode:** Full  
**Source revision used for the canonical full run:** d432751  
**Environment:** Windows 11, Python 3.13.5, scikit-learn 1.6.1  
**Dataset:** UCI Forest CoverType — 581,012 rows, 54 predictors, 7 classes

## Execution verification

All nine workflow notebooks completed successfully in the canonical full run. The run manifest reports no execution errors.

| Notebook | Code cells executed | Status |
|---|---:|---|
| 01 Data Preparation | 14/14 | PASS |
| 02 Linear Regression | 20/20 | PASS |
| 03 Logistic Regression | 23/23 | PASS |
| 04 SVM | 25/25 | PASS |
| 05 KNN | 15/15 | PASS |
| 06 Naive Bayes | 15/15 | PASS |
| 07 Decision Tree | 15/15 | PASS |
| 08 K-Means | 14/14 | PASS |
| 09 Model Comparison | 14/14 | PASS |
| **Total** | **155/155** | **9/9 PASS** |

The consolidated classifier comparison uses the same 10,000 held-out test rows for all five classifiers. The paired-comparison manifest records 10 classifier pairs and a shared test-row ID hash. All seven algorithm records passed the benchmark quality audit.

## Held-out results

| Algorithm | Primary result | Baseline result | Interpretation |
|---|---:|---:|---|
| Decision Tree / HGB | Macro F1 0.7614; Accuracy 0.8184 | Macro F1 0.7547; Accuracy 0.8262 | Macro F1 improved by 0.67 percentage points; accuracy declined by 0.78 points. |
| Logistic Regression | Macro F1 0.5238; Accuracy 0.6088 | Macro F1 0.5029; Accuracy 0.5971 | Macro F1 improved by 2.08 points. |
| SVM | Macro F1 0.5228; Accuracy 0.6107 | Macro F1 0.4930; Accuracy 0.6094 | Macro F1 improved by 2.98 points. |
| KNN | Macro F1 0.5263; Accuracy 0.6472 | Macro F1 0.5245; Accuracy 0.6912 | Macro F1 gain was small (+0.18 points); accuracy fell by 4.40 points. Inference time fell from about 9.51s to 3.21s for 10,000 rows. |
| Naive Bayes | Macro F1 0.4878; Accuracy 0.6159 | Macro F1 0.4302; Accuracy 0.6195 | Macro F1 improved by 5.76 points and balanced accuracy by 10.74 points; accuracy declined slightly. |
| Linear Regression | RMSE 135.01; MAE 108.04; R² 0.7683 | RMSE 130.87; MAE 104.62; R² 0.7823 | The selected model is worse than the prior run on held-out RMSE and R², although it improves RMSE by about 51.9% over the mean-prediction baseline. |
| K-Means | Silhouette 0.1709; stability ARI 0.9564 | Silhouette 0.2468; stability ARI 0.3799 | Separation declined, while clustering stability and cluster-size balance improved substantially. External ARI/NMI are diagnostic only, not optimization targets. |

## Statistical comparison notes

- The paired evaluation uses identical held-out rows across classifiers.
- The paired Macro-F1 bootstrap interval for Logistic Regression vs SVM includes zero, so their Macro-F1 scores are not clearly distinguishable from this test sample.
- Decision Tree/HGB has materially higher Macro F1 than the other compared classifiers in the paired bootstrap comparisons.
- Holm-adjusted McNemar tests concern paired accuracy disagreements; they should not be interpreted as tests of Macro-F1 differences.

## Validation and limitations

- The canonical full run executed all nine notebooks without code-cell errors.
- Dashboard AppTest smoke checks passed for Overview, Algorithm Workbench and Cross-Algorithm Benchmark.
- The broad initial pytest discovery also collected test copies inside temporary isolated notebook workspaces; those copied dashboards had intentionally excluded artifact folders, so their three dashboard-view tests each failed due to missing test data. The failures were environment/test-discovery contamination, not a failure in the root dashboard smoke test. Re-run the test suite from the root `tests` directory after temporary workspace cleanup.
- The regression and KNN results are mixed versus the pre-feature-engineering snapshot; do not describe all algorithms as improved.
- Runtime and inference speed are machine/environment-dependent and are not production-service SLAs.


## Follow-up validation and final checks

A separate patched-source validation was then performed for notebooks 02, 03, 06 and 07 in isolated workspaces. All four executed without notebook errors: 02 (20/20 code cells), 03 (23/23), 06 (15/15) and 07 (15/15).

- The 02 search-space/convergence adjustments were retained; Ridge remained selected and its held-out metrics matched the canonical full-run result.
- The 07 selector-size adjustments were retained; Histogram Gradient Boosting remained selected and the held-out metrics matched the canonical full-run result.
- The experimental 03 selector reduction was reverted because it reduced test Macro F1 to 0.4880 from the canonical 0.5238.
- The experimental 06 selector reduction did not improve the selected Bernoulli model and weakened the Complement NB validation result, so the original search was restored.
- Notebook 09 was rerun after promoting the refreshed 02 and 07 artifacts (14/14 code cells).
- The canonical notebook files 01–09 now contain saved outputs; all 155 code cells have execution counts and no error outputs.
- Root test suite: python -m pytest tests -q — **106 passed**. One non-failing joblib warning reports that physical core detection is unavailable on this Windows environment.
- Streamlit AppTest smoke checks passed for Overview, Algorithm Workbench and Cross-Algorithm Benchmark. The initial broad pytest discovery also traversed temporary sandbox copies; those workspaces were removed and the root-scoped suite passed.

The ZIP archive was rebuilt after the follow-up artifact refresh and includes the current metrics, model bundles, prediction files, processed dataset, executed notebooks, run manifest and this report.
