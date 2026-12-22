# ForestIQ Project Report

**Pattern Recognition & Machine Learning Lab**  
**Report date:** 22 December 2026  
**Live dashboard:** https://patternrecognitionmllab.streamlit.app/  
**GitHub:** https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab

## Executive summary

ForestIQ is an end-to-end machine-learning project built around the UCI Forest CoverType dataset. It combines data preparation, feature engineering, seven algorithm studies, model evaluation, saved artifacts and one interactive Streamlit dashboard.

The project addresses three tasks: predicting terrain elevation (regression), predicting one of seven forest-cover types (classification), and grouping similar terrain observations (clustering). The checked-in classifier benchmark is led by Decision Tree / Histogram Gradient Boosting, with **96.70% accuracy** and **93.03% Macro F1** on the shared held-out test set.

## 1. Project scope and dataset

| Dataset characteristic | Value |
|---|---:|
| Observations | 581,012 |
| Original predictors | 54 |
| Forest-cover classes | 7 |
| Learning tasks | 3 |
| Algorithm studies | 7 |
| Canonical notebooks | 10 (00–09) |

The inputs describe terrain and wilderness conditions. `Cover_Type` is the classification target, `Elevation` is the regression target, and clustering does not use the cover label to fit or select clusters.

**Learning tasks:** Regression estimates elevation in metres; classification selects one of seven forest-cover categories; clustering discovers groups of similar observations without supervised labels.

**Workflow:** Data acquisition and validation → preprocessing and feature engineering → model and parameter experiments → validation and held-out testing → metric exports and dashboard.

## 2. Experiment design

Ten Jupyter notebooks document the workflow. Notebook 01 prepares the shared dataset; notebooks 02–08 study Linear Regression, Logistic Regression, SVM, KNN, Naive Bayes, Decision Tree / ensembles, and K-Means; notebook 09 consolidates model comparisons. Notebook 00 coordinates the Colab workflow.

The five classifiers use the same **10,000-row held-out test set**. Model selection is separated from final test evaluation: learned preprocessing is fitted in the training workflow, candidate families are assessed through cross-validation and validation data, and the held-out test set is reserved for final reporting. Training caps and search budgets can differ by estimator family for practical runtime reasons.

![ForestIQ experiment workflow](../assets/forestiq-workflow.svg)

## 3. Results

### Classification benchmark

All five classifiers below were evaluated on the same held-out test rows.

| Algorithm | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Decision Tree / Histogram Gradient Boosting | **96.70%** | **91.63%** | **93.03%** |
| K-Nearest Neighbors | **95.06%** | **87.54%** | **89.30%** |
| Support Vector Machine | **86.28%** | **75.16%** | **78.45%** |
| Logistic Regression | 72.71% | 50.00% | 51.17% |
| Naive Bayes | 64.80% | 60.18% | 53.48% |

![Classifier benchmark](../assets/classification-benchmark.svg)

Decision Tree / Histogram Gradient Boosting leads this snapshot on all three measures. KNN is the next strongest result. Accuracy describes overall correctness; Balanced Accuracy and Macro F1 provide a more even view across classes.

### Regression and clustering

| Task | Selected method | Results |
|---|---|---|
| Elevation regression | Ridge Regression | RMSE **134.75** · MAE **107.63** · R² **0.7691** |
| Clustering | K-Means (9 clusters) | Silhouette **0.1709** · Stability ARI **0.9564** |

The K-Means external ARI against `Cover_Type` is **0.0146** and is only a post-hoc diagnostic; the target is not used to fit clusters. The modest Silhouette score indicates limited cluster separation despite strong run-to-run stability.

These figures describe the saved experiment snapshot, not a guarantee for new regions or future observations. Results should be interpreted with their metric definitions and recorded training/search budgets.

## 4. Dashboard and implementation

ForestIQ is delivered through **one Streamlit application**. The single entry point is `streamlit_app.py`, which runs `dashboard/app.py`. Shared code lives in `src/`; model bundles and metric exports are stored under `artifacts/`.

Three main dashboard pages provide an Overview, per-algorithm Results, and an All Algorithms Comparison. Advanced tools add dataset exploration, data-quality checks, model recommendations, explainability, anomaly detection, single-row and batch prediction, replayable stream inference, clustering, experiment monitoring and performance analysis.

The runtime uses Python 3.14, NumPy, pandas, SciPy, scikit-learn, Streamlit, Plotly, Matplotlib, SHAP and joblib.

## 5. Verification and reproducibility

The project test suite most recently reported **111 passing tests**. The dashboard smoke suite rendered all **16 pages** and exercised core inference and analysis flows. All seven saved model bundles passed artifact validation and compatibility checks.

GitHub Actions run **#81** succeeded on the current main branch. It passed dependency installation, application compilation, unit/notebook/schema and structure tests, model-artifact validation, offline Streamlit page and inference tests, and the Streamlit HTTP health/entry-point check.

The repository includes pinned runtime dependencies, experiment notebooks, reusable source modules, saved models, metric exports, automated tests and dashboard/deployment guides. The checked-in metrics are the source for this report; refresh them only after a reviewed full notebook run.

## 6. Limitations and next steps

- Live Prediction Stream is a controlled replay of built-in or uploaded rows, not a production Kafka, MQTT or IoT connection.
- Drift and performance checks run on demand; there is no scheduled monitoring, persistent telemetry store or automatic alerting.
- Cloud-local cache may be recreated after restarts. Performance measurements are environment-specific, not production service-level guarantees.
- Next steps are to review interactive flows in the hosted browser, refresh benchmark figures after full experiment reruns, and add persistent ingestion only if live production operation becomes a requirement.

## References

1. Blackard, J. A., & Dean, D. J. (1999). *Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables*. Computers and Electronics in Agriculture, 24(3), 131–151. https://doi.org/10.1016/S0168-1699(99)00046-6
2. UCI Machine Learning Repository. *Covertype dataset*. https://archive.ics.uci.edu/dataset/31/covertype
