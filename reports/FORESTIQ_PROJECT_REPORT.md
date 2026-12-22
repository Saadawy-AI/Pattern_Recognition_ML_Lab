<div align="center"><img src="../assets/report-hero.svg" alt="ForestIQ terrain and data illustration" width="100%"></div>

# ForestIQ Project Report
### Pattern Recognition & Machine Learning Lab
**Report date:** 22 December 2026 · **Project:** [GitHub](https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab) · **Live dashboard:** [Open ForestIQ](https://patternrecognitionmllab.streamlit.app/)

> **Executive summary.** ForestIQ is an end-to-end machine-learning lab built around the UCI Forest CoverType dataset. It combines reproducible notebook experiments, reusable preprocessing and evaluation modules, saved model artifacts, and an interactive Streamlit dashboard. The project studies **three learning tasks**—classification, regression and clustering—across **seven algorithm families**.

## Project at a glance

| Observations | Original predictors | Cover classes | Notebooks |
|---:|---:|---:|---:|
| 581,012 | 54 | 7 | 10 |

The current classifier benchmark is led by Decision Tree / Histogram Gradient Boosting, achieving **96.70% accuracy**, **91.63% balanced accuracy**, and **93.03% Macro F1** on the shared held-out test set.

## 1. Dataset and experimental workflow

The UCI Covertype dataset contains cartographic terrain and wilderness measurements. Cover_Type is the classification target, Elevation is the regression target, and clustering does not use cover labels to fit clusters.

<img src="../assets/forestiq-workflow.svg" alt="ForestIQ experiment workflow" width="100%">

Ten Jupyter notebooks document dataset preparation and algorithm studies: Linear Regression, Logistic Regression, Support Vector Machine, K-Nearest Neighbors, Naive Bayes, Decision Tree / ensembles, and K-Means. The model-comparison notebook consolidates evaluation results.

## 2. Classification results

All five classifiers were evaluated on the **same 10,000-row held-out test set**.

<img src="../assets/report-classifier-benchmark.svg" alt="Grouped bars for Accuracy, Balanced Accuracy and Macro F1 across five classifiers" width="100%">

| Classifier | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Decision Tree / Histogram Gradient Boosting | **96.70%** | **91.63%** | **93.03%** |
| K-Nearest Neighbors | 95.06% | 87.54% | 89.30% |
| Support Vector Machine | 86.28% | 75.16% | 78.45% |
| Logistic Regression | 72.71% | 50.00% | 51.17% |
| Naive Bayes | 64.80% | 60.18% | 53.48% |

Decision Tree / Histogram Gradient Boosting leads this benchmark on all three measures; KNN is the next strongest result. Accuracy reflects overall correctness, while balanced accuracy and Macro F1 give a more even view across classes.

## 3. Regression and clustering

<img src="../assets/report-task-metrics.svg" alt="Separate metric cards for Ridge regression and K-Means clustering" width="100%">

| Task | Selected method | Results |
|---|---|---|
| Elevation regression | Ridge Regression | RMSE **134.75** · MAE **107.63** · R² **0.7691** |
| Clustering | K-Means · 9 clusters | Silhouette **0.1709** · Stability ARI **0.9564** |

The clustering external ARI against Cover_Type is **0.0146** and is post-hoc diagnostic only. The target is not used to fit clusters. A modest Silhouette score indicates limited separation, despite high run-to-run stability. Regression and clustering metrics should not be ranked against classification scores.

## 4. Application architecture and dashboard

<img src="../assets/report-architecture.svg" alt="Logical architecture from notebook experiments through reusable assets to Streamlit UI" width="100%">

ForestIQ has one Streamlit entry point: streamlit_app.py, which runs dashboard/app.py. The application provides three main pages—Overview, Algorithm Results and All Algorithms Comparison—plus 13 advanced tools for exploration, quality checks, explainability, anomaly detection, prediction, stream replay, clustering and performance analysis.

The stream page is a controlled replay of built-in or uploaded rows, not a live Kafka, MQTT or IoT connection. Monitoring and performance checks run on demand; there is no scheduled telemetry or automatic alerting.

## 5. Verification and reproducibility

- **111 passing tests** in the latest recorded test-suite run.
- **16 dashboard pages** rendered by the dashboard smoke suite.
- **7 saved model bundles** passed artifact validation and compatibility checks.
- **GitHub Actions run #81** passed the current pipeline.
- Python **3.14** and scikit-learn **1.8.0** are the checked-in runtime versions.

The repository includes the ten experiment notebooks, reusable source modules, model bundles, metric exports, automated tests and deployment documentation. The metrics in this report represent the checked-in experiment snapshot and should be refreshed only after a reviewed full notebook run.

## 6. Limitations and next steps

Current limitations include simulator-based stream replay rather than a production event broker, on-demand rather than scheduled monitoring, and environment-specific performance measurements that are not production service-level guarantees. Recommended next steps are to review the hosted dashboard end-to-end, refresh benchmark values after complete experiment reruns, and introduce persistent ingestion only if live production operation becomes a requirement.

## References

1. Blackard, J. A., & Dean, D. J. (1999). *Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables*. Computers and Electronics in Agriculture, 24(3), 131–151. [DOI](https://doi.org/10.1016/S0168-1699(99)00046-6)
2. UCI Machine Learning Repository. [Covertype dataset](https://archive.ics.uci.edu/dataset/31/covertype).
