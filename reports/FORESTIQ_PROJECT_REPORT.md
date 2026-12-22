# ForestIQ Project Report

**Pattern Recognition & Machine Learning Lab**  
**Report date:** 22 December 2026  
**Live dashboard:** https://patternrecognitionmllab.streamlit.app/  
**Source repository:** https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab

---

## Executive summary

ForestIQ is an end-to-end machine-learning project built around the UCI Forest CoverType dataset. It combines data preparation, exploratory analysis, feature engineering, seven algorithm studies, model evaluation, saved model artifacts, and an interactive Streamlit application.

The project explores three distinct problems: estimating terrain elevation (regression), predicting one of seven forest-cover categories (classification), and discovering groups of similar terrain observations (clustering). Its dashboard brings model results, parameter comparisons, explanations, and prediction tools into one place.

The latest checked-in classifier benchmark shows that the Decision Tree / Histogram Gradient Boosting study achieved the strongest overall result, with 96.70% accuracy and 93.03% Macro F1 on the shared held-out test set. The project also includes regression and clustering results, with separate metrics appropriate to each task.

## 1. Project scope and dataset

The objective is to build a reproducible laboratory for comparing pattern-recognition methods on a real, structured environmental dataset. The project uses the **UCI Covertype (Forest CoverType)** dataset.

| Dataset characteristic | Value |
|---|---:|
| Observations | 581,012 |
| Original predictors | 54 |
| Forest-cover categories | 7 |
| Learning tasks | 3 |
| Algorithm studies | 7 |
| Canonical notebooks | 10 (00–09) |

The input variables describe terrain and wilderness conditions. The target `Cover_Type` is used for classification experiments. The regression study predicts `Elevation`. Clustering is trained without using the cover-type label to build or select clusters.

### Learning tasks

- **Regression:** estimate elevation as a continuous numeric value.
- **Classification:** predict one of the seven forest-cover classes.
- **Clustering:** group observations by similarity in feature space without supervised target labels.

The workflow is organized as: data acquisition and validation → preprocessing and feature engineering → model-family and parameter experiments → validation and held-out testing → metric exports and dashboard exploration.

![ForestIQ experiment workflow](../assets/forestiq-workflow.svg)

## 2. Methodology and experiment design

Ten Jupyter notebooks (00–09) document the complete workflow. Notebook 01 prepares the shared dataset; notebooks 02–08 study the seven algorithm families; notebook 09 consolidates and checks the experiment results. Notebook 00 coordinates the Colab workflow.

The classifier studies use a common 10,000-row held-out test set, allowing direct comparison on the same observations. Model selection is separated from final test evaluation: preprocessing and learned transformations are fitted within the training workflow, candidate families are assessed using cross-validation and validation data, and the held-out test set is reserved for final reporting. Search budgets and training caps may vary by estimator family for practical runtime reasons, so fit-time comparisons should be interpreted alongside the recorded sample counts.

Classification is evaluated with Accuracy, Balanced Accuracy, Macro F1 and other supported precision/recall diagnostics. Regression uses RMSE, MAE and R². Clustering uses internal quality and stability measures. These task-specific metrics are not combined into one cross-task ranking.

---

<div style="page-break-before: always;"></div>

## 3. Experimental results

### Classification

The following results are the latest checked-in benchmark snapshot. All five classifiers were evaluated on the same held-out test rows.

| Algorithm | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Decision Tree / Histogram Gradient Boosting | **96.70%** | **91.63%** | **93.03%** |
| K-Nearest Neighbors | **95.06%** | **87.54%** | **89.30%** |
| Support Vector Machine | **86.28%** | **75.16%** | **78.45%** |
| Logistic Regression | 72.71% | 50.00% | 51.17% |
| Naive Bayes | 64.80% | 60.18% | 53.48% |

The Decision Tree / Histogram Gradient Boosting study leads this snapshot on all three displayed classifier measures. KNN is the next strongest result. Accuracy alone can hide uneven performance across classes, so Balanced Accuracy and Macro F1 are important companion measures, particularly when class frequencies differ.

![Classifier benchmark chart](../assets/classification-benchmark.svg)

### Regression and clustering

| Task | Selected method | Reported result |
|---|---|---|
| Elevation regression | Ridge Regression | RMSE: **134.75** · MAE: **107.63** · R²: **0.7691** |
| Unsupervised clustering | K-Means (9 clusters) | Silhouette: **0.1709** · Stability ARI mean: **0.9564** |

The K-Means external ARI against `Cover_Type` is **0.0146** and is retained only as a post-hoc diagnostic. The target label is not used to fit or select clusters. The modest Silhouette score indicates that cluster separation is limited even though repeated runs show strong stability; stability should not be mistaken for agreement with the supervised labels.

### Interpretation

These results describe the experiments and data split recorded in the repository. They are not guarantees of performance on new regions, different data collection processes, or future observations. Model scores should be read with the metric definitions, training sample sizes, experiment configuration and report manifest.

---

<div style="page-break-before: always;"></div>

## 4. Application and technical implementation

ForestIQ is delivered through **one Streamlit application**. The single deployment entry point is `streamlit_app.py`, which runs the main dashboard in `dashboard/app.py`. Shared functionality is organized in `src/`; benchmark views and navigation live in `dashboard/`; trained bundles and evaluation exports are stored under `artifacts/`.

The dashboard offers three main destinations:

1. **Overview:** project summary, learning-task explanations and key benchmark charts.
2. **Algorithm Results:** per-algorithm metrics, tested model families, parameter trials and selected configurations.
3. **All Algorithms Comparison:** classifier comparisons on the shared test set, with separate regression and clustering views.

Advanced tools include dataset exploration, data-quality auditing, model recommendations, explainability and feature importance, anomaly detection, single-row and batch prediction, replayable stream inference, clustering assignment, experiment monitoring and performance analysis.

The runtime uses Python 3.14 with NumPy, pandas, SciPy, scikit-learn, Streamlit, Plotly, Matplotlib, SHAP and joblib. GitHub Actions validates the application and its model artifacts. The public dashboard is hosted at https://patternrecognitionmllab.streamlit.app/.

## 5. Verification and reproducibility

The project test suite most recently reported **111 passing tests**. The dashboard smoke suite rendered all **16 application pages** and exercised core inference and analysis flows. All seven saved model bundles passed artifact validation and compatibility checks.

GitHub Actions run **#81** completed successfully on the current main branch. It passed dependency installation, compilation, unit/notebook/schema and structure tests, model-artifact validation, offline Streamlit page and inference smoke tests, and the Streamlit HTTP health/entry-point check.

The repository contains setup instructions, pinned runtime dependencies, experiment notebooks, reusable source modules, model artifacts, metric exports, and deployment/dashboard guides. The benchmark tables in this report reflect the checked-in project snapshot; rerunning the full notebook workflow may produce new results that should be reviewed and documented before replacing them.

## 6. Limitations and future work

- The Live Prediction Stream is a controlled replay of built-in or uploaded rows; it is not connected to a production Kafka, MQTT or IoT event source.
- Drift and performance checks run on demand. The application does not provide scheduled monitoring, persistent production telemetry or automatic alerts.
- Cloud-local cache storage may be recreated after a restart. Performance measurements are environment-specific and are not production service-level guarantees.
- Useful next steps include manually reviewing all public dashboard interactions after deployment, refreshing the benchmark after any full experiment rerun, and adding a persistent ingestion/monitoring service only if real-time production operation becomes a project requirement.

## References

1. Blackard, J. A., & Dean, D. J. (1999). *Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables*. Computers and Electronics in Agriculture, 24(3), 131–151. https://doi.org/10.1016/S0168-1699(99)00046-6
2. UCI Machine Learning Repository. *Covertype dataset*. https://archive.ics.uci.edu/dataset/31/covertype

**Project links:** [Live Streamlit dashboard](https://patternrecognitionmllab.streamlit.app/) · [GitHub repository](https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab)
