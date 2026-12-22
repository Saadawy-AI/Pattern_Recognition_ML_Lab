<div align="center">

<img src="assets/forestiq-hero.svg" alt="ForestIQ forest and data illustration" width="900">

# ForestIQ
### Pattern Recognition & Machine Learning Lab

**Explore terrain data. Compare machine-learning models. Understand predictions.**

[![Build and Test](https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab/actions/workflows/build-test.yml/badge.svg?branch=main)](https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab/actions/workflows/build-test.yml)
[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?logo=streamlit&logoColor=white)](https://patternrecognitionmllab.streamlit.app/)

[**Open the live dashboard**](https://patternrecognitionmllab.streamlit.app/) · [Explore notebooks](notebooks/) · [Read the experiment report](RUN_REPORT.md)

</div>

---

## What is ForestIQ?

ForestIQ is an interactive machine-learning project built on the **UCI Forest CoverType** dataset. It uses terrain and wilderness measurements to study three different machine-learning tasks and compare seven algorithm families.

| Dataset facts | |
|---|---:|
| Observations | 581,012 |
| Original input features | 54 |
| Forest-cover categories | 7 |
| Algorithm studies | 7 |

## How the project works

<img src="assets/forestiq-workflow.svg" alt="ForestIQ workflow from data exploration to prediction" width="100%">

The notebooks prepare the data, train and evaluate models, and export metrics. The Streamlit dashboard turns those results into visual comparisons and interactive prediction tools.

## Three machine-learning tasks

<img src="assets/forestiq-learning-tasks.svg" alt="Regression, classification and clustering explained" width="100%">

- **Regression:** estimate terrain elevation in metres.
- **Classification:** predict one of seven forest-cover categories.
- **Clustering:** group similar terrain observations without using forest-cover labels to fit the clusters.

## Classifier results

The five classifiers below were evaluated on the **same 10,000-row held-out test set**. Accuracy describes overall correctness; Macro F1 gives each class equal weight and is useful when classes are imbalanced.

<img src="assets/classification-benchmark.svg" alt="Accuracy and Macro F1 results for five classifiers" width="100%">

| Classifier | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Decision Tree / Histogram Gradient Boosting | **96.70%** | **91.63%** | **93.03%** |
| K-Nearest Neighbors | **95.06%** | **87.54%** | **89.30%** |
| Support Vector Machine | **86.28%** | **75.16%** | **78.45%** |
| Logistic Regression | 72.71% | 50.00% | 51.17% |
| Naive Bayes | 64.80% | 60.18% | 53.48% |

Other tasks have their own metrics and must not be ranked against classification:

| Task | Selected method | Results |
|---|---|---|
| Elevation regression | Ridge Regression | RMSE **134.75** · MAE **107.63** · R² **0.7691** |
| Clustering | K-Means · 9 clusters | Silhouette **0.1709** · Stability ARI **0.9564** |

These are the latest checked-in experiment results, not a promise that a model will achieve the same score on a different dataset.

## Open the dashboard

**[Launch ForestIQ](https://patternrecognitionmllab.streamlit.app/)**

The app has three main destinations:

1. **Overview** — project summary and the main benchmark charts.
2. **Algorithm Results** — inspect each algorithm, tested model families, selected settings and evaluation results.
3. **All Algorithms Comparison** — compare classifiers on a shared test set, with separate sections for regression and clustering.

The **Advanced Tools** menu contains dataset exploration, data-quality checks, model recommendations, explainability, anomaly detection, prediction, live-stream replay, clustering and performance tools.

### How to use it

- Start with **Overview** to understand the project.
- Open **Algorithm Results** to learn why a model was selected.
- Use **All Algorithms Comparison** to compare model quality and inference cost.
- Open **Prediction Studio** to enter one terrain observation or upload a CSV with the required model features.

The live-stream page is a replay simulator for built-in or uploaded rows. It is not connected to a production Kafka broker or live IoT device. Monitoring and performance tools run on demand; they are not a hosted alerting service.

## Algorithms and notebooks

| Notebook | Study |
|---|---|
| [02 — Linear Regression](notebooks/02_Linear_Regression.ipynb) | Predict elevation |
| [03 — Logistic Regression](notebooks/03_Logistic_Regression.ipynb) | Classify forest cover |
| [04 — SVM](notebooks/04_SVM.ipynb) | Classify forest cover |
| [05 — KNN](notebooks/05_KNN.ipynb) | Classify forest cover |
| [06 — Naive Bayes](notebooks/06_Naive_Bayes.ipynb) | Classify forest cover |
| [07 — Decision Tree](notebooks/07_Decision_Tree.ipynb) | Decision trees and ensembles |
| [08 — K-Means](notebooks/08_KMeans.ipynb) | Discover terrain groups |

Supporting notebooks: [00 — Run the complete workflow](notebooks/00_Run_All_Notebooks_Colab.ipynb), [01 — Prepare the dataset](notebooks/01_Data_Preparation.ipynb), and [09 — Consolidate model comparisons](notebooks/09_Model_Comparison.ipynb).

## Run ForestIQ locally

Use **Python 3.14** to match the checked-in runtime and CI environment.

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

For Jupyter notebook execution, install the additional dependencies with: python -m pip install -r requirements-notebooks.txt. The notebook environment intentionally pins scikit-learn 1.6.1 for notebook execution; the Streamlit dashboard separately uses the Python 3.14 runtime pinned in requirements.txt. The Colab runner installs the notebook requirements only for experiment reruns. On Windows, `RUN_FORESTIQ.bat` is also available.

### Run the tests

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python tests/dashboard_smoke_check.py
python tests/streamlit_app_smoke.py
python tests/streamlit_http_smoke.py
```

GitHub Actions runs the same main validation workflow on pushes and pull requests to `main`.

## Repository map

| Path | What it contains |
|---|---|
| `assets/` | Project illustrations and benchmark graphics |
| `artifacts/metrics/` | Evaluation results, model cards and experiment exports |
| `artifacts/models/` | Saved model bundles used by the dashboard |
| `dashboard/` | Streamlit dashboard and comparison views |
| `notebooks/` | The ten experiment notebooks (00–09) |
| `src/` | Shared preprocessing, evaluation and model utilities |
| `tests/` | Unit tests and dashboard smoke tests |
| `streamlit_app.py` | **Single Streamlit entry point** |

## Documentation

- [Dashboard Guide](DASHBOARD_GUIDE.md) — where to find each feature and how to read the results.
- [Deployment Guide](DEPLOYMENT_GUIDE.md) — Streamlit Community Cloud and local setup.
- [Feature Engineering Guide](FEATURE_ENGINEERING_GUIDE.md) — features, preprocessing and leakage controls.
- [Run Report](RUN_REPORT.md) — experiment methods, detailed results and validation notes.
- [Final Submission Checklist](reports/FINAL_SUBMISSION_CHECKLIST.md) — release and academic review.
- [Visual Project Report (PDF)](reports/FORESTIQ_PROJECT_REPORT_VISUAL.pdf) · [Markdown source](reports/FORESTIQ_PROJECT_REPORT.md) — diagrams, classifier benchmark charts, task metrics and application architecture.

## Dataset reference

ForestIQ uses the [UCI Covertype dataset](https://archive.ics.uci.edu/dataset/31/covertype).

Blackard, J. A., & Dean, D. J. (1999). *Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables*. Computers and Electronics in Agriculture, 24(3), 131–151. [https://doi.org/10.1016/S0168-1699(99)00046-6](https://doi.org/10.1016/S0168-1699(99)00046-6)

---

<div align="center">

**ForestIQ · Pattern Recognition & Machine Learning Lab**

[Live Dashboard](https://patternrecognitionmllab.streamlit.app/) · [GitHub Repository](https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab)

</div>


## Final submission pack

- [Download Source Code ZIP](submission/ForestIQ_Source_Code.zip) — under the 10 MB direct-upload limit. Large trained model binaries are excluded from this source-only archive; the full GitHub repository retains them.
- [Three-page visual Project Report (PDF)](reports/FORESTIQ_PROJECT_REPORT_VISUAL.pdf)
- [Submission requirements matrix](reports/SUBMISSION_REQUIREMENTS_MATRIX.md)
- [Final form details](submission/FINAL_FORM_DETAILS.md)
- [Submission readiness and remaining confirmations](submission/READY_TO_SUBMIT.md)
- [Team responsibilities and work allocation](TEAM_RESPONSIBILITIES.md) — approved notebook, source-module, QA, documentation, report, and presentation ownership.
- [Team contributions record](TEAM_CONTRIBUTIONS.md) — assigned work vs. individually confirmed completion.
- [Dashboard screenshot and evidence index](submission_evidence/README.md)

![ForestIQ hosted dashboard overview](submission_evidence/dashboard_overview.png)
