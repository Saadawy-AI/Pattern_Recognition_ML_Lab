<div align="center">

<img src="assets/forestiq-hero.svg" alt="ForestIQ — forest terrain and machine-learning illustration" width="920">

# ForestIQ
### Pattern Recognition & Machine Learning Lab

**From terrain observations to explainable model comparisons.**

An end-to-end machine-learning study of the UCI Forest CoverType dataset, combining classification, elevation regression, clustering, reproducible Jupyter experiments, and an interactive Streamlit application.

[![Build and Test](https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab/actions/workflows/build-test.yml/badge.svg?branch=main)](https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab/actions/workflows/build-test.yml)
[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/Dataset-UCI%20Covertype-2E8B57)](https://archive.ics.uci.edu/dataset/31/covertype)

[**Launch the live dashboard**](https://patternrecognitionmllab.streamlit.app/) · [Browse the notebooks](notebooks/) · [Read the experiment report](RUN_REPORT.md) · [View the project report](reports/FORESTIQ_PROJECT_REPORT_VISUAL.pdf)

</div>

---

## Contents

- [Project overview](#project-overview)
- [Dataset](#dataset)
- [Machine-learning tasks](#machine-learning-tasks)
- [Benchmark results](#benchmark-results)
- [Interactive dashboard](#interactive-dashboard)
- [Methodology and reliability](#methodology-and-reliability)
- [Repository structure](#repository-structure)
- [Notebooks](#notebooks)
- [Run locally](#run-locally)
- [Tests and validation](#tests-and-validation)
- [Documentation and deliverables](#documentation-and-deliverables)
- [Limitations](#limitations)
- [Dataset citation](#dataset-citation)

## Project overview

ForestIQ is a practical **pattern-recognition and machine-learning lab** built around the UCI Forest CoverType dataset. The project studies how cartographic and terrain measurements can support three different analytical tasks:

1. **Classification** — predict one of seven forest-cover types.
2. **Regression** — estimate terrain elevation in metres.
3. **Clustering** — discover groups of similar terrain observations without using forest-cover labels to fit the clusters.

The repository contains the complete experiment workflow: data preparation, exploratory analysis, feature engineering, model selection, evaluation, saved model artifacts, automated tests, and a Streamlit dashboard for exploring the results.

### At a glance

| Project component | Details |
|---|---|
| Dataset | UCI Forest CoverType |
| Observations | **581,012** |
| Original predictors | **54** |
| Classification target | 7 forest-cover classes |
| Learning tasks | Classification, regression, clustering |
| Model studies | 5 classifier families, 5 regression estimator families, 3 clustering approaches |
| Experiments | 10 canonical notebooks (`00`–`09`) |
| Interactive application | Streamlit |
| Main application entry point | `streamlit_app.py` |

## Dataset

The UCI Covertype dataset contains forest-area observations described by cartographic variables. Its predictors include elevation, aspect, slope, horizontal and vertical distances to hydrology, distances to roads and fire points, hillshade measurements, wilderness-area indicators, and soil-type indicators.

<img src="assets/forestiq-workflow.svg" alt="ForestIQ workflow: data preparation, modelling, evaluation and dashboard" width="100%">

| Dataset property | Value |
|---|---:|
| Rows | 581,012 |
| Predictor columns | 54 |
| Target classes | 7 |
| Missing values in the prepared source snapshot | 0 |
| Duplicate rows in the prepared source snapshot | 0 |

The project treats each target according to its task: `Cover_Type` is the classification target, `Elevation` is the regression target, and the clustering workflow does not use `Cover_Type` to fit clusters.

Dataset source: [UCI Machine Learning Repository — Covertype](https://archive.ics.uci.edu/dataset/31/covertype).

## Machine-learning tasks

<img src="assets/forestiq-learning-tasks.svg" alt="ForestIQ classification, regression and clustering tasks" width="100%">

### 1. Classification

Predict the forest-cover category from the available cartographic predictors. The experiment compares Logistic Regression, Support Vector Machines, K-Nearest Neighbors, Naive Bayes, and tree-based models.

### 2. Regression

Estimate elevation from the remaining terrain and cartographic predictors. The notebook evaluates multiple linear-model families, including Ordinary Least Squares, Ridge, Lasso, Elastic Net, and SGD-based regression.

### 3. Clustering

Explore unsupervised terrain groupings using K-Means and related centroid-based approaches. Cluster quality is evaluated with internal clustering metrics and repeatability checks; the cover-type label is used only for a separate diagnostic comparison, not as a fitting input.

## Benchmark results

### Classification benchmark

All five classifiers below were evaluated on the **same 10,000-row held-out test set**. Accuracy is shown alongside balanced accuracy and Macro F1 because the target classes are imbalanced.

<img src="assets/classification-benchmark.svg" alt="ForestIQ classifier accuracy and Macro F1 benchmark" width="100%">

| Classifier | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Histogram Gradient Boosting (tree study) | **96.70%** | **91.63%** | **93.03%** |
| K-Nearest Neighbors | **95.06%** | **87.54%** | **89.30%** |
| Support Vector Machine (RBF) | **86.28%** | **75.16%** | **78.45%** |
| Logistic Regression | 72.71% | 50.00% | 51.17% |
| Naive Bayes | 64.80% | 60.18% | 53.48% |

### Regression and clustering

These tasks answer different questions and use different metrics. Their results should **not** be ranked against the classification scores.

| Task | Selected method | Test / evaluation metrics |
|---|---|---|
| Elevation regression | Ridge Regression | RMSE **134.75 m** · MAE **107.63 m** · R² **0.7691** |
| Terrain clustering | K-Means · 9 clusters | Silhouette **0.1709** · Stability ARI **0.9564** · External ARI **0.0146** |

The external clustering ARI is a diagnostic comparison with the known cover-type labels; it is not a training objective. A low external ARI indicates that the discovered groups do not simply reproduce the seven cover-type labels.

> **Result interpretation:** These values represent the checked-in experiment snapshot. Model performance may differ on new samples, geographic regions, or data collected under different conditions. See [RUN_REPORT.md](RUN_REPORT.md) for the experiment protocol, selected settings, validation evidence, and interpretation notes.

## Interactive dashboard

<div align="center">

[**Open ForestIQ Dashboard**](https://patternrecognitionmllab.streamlit.app/)

<img src="submission_evidence/dashboard_overview.png" alt="ForestIQ Streamlit dashboard overview" width="920">

</div>

The Streamlit application turns the experiment artifacts into an interactive interface. It uses one application entry point: `streamlit_app.py`.

### Main destinations

| Dashboard area | What it provides |
|---|---|
| **Overview** | Dataset introduction, task summary, and headline benchmark charts |
| **Algorithm Results** | Model-family details, evaluated configurations, selected parameters, and metrics |
| **All Algorithms Comparison** | Side-by-side classifier comparison, with separate regression and clustering results |

### Advanced tools

The **Advanced Tools** area groups specialist functionality:

- Dataset Explorer and Data Quality Studio
- Model Arena and Model Advisor
- Feature importance and explainability
- Anomaly Detection
- Algorithm Guide
- Single-row and batch Prediction Studio
- Live Prediction Stream replay
- Clustering Studio
- Experiment Monitor and Performance Lab
- On-demand Model Monitoring and drift checks

For a page-by-page explanation, see the [Dashboard Guide](DASHBOARD_GUIDE.md).

## Methodology and reliability

The project emphasizes comparable experiments and transparent evaluation:

- **Separate targets by task:** classification, regression, and clustering use their own target definitions and evaluation methods.
- **Leakage-aware pipelines:** preprocessing, scaling, feature selection, and dimensionality reduction are fitted inside model pipelines rather than on the complete dataset before splitting.
- **Feature engineering:** derived terrain and hydrology features are evaluated within the modelling workflow.
- **Model selection:** estimator families and parameter configurations are compared using recorded validation and cross-validation results.
- **Shared classifier test set:** the five headline classifiers use the same held-out rows for paired comparison.
- **Saved artifacts:** model bundles and consolidated metric exports are stored under `artifacts/`.
- **Automated checks:** unit tests, notebook validation, model-artifact checks, and Streamlit smoke tests are part of the repository validation workflow.

Training sample sizes and tuning budgets can differ by estimator because of computational constraints. Consult the experiment report before interpreting runtime or comparing model-training cost.

## Repository structure

| Path | Purpose |
|---|---|
| `assets/` | Project illustrations and benchmark graphics |
| `artifacts/metrics/` | Consolidated metrics, model cards, and experiment exports |
| `artifacts/models/` | Saved model bundles used by the dashboard |
| `dashboard/` | Streamlit pages, components, and visualizations |
| `data/` | Dataset files and prepared data used by the workflow |
| `notebooks/` | Canonical Jupyter experiment notebooks (`00`–`09`) |
| `src/` | Shared preprocessing, feature engineering, evaluation, and model utilities |
| `tests/` | Unit tests and dashboard/notebook smoke checks |
| `reports/` | Project reports and submission documentation |
| `submission/` | Final source archive, report, and submission materials |
| `streamlit_app.py` | Single Streamlit application entry point |
| `requirements.txt` | Dashboard runtime dependencies |
| `requirements-notebooks.txt` | Notebook experiment dependencies |
| `requirements-dev.txt` | Development and test dependencies |

## Notebooks

Run the notebooks in sequence for the complete experiment workflow. The master notebook can orchestrate the numbered notebooks.

| Notebook | Main focus |
|---|---|
| [00 — Run All Notebooks](notebooks/00_Run_All_Notebooks_Colab.ipynb) | Master workflow for running notebooks 01–09 |
| [01 — Data Preparation](notebooks/01_Data_Preparation.ipynb) | Dataset loading, quality checks, exploration, and preparation |
| [02 — Linear Regression](notebooks/02_Linear_Regression.ipynb) | Elevation prediction with linear-model families |
| [03 — Logistic Regression](notebooks/03_Logistic_Regression.ipynb) | Forest-cover classification |
| [04 — SVM](notebooks/04_SVM.ipynb) | Support Vector Machine experiments |
| [05 — KNN](notebooks/05_KNN.ipynb) | Nearest-neighbour classification |
| [06 — Naive Bayes](notebooks/06_Naive_Bayes.ipynb) | Probabilistic classification |
| [07 — Decision Tree](notebooks/07_Decision_Tree.ipynb) | Tree models and ensemble comparisons |
| [08 — K-Means](notebooks/08_KMeans.ipynb) | Unsupervised terrain clustering |
| [09 — Model Comparison](notebooks/09_Model_Comparison.ipynb) | Consolidated evaluation and cross-algorithm comparison |

## Run locally

### Requirements

- Python **3.14** for the Streamlit runtime in `requirements.txt`
- Git
- A virtual environment (recommended)

### 1. Clone the repository

~~~bash
git clone https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab.git
cd Pattern_Recognition_ML_Lab
~~~

### 2. Create and activate a virtual environment

~~~bash
python -m venv .venv
~~~

Windows PowerShell:

~~~powershell
.venv\Scripts\Activate.ps1
~~~

macOS / Linux:

~~~bash
source .venv/bin/activate
~~~

### 3. Install dashboard dependencies

~~~bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

### 4. Start the dashboard

~~~bash
streamlit run streamlit_app.py
~~~

Streamlit will print the local application URL in the terminal.

### Run the notebooks

Install the separate notebook dependencies:

~~~bash
python -m pip install -r requirements-notebooks.txt
~~~

The notebook environment intentionally uses its own scikit-learn pin, separate from the Python 3.14 dashboard runtime. For the guided workflow, open `notebooks/00_Run_All_Notebooks_Colab.ipynb` in Google Colab and follow the notebook instructions.

On Windows, `RUN_FORESTIQ.bat` is also provided as a local launch helper.

## Tests and validation

Install the development dependencies:

~~~bash
python -m pip install -r requirements-dev.txt
~~~

Run the automated checks:

~~~bash
python -m unittest discover -s tests -v
python tests/dashboard_smoke_check.py
python tests/streamlit_app_smoke.py
python tests/streamlit_http_smoke.py
~~~

The GitHub Actions workflow validates the project on pushes and pull requests to `main`. The current workflow status is shown by the badge at the top of this README.

## Documentation and deliverables

| Resource | Description |
|---|---|
| [Dashboard Guide](DASHBOARD_GUIDE.md) | Dashboard navigation, tools, metrics, and limitations |
| [Deployment Guide](DEPLOYMENT_GUIDE.md) | Local setup and Streamlit Community Cloud deployment |
| [Feature Engineering Guide](FEATURE_ENGINEERING_GUIDE.md) | Feature construction, preprocessing, and leakage controls |
| [Run Report](RUN_REPORT.md) | Experiment results, parameter choices, and validation record |
| [Visual Project Report (PDF)](reports/FORESTIQ_PROJECT_REPORT_VISUAL.pdf) | Illustrated project report |
| [Project Report (PDF)](reports/FORESTIQ_PROJECT_REPORT.pdf) | PDF report |
| [Source Code ZIP](submission/ForestIQ_Source_Code.zip) | Packaged source-code submission |
| [Submission Checklist](reports/FINAL_SUBMISSION_CHECKLIST.md) | Final project review checklist |
| [Submission Requirements Matrix](submission/SUBMISSION_REQUIREMENTS_MATRIX.md) | Mapping of submission requirements to evidence |
| [Team Responsibilities](TEAM_RESPONSIBILITIES.md) | Planned work areas and ownership |
| [Team Contributions](TEAM_CONTRIBUTIONS.md) | Recorded team contributions |

## Limitations

- The **Live Prediction Stream** is a row-replay simulator using built-in or uploaded data. It is not connected to a production Kafka broker, MQTT service, or live IoT device.
- **Model Monitoring** and drift checks run on demand. The project does not provide a continuously scheduled monitoring service or automatic alerting.
- Performance measurements are local experiment results, not production-serving SLAs.
- The public dashboard is intended for demonstration and educational analysis. Do not upload confidential or sensitive data.
- Results from this dataset should not be assumed to generalize to every forest region without external validation.

## Dataset citation

ForestIQ uses the [UCI Covertype dataset](https://archive.ics.uci.edu/dataset/31/covertype).

Blackard, J. A., & Dean, D. J. (1999). *Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables*. **Computers and Electronics in Agriculture, 24**(3), 131–151. https://doi.org/10.1016/S0168-1699(99)00046-6

---

<div align="center">

**ForestIQ · Pattern Recognition & Machine Learning Lab**

[Live Dashboard](https://patternrecognitionmllab.streamlit.app/) · [GitHub Repository](https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab) · [UCI Dataset](https://archive.ics.uci.edu/dataset/31/covertype)

</div>

<!-- Profile repository ordering refresh: position 2 of 14 -->
