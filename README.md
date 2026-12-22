# ForestIQ — Pattern Recognition & Machine Learning Lab

[![Build and Test](https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab/actions/workflows/build-test.yml/badge.svg?branch=main)](https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab/actions/workflows/build-test.yml)
[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://patternrecognitionmllab.streamlit.app/)

**ForestIQ** is an end-to-end pattern-recognition project built around the UCI Forest CoverType dataset. It combines seven algorithm studies, reproducible Jupyter notebooks, leakage-aware model evaluation, saved model artifacts, statistical comparisons, and an interactive Streamlit dashboard.

**[Open the live ForestIQ dashboard](https://patternrecognitionmllab.streamlit.app/)** · **[Explore the notebooks](notebooks/)** · **[Read the experiment report](RUN_REPORT.md)**

---

## Project at a glance

| Area | Details |
|---|---|
| Dataset | UCI Forest CoverType |
| Dataset size | 581,012 observations, 54 original predictors, 7 cover classes |
| Learning tasks | Elevation regression, multiclass cover-type classification, unsupervised clustering |
| Algorithm studies | Linear Regression, Logistic Regression, SVM, KNN, Naive Bayes, Decision Tree / ensembles, K-Means |
| Experiment workflow | Data preparation, EDA, feature engineering, cross-validation, validation-based model selection, held-out evaluation |
| Dashboard | Streamlit, Plotly, model inference, explainability, monitoring and performance tools |
| Reproducibility | Ten canonical notebooks, shared utilities, exported metrics and automated tests |

## Live application

The public application is hosted on Streamlit Community Cloud:

**https://patternrecognitionmllab.streamlit.app/**

The dashboard is organized around three main workspaces:

- **Overview** — benchmark health, dataset context and model highlights.
- **Algorithm Results** — per-algorithm metrics, tested estimator families, selected hyperparameters and parameter-trial comparisons.
- **All Algorithms Comparison** — task-aware comparison of classification, regression and clustering results.

Additional tools cover dataset exploration, data quality, model recommendations, explainability, anomaly detection, prediction, stream replay, clustering, experiment monitoring and performance analysis.

> The Live Prediction Stream is a controlled replay simulator. It demonstrates incremental inference from built-in or uploaded rows; it is not connected to a production Kafka broker or live IoT source. Monitoring tools run on demand and do not provide scheduled alerts or persistent production telemetry.

## Latest benchmark snapshot

The five Cover_Type classifiers below were evaluated on the **same 10,000-row held-out test set**. Accuracy should be interpreted alongside Macro F1 and balanced accuracy because the target classes are imbalanced.

### Multiclass classification

| Algorithm | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Decision Tree / Histogram Gradient Boosting | **96.70%** | **91.63%** | **93.03%** |
| KNN | **95.06%** | **87.54%** | **89.30%** |
| Support Vector Machines | **86.28%** | **75.16%** | **78.45%** |
| Logistic Regression | 72.71% | 50.00% | 51.17% |
| Naive Bayes | 64.80% | 60.18% | 53.48% |

### Regression and clustering

| Task | Selected model | Evaluation |
|---|---|---|
| Elevation regression | Ridge Regression | RMSE: **134.75** · MAE: **107.63** · R²: **0.7691** |
| Unsupervised clustering | K-Means (9 clusters) | Silhouette: **0.1709** · Stability ARI mean: **0.9564** |

The K-Means external ARI against Cover_Type is **0.0146** and is reported only as a post-hoc diagnostic. Cover_Type is not used to fit or select clusters. Classification, regression and clustering metrics are task-specific and must not be ranked against one another.

For methodology, full per-class metrics, selected SVM settings, artifact details and validation evidence, see [RUN_REPORT.md](RUN_REPORT.md).

## Algorithms and experiments

| Notebook | Study | Main comparisons |
|---|---|---|
| [02 — Linear Regression](notebooks/02_Linear_Regression.ipynb) | Predict Elevation | OLS, Ridge, Lasso, Elastic Net and SGDRegressor |
| [03 — Logistic Regression](notebooks/03_Logistic_Regression.ipynb) | Predict Cover_Type | LBFGS, SAGA, Liblinear and SGD-based logistic variants |
| [04 — SVM](notebooks/04_SVM.ipynb) | Predict Cover_Type | LinearSVC, SGD-Hinge, linear/RBF SVC and Nystroem-RBF |
| [05 — KNN](notebooks/05_KNN.ipynb) | Predict Cover_Type | Brute, KD-Tree, Ball-Tree and Radius Neighbors |
| [06 — Naive Bayes](notebooks/06_Naive_Bayes.ipynb) | Predict Cover_Type | Gaussian, Multinomial, Complement, Bernoulli and Categorical NB |
| [07 — Decision Tree](notebooks/07_Decision_Tree.ipynb) | Predict Cover_Type | CART, ExtraTree, Random Forest and Histogram Gradient Boosting |
| [08 — K-Means](notebooks/08_KMeans.ipynb) | Discover groups | KMeans, MiniBatchKMeans and BisectingKMeans |

The workflow is coordinated by two additional notebooks:

- [00 — Colab master runner](notebooks/00_Run_All_Notebooks_Colab.ipynb) executes the canonical workflow in dependency order.
- [01 — Data Preparation](notebooks/01_Data_Preparation.ipynb) downloads and prepares the shared dataset, performs EDA and data-quality checks, and exports the processed data contract.
- [09 — Model Comparison](notebooks/09_Model_Comparison.ipynb) validates and consolidates the exported results across algorithm studies.

## Evaluation methodology

The project is designed to make model comparisons more reliable and easier to audit:

1. **Shared data preparation:** the canonical preparation notebook creates one documented processed dataset used by the algorithm notebooks.
2. **Leakage-aware pipelines:** learned scaling, feature selection, dimensionality reduction and feature engineering are fitted inside the relevant training and cross-validation pipelines.
3. **Separate model selection and final evaluation:** estimator families are compared with cross-validation and selected using a validation split. The held-out test set is used only for final evaluation.
4. **Comparable classifier evaluation:** the five Cover_Type classifiers use identical held-out test-row IDs and labels. Notebook 09 checks this shared test contract before paired comparisons.
5. **Task-appropriate metrics:** classification reports accuracy, balanced accuracy, precision, recall, Macro/Weighted F1 and supported ROC/PR diagnostics. Regression reports MAE, RMSE and R². Clustering uses internal quality and stability metrics; target labels are excluded from clustering inputs.
6. **Transparent experiment records:** parameter trials, family comparisons, model cards, benchmark manifests and diagnostic exports are stored under `artifacts/`.

Training caps and search budgets can differ by estimator family for computational practicality. They are recorded in the experiment artifacts and should be considered when interpreting fit time and model quality.

## Technology stack

- **Language and data:** Python, NumPy, pandas, SciPy, PyArrow
- **Machine learning:** scikit-learn, SHAP
- **Visualization and application:** Streamlit, Plotly, Matplotlib
- **Experiments:** Jupyter, Jupyter nbconvert, Google Colab
- **Quality:** unittest, Streamlit AppTest, GitHub Actions

## Run locally

Use Python 3.14 to match the GitHub Actions validation environment and the pinned runtime dependencies.

### 1. Create an environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3.14 -m venv .venv
source .venv/bin/activate
```

### 2. Install dashboard dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Start the dashboard

```bash
streamlit run streamlit_app.py
```

On Windows, you can also launch the local dashboard with `RUN_FORESTIQ.bat`.

## Run tests

Install development and notebook-smoke dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run the automated checks:

```bash
python -m compileall -q src dashboard tests streamlit_app.py
python -m unittest discover -s tests -v
python tests/dashboard_smoke_check.py
python tests/streamlit_app_smoke.py
python tests/streamlit_http_smoke.py
```

The HTTP smoke test starts a local Streamlit process and checks its health endpoint and entry point. GitHub Actions runs the validation workflow on pushes to `main` and pull requests targeting `main`.

## Run the notebooks

For a lightweight local pipeline check, install the development requirements and run:

```bash
python run_notebook_smoke.py
```

The smoke runner executes notebooks 01–09 in order and writes executed copies to the ignored `notebook_smoke_outputs/` directory.

For the full experiment workflow, open [notebooks/00_Run_All_Notebooks_Colab.ipynb](notebooks/00_Run_All_Notebooks_Colab.ipynb) in Google Colab:

1. Run the setup cells and allow the notebook to install `requirements-notebooks.txt`.
2. Set `RUN_MODE = "smoke"` for a short pipeline verification or `RUN_MODE = "full"` for the full experiment searches.
3. Run all cells in order. Data preparation runs first, followed by algorithm notebooks 02–08 and the consolidated comparison in notebook 09.
4. Review the generated metrics and downloadable results archive.

The notebooks are the source of truth for the experiments. Shared code in `src/` contains reusable runtime and evaluation utilities.

## Repository structure

```text
.
├── .github/workflows/       # GitHub Actions validation
├── .streamlit/              # Streamlit app configuration
├── artifacts/
│   ├── metrics/             # Metrics, trials, model cards and benchmark manifests
│   └── models/              # Seven serialized model bundles
├── dashboard/               # Streamlit application and dashboard views
├── data/                    # Generated / cached dataset locations (git-ignored)
├── notebooks/               # Ten canonical notebooks (00–09)
├── reports/                 # Submission checklist, report template and archived baseline
├── src/                     # Reusable preprocessing, feature and evaluation modules
├── tests/                   # Unit, artifact, notebook and dashboard smoke tests
├── streamlit_app.py         # Streamlit Community Cloud entry point
├── requirements.txt         # Pinned dashboard/runtime dependencies
├── requirements-dev.txt     # Runtime + testing / notebook-smoke dependencies
└── requirements-notebooks.txt # Lightweight Colab dependencies
```

## Documentation

| Document | Purpose |
|---|---|
| [Dashboard Guide](DASHBOARD_GUIDE.md) | Dashboard pages, behavior and metric interpretation |
| [Deployment Guide](DEPLOYMENT_GUIDE.md) | Streamlit Community Cloud and local deployment |
| [Feature Engineering Guide](FEATURE_ENGINEERING_GUIDE.md) | Feature representations, preprocessing and leakage controls |
| [Run Report](RUN_REPORT.md) | Latest benchmark results, selected settings and validation record |
| [Contributing](CONTRIBUTING.md) | Branch, pull-request and testing workflow |
| [Submission Checklist](reports/FINAL_SUBMISSION_CHECKLIST.md) | Final academic and release checks |

## Dataset

ForestIQ uses the [UCI Covertype dataset](https://archive.ics.uci.edu/dataset/31/covertype).

Blackard, J. A., & Dean, D. J. (1999). *Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables*. Computers and Electronics in Agriculture, 24(3), 131–151. https://doi.org/10.1016/S0168-1699(99)00046-6

---

**Project:** ForestIQ — Pattern Recognition ML Lab  
**Primary branch:** `main`  
**Dashboard:** https://patternrecognitionmllab.streamlit.app/
