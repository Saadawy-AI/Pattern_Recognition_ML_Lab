# ForestIQ — Pattern Recognition Project Report

> This is a report template populated with the latest verified benchmark snapshot. Complete the team/course metadata and add any required screenshots before academic submission.

## Project information

| Field | Details |
|---|---|
| Project | ForestIQ — Pattern Recognition & Machine Learning Lab |
| Dataset | UCI Forest CoverType |
| Team / section | [Complete with verified details] |
| Team members | [Add actual names and student IDs according to submission rules] |
| Course / instructor | [Complete] |
| Submission date | [Complete] |
| Repository | https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab |
| Live dashboard | https://patternrecognitionmllab.streamlit.app/ |

## 1. Executive summary

ForestIQ is a reproducible machine-learning laboratory for three pattern-recognition tasks: Elevation regression, multiclass Forest Cover_Type classification and unsupervised clustering. The project includes ten canonical Jupyter notebooks, seven algorithm studies, leakage-aware preprocessing and model selection, exported experiment artifacts, automated tests and an interactive Streamlit dashboard.

## 2. Dataset and objectives

The UCI Forest CoverType dataset contains 581,012 observations, 54 original predictor variables and seven forest-cover classes. Each observation describes a 30 m × 30 m forest cell using cartographic and environmental variables.

The project addresses:
- **Regression:** estimate Elevation from the remaining predictors.
- **Classification:** predict one of the seven Cover_Type classes.
- **Clustering:** discover groups without using target labels during fitting or model selection.

## 3. Methodology

The canonical workflow is:

1. Data acquisition, exploratory analysis and data-quality validation.
2. Shared cleaning and export of the processed dataset.
3. Fold-local feature engineering, scaling, feature selection and dimensionality reduction where applicable.
4. Five-fold cross-validation and hyperparameter search within each algorithm study.
5. Validation-based estimator-family selection.
6. Final evaluation on the held-out test data.
7. Consolidation, integrity checks and paired comparisons in notebook 09.

The five Cover_Type classifiers share the same 10,000-row held-out test set. Notebook 09 verifies shared test-row IDs and labels before paired statistical comparisons. K-Means excludes Cover_Type from all fitting and selection stages; external ARI is reported only as a post-hoc diagnostic.

Search spaces and training caps differ by estimator family for computational practicality. These differences are recorded in the experiment artifacts and should be considered when comparing model quality and runtime.

## 4. Algorithms

| Learning task | Algorithm study | Families / variants explored |
|---|---|---|
| Regression | Linear Regression | OLS, Ridge, Lasso, Elastic Net, SGDRegressor |
| Classification | Logistic Regression | LBFGS, SAGA, Liblinear, SGD logistic |
| Classification | SVM | LinearSVC, SGD-Hinge, linear/RBF SVC, Nystroem-RBF |
| Classification | KNN | Brute, KD-Tree, Ball-Tree, Radius Neighbors |
| Classification | Naive Bayes | Gaussian, Multinomial, Complement, Bernoulli, Categorical |
| Classification | Decision Tree / ensembles | CART, ExtraTree, Random Forest, Histogram Gradient Boosting |
| Clustering | K-Means | KMeans, MiniBatchKMeans, BisectingKMeans |

## 5. Latest verified results

### 5.1 Classification — shared 10,000-row test set

| Algorithm | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Decision Tree / Histogram Gradient Boosting | **96.70%** | **91.63%** | **93.03%** |
| KNN | **95.06%** | **87.54%** | **89.30%** |
| Support Vector Machines | **86.28%** | **75.16%** | **78.45%** |
| Logistic Regression | 72.71% | 50.00% | 51.17% |
| Naive Bayes | 64.80% | 60.18% | 53.48% |

### 5.2 Regression

| Selected model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Ridge Regression | 134.75 | 107.63 | 0.7691 |

### 5.3 Clustering

| Selected model | Clusters | Silhouette | Stability ARI mean | External ARI |
|---|---:|---:|---:|---:|
| K-Means | 9 | 0.1709 | 0.9564 | 0.0146* |

*External ARI is a diagnostic comparison against Cover_Type after unsupervised fitting; it is not a training or selection objective.

## 6. Dashboard and software implementation

The Streamlit dashboard provides benchmark overviews, per-algorithm analysis, cross-algorithm comparisons, parameter-trial inspection, dataset exploration, data-quality checks, explainability, anomaly detection, batch and manual prediction, stream replay, clustering, experiment monitoring and performance benchmarking.

The stream replay is a simulator, not a live event-broker integration. Drift and performance tools are interactive diagnostics and do not constitute scheduled production monitoring.

## 7. Reproducibility and validation

The repository contains the source notebooks, shared preprocessing and evaluation modules, trained model bundles, metrics, model cards, test modules and GitHub Actions workflow.

Latest verified repository checks:
- Root test suite: 111 passed in the local validation run.
- Streamlit AppTest: all 16 dashboard pages and tested interactions passed.
- Model artifact smoke test: all seven bundles loaded and produced predictions or cluster assignments.
- Notebook JSON validation: all ten canonical notebooks passed.
- GitHub Actions PR validation: successful.
- GitHub Actions post-merge validation on `main`: successful.
- GitHub Actions documentation-update validation: successful.

## 8. Limitations and future work

- Training caps and hyperparameter search budgets differ by model family.
- Classification accuracy should be interpreted alongside Macro F1, balanced accuracy and class-level recall.
- Clustering internal scores measure geometric structure and do not demonstrate agreement with the cover-type labels.
- The stream page replays rows rather than consuming a live Kafka or IoT stream.
- Monitoring is on demand; persistent historical telemetry and alerts are not implemented.
- Cloud HTTP health checks confirm the app entry point is reachable but are not a manual browser test of every interaction.

Potential extensions include a true event-stream connector, scheduled monitoring with persistent storage and alerts, broader browser-based end-to-end tests, and additional model diagnostics.

## 9. References

Blackard, J. A., & Dean, D. J. (1999). Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables. *Computers and Electronics in Agriculture*, 24(3), 131–151. https://doi.org/10.1016/S0168-1699(99)00046-6

UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/31/covertype

## 10. Submission material to complete

- [ ] Add verified team, course and instructor details.
- [ ] Add approved dashboard and notebook screenshots.
- [ ] Review the final text and format it according to the course rubric.
- [ ] Export and review the final PDF report.
