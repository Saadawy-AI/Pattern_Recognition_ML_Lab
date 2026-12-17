
# ForestIQ — Pattern Recognition ML Lab

An end-to-end machine-learning benchmark and interactive analytics platform for regression, seven-class classification and unsupervised clustering using the UCI Forest CoverType dataset.

## Dataset

- 581,012 observations, 54 original predictors and 7 forest-cover classes.
- 30 m × 30 m forest-cell observations with terrain, hydrology, hillshade, wilderness and soil features.
- Loaded from the UCI Covertype dataset through scikit-learn fetch_covtype and cached locally.

## Learning tasks and algorithms

| Task | Estimator families / algorithm variants | Target / purpose |
|---|---|---|
| Regression | OLS, Ridge, Lasso, Elastic Net, SGD Regressor | Predict Elevation |
| Classification | Logistic (LBFGS, SAGA, SGD), SVM (LinearSVC, SGD-Hinge, RBF, Nystroem-RBF), KNN (Brute, KD Tree, Ball Tree), Naive Bayes (Gaussian, Multinomial, Complement, Bernoulli), Decision Trees (CART, ExtraTree) | Predict Cover_Type |
| Clustering | KMeans, MiniBatchKMeans, BisectingKMeans | Discover groups without labels |

Leakage prevention: regression excludes Elevation and Cover_Type from predictors; classification excludes Elevation; K-Means excludes both targets. Scaling, feature selection and PCA are fitted inside supervised training/CV pipelines.

## Repository structure

- notebooks/ — comprehensive algorithm notebooks, EDA, comparison and advanced experiments.
- 00_Colab_Run_All.ipynb — master Google Colab controller.
- artifacts/models/ — trained model bundles used by dashboard inference and explanations.
- artifacts/metrics/ — measured benchmark and experiment metrics.
- dashboard/app.py and streamlit_app.py — Streamlit application and cloud entry point.
- src/ — reusable feature engineering, imbalance handling, automated data cleaning, monitoring, XAI, model advisor, anomaly detection, streaming inference, performance benchmarking and multi-family experiment utilities.
- generate_algorithm_notebooks.py — reproducibly generates the seven algorithm notebooks.
- improve_notebook_cells.py — applies the shared lifecycle map, data-quality audit, EDA and task-appropriate baseline cells.
- run_notebook_smoke.py — executes all seven notebooks in reduced smoke mode and stores executed copies in an ignored output folder.
- CONTRIBUTING.md and TEAM_CONTRIBUTIONS.md — team workflow and a truthful contribution-record template.
- tests/ — unit, structure and Streamlit smoke tests.
- reports/ — report template, execution log and submission checklist.
- DEPLOYMENT_GUIDE.md — Streamlit Community Cloud and Docker deployment instructions.

## Run the experiments

1. Open 00_Colab_Run_All.ipynb in Google Colab.
2. Upload Pattern_Recognition_ML_Lab_Source.zip when prompted.
3. Run all cells. The controller executes EDA, all seven comprehensive multi-variant algorithm notebooks, Model Comparison and Advanced Experiments.
4. Download Pattern_Recognition_ML_Lab_Colab_Results.zip containing trained models, actual metrics and executed notebooks.
5. Extract the generated models into artifacts/models/ and metrics into artifacts/metrics/ before running the complete dashboard if those artifacts are not already present.

The six supervised algorithm notebooks compare multiple estimator families and parameter settings using five-fold cross-validation on training data only. Each family is selected using an independent validation slice; the final model is evaluated on a separate held-out test slice. K-Means compares several clustering implementations and cluster-count settings using held-out silhouette validation because clustering has no supervised labels.

Each algorithm notebook starts with a compact 24-stage lifecycle map, followed by the actual algorithm-specific experiment cells. Redundant per-notebook package installation and duplicate placeholder lifecycle cells have been removed. The data setup includes executable quality checks and EDA; each task has a measured dummy baseline before tuned model selection. Data integration is explicitly documented as not applicable to the current single-source dataset, while production deployment and monitoring are documented as operational responsibilities rather than falsely simulated.

Use the `generate_algorithm_notebooks.py` script to regenerate the seven algorithm notebooks. The generator automatically applies the cleaned lifecycle and diagnostic cells. Run `python run_notebook_smoke.py` for a reduced local execution check; it sets `FORESTIQ_NOTEBOOK_SMOKE=1` automatically. It uses fewer samples, two CV folds and one parameter draw, and writes to `artifacts_smoke/`. Do not use smoke outputs as final experimental results. The full notebooks default to five-fold CV and write to `artifacts/`.

Never replace reported values with estimates; use the metrics exported by a completed full run of the notebooks.

## Benchmark protocol

- Classification uses stratified train/validation/test splits and a common stratified 10,000-row validation and test evaluation slice.
- Each supervised notebook compares multiple estimator families with RandomizedSearchCV and five-fold CV. Validation data selects the family; the final test slice is untouched until that selection is complete.
- Practical training caps vary by family: linear regression variants 80,000 rows; logistic regression variants 50,000; LinearSVC/SGD-SVM 35,000; exact RBF SVC 4,000; Nystroem-RBF SVM 25,000; KNN 9,000; Naive Bayes 100,000; Decision Tree variants 120,000.
- Every family summary records its training row count, CV score, validation score, tuning time and selected parameters. The full set of sampled CV parameter trials is also exported. These differing caps must be considered when comparing accuracy and runtime.
- Classification reports Accuracy, Macro Precision, Macro Recall, Macro F1, per-class reports, confusion matrices, and score-based ROC/Precision–Recall curves when the estimator exposes usable decision scores.
- Regression reports MAE, MSE, RMSE and R² plus residual diagnostics.
- Clustering compares KMeans, MiniBatchKMeans and BisectingKMeans over several cluster-count/initialisation settings using a held-out validation silhouette. It reports Inertia, Silhouette, Davies-Bouldin and Calinski-Harabasz. External ARI/NMI against Cover_Type are diagnostic only and are not used for selecting the clustering model.
- Random seed: 42. All final scores must come from a completed full Colab run.

## Algorithm notebook outputs

Each supervised notebook saves one selected model bundle and one consolidated per-algorithm metrics row for the existing model comparison dashboard. Additional exports are kept in separate files so they do not interfere with the seven-row consolidated metric table:

- `<algorithm>_variants.csv` — validation-selected winner from each estimator family.
- `<algorithm>_cv_trials.csv` — every sampled parameter configuration and CV result.
- `<algorithm>_class_report.csv` and `<algorithm>_feature_importance.csv` — classification diagnostics.
- `artifacts/predictions/` — row-level held-out test predictions and K-Means assignments.

The K-Means notebook writes `kmeans_variants.csv`, a cluster profile table, external diagnostic metrics and stability ARI. PCA is used only for visualisation; clustering itself uses the full scaled feature space.

## Advanced experiments

- Feature engineering adds hydrology, hillshade, aspect, distance-ratio and one-hot-count features.
- Random oversampling is performed only within estimator fit, so cross-validation validation folds are not resampled.
- The advanced notebook compares original and engineered feature sets, baseline vs oversampling for all five classifiers, per-class reports and repeated-subsample robustness.
- Advanced experiment CSVs are kept separate from original benchmark metrics.
- Model Monitoring checks on-demand feature and prediction drift using PSI and KS statistics. The page is not a scheduled alerting service and does not calculate accuracy drift without ground truth.

## Interactive dashboard

Run locally:

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run dashboard/app.py

Dashboard pages:

1. Overview — project snapshot and benchmark highlights.
2. Dataset Explorer — data preview, distributions, correlations and CSV export.
3. Data Quality Studio — automatic type coercion, missing/infinite/out-of-range repair, duplicate removal, one-hot consistency repair and downloadable audit.
4. Model Arena — compare classification, regression and clustering metrics.
5. Model Advisor — ranks measured classifiers using balanced performance, minority-class recall or overall accuracy.
6. Explainability & Importance — global permutation importance, local model-agnostic SHAP explanations and feature-perturbation sensitivity.
7. Anomaly Detection — reference-trained Isolation Forest flags unusual observations.
8. Algorithm Guide — algorithm descriptions and recorded metrics.
9. Prediction Studio — regression/classification predictions from dataset samples, cleaned CSV uploads or a manual single-row form.
10. Live Prediction Stream — automatically scores replayed dataset/CSV rows in two-second windows with start, pause, reset and rolling history.
11. Clustering Studio — K-Means cluster assignment from samples or cleaned CSV uploads.
12. Experiment Monitor — training sample sizes, search time, fit time and tuned parameters.
13. Performance Lab — local artifact-load, latency, p95 and throughput microbenchmarks at multiple batch sizes.
14. Model Monitoring — on-demand feature and prediction drift.

Prediction, clustering, anomaly detection, monitoring and stream-playback CSV inputs accept up to 50,000 rows and require the selected model's feature columns. Extra columns are ignored. The shared cleaner coerces numeric values, imputes missing/non-numeric/infinite/domain-invalid cells, repairs soil/wilderness one-hot groups, optionally removes duplicate rows and exposes a per-feature audit. Download cleaned data and cleaning reports before using them downstream. Results can be exported as CSV.

### Interpretation notes

Permutation importance is measured on labeled evaluation data and reflects the decrease in score after shuffling one feature. Correlated features can share or mask importance.

SHAP explains one selected prediction relative to a background sample. For multiclass classification, the dashboard explains the predicted class probability. SHAP dependencies are included in requirements.

The quick local sensitivity explanation replaces one feature at a time with its reference median/mode. It is not additive and should not be interpreted causally.

The Model Advisor ranks existing benchmark results; it is not a separate meta-learning model and cannot guarantee the best model for an unrelated dataset.

Isolation Forest identifies observations that look unusual relative to the selected reference sample. Outliers should be reviewed in context rather than treated as automatic data errors.

## Tests

    python -m unittest discover -s tests -v
    python tests/streamlit_app_smoke.py

The dashboard smoke suite runs in offline test mode with a deterministic synthetic sample. The actual app downloads and caches the UCI dataset on its first normal launch.

## Docker

    docker compose up --build -d

Open http://localhost:8501. Dataset cache persists in a Docker volume. See DOCKER_GUIDE.md.

## Data cleaning, streaming and performance notes

The automatic cleaner is a model-input preparation step, not a substitute for expert review of original source records. It uses the uploaded batch's median/mode when possible and documented defaults when an entire feature column is unusable. It reports imputation, duplicate-removal and one-hot-repair counts. For scientific reporting, retain the raw upload as the source of truth.

The Live Prediction Stream is a replay simulator that auto-processes a selected dataset/CSV every two seconds. It demonstrates continuous inference and bounded rolling history; it is not a Kafka/IoT connector or a production ingestion service.

The Performance Lab reports local model-load time, artifact size, repeated inference latency, p95 latency and rows/second for several batch sizes. The dashboard also uses cached model/dataset loading and chunked prediction for large batches. Benchmark values are machine-dependent microbenchmarks, not production SLAs.

## Online deployment

The repository includes streamlit_app.py for Streamlit Community Cloud, Python 3.11 runtime configuration, PORT-aware Docker packaging and a GitHub Actions workflow for tests and image builds.

A live hosted URL is not included yet. Deploy by connecting this repository in Streamlit Community Cloud, selecting branch main and setting the Main file path to streamlit_app.py. See DEPLOYMENT_GUIDE.md. Actual publishing still requires the repository owner to complete the cloud-provider authorization and deployment.

## Dataset citation

Blackard, J. A., & Dean, D. J. (1999). Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables. Computers and Electronics in Agriculture, 24(3), 131–151. UCI Machine Learning Repository, Covertype.

## End-to-End ML Lifecycle in Every Algorithm Notebook

Each of the seven algorithm notebooks now contains a structured 24-stage lifecycle:
Problem Definition, Data Collection, Data Integration, Data Understanding, EDA,
Data Quality Assessment, Data Cleaning, Data Preprocessing, Data Splitting,
Feature Engineering, Feature Extraction, Feature Selection, Dimensionality
Reduction, Imbalance Handling, Baseline Modeling, Model Selection, Model
Training, Cross-Validation, Hyperparameter Optimization, Model Evaluation,
Robustness Validation, Model Serialization, Deployment, and Monitoring.

The lifecycle cells include executable dataset/schema audits, missingness and
duplicate checks, target distribution and baseline diagnostics, feature-schema
inspection, and operational deployment/monitoring checklists. Existing model
experiment cells compare multiple estimator families and parameter settings.
For supervised algorithms, each family has its own randomized search with
five-fold CV in full mode and validation-based family selection before a
single final test evaluation. K-Means compares KMeans, MiniBatchKMeans and
BisectingKMeans using held-out silhouette, internal cluster metrics and
multi-seed stability diagnostics. Some stages (such as multi-source integration
or production monitoring) are documented as operational procedures because
the current UCI benchmark is a static single-source dataset and no live
production telemetry source is connected.
