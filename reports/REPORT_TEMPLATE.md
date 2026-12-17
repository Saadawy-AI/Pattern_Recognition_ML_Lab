
# Pattern Recognition Lab — Final Report

**Project:** A Comprehensive Machine Learning Benchmarking & Interactive Analytics Platform  
**Dataset:** UCI Forest CoverType (Covertype)  
**Team:** [Add team number and members]

## 1. Objective and dataset

This project builds a reproducible platform for three pattern-recognition tasks: regression, multiclass classification and unsupervised clustering. The UCI Forest CoverType dataset contains 581,012 observations, 54 original predictors and seven forest-cover classes. Each observation represents a 30 m × 30 m forest cell.

## 2. Methodology

The workflow includes data-quality checks, exploratory analysis, class-distribution analysis, feature selection, dimensionality reduction, scaling, multiple estimator-family comparisons, randomized hyperparameter optimization and held-out evaluation. The six supervised algorithm notebooks use stratified or random 70/15/15 train/validation/test splits, depending on the task, and five-fold cross-validation during hyperparameter search. Model-family selection is based on a separate validation slice; the final test slice is not used for selecting a family or tuning parameters. Classification uses a common stratified 10,000-row held-out test slice in the full run.

Leakage prevention is enforced: Elevation is the regression target and is excluded from its predictors; Cover_Type is the classification target and Elevation is excluded from classification predictors; both target columns are excluded from K-Means. Learned preprocessing, feature selection and PCA are fitted within supervised pipelines and cross-validation folds.

The new searches use explicit per-family training caps to keep large-scale searches computationally manageable: linear regression variants 80,000 rows; logistic regression variants 50,000; LinearSVC/SGD-SVM 35,000; exact RBF SVC 4,000; Nystroem-RBF SVM 25,000; KNN 9,000; Naive Bayes 100,000; and Decision Tree variants 120,000. K-Means uses a 100,000-row sample and compares KMeans, MiniBatchKMeans and BisectingKMeans using held-out validation silhouette. Training caps differ by design and must be considered when interpreting timing and performance.

## 3. Implemented algorithms

- **Regression:** Ordinary Least Squares, Ridge, Lasso, Elastic Net and SGDRegressor variants to predict Elevation.
- **Classification:** Logistic Regression (LBFGS/L2, SAGA/Elastic Net, SGD/log-loss); SVM (LinearSVC, SGD/hinge, exact RBF SVC, Nystroem-RBF approximation); KNN (Brute, KD Tree, Ball Tree); Naive Bayes (Gaussian, Multinomial, Complement, Bernoulli); Decision Trees (CART and ExtraTree).
- **Clustering:** KMeans, MiniBatchKMeans and BisectingKMeans to discover groups without using target labels.

## 4. Experimental results

The table below contains the previously completed baseline benchmark values from the earlier experiment version. The newly expanded multi-family searches have passed a reduced local execution smoke test, but a full Colab experiment has not yet refreshed these reported scores. Keep these legacy baseline values clearly labelled until the updated 00_Colab_Run_All.ipynb has completed; then replace this table only with the newly exported metrics.

| Task | Algorithm | Training rows | Main test metric(s) |
|---|---|---:|---|
| Regression | Linear Regression + Ridge | 406,708 | MAE 104.738 · RMSE 131.090 · R² 0.77896 · CV RMSE 130.491 |
| Classification | Decision Tree | 406,708 | Accuracy 89.70% · Macro F1 84.46% · CV Macro F1 84.23% |
| Classification | KNN | 10,000 | Accuracy 72.04% · Macro F1 60.53% · CV Macro F1 57.79% |
| Classification | Logistic Regression | 150,000 | Accuracy 63.82% · Macro F1 46.11% · CV Macro F1 47.11% |
| Classification | Linear SVM | 60,000 | Accuracy 57.73% · Macro F1 46.32% · CV Macro F1 48.01% |
| Classification | Gaussian Naive Bayes | 406,708 | Accuracy 55.03% · Macro F1 36.74% · CV Macro F1 37.14% |
| Clustering | K-Means (8 clusters) | 150,000 | Silhouette 0.1391 · Davies–Bouldin 2.4364 · Calinski–Harabasz 692.63 |

Regression errors are measured in the Elevation target's units. K-Means internal metrics are calculated on a reproducible 20,000-row sample from the clustering sample; they are not classification scores.

## 5. Interactive platform and additional features

The 14-section Streamlit application provides dataset exploration, task-specific model comparison, algorithm descriptions, batch CSV prediction, a manual single-observation form, CSV-based cluster assignment, downloadable outputs and experiment timing inspection. Uploaded feature tables pass through an auditable cleaning stage that converts numeric strings, imputes missing/non-numeric/infinite/domain-invalid cells, repairs soil/wilderness one-hot groups, optionally removes duplicates and exports a per-feature cleaning report. The upload limit is 50,000 rows.

Additional features include model-family comparisons with randomized multi-parameter search, five-fold CV, per-family parameter-trial exports, validation-based family selection, feature selection, PCA experiments, Macro-F1/class-wise reporting, ROC/Precision–Recall and confusion-matrix diagnostics, held-out permutation importance, global and local explainability, anomaly detection, a two-second replayable prediction-stream simulator, local model-load/latency/throughput benchmarking, cached artifacts, chunked batch inference and a Colab controller that executes all notebooks and packages the outputs.

Each supervised algorithm notebook exports an algorithm variants CSV family comparison and a CV trials CSV with sampled parameter combinations and CV results. It also exports one final per-algorithm metrics row for the existing comparison workflow, plus prediction and diagnostic reports. K-Means uses validation silhouette for unsupervised model selection; external ARI/NMI against Cover_Type are post-selection diagnostics only.

## 6. Conclusion and limitations

In the earlier baseline experiment, Decision Tree achieved 89.70% accuracy and 84.46% Macro F1 on the shared 10,000-row test slice, while Ridge regression reported R² = 0.77896. These are legacy baseline results, not the results of the expanded multi-family searches. Replace this conclusion after the updated full Colab run. K-Means cluster quality must be described using the newly exported validation silhouette and internal metrics; do not assume the previous k=8 result remains optimal.

The classification comparison should be interpreted with the different training sample sizes in mind, especially for exact RBF SVC, LinearSVC, Nystroem-SVM and KNN. Within each notebook, the model family is selected from validation performance after CV; the final test data is only used after selection. The clustering scores are internal, sample-based measures and do not demonstrate agreement with the known cover-type labels. The revised parameter searches need to be run fully in Colab before their new performance results can replace the legacy baseline table.

## 7. Advanced experiments
The advanced experiment notebook compares all five classifier baselines with training-only random oversampling, reports per-class outcomes, compares original and engineered terrain features, and evaluates Decision Tree stability across three stratified training subsamples. Populate this section with values from ADVANCED_BASELINE_IMBALANCE.csv, FEATURE_ENGINEERING_ABLATION.csv and ROBUSTNESS_SUMMARY.csv after running the updated Colab controller. Do not infer improvements from the presence of these experiments; use the measured results.

The dashboard's Model Monitoring page provides on-demand feature and prediction drift screening; scheduled monitoring, persisted historical snapshots and alerts are not implemented. Live Prediction Stream replays a selected dataset/CSV every two seconds to demonstrate continuous inference, but it is not connected to Kafka, IoT devices or a production event broker. Performance Lab values are local microbenchmarks rather than cloud capacity or SLA guarantees. Team members and their contributions must be verified and recorded in TEAM_CONTRIBUTIONS.md before submission.

## 8. References

Blackard, J. A., & Dean, D. J. (1999). Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables. *Computers and Electronics in Agriculture*, 24(3), 131–151. UCI Machine Learning Repository: Covertype.
