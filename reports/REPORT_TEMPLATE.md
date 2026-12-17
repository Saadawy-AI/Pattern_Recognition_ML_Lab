# Pattern Recognition Lab — Final Report

**Project:** A Comprehensive Machine Learning Benchmarking & Interactive Analytics Platform  
**Dataset:** UCI Forest CoverType (Covertype)  
**Team:** [Add team number and members]

## 1. Objective and dataset

This project builds a reproducible platform for three pattern-recognition tasks: regression, multiclass classification and unsupervised clustering. The UCI Forest CoverType dataset contains 581,012 observations, 54 original predictors and seven forest-cover classes. Each observation represents a 30 m × 30 m forest cell.

## 2. Methodology

The workflow includes data-quality checks, exploratory analysis, class-distribution analysis, feature selection, dimensionality reduction, scaling, hyperparameter optimization and held-out evaluation. Supervised experiments use a stratified 70/15/15 train/validation/test split for classification and five-fold cross-validation during hyperparameter search. The final classification metrics are computed on a common stratified 10,000-row test evaluation slice.

Leakage prevention is enforced: Elevation is the regression target and is excluded from its predictors; Cover_Type is the classification target and Elevation is excluded from classification predictors; both target columns are excluded from K-Means. Learned preprocessing, feature selection and PCA are fitted within supervised pipelines and cross-validation folds.

For practical computation, Logistic Regression uses a stratified 150,000-row training subset, Linear SVM uses 60,000 rows, and KNN uses 10,000 rows. Naive Bayes and Decision Tree use the complete 406,708-row training partition. K-Means uses a 150,000-row sample. These sample-size differences are included when interpreting performance and timing.

## 3. Implemented algorithms

- **Regression:** Linear Regression baseline and Ridge-regularized model selection to predict Elevation.
- **Classification:** Logistic Regression, Linear SVM, K-Nearest Neighbors, Gaussian Naive Bayes and Decision Tree to predict one of seven Cover_Type classes.
- **Clustering:** K-Means to discover groups without using target labels.

## 4. Experimental results

The following values are from the exported model metric files in the completed experiment run. Classification models share a stratified 10,000-row test evaluation sample, but their training sample sizes differ.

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

The Streamlit application provides dataset exploration, task-specific model comparison, algorithm descriptions, batch CSV prediction, CSV-based cluster assignment, downloadable outputs and experiment timing inspection. Uploaded CSV files are validated against each model's required numeric feature schema; missing, non-numeric and infinite values are rejected, extra columns are ignored, and each batch is limited to 50,000 rows.

Additional features include five-fold hyperparameter search, feature selection, PCA experiments, Macro-F1/class-wise reporting, computational benchmarking and a Colab controller that executes all notebooks and packages the outputs.

## 6. Conclusion and limitations

Decision Tree achieved the strongest classification result in this experiment, with 89.70% accuracy and 84.46% Macro F1 on the shared 10,000-row test slice. Ridge regression explained approximately 77.90% of the variance in Elevation (R² = 0.77896). K-Means produced eight clusters, but its Silhouette Score of 0.1391 indicates limited separation in the scaled feature space.

The classification comparison should be interpreted with the different training sample sizes in mind, especially for SVM and KNN. The clustering scores are internal, sample-based measures and do not demonstrate agreement with the known cover-type labels. Further work could compare models using a common training sample, examine per-class errors, and investigate alternative clustering methods or feature representations.

## 7. Advanced experiments
The advanced experiment notebook compares all five classifier baselines with training-only random oversampling, reports per-class outcomes, compares original and engineered terrain features, and evaluates Decision Tree stability across three stratified training subsamples. Populate this section with values from ADVANCED_BASELINE_IMBALANCE.csv, FEATURE_ENGINEERING_ABLATION.csv and ROBUSTNESS_SUMMARY.csv after running the updated Colab controller. Do not infer improvements from the presence of these experiments; use the measured results.

The dashboard's Model Monitoring page provides on-demand feature and prediction drift screening. It does not claim live production accuracy monitoring without labeled outcomes or persisted history.

## 8. References

Blackard, J. A., & Dean, D. J. (1999). Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables. *Computers and Electronics in Agriculture*, 24(3), 131–151. UCI Machine Learning Repository: Covertype.
