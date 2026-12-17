# ForestIQ Dashboard

## Run locally

    python -m pip install -r requirements.txt
    streamlit run dashboard/app.py

For Streamlit Community Cloud, select streamlit_app.py as the Main file path. On Windows, double-click RUN_FORESTIQ.bat.

## Sections

- Overview: project summary and benchmark highlights.
- Dataset Explorer: dataset preview, distributions, correlations and CSV export.
- Model Arena: compare classification, regression and clustering metrics.
- Model Advisor: weighted ranking of measured classifiers based on balanced performance, minority-class recall or overall accuracy.
- Explainability & Importance: global permutation feature importance, local model-agnostic SHAP values and a fast one-feature-at-a-time sensitivity view.
- Anomaly Detection: reference-trained Isolation Forest scores current or uploaded CSV observations.
- Algorithm Guide: explanation and metrics for the seven algorithms.
- Prediction Studio: regression/classification single or batch predictions with CSV export.
- Clustering Studio: K-Means cluster assignment with CSV upload and export.
- Experiment Monitor: training sample sizes, tuning effort, timings and model parameters.
- Model Monitoring: on-demand feature and prediction drift checks.

## Explainability interpretation

Permutation importance measures the score decrease when a feature is randomly shuffled on labeled evaluation rows. It is a global, model-agnostic measure and can understate the importance of correlated features.

SHAP uses a model-agnostic permutation explainer and explains one selected row relative to a small background sample. For multiclass classification, the displayed output is the predicted class probability. SHAP values are additive with respect to the selected explainer output, but feature dependence and the background population affect interpretation.

The quick sensitivity view replaces one feature at a time with its reference median/mode. It is not an additive attribution method and should be treated as a diagnostic rather than a causal explanation.

## Model recommendation

The advisor ranks the recorded classification results using a transparent weighted combination of macro F1, cross-validation macro F1, validation macro F1, macro recall and accuracy. It recommends from the benchmarked classifier set; it does not train a separate meta-model and does not guarantee performance on a different dataset.

## Anomaly detection

Isolation Forest is fitted on a reference sample from the built-in dataset and then scores the current/uploaded batch. The current batch does not participate in fitting. The contamination setting is an expected training outlier proportion, not a guarantee of the exact percentage of anomalies in every batch. Outliers are review candidates, not automatically bad records.

## CSV input requirements

Prediction, clustering, explainability schema validation and anomaly detection require the 54 numeric model features. The app orders columns to match the saved model schema, rejects missing/non-numeric/non-finite values, ignores extra columns such as targets, and limits an uploaded batch to 50,000 rows. Results can be downloaded as CSV.

## Artifacts and compatibility

Models are loaded from artifacts/models/; benchmark metrics are loaded from artifacts/metrics/ALL_MODEL_METRICS.csv. The supplied model artifacts were serialized with scikit-learn 1.6.1. Keep scikit-learn==1.6.1 when training or loading these joblib bundles.

See DEPLOYMENT_GUIDE.md for online deployment steps and current deployment limitations.
