
# ForestIQ Dashboard

## Run locally

    python -m pip install -r requirements.txt
    streamlit run dashboard/app.py

For Streamlit Community Cloud, select streamlit_app.py as the Main file path. On Windows, double-click RUN_FORESTIQ.bat.

## Main dashboards

The sidebar presents three primary destinations: Overview, Algorithm Results, and All Algorithms Comparison. The other specialist pages are grouped under the Advanced Tools selector to keep the main navigation focused.

1. Overview — project summary and a benchmark executive brief showing report integrity, family/trial counts, classification quality/speed trade-offs, regression performance and clustering stability.
2. Algorithm Results — choose one of the seven algorithms to inspect its held-out results, model-family comparison, best family configurations, final selected hyperparameters, and the parameter trials that were actually evaluated. Up to three tested configurations can be compared side-by-side.
3. All Algorithms Comparison — compare all eligible Full-run classifiers on the shared test set. Regression and clustering are available as separate leaderboards with task-appropriate metrics and ranking direction. The Selected Hyperparameter Comparison expander builds a side-by-side parameter matrix from the actual selected configurations and exposes the full parameter dictionaries with a CSV download. Classification adds a Macro-F1 versus inference-latency plot, paired bootstrap/McNemar results, and a downloadable leaderboard.
## Advanced tools

1. Dataset Explorer — dataset preview, distributions, correlations and CSV export.
2. Data Quality Studio — auditable cleaning of uploaded feature files, including numeric coercion, missing-value imputation, infinity/domain checks, duplicate removal and soil/wilderness one-hot repair.
3. Model Arena — compare classification, regression and clustering metrics.
4. Model Advisor — weighted ranking of measured classifiers based on balanced performance, minority-class recall or overall accuracy.
5. Explainability & Importance — global permutation feature importance, local model-agnostic SHAP values and a fast one-feature-at-a-time sensitivity view.
6. Anomaly Detection — reference-trained Isolation Forest scores current or uploaded CSV observations.
7. Algorithm Guide — explanation and metrics for the seven algorithms.
8. Prediction Studio — built-in or CSV batch inference and a manual single-observation form. Predictions are processed in bounded chunks.
9. Live Prediction Stream — replays built-in or uploaded rows in two-second windows, with start/pause/reset controls and a bounded 200-row history.
10. Clustering Studio — K-Means cluster assignment with CSV upload and export.
11. Experiment Monitor — training sample sizes, tuning effort, timings and model parameters.
12. Performance Lab — artifact size/load time, repeated batch latency, p95 latency and throughput across multiple batch sizes.
13. Model Monitoring — on-demand feature and prediction drift checks.

## Benchmark data and interpretation

The dashboards read the consolidated artifacts/metrics/all_algorithms_metrics.csv report from Notebook 09 and the associated family-comparison, parameter-trial, quality-audit and paired-test exports. The checked-in metric exports, model cards and joblib bundles are refreshed together after a verified Full run.

The Algorithm Results dashboard shows every recorded configuration actually sampled during model selection. Randomized searches do not evaluate every possible combination in a parameter distribution; the UI labels these as tested trials, not exhaustive search-space enumeration. For classification, use Macro F1 and per-class recall alongside accuracy. Regression is judged with MAE/RMSE/R². Clustering uses Silhouette, Davies–Bouldin, Calinski–Harabasz and stability measures. Results from different task types are never placed on a single cross-task leaderboard.

### Configuration comparison

The All Algorithms Comparison page presents selected configurations across algorithm families in one parameter matrix. Empty cells mean a parameter was not part of that algorithm's configuration; identical parameter names can also have estimator-specific meanings. The Algorithm Results page provides the deeper trial comparison: the Parameter Trials tab compares up to three configurations from the currently filtered family. Classification configurations show mean cross-validation Macro F1 and its fold variation; regression configurations show CV RMSE (lower is better); clustering configurations show mean CV Silhouette (higher is better) and cluster diagnostics. The full parameter dictionary is displayed for each selection. The parameter guide explains commonly used settings such as C, alpha, n_neighbors, max_depth, n_estimators, n_clusters, PCA and scaling.

### Paired-comparison validation

The classifier head-to-head table is shown only when the paired manifest reports a passed status, its comparison count matches the exported pair table, all expected classifier pairs are present, and its shared test-row hash matches the current benchmark rows. Bootstrap intervals describe the Macro-F1 difference (A minus B); Holm-Bonferroni adjustment applies to the paired McNemar accuracy p-values, not to the bootstrap intervals.

### Inference cost interpretation

The classification benchmark plots held-out Macro F1 against inference latency per row. When a notebook exports a direct per-row measurement, that value is used; otherwise latency is derived as prediction_seconds divided by test_rows. These measurements are specific to the machine and library environment used for the run. They are useful for relative inspection, not a cloud-serving SLA. Model artifact sizes are also shown when available.

## Data quality and CSV inputs

The shared cleaner is used by Prediction Studio, Clustering Studio, Anomaly Detection, Model Monitoring, Live Prediction Stream and Data Quality Studio. It checks the selected model's required schema and ignores extra columns. The upload limit is 50,000 rows.

For each expected feature it:
- Converts numeric strings and records non-numeric values.
- Replaces missing, infinite and domain-invalid cells with per-batch medians/modes or documented feature defaults.
- Restricts soil and wilderness indicators to 0/1.
- Repairs a complete soil/wilderness one-hot group to exactly one active category per row.
- Optionally removes duplicate feature rows.
- Produces per-column counts and a summary of all repairs.

The cleaner does not silently clip arbitrary values. It repairs model-input tables for inference; keep raw files unchanged and have domain owners review the audit before using cleaned data as a source-of-truth dataset. Missing required feature columns cause an explicit error.

## Manual prediction input

The Prediction Studio manual form asks for all continuous terrain values and lets the user select one Wilderness Area and one Soil Type. It builds the exact column order stored in the selected model bundle.

## Live stream behavior and limitations

Live Prediction Stream is an auto-refreshing playback simulator. It replays an uploaded CSV or a deterministic sample from the built-in dataset and sends one small batch to the selected model every two seconds. The most recent 200 rows are retained in session state for display and export. It demonstrates continuous inference, but it is not connected to Kafka, an IoT device or a real production event broker. For an external source, a separately configured ingestion adapter and deployment service are still required.

## Performance measurement and optimization

Performance Lab measures:
- Joblib artifact size and local model-load time.
- Median and p95 warm inference latency.
- Rows/second and latency per row for batch sizes 1, 32, 256, 1,024 and 2,048.

The app also caches the dataset and model bundles and uses chunked prediction for large inference uploads. Benchmark values depend on the current machine, active CPU load and library versions; do not present them as cloud capacity or an SLA.

## Explainability interpretation

Permutation importance measures the score decrease when a feature is randomly shuffled on labeled evaluation rows. It is a global, model-agnostic measure and can understate the importance of correlated features.

SHAP uses a model-agnostic permutation explainer and explains one selected row relative to a small background sample. For multiclass classification, the displayed output is the predicted class probability. Feature dependence and the selected background population affect interpretation.

The quick sensitivity view replaces one feature at a time with its reference median/mode. It is not an additive attribution method and should be treated as a diagnostic rather than a causal explanation.

## Model recommendation

The advisor ranks recorded classification results using a transparent weighted combination of macro F1, cross-validation macro F1, validation macro F1, macro recall and accuracy. It recommends from the benchmarked classifier set; it does not train a separate meta-model and does not guarantee performance on a different dataset.

## Anomaly detection

Isolation Forest is fitted on a reference sample from the built-in dataset and then scores the current/uploaded batch. The current batch does not participate in fitting. The contamination setting is an expected training outlier proportion, not a guarantee of the exact percentage of anomalies in every batch. Outliers are review candidates, not automatically bad records.

## Artifacts and compatibility

Models are loaded from artifacts/models/; benchmark metrics prefer artifacts/metrics/all_algorithms_metrics.csv from notebook 09, then current per-algorithm *_metrics.csv exports. Historical ALL_MODEL_METRICS.csv snapshots are not loaded, so old scores cannot silently replace missing current results. The dashboard labels when current metrics are unavailable and refreshes its cache when metrics files change. The supplied model artifacts were serialized with scikit-learn 1.6.1. Keep scikit-learn==1.6.1 when training or loading these joblib bundles.

See DEPLOYMENT_GUIDE.md for online deployment steps and current deployment limitations.
