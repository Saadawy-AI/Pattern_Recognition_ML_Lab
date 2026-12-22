# ForestIQ Dashboard Guide

**Open the app:** https://patternrecognitionmllab.streamlit.app/

**Run locally:**

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

For Streamlit Community Cloud, use **`streamlit_app.py`** as the Main file path. This is the one and only app entry point.

## Start with these three pages

| Page | What it is for |
|---|---|
| **Overview** | Understand the dataset, the three ML tasks and the headline benchmark charts. |
| **Algorithm Results** | Open an algorithm to inspect its model families, tested settings, selected configuration and detailed scores. |
| **All Algorithms Comparison** | Compare the classifiers on their shared test set. Regression and clustering are shown separately because they solve different tasks. |

## Advanced tools

The **Advanced Tools** selector groups specialist pages so the main navigation stays simple.

| Tool | What you can do |
|---|---|
| Dataset Explorer | Preview the data, view feature distributions and explore correlations. |
| Data Quality Studio | Upload a feature CSV and inspect an audit of missing values, invalid values and repairs. |
| Model Arena | Review model metrics in one place. |
| Model Advisor | Rank the available classifiers using a transparent set of quality measures. |
| Explainability & Importance | Inspect global feature importance and local explanations. |
| Anomaly Detection | Score unusual observations against a reference sample. |
| Algorithm Guide | Read a plain-language explanation of the algorithms. |
| Prediction Studio | Predict one observation or upload a CSV for batch predictions. |
| Live Prediction Stream | Replay built-in or uploaded rows in small batches. |
| Clustering Studio | Assign observations to K-Means clusters. |
| Experiment Monitor | Inspect training sample sizes, tuning effort and experiment timings. |
| Performance Lab | Measure local model load time, latency and throughput. |
| Model Monitoring | Run on-demand feature and prediction drift checks. |

## Understand the scores

- **Accuracy:** share of predictions that are correct.
- **Balanced accuracy:** average recall across classes; useful when class frequencies differ.
- **Macro F1:** F1 score calculated for each class and then averaged equally.
- **Precision / Recall:** describe false positives and missed examples for each class.
- **RMSE / MAE / R²:** regression error and fit-quality measures. Lower error is better; R² closer to 1 is generally better.
- **Silhouette / Davies–Bouldin / Stability ARI:** clustering quality and repeatability measures. Interpret them together, not as classification scores.

The five cover-type classifiers use the same held-out test rows in the consolidated benchmark. The dashboard checks the paired-comparison manifest before showing paired statistical results. Regression predicts elevation; K-Means discovers groups without using the cover label to fit clusters. Do not rank these different tasks on one shared score scale.

## Model settings and comparisons

The Algorithm Results page distinguishes between:

- **Model family:** a type of estimator or pipeline tested in the notebook.
- **Parameter trial:** one configuration that was actually evaluated during the search.
- **Selected configuration:** the settings chosen by the notebook's model-selection process.

A randomized search tests only the sampled configurations; the dashboard does not imply that every possible parameter combination was evaluated. Empty parameter cells mean that a setting does not apply to that model.

## Uploads and predictions

Prediction and analysis tools expect the feature columns required by the selected model. Use the downloadable CSV template where available. Extra columns may be ignored, but missing required columns are reported. The shared data cleaner can repair supported missing or invalid values and provides an audit; keep the original file unchanged and review the audit before relying on repaired inputs.

The current upload controls are designed for interactive analysis, not large-scale production ingestion. Avoid uploading sensitive or confidential data to the public demo.

## Important limitations

- **Live Prediction Stream** replays a dataset sample or uploaded CSV. It is not connected to Kafka, MQTT or a live IoT service.
- **Monitoring** is on demand. There is no scheduled monitoring, persistent telemetry database or automatic alerting service.
- **Performance numbers** are local measurements and are not cloud-serving SLAs.
- Model performance can change on new datasets, geographic regions or different data collection conditions.

## Where the dashboard gets its results

The app reads the saved model bundles from `artifacts/models/` and consolidated metrics from `artifacts/metrics/`. Notebook 09 generates the cross-algorithm benchmark and supporting comparison exports. When consolidated results are missing or stale, the dashboard indicates which metrics source is being displayed.

See the [Deployment Guide](DEPLOYMENT_GUIDE.md) for deployment and environment details, and the [Run Report](RUN_REPORT.md) for experiment-level evidence.
