# ForestIQ — Release and Submission Checklist

## Repository and release

- [x] Canonical notebook workflow (00–09) checked into the repository.
- [x] Shared data preparation and leakage-aware experiment pipelines.
- [x] Seven algorithm studies and consolidated benchmark exports.
- [x] Trained model bundles, model cards and benchmark manifests retained.
- [x] Streamlit Community Cloud entry point and app configuration included.
- [x] Public dashboard URL verified: https://patternrecognitionmllab.streamlit.app/
- [x] Pull Request #1 merged into `main`.
- [x] GitHub Actions PR validation passed.
- [x] GitHub Actions post-merge validation passed.
- [x] GitHub Actions documentation-update validation passed.
- [x] README, deployment guide and run report describe the current repository state.

## Machine-learning methodology

- [x] Regression, multiclass classification and clustering tasks included.
- [x] Exploratory data analysis and data-quality validation.
- [x] Scaling and learned preprocessing are placed inside relevant pipelines.
- [x] Feature selection and PCA are fitted within model-training pipelines.
- [x] Cross-validation and validation-based model-family selection.
- [x] Shared held-out test rows validated for the five classifiers.
- [x] Task-appropriate metrics and per-class diagnostics exported.
- [x] Parameter trials, family comparisons and model cards retained.
- [x] K-Means excludes Cover_Type from fitting and selection.

## Application and engineering

- [x] Streamlit dashboard with classification, regression and clustering results.
- [x] Batch and manual prediction workflows.
- [x] Data cleaning and audit for uploaded feature tables.
- [x] Explainability and feature-importance tools.
- [x] Anomaly detection and on-demand monitoring diagnostics.
- [x] Replay-based streaming simulator.
- [x] Model and inference performance diagnostics.
- [x] Unit, artifact, notebook-schema and dashboard smoke tests.
- [x] GitHub Actions CI validation.

## Remaining academic submission items

- [ ] Complete team member names, roles and evidence in `TEAM_CONTRIBUTIONS.md`.
- [ ] Capture and review approved screenshots of key dashboard pages and notebook outputs.
- [ ] Complete the report template with course/team metadata.
- [ ] Export and proofread the final PDF report.
- [ ] Review the course rubric for any required materials not covered above.

## Operational limitations to disclose

- The replay stream is not connected to Kafka, MQTT or an external IoT event source.
- Drift checks run on demand; scheduled monitoring, persistent history and alerts are not implemented.
- Cloud HTTP checks verify reachability and health endpoints, not every browser interaction.
- Training sample caps differ across algorithm families and should be considered when interpreting model comparisons.
