# ForestIQ Deployment Guide

ForestIQ is deployed on Streamlit Community Cloud and can also be run locally.

## Live application

**Public dashboard:** https://patternrecognitionmllab.streamlit.app/

The repository's Streamlit entry point is `streamlit_app.py`. The public app URL, Streamlit health endpoint and host configuration endpoint were checked on 2026-12-22 and returned HTTP 200. This verifies public reachability and basic runtime health; it is not a substitute for manually testing every browser interaction.

## Streamlit Community Cloud

### Existing deployment

The deployed application uses this repository's `main` branch and the root entry point `streamlit_app.py`.

To inspect or manage the deployment:

1. Open Streamlit Community Cloud and sign in with the GitHub account that owns or has access to the app.
2. Open the ForestIQ app's settings.
3. Confirm the repository is `Saadawy-AI/Pattern_Recognition_ML_Lab`, the branch is `main`, and the main file path is `streamlit_app.py`.
4. Review the deployment logs after changes to runtime dependencies or application code.

When creating a fresh deployment, select Python **3.14** in the Advanced settings to match the GitHub Actions runtime and pinned `requirements.txt` environment. Streamlit Community Cloud controls the Python version in the app's deployment settings; changing the Python version of an existing deployment may require deleting and redeploying the app. Do not delete the working public deployment merely to change versions without first recording its settings and confirming the replacement is ready.

### Deploy a new instance

1. Open https://share.streamlit.io/ and choose **Create app**.
2. Select repository `Saadawy-AI/Pattern_Recognition_ML_Lab`.
3. Select branch `main`.
4. Set **Main file path** to `streamlit_app.py`.
5. In Advanced settings, select Python 3.14.
6. Deploy and review the build logs.
7. Test the main dashboard pages and key inference flows.

The app uses the pinned dependencies in the root `requirements.txt`. Keep runtime dependencies in this one file; development and notebook-only dependencies belong in `requirements-dev.txt` and `requirements-notebooks.txt`.

## Local deployment

From the repository root:

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

On Windows, `RUN_FORESTIQ.bat` launches the dashboard locally.

For development and automated tests:

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python tests/dashboard_smoke_check.py
python tests/streamlit_app_smoke.py
python tests/streamlit_http_smoke.py
```

## Continuous integration

GitHub Actions runs **ForestIQ Build and Test** for pushes to `main` and pull requests targeting `main`. It:

- compiles the application and test modules;
- runs unit, notebook-schema and project-structure tests;
- loads and validates all saved model artifacts;
- runs offline Streamlit page and inference smoke tests;
- starts Streamlit locally and checks the HTTP health endpoint and app entry point.

GitHub Actions validates the repository; it does not independently provision a Streamlit Community Cloud app. The hosted app is managed through Streamlit Community Cloud.

## Runtime and dependency alignment

- `requirements.txt` pins the dashboard and inference dependencies.
- `requirements-dev.txt` adds testing and notebook-smoke tools.
- `requirements-notebooks.txt` is the lighter dependency set used by the Colab notebook workflow.
- The CI workflow is configured for Python 3.14 and scikit-learn 1.8.0.

Use the same Python version in a new Cloud deployment to reduce environment drift. If changing the Python version of the already deployed app, follow Streamlit's current upgrade procedure and preserve the app URL, repository coordinates and any configured secrets.

## Data and storage

The shared processed dataset and download cache are generated locally or fetched on first use. They are not committed to Git. The notebooks regenerate the processed dataset from the public UCI source. Streamlit Community Cloud's local filesystem should be treated as ephemeral; the app may need to recreate its cache after a restart.

Do not commit API keys, `.env` files, private datasets or Streamlit secrets. Configure secrets through the Streamlit Community Cloud app settings.

## Operational limitations

- The live prediction stream is a deterministic or uploaded-row replay simulator, not a Kafka, MQTT or IoT ingestion service.
- Model and feature drift checks run on demand; there is no scheduled monitoring, long-term metrics store or alerting service.
- Artifact size and local inference latency are benchmark measurements, not production-serving SLAs.
