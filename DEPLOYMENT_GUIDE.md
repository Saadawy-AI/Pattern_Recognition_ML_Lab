# ForestIQ — Streamlit Community Cloud Deployment

ForestIQ can be hosted as a Streamlit Community Cloud application. The repository includes the Streamlit entry point, Python runtime declaration, cloud configuration, model artifacts and automated validation.

## Included deployment files

- streamlit_app.py — Streamlit Community Cloud entry point.
- runtime.txt — requests Python 3.11.
- requirements.txt — application, model and dashboard dependencies.
- .streamlit/config.toml — Streamlit server configuration.
- .github/workflows/build-test.yml — runs unit tests, saved-model validation and offline dashboard smoke tests.

## Publish on Streamlit Community Cloud

The repository must contain the project source, required files under artifacts/metrics/, and the seven compatible model bundles under artifacts/models/. Do not upload raw dataset caches, secrets or personal files.

1. Sign in to Streamlit Community Cloud with the GitHub account that can access this repository.
2. Create a new app and select Saadawy-AI/Pattern_Recognition_ML_Lab.
3. Select branch main and set the Main file path to streamlit_app.py.
4. Deploy. The runtime is Python 3.11 as declared in runtime.txt.
5. Check deployment logs and test the dashboard pages, prediction, batch upload and anomaly detection.

The dashboard downloads the public Forest CoverType dataset on first use. The first startup needs outbound internet access while the dataset is retrieved and cached. Streamlit Community Cloud's filesystem may be ephemeral, so cached data may be downloaded again after restarts.

## Run locally

Create and activate a Python virtual environment, then run:

    python -m pip install -r requirements.txt
    streamlit run dashboard/app.py

On Windows, RUN_FORESTIQ.bat is also available as a launcher.

## CI/CD and deployment status

GitHub Actions validates source code, notebook schemas, model artifacts and dashboard inference on pushes and pull requests; the workflow can also be started manually from Actions → ForestIQ Build and Test → Run workflow. It does not automatically publish or deploy the application. A live deployment still requires the repository owner to connect Streamlit Community Cloud and select the repository, branch and entry point. No live public URL is claimed until deployment is completed and tested.

## Model monitoring scope

The Model Monitoring dashboard performs on-demand feature and prediction drift checks. It is not a scheduled production monitoring service: it does not persist historical snapshots, trigger alerts or evaluate accuracy without ground-truth labels. A scheduled ingestion/monitoring job and persistent metrics store would be required for that production extension.
