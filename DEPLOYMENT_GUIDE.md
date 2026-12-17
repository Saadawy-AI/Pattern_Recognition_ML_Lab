# ForestIQ — Cloud Deployment Guide

ForestIQ now has a Streamlit Community Cloud entry point (streamlit_app.py), pinned Python runtime, cloud-aware Streamlit configuration, Docker packaging and a GitHub Actions build/test workflow.

## Included deployment preparation

- streamlit_app.py is the Streamlit Community Cloud entry point.
- runtime.txt requests Python 3.11.
- requirements.txt includes the dashboard, scikit-learn and SHAP dependencies.
- Docker listens on the platform-provided PORT (8501 locally).
- GitHub Actions runs unit tests, dashboard smoke tests and a Docker build on pushes and pull requests.

## Publish on Streamlit Community Cloud

The repository must contain the project source, artifacts/metrics/ and the seven compatible model bundles under artifacts/models/. Do not upload raw dataset caches, secrets or personal files.

1. Sign in to Streamlit Community Cloud with the GitHub account that can access this repository.
2. Create a new app and select Saadawy-AI/Pattern_Recognition_ML_Lab.
3. Select branch main and set the Main file path to streamlit_app.py.
4. Deploy. The runtime is Python 3.11 as declared in runtime.txt.
5. Check the deployment logs and test all dashboard pages, prediction, batch upload and anomaly detection.

The dashboard downloads the public Forest CoverType dataset on first use. The first startup needs outbound internet access and may take longer while the dataset is cached. Streamlit Community Cloud's filesystem may be ephemeral, so cached dataset files can be downloaded again after restarts.

## Docker-based platforms

Build from the project root:

    docker build -t forestiq:latest .

Run locally:

    docker run --rm -p 8501:8501 -e PORT=8501 -v forestiq_dataset_cache:/app/data/cache forestiq:latest

For Azure Container Apps, Azure Web App for Containers, Google Cloud Run or another managed container platform:

- Push the image to the platform's supported container registry.
- Configure the ingress/target port to match PORT.
- Allocate enough memory for Streamlit, model artifacts and dataset caching.
- Configure HTTPS, authentication/access policies and health checks before public exposure.
- Store credentials in a managed identity or cloud secret store; never commit credentials.

## CI/CD and deployment status

The included .github/workflows/build-test.yml validates source code and builds the Docker image. It does not automatically publish or deploy to a cloud provider. A live deployment still requires the repository owner to connect Streamlit Community Cloud or configure a cloud registry, cloud account and deployment credentials. No live public URL is claimed until that deployment is completed and tested.

## Model monitoring scope

The Model Monitoring dashboard performs on-demand feature and prediction drift checks. It is not a scheduled production monitoring service: it does not persist historical snapshots, trigger alerts or evaluate accuracy without ground-truth labels. A scheduled ingestion/monitoring job and persistent metrics store would be required for that production extension.
