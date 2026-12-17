# ForestIQ — Docker

## Requirements
- Docker Desktop installed and running.
- Internet access on first launch (the Forest CoverType dataset is downloaded automatically and cached in a persistent Docker volume).

## Start
From the project root:

    docker compose up --build -d

Open http://localhost:8501.

## Useful commands

    docker compose logs -f forestiq
    docker compose ps
    docker compose restart forestiq
    docker compose down

To stop the app without deleting the downloaded dataset cache:

    docker compose down

To remove the cached dataset too (this deletes the Docker volume):

    docker compose down -v

The trained model and metrics artifacts are included in the image. The dataset cache is stored separately in the named volume forestiq_dataset_cache. The container reads the port from the PORT environment variable (8501 by default), which also supports common managed-container hosting platforms.

See DEPLOYMENT_GUIDE.md for cloud deployment preparation and CI/CD details.
