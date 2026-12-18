"""Deploy artefacts: container, Nginx and platform-specific manifests.

The YAML manifests in this folder are templates. For actual deploys:
    cp deploy/render.yaml .        # Render  (repo root required)
    cp deploy/heroku.yml .         # Heroku  (repo root required)
    docker compose -f deploy/docker-compose.yml up -d --build
"""
