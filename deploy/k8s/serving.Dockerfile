# The image Kubernetes runs: the project image plus the trained models, so the pods mount no folder.
# Build from the project root after training: docker build -f deploy/k8s/serving.Dockerfile -t power-forecast-serving .
FROM power-forecast:latest
COPY --chown=app models /app/models
