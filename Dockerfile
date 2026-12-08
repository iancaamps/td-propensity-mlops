# One image for train / score / monitor. The same image runs under GitLab CI, an Airflow
# KubernetesPodOperator, a Kubernetes CronJob and a Vertex AI pipeline step.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[gcp,vertex]"
COPY configs ./configs

# Run as a non-root user (also what GKE Autopilot / restricted policies expect).
RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

ENTRYPOINT ["tdmodel"]
CMD ["--help"]
