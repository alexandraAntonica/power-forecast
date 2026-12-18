"""Training pipeline: each step runs in its own container of the power-forecast image.
Containers are short-lived and isolated."""

from datetime import datetime, timedelta

from airflow.providers.docker.operators.docker import DockerOperator
from airflow.sdk import DAG
from docker.types import Mount

# Named Docker volumes (declared in docker-compose.yaml) instead of host folders:
# no host path is needed, so the pipeline runs the same on macOS, Linux and Windows.
# volumes live outside the container and persist data between runs, even when the container is removed.
# mouting is attaching the volumes to a container's filesystem
# we use named volumes instead of bind mount (host path) to ensure portability across different OSes
MOUNTS = [
    Mount(source="power-forecast-data", target="/app/data", type="volume"),
    Mount(source="power-forecast-models", target="/app/models", type="volume"),
]


def pipeline_step(step: str) -> DockerOperator:
    """A task that runs `python -m power_forecast.pipeline <step>` in a new container."""
    return DockerOperator(
        task_id=step,
        image="power-forecast:latest",
        command=f"python -m power_forecast.pipeline {step}",
        docker_url="unix://var/run/docker.sock",
        environment={"APP_ENV": "acc"},
        mounts=MOUNTS,
        # the temporary folder mount does not work with Docker Desktop
        # if this was True as default, airflow creates a temp folder which docker will try to mount
        # and it will fail because docker desktop cannot get the temp in airflow's container as it is
        # different from the host's filesystem
        mount_tmp_dir=False,
        # if a container fails, keep it for debugging, if it succeeds, remove it automatically
        auto_remove="success",
    )


with DAG(
    dag_id="power_forecast_training",
    schedule="@weekly",
    start_date=datetime(2026, 12, 1),
    catchup=False,  # no runs for weeks before the DAG was switched on
    max_active_runs=1,  # runs share data/ and models/, so they must not overlap
    default_args={"retries": 2, "retry_delay": timedelta(minutes=2)},
):
    download = pipeline_step("download")
    preprocess = pipeline_step("preprocess")
    features = pipeline_step("features")
    train = pipeline_step("train")

    download >> preprocess >> features >> train
