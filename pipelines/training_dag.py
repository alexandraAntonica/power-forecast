"""Training pipeline: each step runs in its own container of the power-forecast image."""

import socket
from datetime import datetime, timedelta

import docker
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.sdk import DAG
from docker.types import Mount


def project_dir_seen_by_docker() -> str:
    """The project folder as Docker sees it: the parent of the folder mounted as this container's DAG folder.

    Docker mounts folders by its own path for them, which differs per OS (macOS, Linux, Windows/WSL),
    so we ask Docker instead of assuming a path.
    """
    this_container = docker.from_env().containers.get(socket.gethostname())
    dags = next(m["Source"] for m in this_container.attrs["Mounts"] if m["Destination"] == "/opt/airflow/dags")
    return dags.rstrip("/").rsplit("/", 1)[0]


PROJECT_DIR = project_dir_seen_by_docker()

MOUNTS = [
    Mount(source=f"{PROJECT_DIR}/data", target="/app/data", type="bind"),
    Mount(source=f"{PROJECT_DIR}/models", target="/app/models", type="bind"),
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
        mount_tmp_dir=False,  # the temporary folder mount does not work with Docker Desktop
        auto_remove="success",  # keep a failed container for debugging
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
