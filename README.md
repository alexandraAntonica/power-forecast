# power-forecast

Day-ahead forecasts of a household's hourly electricity use (energy and peak power, P10/P50/P90),
and advice on the cheapest safe time to start an appliance under a French peak/off-peak tariff.
Built on the [UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235) dataset.

## Prerequisites

Works on macOS, Linux and Windows. **On Windows, run every command in a WSL2 terminal (Ubuntu)**, not in PowerShell,
and clone the project inside WSL (e.g. in `~`), not under `/mnt/c`.

- [Docker Desktop](https://www.docker.com/products/docker-desktop/), with at least 8 GB of memory
  (Settings → Resources) and Kubernetes enabled (Settings → Kubernetes, cluster type **kubeadm**).
  On Windows, also turn on Settings → Resources → WSL integration for your Ubuntu distribution.
- [uv](https://docs.astral.sh/uv/) (installs Python 3.13 and the dependencies)
- `make` (Ubuntu: `sudo apt install make`)
- Java 17 or newer, for running Spark locally (macOS: e.g. `brew install openjdk@21`;
  Ubuntu: `sudo apt install openjdk-21-jre-headless`)
- macOS only: `libomp`, for LightGBM (`brew install libomp`)

## Setup

```bash
git clone https://github.com/alexandraAntonica/power-forecast.git
cd power-forecast
uv sync
uv run pre-commit install
mkdir -p data models   # not in git; the pipeline writes here
```

## Environments

The settings come from `config/<APP_ENV>.yaml`:

| `APP_ENV` | Where | Used by |
|---|---|---|
| `dev` (default) | locally| `make pipeline` |
| `test` | pytest | the unit tests |
| `acc` | Docker Compose | the Compose stack and the Airflow pipeline |
| `prod` | Kubernetes | the API on Kubernetes |


## Run locally

```bash
make check       # ruff, mypy and the unit tests with coverage
make pipeline    # download, preprocess, features, train
```

One step at a time: `uv run python -m power_forecast.pipeline <download|preprocess|features|train>`.
Data goes to `data/`, trained models to `models/<timestamp>/`; `models/latest` points to the best one.

## Run the stack (Docker Compose)

```bash
make up          # builds the image and starts every service
make down        # stops them
```

| Service | URL |
|---|---|
| API | http://localhost:8000 |
| Airflow | http://localhost:8080 |
| Prometheus | http://localhost:9090 |
| Alertmanager | http://localhost:9093 |
| Grafana | http://localhost:3000 |

Run `make up` from a terminal: Airflow needs the project's folder path from the shell.

**Train with Airflow:** open Airflow, select `power_forecast_training` and press the trigger (▶) button.
The four steps run one after another in containers of the project's image. When a new model is promoted,
restart the API to load it: `docker compose restart api`.

**Integration tests** (with the stack running):

```bash
make test-integration
```

## Deploy the API to Kubernetes

Kubernetes runs a serving image: the project image plus the trained models in `models/`.
Build it after training, and again after each new model:

```bash
docker compose build api                                                   # the project image
docker build -f deploy/k8s/serving.Dockerfile -t power-forecast-serving .   # + the models
kubectl apply -f deploy/k8s
kubectl get pods          # wait for two pods at 1/1 Running
API_URL=http://localhost:8001 uv run pytest -m integration
```

The API is on http://localhost:8001. To deploy a new model, rebuild the serving image and run
`kubectl rollout restart deployment power-forecast-api`. Remove everything with `kubectl delete -f deploy/k8s`.

## Use the API

| Endpoint | |
|---|---|
| `GET /health` | the process is up |
| `GET /ready` | ready to answer, and which model is loaded |
| `POST /forecast` | the next 24 hours: energy (kWh) and peak power (kW), P10/P50/P90 |
| `POST /advise` | the cheapest start time for an appliance that keeps the peak within the subscribed power |
| `GET /metrics` | Prometheus metrics |

Both `POST` endpoints take at least 60 minute readings (up to 3 days), with the dataset's fields:

```json
{
  "readings": [
    {"ts": "2010-03-01T16:00:00", "global_active_power": 1.2, "voltage": 240.1,
     "sub_metering_1": 0.0, "sub_metering_2": 1.0, "sub_metering_3": 17.0}
  ],
  "appliance": "tumble_dryer",
  "deadline": "2010-03-03T08:00:00"
}
```

`appliance` (and the optional `deadline`, `hours`, `power_kw`, `subscribed_kva`) are only for `/advise`.

Available appliances (`hours` and `power_kw` in the request override these values):

| `appliance` | Power | Run length |
|---|---|---|
| `washing_machine` | 2.2 kW | 1.5 h |
| `tumble_dryer` | 2.2 kW | 2 h |
| `dishwasher` | 2.0 kW | 1.5 h |
| `air_conditioner` | 1.5 kW | 2 h |

The appliances, prices, off-peak hours and subscribed power are set in the config files.
