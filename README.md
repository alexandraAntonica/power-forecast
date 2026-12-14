# power-forecast

Day-ahead forecasts of a household's hourly electricity use (energy and peak power, P10/P50/P90),
and advice on the cheapest safe time to start an appliance under a French peak/off-peak tariff.
Built on the [UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235) dataset.

## Prerequisites

Works on macOS, Linux and Windows.

- [Docker Desktop](https://www.docker.com/products/docker-desktop/), with at least 8 GB of memory
  and Kubernetes enabled (Settings → Kubernetes, cluster type **kubeadm**)
- [uv](https://docs.astral.sh/uv/) (installs Python 3.13 and the dependencies)
- `make`
- Java 17 or newer, for running Spark locally
- OpenMP, for LightGBM (`libomp` on macOS, `libgomp1` on Linux)

**macOS:** `brew install openjdk@21 libomp`

**Windows:** run everything in a WSL2 terminal (Ubuntu), not in PowerShell.

1. In PowerShell as Administrator: `wsl --install`, restart, then open **Ubuntu** from the Start menu.
2. Docker Desktop: Settings → General → *Use the WSL 2 based engine*, and Settings → Resources →
   WSL integration → turn on Ubuntu.
3. In Ubuntu, then follow the Linux steps below. Clone the project inside Ubuntu (e.g. in `~`), not under `/mnt/c`.

**Linux / Ubuntu (also in WSL):**

```bash
sudo apt update
sudo apt install -y make openjdk-17-jre-headless libgomp1
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
sudo usermod -aG docker $USER    # use Docker without sudo; then open a new terminal
```

On WSL, "a new terminal" means restarting WSL: `wsl --shutdown` in PowerShell, then open Ubuntu again.

## Setup

```bash
git clone https://github.com/alexandraAntonica/power-forecast.git
cd power-forecast
uv sync
uv run pre-commit install
mkdir -p data models 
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

**Train with Airflow:** open Airflow, select `power_forecast_training` and press the trigger (▶) button.
The four steps run one after another in containers of the project's image. They keep their data and models
in two Docker volumes, `power-forecast-data` and `power-forecast-models`, which the API reads too.
When a new model is promoted, restart the API to load it: `docker compose restart api`.

**Integration tests** (with the stack running):

```bash
make test-integration
```

## Deploy the API to Kubernetes

Kubernetes runs a serving image: the project image plus the trained models.
Build it after training with Airflow, and again after each new model (the stack must be running):

```bash
docker compose cp api:/app/models .                                        # models from the volume to models/
docker build -f deploy/k8s/serving.Dockerfile -t power-forecast-serving .   # + the models
kubectl apply -f deploy/k8s
kubectl get pods          # wait for two pods at 1/1 Running
API_URL=http://localhost:8001 uv run pytest -m integration
```

The API is on http://localhost:8001. To deploy a new model, rebuild the serving image and run
`kubectl rollout restart deployment power-forecast-api`. Remove everything with `kubectl delete -f deploy/k8s`.

## Use the API

`demo/request_example.py` is a request template: each request field is a flag, it sends one real day of
meter data and prints the forecast and the advice.

```bash
uv run python demo/request_example.py --appliance dishwasher
uv run python demo/request_example.py --appliance tumble_dryer --deadline 2010-03-02T23:00
uv run python demo/request_example.py --appliance washing_machine --hours 1 --power-kw 2.0 --subscribed-kva 9
uv run python demo/request_example.py --url http://localhost:8001 --at 2009-12-24T20:00   # Kubernetes API
uv run python demo/request_example.py --appliance dishwasher --html   # also open the answer in the browser
```

Flags: `--appliance`, `--deadline`, `--hours`, `--power-kw`, `--subscribed-kva` (request fields; only the ones given
are sent), `--at` (forecast from this hour), `--url` (default: the Compose API on port 8000).
The readings come from `data/raw/` (run `make pipeline` once, or just the download step:
`uv run python -m power_forecast.pipeline download`); without that file a made-up daily pattern is sent.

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
