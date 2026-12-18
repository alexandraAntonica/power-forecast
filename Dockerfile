FROM python:3.13-slim 

# Java runs Spark; libgomp1 lets LightGBM use several CPU cores.
RUN apt-get update \ 
    # get latest package lists
    # packages for Java (to run spark) and LightGBM regressor
    && apt-get install -y --no-install-recommends default-jre-headless libgomp1 \ 
    && rm -rf /var/lib/apt/lists/* 
    # delete the package lists to reduce image size

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
# install uv

# set environment variables for uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    APP_ENV=prod

WORKDIR /app 
# create and set the working directory for everyting after this line, 
# including running containers

# Dependencies first
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
# run uv sync without actually installing project because this is a slow step and its cached for faster builds

# copy the source code and config files and then run uv sync to install the project dependencies
COPY src ./src
COPY config ./config
RUN uv sync --locked --no-dev

# Data and models are mounted at /app/data and /app/models.
# Creates a normal user app, and the folders /app/data and /app/models where the volumes are mounted.
# chown -R app /app makes app the owner of everything under /app, so it can write data and models.
RUN useradd --create-home app && mkdir -p /app/data /app/models && chown -R app /app

# everything from here on, including the running container, doesn't run as root. 
#If the app were ever compromised, the attacker wouldn't have administrator rights inside the container.
USER app


# api listens on port 8000
EXPOSE 8000 
# CMD is the default command: start the API with gunicorn, using one process with 4 threads, 
# accepting connections from outside the container (0.0.0.0), and allowing 120 seconds per request. 
# Airflow's steps replace this command with python -m power_forecast.pipeline <step>, 
# which is how the same image serves both purposes.
CMD ["gunicorn", "power_forecast.api.app:create_app()", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "--timeout", "120"]
