# (docker run ... python -m power_forecast.pipeline <step>).
FROM python:3.13-slim 

# Java runs Spark; libgomp1 lets LightGBM use several CPU cores.
RUN apt-get update \
    && apt-get install -y --no-install-recommends default-jre-headless libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    APP_ENV=prod

WORKDIR /app

# Dependencies first
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
COPY config ./config
RUN uv sync --locked --no-dev

# Data and models are mounted at /app/data and /app/models.
RUN useradd --create-home app && mkdir -p /app/data /app/models && chown -R app /app
USER app

EXPOSE 8000
CMD ["gunicorn", "power_forecast.api.app:create_app()", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "--timeout", "120"]
