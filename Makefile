.PHONY: install lint format typecheck test check pipeline

install:
	uv sync

lint:
	uv run ruff check .

format:
	uv run ruff check . --fix
	uv run ruff format .

typecheck:
	uv run mypy src

test:
	uv run pytest --cov

check: lint typecheck test

pipeline:
	uv run python -m power_forecast.pipeline all

up:
	docker compose up -d --build

down:
	docker compose down

test-integration:
	uv run pytest -m integration