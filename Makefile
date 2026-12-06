.PHONY: install lint test test-fast data pipeline skeleton rgb mlflow-ui docker-build docker-train

install:
	uv sync --frozen
	uv run pre-commit install

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

test-fast:
	uv run pytest -m "not slow"

test:
	uv run pytest

data:
	bash scripts/download_data.sh
	uv run dvc repro unpack_videos

pipeline:
	uv run dvc repro

skeleton:
	uv run dvc repro train@skeleton evaluate@skeleton export@skeleton

rgb:
	uv run dvc repro train@rgb evaluate@rgb export@rgb

mlflow-ui:
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

docker-build:
	docker build -t rsl:latest .

docker-train:
	docker run --rm --gpus all --shm-size=16g -v $(PWD):/workspace -w /workspace rsl:latest dvc repro
