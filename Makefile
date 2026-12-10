.PHONY: install lint test test-fast data pipeline skeleton rgb mlflow-ui web docker-build docker-web-build docker-web docker-train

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

web:
	uv run uvicorn rsl.web.app:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -t rsl:latest .

docker-web-build: docker-build
	docker build -f Dockerfile.web -t rsl-web:latest .

GPU_ARGS ?= --gpus all

docker-web:
	docker run --rm $(GPU_ARGS) -p 8000:8000 \
		-v $(PWD)/models:/workspace/models:ro \
		-v $(PWD)/configs:/workspace/configs:ro \
		rsl-web:latest

docker-train:
	docker run --rm --gpus all --shm-size=16g -v $(PWD):/workspace -w /workspace rsl:latest dvc repro
