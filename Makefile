.PHONY: install install-dev lint format test test-fast docker-build docker-up docker-down clean

install:
	pip install -e .

install-dev:
	pip install -e ".[all]"

lint:
	ruff check .

format:
	ruff format .

test:
	pytest

test-fast:
	pytest -m "not sla"

docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.py[cod]" -delete
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
