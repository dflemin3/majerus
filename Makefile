.PHONY: install dev fmt lint test test-cov build clean cassettes-record scrape-live-smoke help

help:
	@echo "make install            uv sync (runtime deps only)"
	@echo "make dev                uv sync --all-extras + pre-commit install"
	@echo "make fmt                ruff format + ruff check --fix"
	@echo "make lint               ruff check + ruff format --check"
	@echo "make test               pytest"
	@echo "make test-cov           pytest with coverage"
	@echo "make build              uv build (wheel + sdist)"
	@echo "make clean              remove build/test/cache artifacts"
	@echo "make cassettes-record   re-record VCR cassettes against live network"
	@echo "make scrape-live-smoke  hit live sports-reference for one team to detect upstream breakage"

install:
	uv sync

dev:
	uv sync --all-extras
	uv run pre-commit install

fmt:
	uv run ruff format .
	uv run ruff check --fix .

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest

test-cov:
	uv run pytest --cov=majerus --cov-report=term-missing --cov-report=html

build:
	uv build

clean:
	rm -rf build/ dist/ *.egg-info/ src/*.egg-info/
	rm -rf .pytest_cache/ .ruff_cache/ .coverage htmlcov/
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

cassettes-record:
	uv run pytest tests/test_scrape.py --record-mode=once -v

scrape-live-smoke:
	uv run python -c "from majerus.scrape import scrape_team_combined; df = scrape_team_combined('duke', 2024); assert len(df) > 20, f'only {len(df)} rows'; print(f'OK: {len(df)} games')"
