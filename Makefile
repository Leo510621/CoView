.PHONY: check test lint format build

check: lint test

lint:
	python -m ruff check src tests
	python -m ruff format --check src tests

test:
	python -m pytest -q

format:
	python -m ruff format src tests

build:
	python -m build
