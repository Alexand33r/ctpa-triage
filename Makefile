.PHONY: setup format lint typecheck test check

setup:
	uv sync --all-groups
	uv run pre-commit install

format:
	uv run ruff format
	uv run ruff check --fix

lint:
	uv run ruff format --check
	uv run ruff check

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test
