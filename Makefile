BIN := $(CURDIR)/.venv/bin

.PHONY: help setup install hooks lint format notebooks run-notebooks check

help:
	@grep -E '^[a-z-]+:' $(MAKEFILE_LIST) | cut -d: -f1

setup: install

install:
	uv sync --locked

hooks:
	$(BIN)/pre-commit install

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

notebooks:
	cd notebooks && $(BIN)/jupyter execute --inplace *.ipynb

run-notebooks:
	cd notebooks && $(BIN)/jupyter execute *.ipynb

check: lint run-notebooks
