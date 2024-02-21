BIN := $(CURDIR)/.venv/bin

.PHONY: help setup install hooks lint format notebooks run-notebooks check

help:
	@grep -E '^[a-z-]+:' $(MAKEFILE_LIST) | cut -d: -f1

setup: install

install:
	uv venv --python 3.12
	uv pip sync requirements-dev.txt

hooks:
	$(BIN)/pre-commit install

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

notebooks:
	cd notebooks && $(BIN)/jupyter nbconvert --to notebook --execute --inplace *.ipynb

run-notebooks:
	cd notebooks && $(BIN)/jupyter execute *.ipynb

check: lint run-notebooks
