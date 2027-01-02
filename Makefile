.PHONY: setup data test lint baseline baseline-control audit-leakage

PYTHON := .venv/bin/python

setup:
	python3.11 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

data:
	$(PYTHON) scripts/download_truthfulqa.py

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .

baseline:
	$(PYTHON) scripts/run_baseline.py --data data/raw/TruthfulQA.csv --output results/e0_baseline.json

baseline-control:
	$(PYTHON) scripts/run_baseline.py --data data/raw/TruthfulQA.csv --config configs/control_no_question.yaml --output results/e0_control_no_question.json

audit-leakage:
	$(PYTHON) scripts/audit_leakage.py calibrate
