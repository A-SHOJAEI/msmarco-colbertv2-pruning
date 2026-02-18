SHELL := /bin/bash
CONFIG ?= configs/full.yaml
VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.PHONY: setup data train eval report all clean

setup: $(PYTHON)
	$(PIP) install --upgrade pip setuptools wheel
	$(PIP) install -r requirements.txt

$(PYTHON):
	bash scripts/bootstrap_venv.sh

data: setup
	$(PYTHON) -m data.pipeline --config $(CONFIG)

train: setup
	$(PYTHON) -m training.train --config $(CONFIG)

eval: setup
	$(PYTHON) -m eval.evaluate --config $(CONFIG)
	$(PYTHON) -m eval.report --config $(CONFIG)

report: setup
	$(PYTHON) -m eval.report --config $(CONFIG)

all: setup data train eval

clean:
	rm -rf runs datasets artifacts/results.json artifacts/report.md artifacts/environment.lock.txt
