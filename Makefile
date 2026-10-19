.PHONY: data analyze results figure test all

# Paths are relative so spaces in the parent folder do not break Make.
export PYTHONPATH := src
PY := .venv/bin/python

$(PY):
	python3 -m venv .venv
	$(PY) -m pip install -U pip
	$(PY) -m pip install -r requirements.txt

data: $(PY)
	$(PY) -m liftlab.data

analyze: $(PY)
	$(PY) -m liftlab.pipeline

results: $(PY)
	$(PY) -m liftlab.results

figure: $(PY)
	$(PY) -m liftlab.figure

test: $(PY)
	$(PY) -m pytest tests --tb=short

all: data analyze results
