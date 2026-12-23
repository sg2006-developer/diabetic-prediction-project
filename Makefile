.PHONY: install train run serve test lint docker-build docker-run screenshots clean

VENV ?= .venv
PY := $(VENV)/bin/python

$(PY):
	python3 -m venv $(VENV)

install: $(PY)            ## create venv and install dev dependencies
	$(PY) -m pip install -r requirements-dev.txt

train:                    ## retrain models, write models/diabetes_model.joblib + models/metrics.json
	$(PY) -m healthpredict.train

run:                      ## Flask dev server on http://127.0.0.1:5000
	$(PY) wsgi.py

serve:                    ## gunicorn (production server) on http://0.0.0.0:8000
	$(VENV)/bin/gunicorn --config gunicorn.conf.py wsgi:app

test:
	$(PY) -m pytest -q

lint:
	$(VENV)/bin/ruff check .

docker-build:
	docker build -t smart-health-prediction .

docker-run:
	docker run --rm --cpus=2 -p 8000:8000 smart-health-prediction

screenshots:              ## needs a running app and `pip install playwright`
	$(PY) scripts/screenshots.py http://localhost:8000

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__
