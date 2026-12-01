PY ?= .venv/bin/python

.PHONY: install download clean-data train analyze all test lint serve docker

install:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

download:
	$(PY) -m src.data.download

clean-data:
	$(PY) -m src.data.clean

train:
	$(PY) -m src.train

analyze:
	$(PY) -m src.analysis

all: download clean-data train analyze

lint:
	$(PY) -m ruff check . && $(PY) -m ruff format --check .

test:
	$(PY) -m pytest

serve:
	$(PY) -m uvicorn src.api.main:app --reload

docker:
	docker build -t real-estate-price-predictor . && docker run -p 8000:8000 real-estate-price-predictor
