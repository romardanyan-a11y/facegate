.PHONY: setup demo test api clean

VENV ?= .venv
PY   := $(VENV)/bin/python

setup:
	python3 -m venv $(VENV)
	$(PY) -m pip install -q --upgrade pip
	$(PY) -m pip install -q -r requirements.txt
	$(PY) scripts/gen_demo_data.py

demo:
	$(PY) scripts/run_demo.py

test:
	$(VENV)/bin/pytest -q tests

api:
	$(VENV)/bin/uvicorn poc.api:app --host 127.0.0.1 --port 8000

clean:
	rm -rf $(VENV) demo/frames demo/events demo/employees.json demo/audit_log.jsonl \
	       .pytest_cache poc/__pycache__ tests/__pycache__
