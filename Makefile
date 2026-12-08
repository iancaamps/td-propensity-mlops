PY ?= python
CFG ?= configs/default.yaml
SLICE ?= 0.8:1.0

.PHONY: install lint test train train-baseline batch score monitor drift-demo stable-demo docker vertex-compile clean

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests scripts orchestration pipelines

test:
	pytest -q

train:
	tdmodel train --config $(CFG)

train-baseline:
	tdmodel train --config configs/notebook_baseline.yaml

batch:
	$(PY) scripts/make_demo_batch.py --slice $(SLICE) --out data/batches/batch.csv

score:
	tdmodel score --config $(CFG) --input data/batches/batch.csv --output outputs/scores.csv

monitor:
	tdmodel monitor --config $(CFG) --input data/batches/batch.csv --scores outputs/scores.csv --out outputs/drift_report.json

# score + monitor on the latest rows (expect drift alerts)
drift-demo:
	$(MAKE) batch SLICE=0.8:1.0
	$(MAKE) score
	$(MAKE) monitor

# score + monitor on a random sample of the reference window (expect ok)
stable-demo:
	$(PY) scripts/make_demo_batch.py --slice 0.6:0.8 --sample 4000 --out data/batches/batch.csv
	$(MAKE) score
	$(MAKE) monitor

docker:
	docker build -t tdmodel:local .

vertex-compile:
	pip install -e ".[vertex]" && $(PY) pipelines/vertex_pipeline.py

clean:
	rm -rf mlflow.db mlartifacts mlruns outputs data/batches/*.csv .pytest_cache .ruff_cache
