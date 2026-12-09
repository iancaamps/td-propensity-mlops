# V4 phase 1: development benchmark

Install with `python -m pip install -e ".[dev]"`. Run `tdmodel benchmark --config configs/benchmark.yaml`.
The first 60% of rows alone is used for four expanding-window folds; row order is a chronology proxy.
The remaining 40% is excluded from this command. Historical results on those rows are already known,
so they are not genuinely unseen. Eight fixed configurations compare four algorithms with and without
macro features. Balanced sample weights are used throughout; threshold-dependent metrics use 0.5
for diagnostics only. Mean ROC-AUC orders the report; PR lift, variability and capture inform selection.
The benchmark logs metrics/configurations to a separate MLflow experiment, not the registry.
No gate changes or champion promotion are performed. Results are written to outputs/benchmark.json.
The next phase will add controlled split/complexity comparisons and independent promotion integration,
including model-specific feature schemas and serialization checks. Do not use the benchmark config for train.
