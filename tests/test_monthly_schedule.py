"""Static contract checks for the two alternative monthly schedulers."""
import ast
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_monthly_airflow_schedule():
    source = (ROOT / "orchestration/airflow/dags/td_batch_scoring_dag.py").read_text()
    tree = ast.parse(source)
    dag = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
               and isinstance(n.func, ast.Name) and n.func.id == "DAG")
    kwargs = {kw.arg: kw.value for kw in dag.keywords}
    assert ast.literal_eval(kwargs["schedule"]) == "0 2 1 * *"
    assert ast.literal_eval(kwargs["catchup"]) is False
    assert ast.literal_eval(kwargs["max_active_runs"]) == 1
    assert "data_interval_end.strftime('%Y%m')" in source


def test_monthly_cronjob_schedule():
    docs = yaml.safe_load_all((ROOT / "k8s/cronjob-batch-score.yaml").read_text())
    spec = next(doc["spec"] for doc in docs if doc["kind"] == "CronJob")
    assert spec["schedule"] == "0 2 1 * *"
    assert spec["timeZone"] == "Etc/UTC"
    assert spec["concurrencyPolicy"] == "Forbid"
