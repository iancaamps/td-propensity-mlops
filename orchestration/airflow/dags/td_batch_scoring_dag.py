"""Monthly batch scoring + drift monitoring on Cloud Composer (managed Airflow).

Maps directly to the manual "deploy DAG, sanity check, hypercare" flow:
  - the DAG file is promoted to the Composer bucket by the manual CI job (.gitlab-ci.yml)
  - score    -> runs the container, writes scores to GCS
  - monitor  -> PSI + performance report; with --fail-on-alert the task (and DAG run) FAILS on
                a major drift, so the batch remains staged; configure notifications separately

Needs: apache-airflow-providers-cncf-kubernetes (preinstalled on Composer 2). Not executed in
this repo's tests; validate in a Composer dev environment before promoting.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from airflow import DAG
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator

# Airflow Variables hold non-secret settings; secrets live in Secret Manager (Composer secrets backend).
IMAGE = "{{ var.value.get('td_image', 'asia-southeast1-docker.pkg.dev/PROJECT/REPO/tdmodel:latest') }}"
BUCKET = "{{ var.value.get('td_bucket', 'my-td-bucket') }}"
TRACKING_URI = "{{ var.value.get('mlflow_tracking_uri', 'http://mlflow.mlflow.svc:5000') }}"

COMMON = {
    "namespace": "ml-batch",
    "image": IMAGE,
    "service_account_name": "td-batch",  # Workload Identity -> GCP service account (least privilege)
    "env_vars": {"MLFLOW_TRACKING_URI": TRACKING_URI},
    "get_logs": True,
    "on_finish_action": "delete_pod",  # provider >= 8.0; use is_delete_operator_pod=True on older
    "startup_timeout_seconds": 600,
}

with DAG(
    dag_id="td_batch_scoring",
    description="Score the monthly call list with the champion model, then check drift.",
    schedule="0 2 1 * *",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=10), "owner": "ml-ops"},
    tags=["ml", "td-propensity"],
) as dag:
    score = KubernetesPodOperator(
        task_id="score",
        name="td-score",
        arguments=[
            "score", "--config", "configs/gcp.yaml",
            "--input", f"gs://{BUCKET}/batches/{{{{ data_interval_end.strftime('%Y%m') }}}}/batch.csv",
            "--output", f"gs://{BUCKET}/staging/scores/{{{{ data_interval_end.strftime('%Y%m') }}}}/scores.parquet",
        ],
        **COMMON,
    )

    monitor = KubernetesPodOperator(
        task_id="monitor",
        name="td-monitor",
        arguments=[
            "monitor", "--config", "configs/gcp.yaml",
            "--input", f"gs://{BUCKET}/batches/{{{{ data_interval_end.strftime('%Y%m') }}}}/batch.csv",
            "--scores", f"gs://{BUCKET}/staging/scores/{{{{ data_interval_end.strftime('%Y%m') }}}}/scores.parquet",
            "--out", f"gs://{BUCKET}/reports/{{{{ data_interval_end.strftime('%Y%m') }}}}/drift_report.json",
            "--fail-on-alert",
        ],
        **COMMON,
    )

    score >> monitor
