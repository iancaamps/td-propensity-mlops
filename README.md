# td-propensity-mlops

Monthly term deposit propensity scoring using the UCI Bank Marketing dataset. The model ranks customers for marketing campaigns; the project focuses on the release and operational lifecycle rather than maximizing model accuracy.

## Workflow

```mermaid
flowchart TD
    A[Training data] --> B[Train challenger]
    B --> C[Validation and champion comparison]
    C --> D[Register candidate]
    D --> E{Gates and approval}
    E -->|Pass| F[Champion alias]
    E -->|Fail| G[Retain champion]
    F --> H[Monthly batch scoring]
    G --> H
    S[Monthly input snapshot] --> H
    H --> I[Staged predictions and monitoring]
    I -->|Healthy and approved| J[Publish campaign list]
    J --> K[Delayed outcomes]
    K --> L[Performance review]
    L -->|Retraining justified| A
    I -->|Alert| M[Hold and investigate]
    M -->|Correct data| H
    M -->|Retraining justified| A
    M -->|Rollback justified| F
```

Publication, incident handling and retraining decisions are operator-driven. See [architecture](docs/ARCHITECTURE.md), [monitoring](docs/MONITORING_DESIGN.md) and [incident response](docs/INCIDENT_RUNBOOK.md).

## Monthly batch inference

The campaign requires a ranked customer list once a month, not real-time predictions. Airflow is the primary scheduler; a Kubernetes CronJob is provided as an alternative. Do not enable both for the same workload.

Both schedules use `0 2 1 * *` (02:00 UTC on the first day of each month). Airflow disables catchup and limits active runs to one. The CronJob forbids overlapping jobs.

The input snapshot must be prepared upstream before the scheduled run. For a campaign month such as January 2027, the expected paths are:

| Artifact | GCS path relative to bucket |
|---|---|
| Input | `batches/202701/batch.csv` |
| Staged scores | `staging/scores/202701/scores.parquet` |
| Monitoring report | `reports/202701/drift_report.json` |

Airflow derives the campaign month from the data interval end, rather than the logical start date. The CronJob uses the UTC execution month. The scoring task validates features and loads the champion, then writes ranked predictions to staging. Monitoring checks the batch and fails on major alerts. Publication requires operator approval and is not automated.

Monthly inference does not require monthly retraining. Review drift each month and performance when labels mature. Train a challenger when justified, and promote only after evaluation and approval.

## Repository layout

```text
.github/workflows/       GitHub Actions CI
configs/                 local, baseline and GCP configurations
src/tdmodel/             training, registry, scoring, quality and monitoring
tests/                  unit and end-to-end tests
scripts/                 demonstration batch generation
orchestration/airflow/   monthly Composer DAG
pipelines/               Vertex AI training pipeline
k8s/                     alternative monthly CronJob and service account
terraform/               foundational GCP infrastructure
docs/                    architecture, model card and release procedures
Dockerfile
Makefile
pyproject.toml
```

## Local setup

Use Python 3.11. Download `bank-additional-full.csv` from the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) into `data/raw/`.

```bash
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS or `.\.venv\Scripts\Activate.ps1` in PowerShell.

```bash
python -m pip install -e ".[dev]"
ruff check src tests scripts orchestration pipelines
pytest -q
tdmodel train --config configs/default.yaml
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

With Make installed, `make train-baseline` reproduces the notebook baseline. `make stable-demo` and `make drift-demo` exercise scoring and monitoring when an approved champion exists. These are historical-data demonstrations, not monthly production jobs.

## Model evaluation and registry

The default configuration uses a 60/20/20 time-ordered split. Preprocessing is part of the model pipeline; the classification threshold is tuned on validation. Promotion gates and champion comparison use validation data, while test metrics are reporting-only.

MLflow provides local tracking and registry functionality without cloud infrastructure. The experimental GCP configuration (`configs/gcp.yaml`) uses Vertex AI Model Registry and GCS artifacts with custom batch workers, not an online serving endpoint. Configure the project, bucket and image before using it.

`candidate` identifies the latest registered version; `champion` identifies the approved version used for scoring. A failed challenger does not replace the champion. Cloud promotion and rollback are explicit operations:

```bash
tdmodel promote --config configs/gcp.yaml --version VERSION
tdmodel rollback --config configs/gcp.yaml
```

Serialize these operations. Rollback affects subsequent scoring runs; it does not repair already published predictions.

## CI and infrastructure

GitHub Actions runs application checks (Ruff, Pytest, Docker build and container smoke test) alongside Terraform initialization and validation. The GitLab configuration is retained as a reference release workflow. Cloud image publication and deployment are not automated in GitHub Actions.

Terraform defines foundational GCP resources. Review `terraform -chdir=terraform plan` after initialization and configuration, before applying. A billing-enabled project and credentials are required. Composer/GKE, remote state and notification routing require separate setup.

## Monitoring and recovery

| Check | Response |
|---|---|
| Invalid input or missing batch | Hold scoring/publication; correct source |
| Feature or score PSI | Review population changes; hold on major alerts |
| Performance degradation | Review mature labels; evaluate challenger |
| Model regression | Consider restoring previous approved version |
| Execution failure | Inspect logs, resolve and rerun intended month |

PSI is calculated against a held-out validation reference stored with the model. Monitoring records the scored model version and can calculate performance when labels are present. Separate delayed-label joins, notifications and automatic publication are not implemented. Drift thresholds are illustrative; PSI alone does not justify retraining.

## Historical results

Results from the full 41,188-row dataset before the revised promotion policy:

| Configuration | Test ROC-AUC | Test PR-AUC | PR lift |
|---|---:|---:|---:|
| Random split, macro features included | 0.81 | 0.48 | 4.3x |
| Time split, macro features excluded | 0.60 | 0.40 | 1.3x |

Positive rates were 4.8%, 11.1% and 30.8% across the training, validation and test windows. The time-split validation ROC-AUC was 0.48, so the current promotion policy may reject the model. The configurations differ in both split and feature set; the performance gap cannot be attributed to the split alone. Row order approximates chronology because the dataset lacks a complete timestamp.

Historical drift demos produced score PSI of 0.001 for the reference sample and 0.33 for the latest rows. These results illustrate monitoring, not production readiness.

## Validation status

Version 2 passed 13 local tests and GitHub CI, including Docker build and Terraform validation. Version 3 changes the scheduling and documentation; rerun CI before release. Live Composer, GKE, Vertex integration and GCP provisioning remain unverified.

Remaining work includes upstream monthly extraction, durable customer IDs, immutable run-level output paths, delayed-label joins, notification routing, approved publication, walk-forward evaluation and cloud deployment.
