# td-propensity-mlops

Monthly term deposit propensity scoring using the UCI Bank Marketing dataset. The model ranks customers for marketing campaigns. The focus of this project is the operational lifecycle of a model, from training and validation to release, inference, monitoring and recovery.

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

The workflow includes feedback loops for data correction, model retraining and rollback. A failed challenger does not replace the current champion. Publication, incident handling and retraining decisions are operator-driven; the diagram includes operational steps that are not yet automated.

See [architecture](docs/ARCHITECTURE.md), [monitoring design](docs/MONITORING_DESIGN.md) and [incident runbook](docs/INCIDENT_RUNBOOK.md).

## Monthly batch inference

The marketing team needs a ranked customer list for each monthly campaign rather than predictions on demand. Batch inference avoids the need to maintain an always-on serving endpoint and allows the entire campaign list to be checked before release.

Airflow is the primary scheduler. A Kubernetes CronJob is available as an alternative; both should not be enabled for the same workload.

- Schedule: `0 2 1 * *` — first day of each month at 02:00 UTC (10:00 AM Philippine time).
- Airflow catchup is disabled and active runs are limited to one.
- The Kubernetes CronJob prohibits overlapping jobs.
- The monthly input snapshot must be prepared upstream before scoring.

For January 2027, the expected storage paths are:

| Artifact | GCS path relative to bucket |
|---|---|
| Input snapshot | `batches/202701/batch.csv` |
| Staged predictions | `staging/scores/202701/scores.parquet` |
| Monitoring report | `reports/202701/drift_report.json` |

Airflow derives the campaign month from the data interval end. The CronJob uses the UTC execution month. The scoring task validates the input and retrieves the champion model. The monitoring task checks the resulting batch and fails on major alerts. Publication requires operator approval and is not automated.

### Prediction output

Each input record receives a propensity score estimating the likelihood of subscribing to a term deposit. Customers are ranked by score so the marketing team can prioritize outreach. This is a classification problem, not a forecast of daily subscription counts.

Example output (synthetic values, assuming a threshold of 0.50):

| row_id | score | rank | contact_flag | model_version |
|---:|---:|---:|---:|---:|
| 104 | 0.92 | 1 | 1 | 3 |
| 108 | 0.85 | 2 | 1 | 3 |
| 102 | 0.71 | 3 | 1 | 3 |
| 105 | 0.32 | 4 | 0 | 3 |
| 103 | 0.15 | 5 | 0 | 3 |

The output also contains `decile`, `model_name` and `scored_at`. The actual contact threshold is determined during validation, not fixed at 0.50. Scores are model estimates and are not guaranteed to be calibrated probabilities. The source dataset does not provide durable customer identifiers; these would be required in production.

Monthly inference and model retraining are separate processes. The same approved model can score several monthly batches until performance evidence justifies a new challenger.

## Repository layout

```text
.github/workflows/       GitHub Actions CI
configs/                 local, baseline and GCP configurations
src/tdmodel/             training, registry, scoring, quality and monitoring
tests/                   unit and end-to-end tests
scripts/                 demonstration batch generation
orchestration/airflow/   monthly Composer DAG
pipelines/               Vertex AI training pipeline
k8s/                     alternative monthly CronJob and service account
terraform/               foundational GCP infrastructure
docs/                    architecture, model card and release procedures
Dockerfile
.gitlab-ci.yml           reference release workflow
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

With Make installed, `make train-baseline` reproduces the notebook baseline. `make stable-demo` and `make drift-demo` demonstrate scoring and monitoring using historical data when an approved champion exists. They are not monthly production jobs.

## Model evaluation and registry

The default configuration uses a 60/20/20 time-ordered split to approximate how a model would encounter future campaign data. Preprocessing is included in the model pipeline to keep training and inference consistent. The classification threshold is selected on validation data, and test metrics are used for reporting only.

### Champion-challenger

A new model is evaluated against the current champion on the same validation observations. Promotion requires the configured performance gates and champion comparison criteria to pass. If the challenger fails, the existing champion remains active. If no approved champion exists, scoring cannot proceed until one is approved.

The `candidate` alias identifies the latest registered version, while `champion` identifies the approved model used for inference. Previous versions are retained for recovery.

### MLflow and Vertex AI

MLflow is used for local experiment tracking and model registration so the lifecycle can be tested without a cloud account. For GCP, the experimental `configs/gcp.yaml` configuration uses Vertex AI Model Registry and GCS artifacts instead of requiring a separate MLflow registry. Custom batch workers perform inference; a Vertex online endpoint is not required.

Configure the GCP project, bucket and image before using the cloud path. Promotion and rollback are explicit operations:

```bash
tdmodel promote --config configs/gcp.yaml --version VERSION
tdmodel rollback --config configs/gcp.yaml
```

Serialize these operations to avoid conflicting alias changes. Rollback changes the model used in subsequent scoring runs; it does not correct predictions that have already been published.

## CI and infrastructure

### Continuous integration and delivery

GitHub Actions validates changes on pushes and pull requests and supports manual execution. Application and infrastructure checks run independently.

```mermaid
flowchart TD
    A[Push or pull request] --> B[GitHub Actions]
    B --> C[Install Python dependencies]
    C --> D[Ruff and Pytest]
    D --> E[Docker build and smoke test]
    B --> F[Terraform init and validate]
    E --> G[CI checks complete]
    F --> G
    G -.-> H[Release review and approval]
    H -.-> I[Publish image to Artifact Registry]
    I -.-> J[Deploy production Airflow DAG]
    J -.-> K[Sanity check and hypercare]
```

Solid connections represent the current CI workflow; dashed connections represent the proposed release process. The GitLab configuration is retained as a reference for a governed release workflow. Image publication and production deployment are not automated in GitHub Actions.

### Infrastructure as Code

Terraform defines foundational GCP resources, including Cloud Storage, Artifact Registry and IAM configuration. Keeping infrastructure definitions in version control makes changes reviewable and repeatable.

```mermaid
flowchart TD
    T[Terraform] --> S[Cloud Storage]
    T --> R[Artifact Registry]
    T --> I[IAM and service accounts]
    C[Cloud Composer] --> W[Batch scoring worker]
    R --> W
    S --> W
    V[Vertex AI Model Registry] --> W
    W --> P[Staged predictions]
    P --> M[Monitoring report]
    M --> O[Operator review]
```

This diagram shows the intended cloud architecture, not an existing live deployment. Composer/GKE, remote Terraform state and notification routing require separate setup. Workload Identity is the intended access mechanism for Kubernetes workers rather than storing service account keys in the repository.

A billing-enabled GCP project and appropriate credentials are required. Initialize and configure Terraform before reviewing the plan:

```bash
terraform -chdir=terraform init
terraform -chdir=terraform validate
terraform -chdir=terraform plan
```

Review the proposed resources and costs before applying any changes.

## Monitoring and recovery

Monitoring runs with each monthly scoring batch. Feature and score drift are measured against a held-out validation reference stored alongside the model. The exact model version is recorded so that monitoring results can be traced to the model that produced the predictions.

| Area | Checks | Status |
|---|---|---|
| Input quality | Required features, invalid values, missing values, empty batches, duplicates | Implemented core checks |
| Feature drift | Feature PSI | Implemented |
| Prediction drift | Score PSI | Implemented |
| Output integrity | Score range and row alignment | Implemented |
| Model performance | ROC-AUC, PR-AUC and PR lift when labels are available | Implemented with available labels |
| Data freshness | Monthly snapshot arrival and completeness | Operational requirement |
| Business performance | Campaign conversion and lift | Planned |
| Infrastructure | Runtime, failures and resource cost | Planned |
| Alert routing | Owner notification and escalation | Planned |

The illustrative PSI thresholds are below 0.10 for normal drift, 0.10 to below 0.25 for warning, and 0.25 or higher for alert. These should be calibrated against production history. Drift alone does not establish model degradation or justify automatic retraining.

### Incident response

| Incident | Response |
|---|---|
| Invalid or missing input | Hold the batch, correct the source and rescore |
| Significant drift | Investigate feature and population changes before publication |
| Performance degradation | Review mature labels and evaluate a challenger |
| Model regression | Consider restoring the previous approved champion |
| Execution failure | Inspect logs, resolve the issue and rerun the intended month |

```mermaid
flowchart TD
    A[Alert or failed task] --> B[Hold publication]
    B --> C{Root cause}
    C -->|Data| D[Correct input]
    C -->|Model| E[Evaluate challenger or rollback]
    C -->|Infrastructure| F[Fix execution failure]
    D --> G[Rescore intended month]
    E --> G
    F --> G
    G --> H[Monitor again]
    H -->|Healthy and approved| I[Publish]
    H -->|Still failing| B
```

The monitoring task uses `--fail-on-alert` to fail on major alerts. The recovery workflow requires operator involvement. Automated notification, delayed-label joins and approved publication are not implemented. Previously published incorrect predictions require separate remediation.

See [monitoring design](docs/MONITORING_DESIGN.md) and [incident runbook](docs/INCIDENT_RUNBOOK.md) for operational details.

## Historical results

Results from the full 41,188-row dataset before the revised promotion policy:

| Configuration | Test ROC-AUC | Test PR-AUC | PR lift |
|---|---:|---:|---:|
| Random split, macro features included | 0.81 | 0.48 | 4.3x |
| Time split, macro features excluded | 0.60 | 0.40 | 1.3x |

Positive rates were 4.8%, 11.1% and 30.8% across the training, validation and test windows. The time-split validation ROC-AUC was 0.48, so the current promotion policy may reject the model. The configurations differ in both split and feature set; the performance gap cannot be attributed to the split alone. Row order approximates chronology because the dataset lacks a complete timestamp.

Historical drift demos produced score PSI of 0.001 for the reference sample and 0.33 for the latest rows. These results illustrate monitoring behavior, not production readiness.

## Validation status

The monthly scheduling revision passed Ruff linting and all 15 local automated tests. An earlier GitHub Actions run passed the Docker build and Terraform validation. The latest revision's CI result should be confirmed separately.

Live GCP provisioning, Vertex AI integration, Cloud Composer and GKE execution remain unverified.

Remaining work includes upstream monthly extraction, durable customer IDs, immutable run-level output paths, delayed-label joins, notification routing, approved publication, walk-forward evaluation and cloud deployment.
