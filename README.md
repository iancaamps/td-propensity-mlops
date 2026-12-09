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
    E -->|Fail| G[Retain champion if available; otherwise hold scoring]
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

With Make installed, `make train-baseline` runs a notebook-inspired random-split baseline. `make stable-demo` and `make drift-demo` demonstrate scoring and monitoring using historical data when an approved champion exists. They are not monthly production jobs.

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

## Modeling experiments and observed results

### Original research notebook

`Term_Deposit_Subscription_Model.ipynb` established the initial modeling approach using the UCI Bank Marketing dataset (41,188 observations, 11.27% positive rate). It engineered `was_contacted_before` from `pdays`, excluded call duration to avoid leakage, and retained five macroeconomic variables. The notebook used an 80/20 stratified random split and five-fold stratified cross-validation on the training partition.

| Model | Mean CV ROC-AUC | Mean CV PR-AUC |
|---|---:|---:|
| Logistic Regression | 0.7896 | 0.4439 |
| Random Forest | 0.7972 | 0.4680 |
| Gradient Boosting | 0.7971 | 0.4600 |
| Gradient Boosting with balanced sample weights | 0.7871 | 0.4548 |

The selected weighted Gradient Boosting model achieved test ROC-AUC **0.8110**, average precision (PR-AUC) **0.4905**, and PR lift of approximately **4.35x** (928 positives among 8,238 test observations). Its threshold was optimized on the test set (0.71, F1 0.5330), so the optimized F1 is exploratory rather than an independent estimate. The notebook did not define numerical promotion gates or register an approved champion.

### Research-to-MLOps transition

| Setting | Research notebook | Default MLOps configuration |
|---|---|---|
| Split | Stratified random 80/20 | Row-order 60/20/20 |
| Validation | Five-fold CV | Separate holdout |
| Macro features | Included | Excluded |
| Estimators | 300 | 200 |
| Maximum depth | 5 | 3 |
| Learning rate / subsample | 0.05 / 0.8 | 0.05 / 0.8 |
| Threshold selection | Test | Validation |

The row-order split approximates future campaign evaluation for monthly inference; the dataset lacks a complete timestamp. Macroeconomic variables are excluded by default because they may act as calendar proxies and their availability at scoring time must be established. The performance difference cannot be attributed to any single change. `configs/notebook_baseline.yaml` provides a notebook-inspired comparison with macro features and a random 60/20/20 split, under the separate registry name `td_subscription_baseline`; it is not an exact reproduction of the original notebook or an approved production champion.

### Local candidate registration and promotion outcome

The first local training run of `td_subscription` registered Version 1 in MLflow (run ID `0cf28d5cbfb44aa3a3c72105237ccde0`). Its validation-based promotion checks failed:

| Metric | Validation | Test (reporting only) | Minimum gate |
|---|---:|---:|---:|
| Observations | 8,238 | 8,238 | — |
| Positive rate | 11.07% | 30.83% | — |
| ROC-AUC | 0.4761 | 0.6014 | 0.55 |
| PR-AUC | 0.0969 | 0.3987 | — |
| PR lift | 0.8755x | 1.2931x | 1.10x |
| Precision | 0.1172 | 0.3451 | — |
| Recall | 0.8300 | 0.7130 | — |
| F1 | 0.2054 | 0.4651 | — |

The classification threshold was 0.396756. The training positive rate was approximately 4.8%, indicating substantial prevalence variation across the ordered partitions. Further analysis is needed to identify the causes of weak validation ranking.

The observed registry state was `aliases={'candidate': 1}`, registration status `READY`, and tag `gate_status=failed`. No champion or previous champion alias was present. Registration success is not production approval. Although the test metrics exceed the illustrative minimum gates, they are not used to override a failed validation decision. The gate values are engineering acceptance criteria, not thresholds established by the original notebook; business justification and temporal validation remain necessary.

### Establishing the first champion

Keep the original candidate and its metrics for traceability. Evaluate controlled feature and hyperparameter experiments, including macroeconomic features with the same ordered split if point-in-time availability can be established. Use additional temporal validation windows to reduce selection bias. A first champion must pass the validation gates; subsequent challengers must also satisfy the champion comparison policy on the same observations. Do not manually promote the failed candidate or lower gates merely to obtain a champion. Until approval, champion-based monthly scoring is blocked. Promotion, challenger replacement and rollback still require an end-to-end demonstration.

Historical drift demos produced score PSI of 0.001 for the reference sample and 0.33 for the latest rows. These results illustrate monitoring behavior, not production readiness or successful inference using the current registry.

## Validation status

The monthly scheduling revision passed Ruff linting and all 15 local automated tests. An earlier GitHub Actions run passed the Docker build and Terraform validation. The latest revision's CI result should be confirmed separately.

Local training, registration and rejection of the first candidate have been demonstrated. Successful first-champion promotion and subsequent champion-based inference remain unverified.

Live GCP provisioning, Vertex AI integration, Cloud Composer and GKE execution remain unverified.

Remaining work includes upstream monthly extraction, durable customer IDs, immutable run-level output paths, delayed-label joins, notification routing, approved publication, walk-forward evaluation and cloud deployment.
