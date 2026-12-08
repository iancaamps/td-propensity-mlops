# Term Deposit Propensity — MLOps Pipeline

An end-to-end MLOps project for predicting customer term deposit subscriptions using the UCI Bank Marketing dataset.

The project covers model training, evaluation, model versioning, champion-challenger selection, batch inference, monitoring, and rollback. It includes a local implementation using MLflow and a Google Cloud configuration using Vertex AI Model Registry.

## Architecture

```mermaid
flowchart TD
    A[Bank Marketing Data] --> B[Data Validation]
    B --> C[Preprocessing and Training]
    C --> D[Model Evaluation]
    D --> E{Promotion Gates}
    E -->|Fail| F[Retain Existing Champion]
    E -->|Pass| G[Candidate Review]
    G -->|Approved| H[Model Registry]
    H --> I[Champion Model]
    I --> J[Scheduled Batch Inference]
    J --> K[Predictions]
    K --> L[Model Monitoring]
    L --> M{Monitoring Status}
    M -->|Normal| J
    M -->|Alert| N[Incident Investigation]
    N -->|Data Issue| O[Data Remediation]
    O --> B
    N -->|Model Degradation| P[Retraining]
    P --> C
    N -->|Model Regression| Q[Rollback]
    Q --> I
```

The workflow includes feedback loops for data remediation, model retraining, and rollback. Retraining and incident resolution require review before a new model is promoted.

Additional documentation:

- [Architecture and Feedback Loops](docs/ARCHITECTURE.md)
- [Monitoring Design](docs/MONITORING_DESIGN.md)
- [Incident Runbook](docs/INCIDENT_RUNBOOK.md)
- [Model Card](docs/MODEL_CARD.md)
- [Release Checklist](docs/RELEASE_CHECKLIST.md)

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Machine Learning | scikit-learn |
| Experiment Tracking | MLflow |
| Local Model Registry | MLflow Model Registry |
| Cloud Model Registry | Vertex AI Model Registry |
| CI/CD | GitHub Actions |
| Containerization | Docker |
| Infrastructure as Code | Terraform |
| Workflow Orchestration | Apache Airflow / Cloud Composer |
| ML Pipeline | Vertex AI Pipelines |
| Container Orchestration | Kubernetes |
| Model Monitoring | PSI, data quality checks, performance metrics |
| Testing | Pytest |
| Code Quality | Ruff |

## Repository Structure

```text
td-propensity-mlops/
├── .github/
│   └── workflows/
│       └── ci.yml
├── configs/
│   ├── default.yaml
│   ├── notebook_baseline.yaml
│   └── gcp.yaml
├── src/
│   └── tdmodel/
├── tests/
├── scripts/
├── orchestration/
│   └── airflow/
├── pipelines/
├── k8s/
├── terraform/
├── docs/
├── Dockerfile
├── Makefile
├── pyproject.toml
└── README.md
```

| Directory | Description |
|---|---|
| `configs/` | Model, evaluation, and environment configurations |
| `src/tdmodel/` | Training, inference, registry, monitoring, and data quality modules |
| `tests/` | Unit and end-to-end tests |
| `scripts/` | Utilities for generating demonstration batches |
| `orchestration/` | Airflow DAG definitions |
| `pipelines/` | Vertex AI training pipeline definitions |
| `k8s/` | Kubernetes deployment configurations |
| `terraform/` | GCP infrastructure definitions |
| `docs/` | Architecture, release, monitoring, and incident documentation |

## Getting Started

### Dataset

Download the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) and place `bank-additional-full.csv` in:

```text
data/raw/bank-additional-full.csv
```

The dataset contains 41,188 records from direct marketing campaigns conducted by a Portuguese banking institution.

The target variable indicates whether a customer subscribed to a term deposit.

### Installation

```bash
git clone https://github.com/iancaamps/td-propensity-mlops.git
cd td-propensity-mlops

python -m venv .venv
```

Activate the virtual environment.

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install -e ".[dev]"
```

### Running the Tests

```bash
ruff check src tests scripts orchestration pipelines
pytest -q
```

### Model Training

```bash
make train
```

To reproduce the notebook baseline:

```bash
make train-baseline
```

To inspect local experiments and registered models:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The MLflow interface is available at `http://localhost:5000`.

The project also provides a command-line interface:

```bash
tdmodel --help
```

## Model Development

Two configurations are available for model evaluation.

| Configuration | Data Split | Macroeconomic Features |
|---|---|---|
| `notebook_baseline.yaml` | Random | Included |
| `default.yaml` | Time-ordered | Excluded |

The default configuration uses a 60/20/20 time-ordered split for training, validation, and testing.

This approach approximates a production scenario where the model is trained on historical observations and evaluated on subsequent campaigns.

Preprocessing is included in the serialized model pipeline to maintain consistency between training and inference.

The classification threshold is selected using the validation dataset. Test metrics are reserved for final performance reporting.

## Model Registry

The project supports two registry configurations.

### MLflow

MLflow is used for local development, experiment tracking, model versioning, and testing the model promotion workflow without requiring cloud infrastructure.

Training runs record model metrics, parameters, artifacts, and version information.

### Vertex AI Model Registry

Vertex AI Model Registry is the intended registry for the GCP environment.

The cloud configuration is defined in:

```text
configs/gcp.yaml
```

This configuration requires a GCP project, storage bucket, and container image.

The Vertex AI integration is implemented but has not yet been validated against a live GCP environment.

## Champion-Challenger Strategy

Each training run produces a new model version that can be evaluated as a candidate.

The candidate and existing champion are evaluated on the same validation dataset. Promotion depends on the configured performance gates and comparison against the existing champion.

Test metrics are recorded separately and are not used to determine promotion eligibility.

| Alias | Description |
|---|---|
| `candidate` | Most recently registered model version |
| `champion` | Approved model used for batch inference |

For the cloud configuration, an eligible candidate can be promoted after review:

```bash
tdmodel promote --config configs/gcp.yaml --version VERSION
```

If a candidate fails the promotion criteria, the existing champion remains active.

## Continuous Integration

GitHub Actions is configured in `.github/workflows/ci.yml`.

The workflow runs application and infrastructure validation in parallel.

```mermaid
flowchart TD
    A[Push to GitHub] --> B[GitHub Actions]
    B --> C[Application Validation]
    B --> D[Infrastructure Validation]
    C --> E[Install Dependencies]
    E --> F[Ruff Linting]
    F --> G[Pytest]
    G --> H[Docker Build]
    H --> I[Container Smoke Test]
    D --> J[Terraform Init]
    J --> K[Terraform Validate]
    I --> L[CI Result]
    K --> L
```

The application job checks code quality, runs automated tests, and builds the Docker image.

The infrastructure job validates the Terraform configuration independently of the application job.

The current CI workflow has been executed successfully on GitHub Actions.

Automated publication of container images and deployment to GCP are planned extensions of the release workflow.

## Infrastructure as Code

Terraform configurations are maintained in the `terraform/` directory.

The configurations define foundational GCP resources required by the cloud implementation.

Infrastructure changes can be reviewed before deployment using:

```bash
terraform init
terraform validate
terraform plan
```

Resource provisioning requires an authenticated GCP account and a billing-enabled project.

Terraform validation has passed in CI. Actual resource provisioning has not yet been performed.

Remote state management and the provisioning of Cloud Composer and GKE environments require additional configuration.

## Batch Inference

The model generates customer propensity scores for marketing campaigns.

Batch inference is used instead of an online prediction endpoint because the business requirement is to generate a ranked customer list before campaign execution. Predictions do not need to be returned in real time.

The batch workflow is designed to run through Airflow or Kubernetes using the approved champion model.

The Airflow DAG uses the following task sequence:

```mermaid
flowchart LR
    A[Scheduled Execution] --> B[Batch Scoring]
    B --> C[Monitoring]
```

The containerized application provides a consistent execution environment across local development, CI, and the proposed cloud infrastructure.

## Model Monitoring

Monitoring covers input data quality, feature distributions, prediction distributions, and model performance when actual outcomes become available.

| Monitoring Area | Checks |
|---|---|
| Data Quality | Input schema and data quality validation |
| Feature Drift | Population Stability Index |
| Prediction Drift | Changes in predicted score distributions |
| Model Performance | Classification metrics when labels are available |
| Operational Health | Batch execution status and failures |

Feature and prediction drift are measured against a reference profile generated from the held-out validation dataset.

The reference profile is stored alongside the model artifact, allowing monitoring to run without loading the original training dataset.

Monitoring thresholds are configurable and intended to be calibrated against production data.

### Incident Response

Monitoring alerts are investigated before corrective action is taken.

| Incident | Response |
|---|---|
| Invalid input data | Investigate the source and correct the affected batch |
| Feature drift | Review changes in the input population |
| Prediction drift | Investigate score distribution changes and model behavior |
| Performance degradation | Evaluate the need for retraining |
| Model regression | Restore the previous approved model |
| Pipeline failure | Investigate execution logs and rerun after resolution |

Drift alone does not automatically trigger model promotion or rollback.

See the [Incident Runbook](docs/INCIDENT_RUNBOOK.md) for the proposed investigation and recovery process.

### Model Rollback

The previous approved model version can be restored by updating the registry alias.

```bash
tdmodel rollback --config configs/gcp.yaml
```

Subsequent batch jobs resolve the restored champion version without requiring a new application build.

Promotion and rollback operations should be serialized to avoid conflicting registry updates.

## Model Evaluation Results

The following results were obtained using the full Bank Marketing dataset before the updated promotion policy was introduced.

| Configuration | ROC-AUC | PR-AUC | PR-AUC Lift |
|---|---:|---:|---:|
| Random split baseline | 0.81 | 0.48 | 4.3x |
| Time-ordered split | 0.60 | 0.40 | 1.3x |

The positive target rate also changes across the time-ordered partitions.

| Partition | Positive Rate |
|---|---:|
| Training | 4.8% |
| Validation | 11.1% |
| Test | 30.8% |

The results indicate a substantial distribution shift between campaign periods. The difference in performance also reflects differences in the feature sets used by the two configurations.

The time-ordered model obtained a validation ROC-AUC of 0.48. Under the updated promotion policy, this model may not qualify for promotion.

## Drift Monitoring Results

Historical monitoring experiments compared a stable reference sample with observations from the latest campaign period.

| Scenario | Score PSI | Status |
|---|---:|---|
| Stable reference sample | 0.001 | OK |
| Latest campaign sample | 0.33 | ALERT |

The latest campaign sample also showed drift in selected features:

| Feature | PSI |
|---|---:|
| `month` | 5.10 |
| `poutcome` | 0.29 |

These experiments demonstrate the monitoring workflow rather than establish production-ready drift thresholds.

The demonstration commands require an approved champion model.

```bash
make stable-demo
make drift-demo
```

## Testing

The automated test suite covers individual pipeline components and an end-to-end workflow using synthetic data.

The end-to-end test includes model training, evaluation, registration, promotion, batch inference, and monitoring.

Current validation status:

| Component | Status |
|---|---|
| Local automated tests | 13 passed |
| GitHub Actions CI | Passed |
| Ruff linting | Passed |
| Docker image build | Passed |
| Terraform validation | Passed |
| GCP resource provisioning | Pending |
| Vertex AI cloud integration | Pending |
| Production Airflow execution | Pending |
| GKE execution | Pending |

## Limitations

- The dataset does not contain a complete timestamp column. Time-ordered evaluation relies on the documented ordering of the observations.
- The model shows limited generalization across campaign periods.
- Classification thresholds may require recalibration when the target distribution changes.
- Promotion and monitoring thresholds require further calibration before production use.
- Cloud deployment, notification routing, and automated retraining have not yet been validated.

## Future Improvements

- Provision the GCP infrastructure using Terraform.
- Configure GitHub Actions authentication through Workload Identity Federation.
- Publish Docker images to Google Artifact Registry.
- Validate the Vertex AI Model Registry integration.
- Deploy and validate the scheduled batch inference workflow.
- Implement notification routing and delayed-label performance monitoring.
- Introduce walk-forward model evaluation.
- Automate retraining triggers with model approval gates.
- Configure Terraform remote state management.

## References

- [UCI Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- [MLflow](https://mlflow.org/)
- [Vertex AI](https://cloud.google.com/vertex-ai)
- [Apache Airflow](https://airflow.apache.org/)
- [Terraform](https://developer.hashicorp.com/terraform)
- [GitHub Actions](https://docs.github.com/en/actions)
## Version 2: operational lifecycle

See [architecture and feedback loops](docs/ARCHITECTURE.md), [monitoring design](docs/MONITORING_DESIGN.md), and [incident runbook](docs/INCIDENT_RUNBOOK.md).

GitHub Actions validates Python, Docker and Terraform. Terraform provisions foundational GCP resources. Local MLflow remains the default; `configs/gcp.yaml` is an experimental Vertex registry configuration requiring project, bucket and image values. The cloud path uses custom batch inference, not a Vertex serving endpoint. Run `tdmodel promote --config configs/gcp.yaml --version VERSION` after reviewing a passing candidate; `tdmodel rollback --config configs/gcp.yaml` restores the previous alias. Serialize these operations. Cloud SDK integration is not live-tested.

Promotion now gates on validation and compares the existing champion on the same validation rows; test metrics are reporting-only. The historical results above predate this change: the weak default model may now be rejected, so the original stable/drift demos require an approved model. Do not lower gates just to obtain a champion. GitHub CI and cloud deployment have not yet been executed for this revision. Terraform requires credentials and a billing-enabled project; review `terraform plan` before applying. Configure remote state, Composer/GKE, notification routing and approved batch publication separately.
