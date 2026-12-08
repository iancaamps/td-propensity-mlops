# Term Deposit Propensity — MLOps Pipeline

An end-to-end MLOps project for predicting customer subscriptions to term deposits using the UCI Bank Marketing dataset.

The project focuses on automating the machine learning lifecycle, from model training and evaluation to model registration, batch inference, monitoring, and rollback. It uses MLflow for model management, Docker for containerization, GitLab CI/CD for release automation, and includes configurations for deployment on Google Cloud Platform.

## Project Workflow

```text
Data Preprocessing
        |
Model Training
        |
Model Evaluation
        |
Promotion Gates
        |
MLflow Model Registry
        |
Batch Scoring
        |
Drift Monitoring
```

Models that pass the configured evaluation thresholds are promoted to the `champion` alias in MLflow. Batch scoring retrieves the champion model, while monitoring checks for changes in feature and prediction distributions. Previous model versions are retained to support rollback.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Pipeline development |
| Scikit-learn | Data preprocessing and model training |
| MLflow | Experiment tracking and model registry |
| Docker | Containerization |
| GitLab CI/CD | Automated testing, builds, and release management |
| Pytest | Unit and integration testing |
| Ruff | Code linting |
| Apache Airflow / Cloud Composer | Workflow orchestration |
| Kubernetes / GKE | Containerized workload execution |
| Vertex AI Pipelines | Training pipeline orchestration |
| Google Cloud Storage | Batch data and prediction storage |
| Google Artifact Registry | Container image storage |

## Repository Structure

```text
td-propensity-mlops/
├── configs/
│   ├── default.yaml
│   └── notebook_baseline.yaml
├── src/
│   └── tdmodel/
│       ├── train.py
│       ├── score.py
│       ├── monitor.py
│       ├── drift.py
│       ├── registry.py
│       └── cli.py
├── tests/
├── scripts/
│   └── make_demo_batch.py
├── orchestration/
│   └── airflow/
├── pipelines/
├── k8s/
├── docs/
│   ├── RELEASE_CHECKLIST.md
│   ├── MODEL_CARD.md
│   └── STACK_MAPPING.md
├── Dockerfile
├── .gitlab-ci.yml
├── Makefile
└── README.md
```

## Getting Started

### Dataset

The project uses the UCI Bank Marketing dataset (Moro et al., 2014), which contains 41,188 records from direct marketing campaigns conducted by a Portuguese banking institution.

Download `bank-additional-full.csv` from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing) and place it in:

```text
data/raw/bank-additional-full.csv
```

The dataset is not included in this repository.

### Installation

Install the project and development dependencies:

```bash
make install
```

Run the automated tests:

```bash
make test
```

### Model Training

Train the model using the default configuration:

```bash
make train
```

Run the baseline configuration for comparison:

```bash
make train-baseline
```

### Batch Scoring and Monitoring

Run batch scoring and monitoring on a sample from the reference window:

```bash
make stable-demo
```

Run batch scoring and monitoring on the latest campaign records:

```bash
make drift-demo
```

### MLflow UI

Start the MLflow UI to view experiment runs, evaluation metrics, artifacts, and registered model versions:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The training, scoring, and monitoring modules share a common CLI entry point:

```bash
tdmodel train
tdmodel score
tdmodel monitor
```

This allows the same application image to be used across different execution environments.

## Model Development

The model predicts the probability of a customer subscribing to a term deposit. Predictions are used to rank customers for marketing campaigns.

Data preprocessing and the classifier are packaged into a single Scikit-learn pipeline to maintain consistency between training and inference.

Two training configurations are available:

| Configuration | Data Split | Macroeconomic Features |
|---|---|---|
| `default.yaml` | Time-ordered (60/20/20) | Excluded |
| `notebook_baseline.yaml` | Random | Included |

The default configuration uses a time-ordered split to better represent future campaign data. The classification threshold is selected using the validation set and evaluated on the test set.

The dataset is assumed to follow campaign order based on its documentation, as an explicit date column is unavailable.

## Experiment Tracking and Model Registry

MLflow is used to track training experiments and manage model versions.

Each training run records:

- Model parameters and evaluation metrics
- Training configuration
- Classification threshold
- Git commit SHA
- Dataset hash
- Model artifacts
- Model promotion results
- Drift reference profile

Each trained model is registered as a new version. Existing versions are retained.

Two model aliases are used:

- `candidate`: The most recently registered model.
- `champion`: The model approved by the configured promotion gates.

A candidate is promoted only when it satisfies the minimum evaluation requirements. Otherwise, the current champion remains unchanged.

The promotion thresholds are configurable and are intended for demonstration purposes.

## CI/CD

The GitLab CI/CD pipeline consists of the following stages:

```text
Lint → Test → Build Image → Publish DAG
```

The pipeline runs code quality checks and automated tests before building the Docker image. Publishing the Airflow DAG requires manual approval.

The release process includes the following controls:

| Release Activity | Implementation |
|---|---|
| Deployment documentation | Release checklist and model card |
| Code validation | Ruff and Pytest |
| Release approval | Protected branches, merge request approvals, and manual deployment |
| Container build | Docker and Artifact Registry |
| Credential management | Secret Manager and Workload Identity integration |
| Post-deployment validation | Scoring and monitoring smoke tests |
| Rollback | MLflow model alias reassignment |
| Post-deployment monitoring | Feature drift, prediction drift, and model performance |

Additional release documentation is available in `docs/RELEASE_CHECKLIST.md`.

## Workflow Orchestration

### Airflow / Cloud Composer

The Airflow DAG defines two sequential tasks:

```text
Batch Scoring → Drift Monitoring
```

Both tasks use `KubernetesPodOperator` to execute the application in containerized environments.

The scoring task retrieves the champion model and generates customer propensity scores. The monitoring task evaluates the resulting batch against the reference profile associated with the model.

### Kubernetes

The `k8s/` directory contains configurations for:

- CronJob for scheduled batch scoring
- ServiceAccount for workload authentication
- ConfigMap for runtime configuration

The CronJob provides an alternative to Airflow for scheduled batch inference. Workload Identity integration is included for accessing GCP resources without storing credentials in the application.

### Vertex AI Pipelines

The `pipelines/` directory contains a Kubeflow Pipelines v2 definition for model training, evaluation, and promotion.

## Batch Inference

Batch inference is used instead of an online prediction endpoint because the use case requires a ranked customer list for periodic marketing campaigns rather than real-time predictions.

The scoring pipeline loads the champion model from MLflow and generates customer propensity scores for the input batch.

## Model Monitoring

Population Stability Index (PSI) is used to monitor changes in feature distributions and predicted probabilities.

The reference profile is generated from the held-out validation set rather than the training set to avoid comparing production predictions against in-sample predictions.

The reference profile is stored as a JSON artifact alongside the registered model, allowing monitoring to run without accessing the original training dataset.

The monitoring pipeline evaluates:

- Feature distribution drift
- Prediction distribution drift
- Model performance when actual outcomes are available

Significant drift is reported for further investigation. Drift detection does not automatically trigger model retraining or rollback.

## Model Rollback

Rollback is handled through MLflow model aliases.

If an issue is identified with the current champion, the alias can be reassigned to a previous model version. Subsequent scoring runs will retrieve the restored model without requiring a new container build or application deployment.

## Results

### Model Performance

The following results were obtained using the full dataset of 41,188 records.

| Configuration | Test ROC-AUC | Test PR-AUC | PR-AUC Lift |
|---|---:|---:|---:|
| Random-split baseline | 0.81 | 0.48 | 4.3x |
| Time-ordered split | 0.60 | 0.40 | 1.3x |

The subscription rate also varies considerably across the time-ordered data partitions.

| Dataset | Proportion | Subscription Rate |
|---|---:|---:|
| Training | 60% | 4.8% |
| Validation | 20% | 11.1% |
| Test | 20% | 30.8% |

The time-ordered configuration achieved lower performance than the random-split baseline. This suggests that random validation may overestimate generalization to future campaigns. However, the configurations also differ in their feature selection, so the performance difference cannot be attributed solely to the splitting strategy.

Exploratory time-ordered runs with macroeconomic features included also produced ROC-AUC scores near or below 0.50.

### Drift Monitoring

Monitoring was evaluated using two sample batches.

| Scenario | Score PSI | Status |
|---|---:|---|
| Sample from reference window | 0.001 | OK |
| Latest campaign records | 0.33 | ALERT |

The latest campaign records also showed significant drift in the following features:

| Feature | PSI |
|---|---:|
| `month` | 5.10 |
| `poutcome` | 0.29 |

These results demonstrate the monitoring pipeline's ability to identify distribution changes between the reference population and subsequent batches.

## Testing

The repository includes 11 automated tests covering unit and end-to-end workflows using synthetic data.

The end-to-end tests cover the model lifecycle from training and registration to promotion, scoring, and monitoring.

Run the test suite using:

```bash
make test
```

## Security

The deployment configurations include integration patterns for Secret Manager, service accounts, and Workload Identity. Credentials are not stored in the repository.

Model serialization uses the `skops` format supported by MLflow 3. Trusted types are restricted to the required tree node type for models generated by the training pipeline.

## Limitations

- The default model achieved a validation ROC-AUC of 0.48 despite achieving 0.60 on the test set. The current promotion policy evaluates the test window, which allows this model to be promoted.
- Changes in subscription rates across campaign windows affect the reliability of the classification threshold.
- The current promotion thresholds are illustrative and require further validation before production use.
- The dataset does not contain an explicit date column.
- Automated retraining and external alert notifications are not implemented.
- The Docker build, Cloud Composer DAG execution, Vertex AI pipeline submission, and GKE CronJob execution have not been tested in a deployed cloud environment.

Local validation includes linting, automated tests, DAG syntax checks, Kubernetes YAML parsing, and KFP pipeline compilation.

The project is intended as an MLOps proof of concept rather than a production-ready propensity model.

## Future Improvements

- Implement promotion gates for both validation and test performance.
- Introduce walk-forward model evaluation.
- Provision GCP infrastructure using Terraform.
- Deploy a centralized MLflow tracking server on GKE with Cloud SQL and GCS artifact storage.
- Integrate alert notifications with Airflow failure callbacks.
- Implement delayed-label model performance tracking.

## References

- [UCI Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [Apache Airflow Documentation](https://airflow.apache.org/docs/)
- [Kubernetes Documentation](https://kubernetes.io/docs/)
- [Vertex AI Pipelines Documentation](https://cloud.google.com/vertex-ai/docs/pipelines)
