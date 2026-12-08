# Stack mapping: AWS / Alibaba Cloud / Airflow  ->  GCP / MLflow / Kubernetes

| Concern | Typical current stack | GCP / target equivalent | In this repo |
|---|---|---|---|
| Training / registry | SageMaker | Vertex AI Training + Model Registry, or MLflow | MLflow registry with aliases |
| Orchestration | Airflow DAGs, promoted to S3 | Cloud Composer (DAGs live in a GCS bucket) or Vertex Pipelines | `orchestration/`, `pipelines/` |
| Warehouse | MaxCompute | BigQuery | CSV here; swap `io.py` for BigQuery |
| Object storage | S3 | Cloud Storage (`gs://`) | `io.py` + `gcsfs` extra |
| Secrets | Airflow variables | Secret Manager | env vars, none in git |
| Access | Table access requests to a service account | IAM + BigQuery dataset roles + Workload Identity | `k8s/` ServiceAccount |
| CI/CD | GitLab MR + pipeline | GitLab CI or Cloud Build + Artifact Registry | `.gitlab-ci.yml` |
| Monitoring | Custom health aggregator | Vertex Model Monitoring, or PSI jobs + dashboards | `drift.py`, `monitor.py` |
| Rollback | Revert plan | Repoint registry alias / image tag | `champion` alias |

## Kubernetes in one paragraph
A batch DAG answers "run this on a schedule"; Kubernetes answers "run this container with these
resources, restart or replace it if it fails". Know: Pod, Deployment, Job/CronJob, Service,
ConfigMap/Secret, resource requests vs limits, probes, HPA, rolling update and `kubectl rollout
undo`, and the `KubernetesPodOperator` that links Airflow to it.

## MLflow in one paragraph
Tracking records runs (params, metrics, artifacts). The registry gives versioned models with
aliases such as `champion`. Deploy by alias, roll back by moving it. Here the registered
artifact is a whole sklearn pipeline plus a drift profile.

## What to say when you have not used a tool in production
"The pattern is the same, the tooling differs. My production experience is with X; here is a
working project where I did the equivalent with Y, and here is what I would verify first."
Only say it if the project exists. This repo is meant to be that project.
