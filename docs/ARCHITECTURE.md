# Architecture and feedback loops

```mermaid
flowchart TD
  A[Code change] --> B[GitHub CI: lint test build]
  B --> C[Approved image release]
  T[Terraform] --> I[GCS IAM Artifact Registry]
  I --> D[Vertex training pipeline]
  C --> D
  N[New validated labeled data] --> D
  D --> E[Evaluate challenger against champion]
  E --> F[Register candidate]
  F --> G{Gates and approval}
  G -->|Pass| H[Champion alias]
  G -->|Fail| J[Retain champion]
  S[Monthly trigger: first day 02:00 UTC] --> K[Batch scoring to staging]
  H --> K
  J --> K
  K --> L[Monitoring]
  L -->|Healthy and approved| M[Publish campaign list]
  M --> O[Delayed outcomes]
  O --> N
  L -->|Alert| P[Hold and investigate]
  P -->|Data fix| K
  P -->|Retrain justified| D
  P -->|Rollback justified| H
  P -->|Verify recovery| L
```

Local MLflow is retained for offline development. Vertex registry is the proposed cloud source of truth. Custom batch workers load skops artifacts from GCS; managed Vertex serving is not implemented. Terraform provisions foundational resources only; Composer/GKE, federation, alert routing and remote state bootstrap remain deployment prerequisites. GitHub CI validates code and Terraform; cloud delivery and continuous training are operator-driven until configured. Batch inference produces a monthly ranked call list rather than millisecond responses. Airflow is the primary scheduler; the CronJob is an alternative only. Input snapshots must be prepared upstream at batches/YYYYMM/batch.csv before scoring. Airflow uses the interval end month; the CronJob uses the UTC execution month. Outputs are staged by month; publication is manual. Retraining is independent of the monthly scoring schedule.
