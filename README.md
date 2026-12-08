# td-propensity-mlops

A small, runnable MLOps wrapper around a term-deposit propensity model (UCI Bank Marketing).
The modelling is deliberately modest; the point is the **release path**: train → evaluate on a
time split → promotion gates → registry → batch scoring → drift monitoring → rollback.

It is built so each step maps onto a governed deployment process (ticket, artifacts, approvals,
deploy, sanity check, hypercare) and onto GCP / MLflow / Kubernetes tooling.

## Layout

```
configs/                  default.yaml (time split, no macro) | notebook_baseline.yaml (random split)
src/tdmodel/              train.py, score.py, monitor.py, drift.py (PSI), registry.py, cli.py
tests/                    unit + end-to-end (train -> promote -> score -> monitor) on synthetic data
scripts/                  make_demo_batch.py
orchestration/airflow/    Cloud Composer DAG (KubernetesPodOperator): score >> monitor
pipelines/                Vertex AI Pipelines (KFP v2) train-and-gate definition
k8s/                      CronJob + ServiceAccount (Workload Identity) + ConfigMap
Dockerfile, .gitlab-ci.yml, Makefile
docs/                     RELEASE_CHECKLIST.md, MODEL_CARD.md, STACK_MAPPING.md
```

## Quickstart

Data is not included. Download `bank-additional-full.csv` (UCI Bank Marketing, Moro et al., 2014)
into `data/raw/`.

```bash
make install            # pip install -e ".[dev]"
make test               # 11 tests, ~15 s
make train              # default config; registers a version, promotes only if gates pass
make train-baseline     # notebook-faithful run, for comparison
make stable-demo        # score + monitor a random sample of the reference window  -> OK
make drift-demo         # score + monitor the latest rows                           -> ALERT
mlflow ui --backend-store-uri sqlite:///mlflow.db     # browse runs and the registry
```

Everything runs through one entrypoint, `tdmodel {train,score,monitor}`, so the same image works
in CI, Airflow, Kubernetes and Vertex.

## How it maps to a governed deployment flow

| Step in a typical release | Here |
|---|---|
| Deployment artifacts / MOP | `docs/RELEASE_CHECKLIST.md`, `docs/MODEL_CARD.md` |
| Unit tests / UT plan | `tests/` (run in CI before anything is built) |
| Approvals (owner, release, SRE) | Protected branch + MR approvals; manual `publish-dags` job |
| Secrets and service-account access | Secret Manager, Workload Identity (`k8s/`), no secrets in the repo |
| Merge, CI/CD green | `.gitlab-ci.yml`: lint → test → build image → manual DAG publish |
| Sanity check after deploy | Tests exercise score + monitor; `make stable-demo` is the smoke test |
| Revert plan | Move the `champion` alias to the previous version (no redeploy) |
| Hypercare and monitoring | `tdmodel monitor`: feature PSI, score PSI, performance when outcomes land |

Model versions are never overwritten. Each run registers a new version tagged with its gate
result, git SHA and data hash. `candidate` always points at the newest version; `champion` moves
only when the gates pass.

## Results (from running this repo on the full 41,188-row file)

| Config | Split | Test ROC-AUC | Test PR-AUC (lift vs base rate) |
|---|---|---|---|
| `notebook_baseline.yaml` | random, macro features kept | 0.81 | 0.48 (4.3x) |
| `default.yaml` | time 60/20/20, macro features excluded | 0.60 | 0.40 (1.3x) |

Target base rate by time block: 4.8% (first 60% of rows), 11.1% (next 20%), 30.8% (last 20%).

Monitoring behaves as intended: a random sample from the reference window gives OK (score PSI
0.001); the latest rows give ALERT (score PSI 0.33; `month` PSI 5.1, `poutcome` 0.29).

## Read this before presenting it as a good model

- **The honest headline is the gap.** 0.81 vs 0.60 is what a random split hides. With macro
  features kept, my exploratory time-split runs scored near or below 0.5 ROC-AUC. The data is
  assumed to be in campaign order (UCI documents this); there is no date column to verify it.
- **The default champion is weak.** Its *validation* ROC-AUC is 0.48. It was promoted in v1 because the
  gate checks the test window, where it scores 0.60. The population shifts sharply between
  windows, so two windows disagree. Treat this as a pipeline demo, not a usable model. A stricter
  policy would gate on validation as well as test (a one-line change in `metrics.check_gates`).
- **Thresholds do not transfer across base-rate shifts.** The F1 threshold tuned on validation
  flags most rows in the later windows.
- Gate values in the configs are illustrative placeholders.
- Not executed here: the Docker build, the Airflow DAG, a real Vertex submission and the GKE
  CronJob. Checked only: DAG syntax, the KFP spec compiles, the YAML parses, lint, and tests.

## Design decisions worth being able to explain

1. **Preprocessing inside the registered pipeline**, so train and serve cannot diverge.
2. **Threshold tuned on validation, reported once on test.** The notebook tuned it on test.
3. **Drift reference = held-out validation window** for features and scores. Training rows give
   in-sample scores, which falsely alert on a clean batch.
4. **Monitoring needs no training data**, only a small JSON profile stored beside the model.
5. **Rollback is an alias move.** Fast and auditable.
6. **Batch scoring, not an online endpoint.** The output is a ranked call list per campaign.
7. **Model artifact trust.** MLflow 3 saves sklearn models with skops and refuses unknown types on
   load. `train.py` trusts only the tree node type of a model it just trained. Never widen that
   list for artifacts you did not create.

## Next steps

Gate on validation as well as test; walk-forward evaluation across several windows; a Terraform
module for the bucket, service account and Composer environment; deploy MLflow on GKE with Cloud
SQL and a GCS artifact store; alert routing from the Composer failure callback; delayed-label
performance tracking.

## Version 2: operational lifecycle

See [architecture and feedback loops](docs/ARCHITECTURE.md), [monitoring design](docs/MONITORING_DESIGN.md), and [incident runbook](docs/INCIDENT_RUNBOOK.md).

GitHub Actions validates Python, Docker and Terraform. Terraform provisions foundational GCP resources. Local MLflow remains the default; `configs/gcp.yaml` is an experimental Vertex registry configuration requiring project, bucket and image values. The cloud path uses custom batch inference, not a Vertex serving endpoint. Run `tdmodel promote --config configs/gcp.yaml --version VERSION` after reviewing a passing candidate; `tdmodel rollback --config configs/gcp.yaml` restores the previous alias. Serialize these operations. Cloud SDK integration is not live-tested.

Promotion now gates on validation and compares the existing champion on the same validation rows; test metrics are reporting-only. The historical results above predate this change: the weak default model may now be rejected, so the original stable/drift demos require an approved model. Do not lower gates just to obtain a champion. GitHub CI and cloud deployment have not yet been executed for this revision. Terraform requires credentials and a billing-enabled project; review `terraform plan` before applying. Configure remote state, Composer/GKE, notification routing and approved batch publication separately.
