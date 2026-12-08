# Monitoring design

Implemented: pre-score feature presence/type/missing-rate checks; duplicate row count (informational); feature and prediction PSI; score range and row alignment; exact scored model version; delayed performance when labels are present in the same input snapshot; persisted JSON report and incident recommendation. PSI thresholds 0.10/0.25 and missing rate 10% are illustrative. Airflow fails the monitoring task on alert; scores remain staged.

Production extensions: durable customer/campaign IDs, input snapshot hashes, label maturity and join coverage, freshness, segment performance, calibration, conversion lift against a control group, job duration, failure rate and cost. Route metrics to Cloud Monitoring and notify owners; establish SLOs, minimum sample sizes and alert deduplication. No automatic retraining from PSI. See incident runbook.

Each monthly batch is monitored before manual publication. Review delayed outcomes when mature; a separate scheduled label-join job is not implemented. Check missing monthly inputs and missed runs operationally.
