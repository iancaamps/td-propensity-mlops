# Incident response

Scores are staged, not delivered to marketing. A successful monitoring report is a prerequisite for an authorized operator to publish a batch. No automatic publication or retraining is enabled.

| Signal | Owner | Response | Recovery verification |
|---|---|---|---|
| Missing/invalid schema | Data engineering | Hold batch, correct source | Revalidate and rescore |
| PSI >= 0.25 | ML operations | Hold batch, inspect features and campaign mix | Review labels and approve release or train challenger |
| Performance deterioration | Model owner | Compare on mature labels | Approve replacement or rollback if appropriate |
| Job failure | Platform team | Retry transient failures once, inspect logs | Confirm complete output and matching version |

Record batch ID, model version, time, severity, owner, root cause and resolution. Configure Composer failure notifications before production. Re-run scoring and monitoring after remediation; escalate if still unhealthy. Rollback is explicit (`tdmodel rollback --config ...`) and affects future jobs only. Never automatically retrain on malformed data. Serialize promotion/rollback operations and record approvals. Use immutable input snapshots and unique batch IDs; the demo uses positional row IDs, not durable customer IDs.

For a missed monthly run or late input, hold publication and verify the intended YYYYMM snapshot before an operator reruns the batch. Preserve prior outputs externally before rerunning the same month; immutable run-level output paths are a production extension.
