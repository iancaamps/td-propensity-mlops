# Model card: term-deposit subscription propensity

**Purpose.** Rank customers by likelihood of subscribing to a term deposit so a campaign team
calls the most promising first. Output is a score in [0,1], a rank/decile and a contact flag.

**Not for.** Credit decisions, or any use that treats the score as a probability on a population
unlike the training data.

## Data
UCI Bank Marketing (`bank-additional-full.csv`), 41,188 calls, May 2008 to Nov 2010 (row order
treated as time order). Target `y` = subscribed. `duration` is excluded because it is only known
after the call (leakage). `pdays` becomes `was_contacted_before`.

## Method
Gradient boosting with balanced sample weights; one-hot categoricals; preprocessing inside the
registered pipeline. Validation: 60/20/20 time split. Threshold tuned on validation (F1).

## Results (default config, test window = last 20% of rows)
| Metric | Value |
|---|---|
| Test base rate | 30.8% |
| ROC-AUC | 0.60 |
| PR-AUC (lift) | 0.40 (1.3x) |
| Precision / recall at threshold | 0.35 / 0.71 |
| Validation ROC-AUC | 0.48 |

Notebook baseline (random split, macro features kept): ROC-AUC 0.81. That number does not hold
on a later time window.

## Known limitations
- The target base rate moves from about 5% to 31% across the dataset: the contacted population
  changed, so windows disagree and performance is unstable.
- Historical validation ROC-AUC is below 0.5; the current validation-based promotion policy may reject this model.
- Macro indicators act as calendar proxies and were excluded; month and prior-outcome features
  remain sensitive to campaign mix.
- The threshold does not transfer across base-rate shifts; re-tune per cycle.
- Fairness: age, job, marital status and education are inputs. Review before any production use.

## Monitoring and retraining
Feature and score PSI vs the validation-window reference (warn 0.10, alert 0.25). Performance when
outcomes land. Score and monitor monthly. Review mature labels and persistent drift before deciding whether to retrain; do not retrain automatically on PSI alone.

## Rollback
Move the `champion` alias to the previous version.
