# Release checklist: model deployment

Copy this per release and attach it to the change ticket. Tick items with evidence (link, log or
screenshot), not just a checkmark.

**Release:** ______  **Model / version:** ______  **Ticket:** ______  **Date:** ______

## 1. Request
- [ ] Change ticket raised by the ML engineer; scope, owner and deployment date stated
- [ ] Release owner (ML Ops) assigned

## 2. Artifacts (ML engineer completes, ML Ops reviews)
- [ ] Model card filled in (`docs/MODEL_CARD.md`): data, metrics, limitations
- [ ] Validation method stated (time split vs random) and test metrics attached
- [ ] Run link in MLflow; git SHA and data hash recorded
- [ ] Impacted tables / outputs, lineage, data dictionary
- [ ] Unit test results (CI link)
- [ ] Operations manual and monitoring plan
- [ ] **Revert plan:** previous champion version number and the alias command to restore it
- [ ] Hypercare checklist agreed (duration, owners, thresholds)

## 3. Approvals and access
- [ ] System owner approval
- [ ] Release / program approval
- [ ] SRE approval
- [ ] Service account has only the table / bucket access it needs (least privilege)
- [ ] Secrets exist in Secret Manager and are mapped into the runtime (none in git)

## 4. Pre-deploy (deployment day)
- [ ] ML engineer and operations observer present; start announced in the release channel
- [ ] MR approved by required reviewers
- [ ] CI green on the commit being released (lint, tests)
- [ ] Image built and pushed; tag/digest recorded
- [ ] `candidate` model version passed its gates (`gate_status=passed`)

## 5. Deploy
- [ ] Merge to the default branch
- [ ] New tables / outputs created as expected
- [ ] DAG published via the manual protected CI job
- [ ] DAG visible and unpaused in the orchestrator
- [ ] `champion` alias moved to the new version (only after gates pass)

## 6. Sanity check
- [ ] Smoke run: score a known batch; row count, score range [0,1], decile coverage
- [ ] `tdmodel monitor` runs; score PSI and feature PSI below alert thresholds
- [ ] Announce success only when every criterion above is met; otherwise run the revert plan

## 7. Hypercare (minimum one month)
- [ ] Review each monthly drift report and scored volumes; verify first-day 02:00 UTC schedule and input readiness
- [ ] Performance computed once outcomes arrive; compared with test metrics
- [ ] Incidents logged; thresholds adjusted with the owner

## 8. Close-out
- [ ] Model onboarded to the standing monitoring dashboard
- [ ] Hypercare sign-off recorded; ticket closed
