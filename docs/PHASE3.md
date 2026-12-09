# Methodology audit

Run `tdmodel methodology --config configs/methodology.yaml --output outputs/methodology.json`.
Four development-only fits compare random stratified and ordered 80/20 splits with and without macro features. Both splits have identical sizes but different evaluation rows; prevalence and campaign composition can differ. All use notebook Gradient Boosting parameters, balanced weights, standard scaling and one-hot encoding. No registration or promotion. Fixed threshold 0.5 is diagnostic only. The notebook reported ROC-AUC 0.8110 and average precision 0.4905 on its full-data random holdout; this experiment is not an exact reproduction. Earlier versions already reported the final test metrics, so that partition is not pristine.

## Feature availability audit

Assume scoring before monthly campaign starts. Customer attributes (age, job, marital, education, default, housing, loan) require as-of snapshots. Previous, poutcome and pdays-derived history must precede scoring. Contact, month and day_of_week describe actual contact unless a plan is available; campaign includes current contact and is not safe as recorded. Macro variables require publication-time alignment. Duration is excluded. The dataset lacks complete timestamps and customer identifiers; monthly point-in-time validity and customer-level separation cannot be established. No production feature changes are made here.
