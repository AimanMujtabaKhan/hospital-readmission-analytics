# Experiment results

Run mode: Full cohort

Cohort: 99,343 encounters, 69,990 unique patients.
Selected model: **Hist gradient boosting** (validation AP 0.213).
Frozen threshold: 0.08.

## Held-out performance

- Average precision: 0.237 (test prevalence 0.114)
- ROC-AUC: 0.671
- Precision: 0.144
- Recall: 0.820
- F1: 0.245
- Brier score: 0.096

## Interpretation

Top XGBoost SHAP features: number_inpatient, discharge_disposition_id, prior_visits, number_diagnoses, diag_1_group.
See bootstrap_ci.csv and subgroup_metrics.csv for uncertainty and subgroup checks.

Historical observational data; no external or temporal validation. Scores are not clinical recommendations. SHAP is not causal.
