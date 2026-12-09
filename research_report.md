# Research report: hospital readmission prediction

## Abstract
This study investigates early readmission prediction using the UCI Diabetes 130-US Hospitals dataset. It compares a prevalence baseline and four supervised learning methods on patient-disjoint partitions and uses SHAP to examine XGBoost feature contributions. Quantitative findings should be inserted after the full-cohort run, using the generated results summary.

## Introduction
Hospital readmission is a complex outcome influenced by clinical, social and healthcare-system factors. This project examines whether structured historical encounter records contain useful predictive signals at discharge.

## Methods
See README and notebook for data provenance, cohort exclusions, grouped split, preprocessing, fixed model configurations, validation selection and evaluation. Compare AP with test prevalence; report the selected model's threshold and uncertainty. Describe feature importance as predictive association rather than causation.

## Results (complete after full run)
- Cohort and patient counts, exclusions, split prevalence: `run_manifest.json`, `split_summary.csv`.
- Model comparison and selected model: `model_comparison.csv`, `RESULTS.md`.
- Confidence intervals: `bootstrap_ci.csv`.
- Subgroup observations with denominator and support: `subgroup_metrics.csv`.
- SHAP results and interpretation: `shap_source_importance.csv`, figures 12–13.
- Examine calibration and precision–recall trade-offs; discuss false positives and negatives.

## Discussion
Compare the best held-out AP with the baseline, examine trade-offs at the validation-selected threshold, and discuss plausible associations without causal claims. Explain how patient clustering, historical data and unobserved readmissions limit generalization. Add a comparison with relevant published literature only after reading it.

## Conclusion
Write conclusions supported by actual results. Avoid claiming clinical utility without prospective or external validation.

## References
UCI Diabetes 130-US Hospitals (1999–2008): https://doi.org/10.24432/C5230J

Strack et al. (2014): https://doi.org/10.1155/2014/781670
