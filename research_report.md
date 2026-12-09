# Early hospital readmission prediction using structured clinical data

## Abstract

This retrospective research portfolio study evaluates machine learning for predicting recorded hospital readmission within 30 days among encounters involving patients with diabetes. The UCI Diabetes 130-US Hospitals dataset yielded 99,343 eligible encounters from 69,990 patients. A prevalence baseline and four supervised classifiers were compared using patient-disjoint partitions. Histogram gradient boosting was selected using validation average precision (AP) and achieved held-out AP of 0.237 (95% patient-cluster bootstrap interval: 0.213–0.261), ROC-AUC of 0.671 (0.657–0.686), and recall of 82.01% (80.28–83.60%). Precision was 14.41% at the validation-selected threshold of 0.08. Separate XGBoost SHAP analysis identified prior inpatient admissions and discharge disposition as leading predictive features. The results indicate modest discrimination above the prevalence baseline, with considerable false-positive burden and no established clinical utility.

## Introduction

Hospital readmission is influenced by clinical, social and healthcare-system factors. This study investigates whether historical structured encounter records contain predictive signals available at discharge and evaluates the trade-offs of a sensitivity-oriented classification threshold.

## Methods

The dataset contains encounters recorded from 1999 to 2008 at 130 US hospitals. The binary outcome was recorded readmission within 30 days versus later or no recorded readmission. The analysis excluded invalid patient IDs or outcomes, duplicate encounters and selected death/hospice discharge dispositions. Identifiers, race and gender were excluded as predictors; age was retained. The unit of analysis was the encounter.

Patient-grouped splitting yielded training (59,669 encounters; 41,994 patients), validation (19,749; 13,998), and test (19,925; 13,998) partitions. Preprocessing was fitted on training data. Models comprised a dummy prior baseline, logistic regression, random forest, histogram gradient boosting and XGBoost with fixed hyperparameters. Validation AP determined model selection; the classification threshold maximized validation F2 for the supervised models. Test data were held out from selection. Uncertainty was estimated using 200 patient-cluster bootstrap replicates for the selected model. SHAP was applied separately to XGBoost on a sample of 600 encounters; subgroup metrics were descriptive and subject to minimum support requirements.

## Results

The overall early-readmission rate was 11.39%; test prevalence was 11.44%. Histogram gradient boosting achieved validation AP of 0.213280, narrowly exceeding XGBoost's 0.213245. Test AP was 0.236743 versus the dummy baseline of 0.114379. Random forest yielded the highest test ROC-AUC (0.673) and F1 (0.259); XGBoost yielded the highest recall (83.33%). These held-out differences were not used to revise model selection.

| Model | Test AP | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Dummy prior | 0.114 | 0.500 | 0.000 | 0.000 | 0.000 |
| Logistic regression | 0.228 | 0.669 | 0.153 | 0.764 | 0.254 |
| Random forest | 0.222 | 0.673 | 0.155 | 0.778 | 0.259 |
| Histogram gradient boosting | 0.237 | 0.671 | 0.144 | 0.820 | 0.245 |
| XGBoost | 0.234 | 0.671 | 0.142 | 0.833 | 0.242 |

![Model comparison](results/figures/06_model_comparison.png)

At the frozen threshold of 0.08, histogram gradient boosting generated 1,869 true positives, 410 false negatives, 6,546 true negatives and 11,100 false positives. Specificity was 37.10%, accuracy 42.23%, and Brier score 0.0961. Approximately 65.1% of encounters were flagged positive; only 14.41% of flags corresponded to recorded early readmission.

![Confusion matrix](results/figures/09_confusion.png)

Patient-cluster bootstrap intervals were 0.213–0.261 for AP, 0.657–0.686 for ROC-AUC and 0.803–0.836 for recall. These reflect held-out sampling uncertainty, not training or model-selection uncertainty.

### Exploratory and explainability findings

Training-set readmission rates varied across age groups and discharge categories. The XGBoost SHAP ranking identified number of prior inpatient admissions (mean absolute grouped SHAP 0.259), discharge disposition (0.179), prior visits (0.085), number of diagnoses (0.058) and primary diagnosis group (0.054) as the leading features. These are model-specific contributions in raw margin units, not probability changes or causal effects.

![SHAP importance](results/figures/12_shap_importance.png)

### Subgroup observations

Recall was 84.03% among female encounters (984/1,171 positive encounters) and 79.87% among male encounters (885/1,108). Specificity varied substantially across age groups; for example, it was 54.01% in ages 50–59 and 19.06% in ages 80–89. Groups with insufficient outcome support were not assigned performance estimates. Differences are descriptive, may be confounded by case mix, and do not establish fairness or discrimination.

## Discussion

The selected model improved AP approximately 2.07-fold over the test prevalence baseline, but the modest ROC-AUC and low precision indicate limited discrimination and considerable alert burden. High recall is a consequence of the chosen sensitivity-oriented threshold and should not be reported as accuracy. The very small validation AP difference between histogram gradient boosting and XGBoost does not establish meaningful superiority.

The dataset is historical, retrospective and US-specific. No temporal or external hospital validation was performed, recorded outcomes may miss readmissions outside participating systems, and predictor availability must be assessed at the intended prediction time. SHAP explains XGBoost rather than the selected model. Fixed hyperparameters, class-weighted scores and limited subgroup support constrain interpretation.

Future work should investigate calibration, alternative operating thresholds tied to practical costs, nested patient-grouped validation, temporal/external validation where data permit, and explainability for the selected model. No clinical deployment or causal inference is justified by this experiment.

## Conclusion

Structured historical encounter records contain modest predictive signals for recorded early hospital readmission. Patient-disjoint evaluation and transparent reporting demonstrate a reproducible machine learning workflow, while the false-positive burden and validation limitations preclude claims of clinical readiness.

## Data and reproducibility

See [README](README.md), [run manifest](results/run_manifest.json), [model metrics](results/model_comparison.csv), [bootstrap intervals](results/bootstrap_ci.csv) and [subgroup results](results/subgroup_metrics.csv). This report describes the supplied full-cohort run; it is not a peer-reviewed publication.

## References

- UCI Diabetes 130-US Hospitals for Years 1999–2008. https://doi.org/10.24432/C5230J
- Strack et al. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. https://doi.org/10.1155/2014/781670
