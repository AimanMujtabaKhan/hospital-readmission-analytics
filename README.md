# Explainable Hospital Readmission Prediction & Healthcare Data Analytics

An end-to-end reproducible research portfolio project investigating early readmission among historical inpatient encounters involving patients with diabetes. Combines statistical exploration, machine learning, uncertainty quantification, model explainability and an aggregate-only analytics dashboard.

**Version 1.0 — Baseline research:** Full-cohort experiment completed in Google Colab. Aggregate results, figures and run metadata are included. This is an educational research project, not a clinical decision tool.

## Reproduce the experiment — Google Colab (optional)

1. Download `notebooks/Hospital_Readmission_Analytics.ipynb` from this repository.
2. Open [Google Colab](https://colab.research.google.com/), choose File → Upload notebook, and select the file.
3. Choose Runtime → Run all. CPU is sufficient; the notebook downloads the original dataset. Keep `FAST_MODE` false for final results.
4. The last cell downloads `research_results.zip`. Extract it and copy the `results/` directory into the repository root (merge with the existing directory).
5. Review `results/RESULTS.md`, `results/model_comparison.csv`, and the plots. The included results document the completed full-cohort run. Do not upload raw patient data.

If the download fails, download the ZIP from the [official UCI dataset page](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008), extract `diabetic_data.csv`, create a `data` folder in the Colab working directory, and upload the CSV to that folder via the Files panel. Rerun from the data-loading cell onward.

## Research questions

- Which encounter characteristics are associated with recorded readmission within 30 days?
- How do classical and ensemble classifiers perform compared with an outcome-prevalence baseline on patient-disjoint data?
- Which features contribute most to XGBoost predictions, and how does the selected model perform across demographic groups?

## Data and methods

- Dataset: UCI Diabetes 130-US Hospitals for Years 1999–2008, originally 101,766 encounters. Unit of analysis: encounter, not unique patient.
- Target: recorded `readmitted == '<30'` versus `'>30'` or `'NO'`.
- Cohort: valid patient IDs and outcomes, unique encounters, excluding selected death and hospice discharge dispositions (11, 13, 14, 19, 20, 21).
- Prediction time: discharge. Utilization, diagnoses, medications and discharge information are included. No post-discharge information or identifiers are included as predictors. Race and gender are retained for subgroup checks, excluded as predictors; age is used in both.
- GroupShuffleSplit creates approximately 60/20/20 partitions by unique patient. Train-only preprocessing, validation AP selection, validation F2 threshold optimization. No balancing of the held-out sets.
- Models: dummy prior, logistic regression, random forest, histogram gradient boosting, XGBoost. Fixed hyperparameters; no extensive tuning claimed.
- Evaluation: average precision, ROC-AUC, precision, recall, F1/F2, specificity, balanced accuracy, Brier score, ROC/PR/calibration plots, and patient-cluster bootstrap intervals for the selected model.
- Explainability: TreeSHAP for XGBoost (regardless of selected model), with encoded and grouped original-feature importance. Grouped magnitude = mean absolute sum of signed SHAP values within a source feature. Raw model margins are not probability points.
- Subgroups: age, race, gender, with minimum encounter and outcome support. Descriptive, not a formal fairness or bias assessment.

## Results

The full-cohort run retained 99,343 encounters from 69,990 patients (11.39% early readmission). The patient-disjoint train, validation and test sets contained 59,669, 19,749 and 19,925 encounters, respectively.

| Model | Validation AP | Test AP | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Dummy prior | 0.1125 | 0.1144 | 0.500 | 0.000 | 0.000 | 0.000 |
| Logistic regression | 0.2092 | 0.2279 | 0.669 | 0.153 | 0.764 | 0.254 |
| Random forest | 0.2026 | 0.2224 | 0.673 | 0.155 | 0.778 | 0.259 |
| **Histogram gradient boosting** | **0.21328** | **0.2367** | **0.671** | **0.144** | **0.820** | **0.245** |
| XGBoost | 0.21325 | 0.2336 | 0.671 | 0.142 | 0.833 | 0.242 |

Histogram gradient boosting was selected by validation average precision (AP), narrowly ahead of XGBoost. Its held-out AP was approximately 2.07 times test prevalence. Patient-cluster bootstrap 95% intervals were 0.213–0.261 for AP, 0.657–0.686 for ROC-AUC and 0.803–0.836 for recall (200 replicates).

![Model comparison](results/figures/06_model_comparison.png)

At the validation-selected F2 threshold of 0.08, the selected model detected 1,869 of 2,279 positive encounters, with 410 false negatives and 11,100 false positives. Precision was 14.41%, specificity 37.10%, and accuracy 42.23%; the threshold favors sensitivity rather than overall accuracy. The dummy classifier's 88.56% accuracy masks its zero recall.

![Precision-recall curves](results/figures/08_pr.png)

### Explainability

The XGBoost SHAP analysis (600 sampled encounters) ranked previous inpatient admissions, discharge disposition, prior visits, number of diagnoses and primary diagnosis group highest. These results explain XGBoost specifically, not the selected histogram gradient boosting model. Feature importance is not evidence of causality.

![SHAP importance](results/figures/12_shap_importance.png)

### Subgroup analysis

Selected-model recall was 84.03% for female encounters (1,171 positives) and 79.87% for male encounters (1,108 positives). Recall and specificity varied across age and race groups; some groups had insufficient outcome support for reporting. These are descriptive comparisons, not proof of fairness.

See [experiment summary](results/RESULTS.md), [model metrics](results/model_comparison.csv), [bootstrap intervals](results/bootstrap_ci.csv), [subgroup metrics](results/subgroup_metrics.csv), and [run manifest](results/run_manifest.json) for the full results. The Streamlit dashboard can be launched using the instructions below; hosted deployment has not been verified.


## Run locally (Python 3.11 or 3.12 recommended)

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run_experiment.py
streamlit run dashboard/app.py
```

Run commands from the repository root. For a fast trial, set environment variable `READMISSION_FAST=1`; for headless execution, set `READMISSION_SHOW=0`. Quick mode uses a seeded patient subset, fewer trees, fewer SHAP cases and fewer bootstrap replicates. It is not final evidence.

## Dashboard

The Streamlit application reads only generated aggregate CSV, JSON and PNG files. It includes an interactive training-data explorer, model metrics and curves, SHAP rankings, subgroup comparisons, and a methods tab. To publish with Streamlit Community Cloud, first commit the actual `results/` directory, then select `dashboard/app.py` as the entry point and use the root `requirements.txt`.

## Repository map

```text
notebooks/Hospital_Readmission_Analytics.ipynb  # standalone Colab experiment
src/run_experiment.py                          # equivalent command-line experiment
dashboard/app.py                               # Streamlit dashboard
data/README.md                                 # source and attribution
results/README.md                              # output guide
tests/smoke_test.py                            # synthetic integration test
research_report.md                             # completed research report
requirements.txt
```

## Limitations and ethical considerations

The dataset is historical, retrospective and US-specific. Recorded readmissions may miss events outside participating systems. Discharge codes and broad diagnosis groups simplify clinical context. There is no external hospital or chronological validation; repeated encounters remain correlated within patient. The bootstrap accounts for test patient clustering but not model-selection or training uncertainty. Class-weighted scores may be poorly calibrated. Subgroup differences may reflect case mix, missing data and other confounding; do not interpret them as causal or proof of fairness. No clinical deployment is proposed.

## Attribution

Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records*. BioMed Research International, 2014, 781670. https://doi.org/10.1155/2014/781670

UCI dataset: https://doi.org/10.24432/C5230J. Dataset is distributed separately by UCI; see the official dataset page for licensing terms. Project source code uses the MIT license. The original study and dataset are not authored by this project.
