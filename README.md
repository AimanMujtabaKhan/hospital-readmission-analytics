# Explainable hospital readmission prediction & healthcare data analytics

An end-to-end reproducible research portfolio project investigating early readmission among historical inpatient encounters involving patients with diabetes. Combines statistical exploration, machine learning, uncertainty quantification, model explainability and an aggregate-only analytics dashboard.

**Status:** Source code ready to run. Real-data results are not included until the notebook has been executed successfully. This is an educational research project, not a clinical decision tool.

## Quick start — Google Colab (no local installation)

1. Download `notebooks/Hospital_Readmission_Analytics.ipynb` from this repository.
2. Open [Google Colab](https://colab.research.google.com/), choose File → Upload notebook, and select the file.
3. Choose Runtime → Run all. CPU is sufficient; the notebook downloads the original dataset. Keep `FAST_MODE` false for final results.
4. The last cell downloads `research_results.zip`. Extract it and copy the `results/` directory into the repository root (merge with the existing directory).
5. Review `results/RESULTS.md`, `results/model_comparison.csv`, and the plots. Add your own interpretation and upload the generated aggregate results to GitHub. Do not upload raw patient data.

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

After running the notebook, see [results/RESULTS.md](results/RESULTS.md) (generated). Do not claim numerical performance until that file exists. The generated manifest records the dataset hash, package versions, seed, split strategy and run mode.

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
research_report.md                             # research report template
requirements.txt
```

## Limitations and ethical considerations

The dataset is historical, retrospective and US-specific. Recorded readmissions may miss events outside participating systems. Discharge codes and broad diagnosis groups simplify clinical context. There is no external hospital or chronological validation; repeated encounters remain correlated within patient. The bootstrap accounts for test patient clustering but not model-selection or training uncertainty. Class-weighted scores may be poorly calibrated. Subgroup differences may reflect case mix, missing data and other confounding; do not interpret them as causal or proof of fairness. No clinical deployment is proposed.

## Attribution

Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records*. BioMed Research International, 2014, 781670. https://doi.org/10.1155/2014/781670

UCI dataset: https://doi.org/10.24432/C5230J. Dataset is distributed separately by UCI; see the official dataset page for licensing terms. Project source code uses the MIT license. The original study and dataset are not authored by this project.
