# Hospital Readmission Prediction & Healthcare Data Analytics — V1

## Overview

A personal research project exploring machine learning for predicting 30-day hospital readmission in patients with diabetes.

The project uses the UCI Diabetes 130-US Hospitals (1999–2008) dataset, containing 101,766 hospital encounters.

## Experiments

- Exploratory data analysis
- Data preprocessing and feature engineering
- Logistic Regression
- Random Forest
- Histogram Gradient Boosting
- XGBoost
- SHAP feature importance
- Demographic subgroup analysis

## Results

Histogram Gradient Boosting was selected based on validation average precision.

- ROC-AUC: 0.671
- Average Precision: 0.237
- Recall: 82%
- Precision: 14.4%
- F1-score: 0.245

The model achieved reasonable recall but struggled with precision. Further experiments are needed to reduce false positives.

![Model Comparison](results/figures/06_model_comparison.png)

## Explainability

SHAP analysis was performed on XGBoost to identify the features influencing readmission predictions.

![SHAP Feature Importance](results/figures/12_shap_importance.png)

## Repository Structure

`data/`, `src/`, `notebooks/`, `dashboard/`, `results/`, `tests/`

## Usage

Run `Hospital_Readmission_Analytics.ipynb` in Google Colab or execute:

```bash
pip install -r requirements.txt
python src/run_experiment.py
streamlit run dashboard/app.py
```

## Future Work

- Explore alternative machine learning and deep learning architectures.
- Investigate class imbalance techniques.
- Reproduce and extend existing research.

## Dataset

[UCI Diabetes 130-US Hospitals](https://doi.org/10.24432/C5230J)
