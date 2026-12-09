# Verification

The synthetic integration test passed with Python 3.13, pandas 2.2.3, NumPy 2.3.5, scikit-learn 1.8.0, XGBoost 3.1.3, SHAP 0.50.0, Matplotlib 3.10.8 and Seaborn 0.13.2. It exercises data loading from a local CSV, patient grouping, preprocessing, EDA, all five models, evaluation, subgroup analysis, SHAP and export. Its temporary outputs are deleted. The notebook uses the same code as the CLI. The notebook format and Python source syntax were checked.

Run `python tests/smoke_test.py` from the repository root to repeat the check. The actual UCI dataset could not be downloaded in the isolated build environment, so full-cohort execution and its runtime are not verified. Streamlit was unavailable in the build environment; dashboard syntax was checked but its runtime was not tested. Do not treat synthetic metrics as research findings.
