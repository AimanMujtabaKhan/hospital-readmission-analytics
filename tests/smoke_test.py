"""Run entire pipeline against temporary synthetic data, never real research results."""
import os, sys, tempfile, subprocess, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
rng=np.random.default_rng(17)
n=1600
raw=pd.DataFrame({'patient_nbr':rng.integers(0,1100,n),'encounter_id':np.arange(n),
                  'readmitted':rng.choice(['<30','>30','NO'],n,p=[.25,.30,.45]),
                  'race':rng.choice(['Caucasian','AfricanAmerican','?'],n),
                  'gender':rng.choice(['Male','Female'],n),'age':rng.choice(['[40-50)','[50-60)','[60-70)'],n),
                  'discharge_disposition_id':rng.choice([1,3,6,11],n,p=[.65,.2,.13,.02])})
for col in ['time_in_hospital','num_lab_procedures','num_procedures','num_medications','number_outpatient','number_emergency','number_inpatient','number_diagnoses']:
    raw[col]=rng.integers(0,12,n)
for col in ['admission_type_id','admission_source_id']:
    raw[col]=rng.integers(1,4,n)
for col in ['medical_specialty','max_glu_serum','A1Cresult','insulin','change','diabetesMed','metformin','repaglinide','nateglinide','chlorpropamide','glimepiride','glipizide','glyburide','pioglitazone','rosiglitazone','acarbose','miglitol','glyburide-metformin']:
    raw[col]=rng.choice(['A','B','?'],n,p=[.7,.2,.1])
for col in ['diag_1','diag_2','diag_3']:
    raw[col]=rng.choice(['250.1','410','490','?','V12'],n)
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp); (p/'data').mkdir(); raw.to_csv(p/'data/diabetic_data.csv',index=False)
    env=dict(os.environ,READMISSION_FAST='1',READMISSION_SHOW='0',MPLBACKEND='Agg')
    subprocess.run([sys.executable,str(ROOT/'src/run_experiment.py')],cwd=p,env=env,check=True)
    r=p/'results'; m=json.loads((r/'run_manifest.json').read_text()); assert m['fast_mode']
    assert len(pd.read_csv(r/'model_comparison.csv'))==5
    assert (r/'figures/13_shap_beeswarm.png').exists()
    assert (p/'research_results.zip').exists()
    print('PASS: synthetic end-to-end integration; temporary outputs deleted.')
