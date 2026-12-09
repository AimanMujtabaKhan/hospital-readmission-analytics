# 1. Setup and configuration
import os, json, io, zipfile, shutil, hashlib, warnings, platform
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score, recall_score, f1_score,
    accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix, roc_curve,
    precision_recall_curve, fbeta_score)
from sklearn.calibration import calibration_curve
from xgboost import XGBClassifier
import shap

SEED = 42
FAST_MODE = os.environ.get('READMISSION_FAST', '0') == '1'
SHOW_PLOTS = os.environ.get('READMISSION_SHOW', '1') == '1'
BASE = Path.cwd()
OUT = BASE / 'results'
FIG = OUT / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
DATA = BASE / 'data' / 'diabetic_data.csv'
URL = 'https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip'
THREADS = min(4, os.cpu_count() or 1)
np.random.seed(SEED)
sns.set_theme(style='whitegrid', palette='colorblind')

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / (name + '.png'), dpi=160, bbox_inches='tight')
    if SHOW_PLOTS: plt.show()
    plt.close()

def save_table(df, name):
    df.to_csv(OUT / (name + '.csv'), index=False)

print('Output:', OUT, '| Fast mode:', FAST_MODE)

# 2. Download and define the cohort
def load_data(path=DATA):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(URL, timeout=120)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            member = next(n for n in z.namelist() if Path(n).name == 'diabetic_data.csv')
            path.write_bytes(z.read(member))
    return pd.read_csv(path, na_values=['?'], keep_default_na=True, low_memory=False)

raw = load_data()
assert {'patient_nbr','encounter_id','readmitted','discharge_disposition_id'}.issubset(raw.columns)
source_hash = hashlib.sha256(DATA.read_bytes()).hexdigest()
cohort = raw.drop_duplicates('encounter_id').copy()
cohort = cohort[cohort.patient_nbr.notna() & cohort.readmitted.isin(['<30','>30','NO'])].copy()
# UCI IDS_mapping: expired, hospice home/facility, and expired at other locations.
cohort = cohort[~cohort.discharge_disposition_id.isin([11,13,14,19,20,21])].copy()
cohort['target'] = (cohort.readmitted == '<30').astype(int)
cohort['race'] = cohort.race.fillna('Unknown').astype(str)
cohort['gender'] = cohort.gender.fillna('Unknown').replace('Unknown/Invalid','Unknown').astype(str)
cohort['age'] = cohort.age.fillna('Unknown').astype(str)
if FAST_MODE:
    ids = cohort.patient_nbr.drop_duplicates().sample(n=min(6000,cohort.patient_nbr.nunique()),random_state=SEED)
    cohort = cohort[cohort.patient_nbr.isin(ids)].copy()
cohort = cohort.reset_index(drop=True)
assert cohort.target.nunique() == 2
print(f'Raw encounters: {len(raw):,}; analysis encounters: {len(cohort):,}; patients: {cohort.patient_nbr.nunique():,}')

# 3. Patient-disjoint splits and feature engineering
def group_split(frame):
    a,b = next(GroupShuffleSplit(n_splits=1,test_size=.40,random_state=SEED).split(frame, groups=frame.patient_nbr))
    rest = frame.iloc[b]
    c,d = next(GroupShuffleSplit(n_splits=1,test_size=.50,random_state=SEED+1).split(rest,groups=rest.patient_nbr))
    parts = [frame.iloc[a].copy(),rest.iloc[c].copy(),rest.iloc[d].copy()]
    ids = [set(p.patient_nbr) for p in parts]
    assert not (ids[0]&ids[1] or ids[0]&ids[2] or ids[1]&ids[2]), 'Patient leakage'
    assert sum(map(len,parts)) == len(frame)
    assert all(p.target.nunique()==2 for p in parts), 'A split has only one outcome class'
    return parts

train,val,test = group_split(cohort)
NUM = ['time_in_hospital','num_lab_procedures','num_procedures','num_medications','number_outpatient',
       'number_emergency','number_inpatient','number_diagnoses','prior_visits']
CAT = ['age','admission_type_id','admission_source_id','discharge_disposition_id','medical_specialty',
       'max_glu_serum','A1Cresult','insulin','change','diabetesMed','diag_1_group','diag_2_group','diag_3_group']
MEDS = ['metformin','repaglinide','nateglinide','chlorpropamide','glimepiride','glipizide','glyburide',
        'pioglitazone','rosiglitazone','acarbose','miglitol','glyburide-metformin']
CAT += MEDS

def diagnosis_group(value):
    if pd.isna(value): return 'Unknown'
    s = str(value).strip().upper()
    if s.startswith(('V','E')): return 'Supplementary'
    try: n = float(s)
    except ValueError: return 'Other'
    if 250 <= n < 251: return 'Diabetes'
    if 390 <= n < 460 or n == 785: return 'Circulatory'
    if 460 <= n < 520 or n == 786: return 'Respiratory'
    if 520 <= n < 580 or n == 787: return 'Digestive'
    if 580 <= n < 630 or n == 788: return 'Genitourinary'
    if 710 <= n < 740: return 'Musculoskeletal'
    if 800 <= n < 1000: return 'Injury'
    if 140 <= n < 240: return 'Neoplasms'
    return 'Other'

def features(frame):
    x = frame.copy()
    x['prior_visits'] = x[['number_outpatient','number_emergency','number_inpatient']].sum(axis=1,min_count=3)
    for col in ['diag_1','diag_2','diag_3']:
        x[col+'_group'] = x[col].map(diagnosis_group)
    for col in NUM: x[col] = pd.to_numeric(x[col],errors='coerce')
    for col in CAT:
        # UCI lab-test 'None' denotes not measured; pandas may parse it as null.
        fill = 'Not measured / missing' if col in ['max_glu_serum','A1Cresult'] else 'Unknown'
        x[col] = x[col].fillna(fill).astype(str)
    return x[NUM+CAT]

Xtr,Xva,Xte = map(features,[train,val,test])
ytr,yva,yte = [p.target.to_numpy() for p in [train,val,test]]
assert not {'patient_nbr','encounter_id','readmitted','target','race','gender'} & set(Xtr.columns)
split_summary = pd.DataFrame([{'split':n,'encounters':len(p),'patients':p.patient_nbr.nunique(),'positive':int(p.target.sum()),'prevalence':p.target.mean()} for n,p in zip(['train','validation','test'],[train,val,test])])
save_table(split_summary,'split_summary')
print(split_summary.to_string(index=False))

# 4. Exploratory data analysis
eda = train.copy()
eda['prior_visits'] = Xtr.prior_visits
missing = raw[raw.encounter_id.isin(train.encounter_id)].drop_duplicates('encounter_id').drop(columns=['patient_nbr','encounter_id']).isna().mean().sort_values(ascending=False).rename('missing_fraction').reset_index().rename(columns={'index':'feature'})
save_table(missing,'missingness')
save_table(eda[NUM].describe().T.rename_axis('feature').reset_index(),'descriptive_statistics')
plt.figure(figsize=(8,5)); sns.barplot(color='#4477AA',data=missing.head(15),x='missing_fraction',y='feature'); plt.title('Training data: missingness'); savefig('01_missingness')
plt.figure(figsize=(6,4)); sns.countplot(color='#4477AA',data=eda,x='target'); plt.xticks([0,1],['No early readmission','<30 days']); plt.title('Training outcome distribution'); savefig('02_outcome')

def group_rates(frame, col):
    t=frame.groupby(col,dropna=False,observed=True).target.agg(['size','sum','mean']).reset_index()
    return t.rename(columns={col:'group','size':'encounters','sum':'early_readmissions','mean':'rate'}).assign(attribute=col)

rates = pd.concat([group_rates(eda,c) for c in ['age','race','gender','admission_type_id','discharge_disposition_id']],ignore_index=True)
rates['group'] = rates.group.astype(str)
save_table(rates,'eda_group_rates')
age_rates = rates[rates.attribute=='age'].sort_values('group')
plt.figure(figsize=(9,4)); sns.barplot(color='#4477AA',data=age_rates,x='group',y='rate'); plt.xticks(rotation=35,ha='right'); plt.ylabel('Early readmission fraction'); plt.title('Training readmission by age'); savefig('03_age_rates')
plt.figure(figsize=(8,5)); sns.boxplot(color='#4477AA',data=eda,x='target',y='time_in_hospital'); plt.title('Length of stay by outcome'); savefig('04_length_of_stay')
plt.figure(figsize=(10,7)); sns.heatmap(eda[NUM+['target']].corr(),cmap='vlag',center=0,annot=True,fmt='.2f'); plt.title('Training numeric correlations'); savefig('05_correlations')
# Group-level association table, including count and event rate, supports dashboard exploration.
print(rates[rates.attribute=='age'].to_string(index=False))

# 5. Train baseline and four machine learning models
pre = ColumnTransformer([
    ('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM),
    ('cat',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=40,max_categories=20,sparse_output=False,dtype=np.float32),CAT)
],remainder='drop')
# Fit preprocessing once, using training only; no model sees labels or data from another split during fit.
Atr = pre.fit_transform(Xtr).astype(np.float32)
Ava = pre.transform(Xva).astype(np.float32)
Ate = pre.transform(Xte).astype(np.float32)
feature_names = [s.split('__',1)[-1] for s in pre.get_feature_names_out()]
ratio = (ytr==0).sum() / (ytr==1).sum()
n_trees = 30 if FAST_MODE else 180
models = {
    'Dummy prior':DummyClassifier(strategy='prior'),
    'Logistic regression':LogisticRegression(max_iter=1000,class_weight='balanced',random_state=SEED),
    'Random forest':RandomForestClassifier(n_estimators=n_trees,max_depth=12,min_samples_leaf=8,class_weight='balanced_subsample',n_jobs=THREADS,random_state=SEED),
    'Hist gradient boosting':HistGradientBoostingClassifier(max_iter=40 if FAST_MODE else 150,max_leaf_nodes=25,learning_rate=.08,random_state=SEED),
    'XGBoost':XGBClassifier(n_estimators=n_trees,max_depth=4,learning_rate=.06,subsample=.85,colsample_bytree=.85,scale_pos_weight=ratio,eval_metric='logloss',tree_method='hist',n_jobs=THREADS,random_state=SEED)
}
from threadpoolctl import threadpool_limits
validation_scores = {}; val_prob = {}
with threadpool_limits(limits=THREADS):
    for name,model in models.items():
        model.fit(Atr,ytr)
        p = model.predict_proba(Ava)[:,1]
        val_prob[name]=p
        validation_scores[name]=float(average_precision_score(yva,p))
        print(f'{name}: validation AP = {validation_scores[name]:.4f}')
winner = max((n for n in models if n!='Dummy prior'),key=validation_scores.get)
# Choose threshold on validation only, maximizing F2 (recall receives more weight).
thresholds = np.linspace(.01,.99,99)
threshold_by_model = {n:float(max(thresholds,key=lambda t:fbeta_score(yva,p>=t,beta=2,zero_division=0))) for n,p in val_prob.items()}
# Dummy baseline uses fixed 0.5 rather than an optimized operating threshold.
threshold_by_model['Dummy prior']=.5
threshold = threshold_by_model[winner]
print('Frozen model:',winner,'| threshold:',threshold)

# 6. Held-out evaluation
def metrics(y,p,t):
    pred = p>=t
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'average_precision':average_precision_score(y,p),'roc_auc':roc_auc_score(y,p),
            'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),
            'f1':f1_score(y,pred,zero_division=0),'f2':fbeta_score(y,pred,beta=2,zero_division=0),
            'accuracy':accuracy_score(y,pred),'balanced_accuracy':balanced_accuracy_score(y,pred),
            'specificity':tn/(tn+fp) if tn+fp else np.nan,'brier_score':brier_score_loss(y,p),
            'threshold':t,'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

probs = {n:m.predict_proba(Ate)[:,1] for n,m in models.items()}
comparison = pd.DataFrame([dict(model=n,selected=n==winner,validation_ap=validation_scores[n],**metrics(yte,p,threshold_by_model[n])) for n,p in probs.items()])
save_table(comparison,'model_comparison')
print(comparison[['model','selected','average_precision','roc_auc','precision','recall','f1']].to_string(index=False))
plt.figure(figsize=(8,5)); sns.barplot(color='#4477AA',data=comparison,x='average_precision',y='model'); plt.axvline(yte.mean(),ls='--',color='gray',label='Test prevalence'); plt.legend(); plt.title('Held-out average precision'); savefig('06_model_comparison')
plt.figure(figsize=(7,5))
for n,p in probs.items():
    fpr,tpr,_=roc_curve(yte,p); plt.plot(fpr,tpr,label=n)
plt.plot([0,1],[0,1],'--',color='gray'); plt.xlabel('False positive rate'); plt.ylabel('True positive rate'); plt.legend(fontsize=8); plt.title('Held-out ROC curves'); savefig('07_roc')
plt.figure(figsize=(7,5))
for n,p in probs.items():
    precision,recall,_=precision_recall_curve(yte,p); plt.plot(recall,precision,label=n)
plt.axhline(yte.mean(),ls='--',color='gray'); plt.xlabel('Recall'); plt.ylabel('Precision'); plt.legend(fontsize=8); plt.title('Held-out precision–recall curves'); savefig('08_pr')
pwin = probs[winner]
cm = confusion_matrix(yte,pwin>=threshold,labels=[0,1]); plt.figure(figsize=(5,4)); sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=['Not early','Early'],yticklabels=['Not early','Early']); plt.xlabel('Prediction'); plt.ylabel('Observed'); plt.title(winner+' confusion matrix'); savefig('09_confusion')
plt.figure(figsize=(6,5))
for n,p in probs.items():
    frac,mean=calibration_curve(yte,p,n_bins=10,strategy='quantile'); plt.plot(mean,frac,'o-',label=n)
plt.plot([0,1],[0,1],'--',color='gray'); plt.xlabel('Mean predicted score'); plt.ylabel('Observed fraction'); plt.legend(fontsize=8); plt.title('Held-out calibration'); savefig('10_calibration')

# 7. Patient-cluster bootstrap and subgroup analysis
rng=np.random.default_rng(SEED)
patient_rows = list(test.reset_index(drop=True).groupby('patient_nbr').indices.values())
boot=[]
for _ in range(30 if FAST_MODE else 200):
    ix=np.concatenate([patient_rows[i] for i in rng.integers(0,len(patient_rows),len(patient_rows))])
    if np.unique(yte[ix]).size==2:
        boot.append([average_precision_score(yte[ix],pwin[ix]),roc_auc_score(yte[ix],pwin[ix]),recall_score(yte[ix],pwin[ix]>=threshold,zero_division=0)])
ci = pd.DataFrame([{'metric':n,'estimate':v,'lower_95':lo,'upper_95':hi,'replicates':len(boot)} for n,v,lo,hi in zip(['average_precision','roc_auc','recall'],[average_precision_score(yte,pwin),roc_auc_score(yte,pwin),recall_score(yte,pwin>=threshold)],np.percentile(boot,2.5,axis=0),np.percentile(boot,97.5,axis=0))])
save_table(ci,'bootstrap_ci')
sub=[]
for col in ['race','gender','age']:
    for group,ix in test.reset_index(drop=True).groupby(col,dropna=False).indices.items():
        y,p=yte[ix],pwin[ix]; pos=int(y.sum()); neg=len(y)-pos
        row=dict(attribute=col,group=str(group),encounters=len(y),positive=pos,prevalence=y.mean(),status='reported' if len(y)>=100 and min(pos,neg)>=20 else 'insufficient support')
        if row['status']=='reported': row.update(metrics(y,p,threshold))
        sub.append(row)
subgroups=pd.DataFrame(sub)
for col in ['recall','precision','average_precision','roc_auc','specificity']:
    if col not in subgroups: subgroups[col]=np.nan
save_table(subgroups,'subgroup_metrics')
(FIG/'11_subgroup_recall.png').unlink(missing_ok=True)
reported=subgroups[(subgroups.attribute=='age') & (subgroups.status=='reported')]
if not reported.empty:
    plt.figure(figsize=(8,4)); sns.barplot(color='#4477AA',data=reported,x='group',y='recall'); plt.xticks(rotation=35,ha='right'); plt.ylim(0,1); plt.title('Test recall by age, supported groups'); savefig('11_subgroup_recall')
print(ci.to_string(index=False))

# 8. Explainable AI: SHAP
idx=np.random.default_rng(SEED).choice(len(Ate),size=min(150 if FAST_MODE else 600,len(Ate)),replace=False)
sample=pd.DataFrame(Ate[idx],columns=feature_names)
explainer=shap.TreeExplainer(models['XGBoost'])
explanation=explainer(sample.to_numpy())
explanation.feature_names=feature_names
values=np.asarray(explanation.values)
assert values.shape==sample.shape
importance=pd.DataFrame({'feature':feature_names,'mean_abs_shap':np.abs(values).mean(axis=0)}).sort_values('mean_abs_shap',ascending=False)
save_table(importance,'shap_encoded_importance')
# Sum signed contributions within each original feature first, then take mean absolute magnitude.
orig=[]
for name in feature_names:
    orig.append(name if name in NUM else next(c for c in sorted(CAT,key=len,reverse=True) if name.startswith(c+'_')))
agg=pd.DataFrame([{'feature':c,'mean_abs_shap':np.abs(values[:,np.array(orig)==c].sum(axis=1)).mean()} for c in NUM+CAT]).sort_values('mean_abs_shap',ascending=False)
save_table(agg,'shap_source_importance')
plt.figure(figsize=(8,6)); sns.barplot(color='#4477AA',data=agg.head(15),x='mean_abs_shap',y='feature'); plt.title('XGBoost: grouped SHAP importance'); savefig('12_shap_importance')
shap.plots.beeswarm(explanation,max_display=15,show=False); savefig('13_shap_beeswarm')
print(agg.head(10).to_string(index=False))

# 9. Export reproducible research artifacts
manifest={'dataset':'UCI Diabetes 130-US Hospitals (1999–2008)','dataset_doi':'10.24432/C5230J','data_sha256':source_hash,
          'raw_encounters':len(raw),'cohort_encounters':len(cohort),'cohort_patients':cohort.patient_nbr.nunique(),
          'early_readmission_rate':float(cohort.target.mean()),'seed':SEED,'fast_mode':FAST_MODE,
          'selected_model':winner,'selection_metric':'validation average precision','threshold':threshold,
          'threshold_rule':'validation maximum F2','shap_model':'XGBoost','shap_sample':len(idx),
          'split':'60/20/20 approximately by patient groups','python':platform.python_version(),
          'packages':{p:version(p) for p in ['pandas','numpy','scikit-learn','xgboost','shap','matplotlib','seaborn']}}
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2))
best=comparison.loc[comparison.selected].iloc[0]
lines=['# Experiment results','',f"Run mode: {'QUICK TRIAL — not final' if FAST_MODE else 'Full cohort'}",'',
       f"Cohort: {len(cohort):,} encounters, {cohort.patient_nbr.nunique():,} unique patients.",
       f"Selected model: **{winner}** (validation AP {best.validation_ap:.3f}).",f"Frozen threshold: {threshold:.2f}.",'',
       '## Held-out performance','',f"- Average precision: {best.average_precision:.3f} (test prevalence {yte.mean():.3f})",
       f"- ROC-AUC: {best.roc_auc:.3f}",f"- Precision: {best.precision:.3f}",f"- Recall: {best.recall:.3f}",f"- F1: {best.f1:.3f}",
       f"- Brier score: {best.brier_score:.3f}",'','## Interpretation', '',
       'Top XGBoost SHAP features: '+', '.join(agg.feature.head(5))+'.',
       'See bootstrap_ci.csv and subgroup_metrics.csv for uncertainty and subgroup checks.', '',
       'Historical observational data; no external or temporal validation. Scores are not clinical recommendations. SHAP is not causal.']
(OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
archive=BASE/'research_results.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for file in sorted(OUT.rglob('*')):
        if file.is_file() and file.suffix in ['.csv','.json','.md','.png'] and file.name!='README.md':
            z.write(file,arcname=str(file.relative_to(BASE)))
print('Results archive:',archive)
print((OUT/'RESULTS.md').read_text())
