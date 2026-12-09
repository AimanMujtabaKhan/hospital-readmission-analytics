"""Aggregate-only research dashboard. Run from repository root with streamlit run dashboard/app.py."""
from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
st.set_page_config(page_title='Hospital readmission research',page_icon='📊',layout='wide')
st.title('Hospital readmission | Research analytics')
st.caption('UCI diabetes encounters · 1999–2008 · Retrospective research only')
if not (R/'run_manifest.json').exists():
    st.info('Run the notebook, then extract research_results.zip into the repository root. Reload this dashboard.')
    st.stop()
@st.cache_data
def load(name, modified):
    return pd.read_csv(R/(name+'.csv'))
def table(name):
    path=R/(name+'.csv')
    return load(name,path.stat().st_mtime_ns)
def figure(name):
    path=R/'figures'/(name+'.png')
    if path.exists(): st.image(str(path),use_container_width=True)
meta=json.loads((R/'run_manifest.json').read_text())
if meta['fast_mode']: st.warning('Quick trial results — rerun without FAST_MODE for the full cohort.')
metrics=table('model_comparison')
best=metrics.loc[metrics.model==meta['selected_model']].iloc[0]
a,b,c,d=st.columns(4)
a.metric('Cohort encounters',f"{meta['cohort_encounters']:,}")
b.metric('Unique patients',f"{meta['cohort_patients']:,}")
c.metric('Early readmission rate',f"{meta['early_readmission_rate']:.1%}")
d.metric('Selected model AP',f"{best.average_precision:.3f}")
st.caption(f"Selected by validation AP: {meta['selected_model']} · frozen threshold {meta['threshold']:.2f}")
t1,t2,t3,t4,t5=st.tabs(['Data explorer','Model evaluation','Explainability','Subgroups','Methods'])
with t1:
    st.subheader('Development cohort')
    st.dataframe(table('split_summary'),hide_index=True)
    data=table('eda_group_rates')
    attr=st.selectbox('Break down training data by',sorted(data.attribute.unique()))
    d=data[data.attribute==attr].copy(); d['group']=d.group.astype(str)
    st.plotly_chart(px.bar(d,x='group',y='rate',hover_data=['encounters','early_readmissions'],labels={'rate':'Early readmission fraction'}),use_container_width=True)
    st.dataframe(d,hide_index=True)
    left,right=st.columns(2)
    with left: figure('01_missingness')
    with right: figure('05_correlations')
with t2:
    st.subheader('Held-out performance')
    measure=st.selectbox('Comparison metric',['average_precision','roc_auc','recall','precision','f1','balanced_accuracy','brier_score'])
    st.plotly_chart(px.bar(metrics,x=measure,y='model',orientation='h',color='selected'),use_container_width=True)
    st.caption('Higher is generally better except Brier score (lower is better).')
    st.dataframe(metrics,hide_index=True)
    st.subheader('Patient-cluster bootstrap intervals')
    st.dataframe(table('bootstrap_ci'),hide_index=True)
    left,right=st.columns(2)
    with left: figure('07_roc'); figure('09_confusion')
    with right: figure('08_pr'); figure('10_calibration')
with t3:
    st.subheader('XGBoost SHAP analysis')
    st.caption('SHAP always explains XGBoost, which may not be the selected model. Values are in raw margin units; not causal.')
    gran=st.radio('Feature granularity',['Source feature','Encoded feature'],horizontal=True)
    d=table('shap_source_importance' if gran=='Source feature' else 'shap_encoded_importance')
    n=st.slider('Number of features',5,min(25,len(d)),min(15,len(d)))
    st.plotly_chart(px.bar(d.head(n).sort_values('mean_abs_shap'),x='mean_abs_shap',y='feature',orientation='h'),use_container_width=True)
    figure('13_shap_beeswarm')
with t4:
    st.subheader('Descriptive subgroup checks')
    d=table('subgroup_metrics')
    attr=st.selectbox('Attribute',sorted(d.attribute.unique()))
    metric=st.selectbox('Subgroup metric',['recall','precision','average_precision','roc_auc','specificity'])
    d=d[d.attribute==attr].copy(); d['group']=d.group.astype(str)
    valid=d[d.status=='reported']
    if not valid.empty: st.plotly_chart(px.bar(valid,x='group',y=metric,hover_data=['encounters','positive']),use_container_width=True)
    else: st.info('No groups meet the reporting threshold for this attribute.')
    st.dataframe(d[['group','encounters','positive','prevalence','status',metric]],hide_index=True)
    st.caption('Groups with fewer than 100 encounters or fewer than 20 outcomes in either class do not receive performance estimates. Not a formal fairness audit.')
with t5:
    st.markdown('**Data source:** [UCI Diabetes 130-US Hospitals](https://doi.org/10.24432/C5230J).')
    st.markdown('Patient-disjoint train, validation and test sets; train-only preprocessing; validation-only selection and threshold optimization. No external or temporal validation. Scores are not calibrated clinical probabilities and must not guide care.')
    st.json(meta)
    st.download_button('Download model comparison CSV',data=(R/'model_comparison.csv').read_bytes(),file_name='model_comparison.csv',mime='text/csv')
