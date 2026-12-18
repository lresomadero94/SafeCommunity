from pathlib import Path
from io import BytesIO
import pandas as pd
import streamlit as st
from analytics import FEATURES,LABELS,validate,evaluate,insights
st.set_page_config(page_title='SafeCommunity | Community safety analytics',page_icon='🛡️',layout='wide')
st.markdown("""<style>
.block-container{padding-top:2rem;max-width:1450px}
[data-testid="stMetric"]{background:rgba(22,133,120,.065);border:1px solid rgba(22,133,120,.2);border-radius:12px;padding:16px}
[data-testid="stMetricValue"]{color:#168578;font-weight:700}
[data-testid="stSidebar"]{border-right:1px solid #dce5ed}
</style>""",unsafe_allow_html=True)
ROOT=Path(__file__).parent
@st.cache_data
def bundled(): return validate(pd.read_csv(ROOT/'data/area_monthly_summary.csv'))
@st.cache_data
def run_model(d,k): return evaluate(d,k)
st.title('SafeCommunity')
st.caption('Community crime incident pattern analysis  |  Lawrence C. Resomadero • BSIS • Agusan del Sur State University')
st.caption('Capstone 1 prototype · Synthetic demonstration data only · Fictional areas (not real Rosario barangays)')
with st.sidebar:
    st.header('SafeCommunity')
    page=st.radio('Navigation',['Overview','Crime analytics','Community areas','Clustering analysis','Model evaluation','Decision support & reports','Data explorer','Research information'])
    st.divider()
    st.subheader('Dataset and filters')
    mode=st.radio('Data source',['Bundled sample','Upload synthetic CSV'])
    if mode=='Upload synthetic CSV':
        upload=st.file_uploader('Area-month summary CSV',type='csv',help='Use fictional AREA codes and the exact sample schema; no real records or personal data.')
        st.download_button('Sample CSV template', (ROOT/'data/area_monthly_summary.csv').read_bytes(),'area_monthly_summary.csv','text/csv')
        if upload is None: st.info('Upload a synthetic summary to continue.'); st.stop()
        try: data=validate(pd.read_csv(upload))
        except Exception as e: st.error(f'Dataset rejected: {e}'); st.stop()
    else: data=bundled()
    year_values=sorted(data.incident_month.str[:4].unique())
    years=st.multiselect('Year',year_values,default=year_values)
    area_values=sorted(data.area_code.unique())
    areas=st.multiselect('Fictional area',area_values,default=area_values)
    st.caption('Analysis describes reports, not actual crime risk. Do not use for individual profiling or enforcement decisions.')
d=data[data.incident_month.str[:4].isin(years)&data.area_code.isin(areas)].copy()
if d.empty: st.info('Select at least one covered year and area.'); st.stop()
total=int(d.total_incidents.sum()); monthly=d.groupby('incident_month').total_incidents.sum().sort_index()
cat=d[FEATURES].sum().rename(index=LABELS).sort_values(ascending=False)
if page=='Overview':
    st.subheader('Community incident overview')
    c=st.columns(4)
    c[0].metric('Simulated reports',f'{total:,}')
    c[1].metric('Fictional areas',d.area_code.nunique())
    c[2].metric('Covered months',d.incident_month.nunique())
    c[3].metric('Area-month observations',len(d))
    l,r=st.columns([1.5,1])
    with l: st.markdown('**Monthly incident counts**'); st.line_chart(monthly,color='#168578',height=310)
    with r: st.markdown('**Incident categories**'); st.bar_chart(cat,color='#168578',height=310)
    st.subheader('Automatic insights')
    for msg in insights(d): st.write('• '+msg)
elif page=='Crime analytics':
    st.subheader('Recorded incident category and trend analysis')
    selected=st.selectbox('Incident category',['All categories']+FEATURES,format_func=lambda x: LABELS.get(x,x))
    column='total_incidents' if selected=='All categories' else selected
    st.metric('Reports in selected category',f'{int(d[column].sum()):,}')
    st.line_chart(d.groupby('incident_month')[column].sum().sort_index(),color='#168578')
    st.bar_chart(cat,color='#168578')
    summary=cat.rename('incident_count').to_frame(); summary['share_pct']=(summary.incident_count/total*100).round(2) if total else 0.0
    st.dataframe(summary,width='stretch')
elif page=='Community areas':
    st.subheader('Fictional area profiles')
    comparison=d.groupby('area_code').agg(covered_months=('incident_month','nunique'),total_reports=('total_incidents','sum'),mean_reports_per_month=('total_incidents','mean'))
    st.bar_chart(comparison.mean_reports_per_month,color='#168578')
    st.dataframe(comparison.round(2),width='stretch')
    st.caption('Counts describe simulated reports and coverage, not population-adjusted crime rates or area danger.')
elif page in ['Clustering analysis','Model evaluation']:
    st.subheader('K-Means clustering' if page=='Clustering analysis' else 'Model evaluation')
    st.caption('Unit: area-month. Six standardized crime category counts are used; totals and identifiers are excluded.')
    try:
        _,_,initial,best,_=run_model(d,None)
        choices=[int(x) for x in initial.k]
        choice=st.selectbox('Number of clusters (k)',choices,index=choices.index(best))
        labeled,profile,scores,best,k=run_model(d,choice)
        row=scores[scores.k==k].iloc[0]
        c=st.columns(4); c[0].metric('Clusters',k); c[1].metric('Silhouette',f'{row.silhouette:.3f}'); c[2].metric('Davies–Bouldin',f'{row.davies_bouldin:.3f}'); c[3].metric('Seed stability (ARI)',f'{row.seed_stability_ARI:.3f}')
        if page=='Clustering analysis':
            st.markdown('**Average incident counts by cluster**')
            st.bar_chart(profile.set_index('cluster')[FEATURES].rename(columns=LABELS))
            st.dataframe(profile.round(2),width='stretch')
            for _,p in profile.iterrows():
                strongest=max(FEATURES,key=lambda col:p[col])
                note='no recorded reports on average' if p.mean_total==0 else f'{p.mean_total:.1f} reports per area-month on average; largest category: {LABELS[strongest]}'
                st.write(f'Cluster {int(p.cluster)}: {int(p.observations)} area-months, {note}.')
            st.download_button('Download cluster assignments (synthetic)',labeled.to_csv(index=False),'cluster_assignments.csv','text/csv')
        else:
            st.markdown('**Elbow method — inertia by k**'); st.line_chart(scores.set_index('k').inertia,color='#168578')
            st.markdown('**Silhouette score by k**'); st.line_chart(scores.set_index('k').silhouette,color='#168578')
            st.dataframe(scores.round(4),width='stretch')
            st.write(f'Highest silhouette among tested solutions: k = {best}. Review cluster sizes, alternative scores and interpretability before selection.')
            st.caption('Higher silhouette and seed ARI generally indicate better separation and repeatability; lower Davies–Bouldin and inertia are generally preferable. These are internal clustering diagnostics, not crime prediction accuracy.')
            st.download_button('Download model evaluation',scores.to_csv(index=False),'model_evaluation.csv','text/csv')
    except ValueError as e: st.info(str(e))
elif page=='Decision support & reports':
    st.subheader('Evidence-linked community safety review')
    messages=insights(d)
    for msg in messages: st.write('• '+msg)
    recommendations=['Use aggregated trends to plan community awareness and victim-support initiatives.','Discuss environmental safety improvements, accessible reporting channels and community feedback with stakeholders.','Review reporting coverage, category definitions and population/context before interpreting differences.']
    if total>0:
        most=cat.idxmax(); recommendations.insert(0,f'Review prevention education relevant to {most.lower()}, the largest category in this simulated selection.')
    st.subheader('Suggested actions')
    for item in recommendations: st.write('• '+item)
    st.caption('Advisory examples only. No enforcement targets, individual risk scores or automatic patrol recommendations.')
    report='SafeCommunity | Synthetic prototype report\n'+f'Filters: {", ".join(years)}; {len(areas)} fictional areas\n\nInsights\n'+'\n'.join(messages)+'\n\nSuggested actions\n'+'\n'.join(recommendations)+'\n\nNot evidence of actual crime in Rosario.'
    st.download_button('Download executive report',report,'safecommunity_report.txt','text/plain')
    st.download_button('Download filtered aggregate records',d.to_csv(index=False),'filtered_area_months.csv','text/csv')
elif page=='Data explorer':
    st.subheader('Aggregate dataset')
    st.write(f'{len(d):,} validated area-month rows; {int((d.total_incidents==0).sum())} explicit zero-count rows.')
    st.dataframe(d,width='stretch')
    st.download_button('Download selected data',d.to_csv(index=False),'area_monthly_summary.csv','text/csv')
    if mode=='Bundled sample':
        with st.expander('Bundled fictional incident-level data'):
            raw=pd.read_csv(ROOT/'data/crime_incidents.csv')
            raw=raw[raw.area_code.isin(areas)&raw.incident_month.str[:4].isin(years)]
            st.dataframe(raw,width='stretch')
    st.caption('Uploaded data must be synthetic and aggregate-only. Do not substitute identifiable real records into this public prototype.')
else:
    st.subheader('Research information')
    st.markdown('**SafeCommunity: Community Crime Incident Pattern Analysis and Interactive Decision Support Dashboard for Crime Prevention Using K-Means Clustering in Rosario, Agusan del Sur**')
    st.write('Researcher: Lawrence C. Resomadero')
    st.write('Program: Bachelor of Science in Information Systems (BSIS)')
    st.write('Institution: Agusan del Sur State University')
    st.write('Technique: K-Means Clustering of area-month incident counts.')
    st.write('Purpose: Support aggregated community safety planning and crime prevention research.')
    st.info('The fictional dataset is designed for Capstone 1 software demonstration. Actual data access, stakeholder approval and real-world validation remain proposed.')
