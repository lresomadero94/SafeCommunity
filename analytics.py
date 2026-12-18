"""Aggregate-only analytical engine for the SafeCommunity research prototype."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from threadpoolctl import threadpool_limits

FEATURES = ['theft','robbery','physical_injuries','fraud','property_damage','other_offenses']
LABELS = dict(zip(FEATURES,['Theft','Robbery','Physical injuries','Fraud','Property damage','Other offenses']))
COLUMNS = ['area_code','incident_month',*FEATURES,'total_incidents','data_status']

def validate(frame):
    if set(frame.columns)!=set(COLUMNS): raise ValueError('Use the exact aggregate CSV schema provided in the sample template.')
    d=frame[COLUMNS].copy()
    if d.empty or len(d)>5000: raise ValueError('Provide 1–5,000 area-month rows.')
    if not d.data_status.astype(str).str.upper().eq('SYNTHETIC').all(): raise ValueError('Only synthetic data are supported by this public demonstration.')
    if not d.area_code.astype(str).str.fullmatch(r'AREA-[0-9]{2,3}').all(): raise ValueError('Use only fictional codes like AREA-01.')
    if not d.incident_month.astype(str).str.fullmatch(r'[0-9]{4}-(0[1-9]|1[0-2])').all(): raise ValueError('Months must be YYYY-MM.')
    d.incident_month=pd.to_datetime(d.incident_month,format='%Y-%m').dt.strftime('%Y-%m')
    if d.duplicated(['area_code','incident_month']).any(): raise ValueError('Duplicate area-month rows.')
    for c in FEATURES+['total_incidents']:
        n=pd.to_numeric(d[c],errors='raise')
        if not np.isfinite(n).all() or (n<0).any() or (n>1000000).any() or not np.equal(n,np.floor(n)).all(): raise ValueError('Counts must be finite nonnegative integers, at most 1,000,000.')
        d[c]=n.astype(int)
    if not d[FEATURES].sum(axis=1).eq(d.total_incidents).all(): raise ValueError('Category counts must sum to the recorded total.')
    d['data_status']='SYNTHETIC'
    return d.sort_values(['area_code','incident_month']).reset_index(drop=True)

def evaluate(d,selected_k=None):
    """K-Means clusters area-months, not individuals or real-world risk."""
    if len(d)<4: raise ValueError('Select at least four area-month observations.')
    raw=d[FEATURES].to_numpy(); x=StandardScaler().fit_transform(raw)
    maximum=min(6,len(d)-1,len(np.unique(x,axis=0)))
    if maximum<2: raise ValueError('Not enough distinct incident profiles.')
    models={}; rows=[]
    with threadpool_limits(limits=1):
        for k in range(2,maximum+1):
            km=KMeans(n_clusters=k,random_state=42,n_init=20).fit(x)
            labels=km.labels_
            if len(np.unique(labels))<2 or len(np.unique(labels))>=len(x): continue
            alt=KMeans(n_clusters=k,random_state=17,n_init=20).fit(x)
            models[k]=km
            rows.append({'k':k,'silhouette':silhouette_score(x,labels),'davies_bouldin':davies_bouldin_score(x,labels),'inertia':km.inertia_,'seed_stability_ARI':adjusted_rand_score(labels,alt.labels_)})
    if not rows: raise ValueError('No valid cluster solution for these filters.')
    scores=pd.DataFrame(rows); best=int(scores.loc[scores.silhouette.idxmax(),'k']); k=best if selected_k is None else selected_k
    if k not in models: raise ValueError('Chosen k is not valid for this selection.')
    result=d.copy(); result['cluster']=models[k].labels_+1
    profile=result.groupby('cluster').agg(observations=('total_incidents','size'),mean_total=('total_incidents','mean'),**{c:(c,'mean') for c in FEATURES}).reset_index()
    return result,profile,scores,best,k

def insights(d):
    totals=d[FEATURES].sum(); n=int(d.total_incidents.sum()); periods=d.groupby('incident_month').total_incidents.sum().sort_index()
    out=[f'{n:,} simulated incident records across {len(d):,} covered area-months in the selected data.']
    if n:
        cat=totals.idxmax(); out.append(f'{LABELS[cat]} is the largest category ({totals[cat]:,} reports; {100*totals[cat]/n:.1f}% of the selected total).')
    if len(periods):
        counts=d.groupby('incident_month').area_code.nunique()
        peak=periods.idxmax(); out.append(f'{peak} has the largest monthly recorded count ({periods[peak]:,}) across {counts[peak]} included areas.')
        if counts.nunique()>1: out.append('Monthly area coverage varies; counts may not be directly comparable.')
    out.append(f'{int((d.total_incidents==0).sum())} covered area-months have zero simulated reports. This does not imply zero actual crime.')
    return out
