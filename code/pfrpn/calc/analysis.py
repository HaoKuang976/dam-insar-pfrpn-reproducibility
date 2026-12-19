"""Regional LOS features and separate observation-support decisions."""
from datetime import datetime
import warnings,json
import numpy as np
import pandas as pd
from scipy.stats import theilslopes
from common import BASE,ROOT,DATA,CACHE,SITES,ZONE_NAMES,REFERENCES,PARAMS,score_dates,save,write_json,orbit_truth,combine_tracks,pf_mean,pf_score,encode,logistic

def dates_of(times):return pd.DatetimeIndex([datetime.strptime(str(t)[:8],'%Y%m%d') for t in times])

def load_cube(site,track,cutoff):
    folder=CACHE/f'{site}_{track}'
    with np.load(folder/'geometry.npz') as f:geometry={k:f[k] for k in f.files}
    with np.load(folder/(cutoff+'.npz')) as f:
        cube=f['displacement_mm'].astype(float);dates=dates_of(f['times']);rms=f['rms_mm'].astype(float)
    return cube,dates,geometry,rms

def regional_series(cube,dates,geometry,zone,reference='all',min_fraction=.10):
    mask=geometry[zone];ref=geometry['reference'].copy();rows=np.indices(ref.shape)[0]
    if reference=='north':ref&=rows<ref.shape[0]//2
    if reference=='south':ref&=rows>=ref.shape[0]//2
    count=np.isfinite(cube[:,mask]).sum(1);refcount=np.isfinite(cube[:,ref]).sum(1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        refcurve=np.nanmedian(cube[:,ref],axis=1)
        val=np.nanmedian(cube[:,mask],axis=1)-refcurve
    acceptable=(count>=3)&(count/max(1,mask.sum())>=min_fraction)&(refcount>=20)
    val[~acceptable]=np.nan
    val[0]=np.nan # a fixed reference epoch is not a new measurement
    return val,count,refcount,refcurve

def feature(cube,dates,geometry,zone,end,reference='all',min_fraction=.10,spatial_check=True):
    end=pd.Timestamp(end);start=end-pd.DateOffset(months=18)
    val,count,refcount,refcurve=regional_series(cube,dates,geometry,zone,reference,min_fraction)
    # All smoothing inputs must be available by the declared scoring date.
    past=dates<=end;values=val[past];d=dates[past];counts=count[past]
    smooth=np.full(len(values),np.nan)
    for i in range(len(values)):
        if np.isfinite(values[i]):
            hist=values[max(0,i-2):i+1];smooth[i]=np.mean(hist[np.isfinite(hist)])
    ix=(d>=start)&np.isfinite(smooth);dt=d[ix];v=smooth[ix]
    record=dict(n=len(v),span_days=0,latest_age_days=9999,max_gap_days=9999,
                median_pixel_fraction=0.,rate=np.nan,jump=np.nan,linear=np.nan,score=np.nan,
                truth_u=np.nan,truth_v=np.nan,support=0,sign_agreement=np.nan,
                nominal_pixels=int(geometry[zone].sum()))
    if len(v):
        record.update(span_days=int((dt[-1]-dt[0]).days),latest_age_days=int((end-dt[-1]).days),
                      median_pixel_fraction=float(np.median(counts[ix]/max(1,geometry[zone].sum()))))
    if len(v)>=3:
        x=(dt-dt[0]).days.to_numpy()/365.25
        rate=float(theilslopes(v,x)[0]);gaps=np.diff(dt.values).astype('timedelta64[D]').astype(int)
        adjacent=abs(np.diff(v))[gaps<=45]/gaps[gaps<=45]*30.44
        jump=float(np.quantile(adjacent,.9)) if len(adjacent) else np.nan
        record.update(rate=rate,jump=jump,max_gap_days=int(max(gaps)))
        if np.isfinite(jump):
            truth=orbit_truth(rate,jump);record.update(score=pf_score(truth),truth_u=truth[0],truth_v=truth[1],
                     linear=.5*(logistic(abs(rate),3,.35)+logistic(jump,2,.6)))
        record['support']=int(record['n']>=12 and record['span_days']>=365 and record['latest_age_days']<=60 and record['max_gap_days']<=90)
        recent=(dates<=end)&(dates>=end-pd.DateOffset(months=6))
        sign=[]
        for r,c in zip(*np.where(geometry[zone] if spatial_check else np.zeros_like(geometry[zone]))):
            a=cube[recent,r,c]-refcurve[recent];dd=dates[recent];valid=np.isfinite(a)
            if valid.sum()>=6 and (dd[valid][-1]-dd[valid][0]).days>=90:
                slope=theilslopes(a[valid],(dd[valid]-dd[valid][0]).days.to_numpy()/365.25)[0]
                if abs(slope)>=3:sign.append(np.sign(slope))
        if sign:record['sign_agreement']=float(abs(np.mean(sign)))
    return record

def joint(records,threshold=.30):
    byref={}
    for ref in REFERENCES:
        rows=[r for r in records if r['reference']==ref]
        available=[r for r in rows if np.isfinite(r['score'])]
        s=combine_tracks([(r['truth_u'],r['truth_v']) for r in available])
        byref[ref]=dict(score=s,support=int(len(available)==2 and all(r['support'] for r in rows)),
                      linear=float(np.mean([r['linear'] for r in available])) if available else np.nan)
    scores=[r['score'] for r in byref.values()];finite=np.array([v for v in scores if np.isfinite(v)])
    support=int(all(r['support'] for r in byref.values()))
    minimum=float(min(finite)) if len(finite) else np.nan;maximum=float(max(finite)) if len(finite) else np.nan
    spread=maximum-minimum
    if not support:action='补充观测'
    elif minimum>=threshold:action='优先复查'
    elif maximum>=threshold or spread>.15:action='复核参考'
    else:action='常规跟踪'
    return dict(score=byref['all']['score'],linear=byref['all']['linear'],min_score=minimum,max_score=maximum,
                spread=spread,support=support,action=action,**{f'{ref}_score':v['score'] for ref,v in byref.items()})

def run():
    features=[];decisions=[];supportrows=[];epochrows=[]
    for site in SITES:
        print('Features',site,flush=True)
        for track in ['asc','desc']:
            cube,dates,g,rms=load_cube(site,track,'full')
            for zone in ZONE_NAMES:
                if zone not in g:continue
                val,count,refcount,_=regional_series(cube,dates,g,zone)
                valid=np.isfinite(cube[1:,g[zone]])
                supportrows.append(dict(site=site,label=SITES[site][1],track=track,zone=zone,zone_label=ZONE_NAMES[zone],
                    nominal_pixels=int(g[zone].sum()),nonbaseline_epochs=len(dates)-1,
                    median_valid_pixels=float(np.median(valid.sum(1))),min_valid_pixels=int(min(valid.sum(1))),
                    qualified_epochs=int(np.isfinite(val).sum()),median_solve_rms_mm=float(np.nanmedian(rms[g[zone]])) if np.isfinite(rms[g[zone]]).any() else np.nan))
                for k in range(1,len(dates)):
                    epochrows.append(dict(site=site,track=track,zone=zone,date=str(dates[k].date()),pixels=int(count[k]),
                                          fraction=float(count[k]/max(1,g[zone].sum())),los_mm=val[k],reference_pixels=int(refcount[k])))
        for mode in ['prefix','full']:
            for cutoff in score_dates(site):
                packed={t:load_cube(site,t,cutoff if mode=='prefix' else 'full') for t in ['asc','desc']}
                for zone in ZONE_NAMES:
                    if zone not in packed['asc'][2]:continue
                    rows=[]
                    for track,(cube,dates,g,rms) in packed.items():
                        for ref in REFERENCES:
                            r=feature(cube,dates,g,zone,cutoff,ref)
                            r.update(site=site,track=track,zone=zone,date=cutoff,mode=mode,reference=ref)
                            features.append(r);rows.append(r)
                    decision=joint(rows);decision.update(site=site,label=SITES[site][1],zone=zone,zone_label=ZONE_NAMES[zone],date=cutoff,mode=mode)
                    decisions.append(decision)
    f=save('regional_features.csv',features);d=save('regional_decisions.csv',decisions)
    save('spatial_support.csv',supportrows);save('epoch_support.csv',epochrows)
    summary=d.groupby(['mode','site','zone','action']).size().reset_index(name='windows');save('action_counts.csv',summary)
    # Contiguous scoring windows are grouped, not counted as independent events.
    runs=[]
    for (site,zone),group in d[d['mode'].eq('prefix')].groupby(['site','zone']):
        selected=group[group.action.eq('优先复查')].sort_values('date')
        groups=[]
        for date in selected.date:
            if not groups or pd.Timestamp(date)!=pd.Timestamp(groups[-1][-1])+pd.DateOffset(months=1):groups.append([])
            groups[-1].append(date)
        for items in groups:runs.append(dict(site=site,zone=zone,start=items[0],end=items[-1],months=len(items)))
    save('review_periods.csv',runs)
    # Changes between fixed declared modes use a common regional/month universe.
    a=d[d['mode'].eq('prefix')].merge(d[d['mode'].eq('full')],on=['site','zone','date'],suffixes=('_prefix','_full'))
    save('prefix_full_comparison.csv',a[['site','zone','date','score_prefix','score_full','action_prefix','action_full','support_prefix','support_full']])
    print(summary.to_string(index=False),flush=True)

if __name__=='__main__':run()
