"""Frozen pre-2022 trend/annual baseline and post-2021 departures.

The baseline is estimated from the 2021-12-31 network, not from a
full-period inversion subsequently sliced into training/test dates.
"""
import warnings
import numpy as np
import pandas as pd
from scipy.stats import theilslopes
from common import ROOT,DATA,CACHE,SITES,ZONE_NAMES,REFERENCES,score_dates,save,write_json,pf_mean,pf_score,encode,logistic,token_transition
from analysis import load_cube,regional_series,joint

def design(dates,annual=True):
    t=(pd.DatetimeIndex(dates)-pd.Timestamp('2020-01-01')).days.to_numpy()/365.25
    return np.column_stack([np.ones(len(t)),t,*([np.sin(2*np.pi*t),np.cos(2*np.pi*t)] if annual else [])])

def causal_median(val):
    values=val.copy()
    for k in range(len(values)):
        if np.isfinite(val[k]):values[k]=np.nanmedian(val[max(0,k-2):k+1])
    return values

def fit_background(cube,dates,g,zone,ref='all',annual=True,fit_end='2021-12-31'):
    val,count,refcount,reference=regional_series(cube,dates,g,zone,ref)
    val=causal_median(val)
    good=np.isfinite(val)&(dates<=pd.Timestamp(fit_end))
    if good.sum()<24 or (dates[good][-1]-dates[good][0]).days<365:return None
    x=design(dates[good],annual);y=val[good];weights=np.ones(len(y));coef=np.zeros(x.shape[1])
    for _ in range(6):
        coef=np.linalg.lstsq(x*np.sqrt(weights[:,None]),y*np.sqrt(weights),rcond=None)[0]
        e=y-x@coef;s=max(1.4826*np.median(abs(e-np.median(e))),2.)
        weights=np.minimum(1,1.345*s/np.maximum(abs(e),1e-12))
    return dict(coef=coef,scale=float(s),n=int(good.sum()),span_days=int((dates[good][-1]-dates[good][0]).days),annual=annual,
                training_mae=float(np.mean(abs(e))),training_rate=float(coef[1]))

def model_bank(site,annual=True):
    bank={}
    for track in ['asc','desc']:
        cube,dates,g,rms=load_cube(site,track,'2021-12-31')
        for zone in ZONE_NAMES:
            if zone not in g:continue
            for ref in REFERENCES:bank[(track,zone,ref)]=fit_background(cube,dates,g,zone,ref,annual)
    return bank

def departure(cube,dates,g,zone,end,ref,model,min_fraction=.10):
    result=dict(n=0,span_days=0,latest_age_days=9999,max_gap_days=9999,median_pixel_fraction=0.,
                rate=np.nan,jump=np.nan,linear=np.nan,score=np.nan,truth_u=np.nan,truth_v=np.nan,support=0,
                level_z=np.nan,drift_z=np.nan,scale_mm=np.nan,reference=ref,nominal_pixels=int(g[zone].sum()))
    if model is None:return result
    end=pd.Timestamp(end);val,count,refcount,reference=regional_series(cube,dates,g,zone,ref,min_fraction)
    good=(dates<=end)&(dates>=end-pd.DateOffset(months=6))&np.isfinite(val)
    # A trailing 3-acquisition median suppresses a solitary spike without future samples.
    vals=causal_median(val)
    d=dates[good];v=vals[good];pred=design(d,model['annual'])@model['coef'];res=v-pred
    result.update(n=len(v),scale_mm=model['scale'])
    if len(v):result.update(span_days=int((d[-1]-d[0]).days),latest_age_days=int((end-d[-1]).days),
                           median_pixel_fraction=float(np.median(count[good]/max(1,g[zone].sum()))))
    if len(v)>=3:
        gaps=np.diff(d.values).astype('timedelta64[D]').astype(int)
        rate=float(theilslopes(res,(d-d[0]).days.to_numpy()/365.25)[0])
        level=abs(float(np.median(res)))/model['scale'];drift=abs(rate)*.5/model['scale']
        a=encode(logistic(level,2.,1.2));b=encode(logistic(drift,2.,1.2))
        truth=token_transition([(f'{zone}:{end.date()}:{ref}:level',a),(f'{zone}:{end.date()}:{ref}:drift',b)])
        result.update(rate=rate,jump=float(np.median(abs(res))),max_gap_days=int(max(gaps)),level_z=level,drift_z=drift,
                      truth_u=truth[0],truth_v=truth[1],score=pf_score(truth),linear=.5*(a[0]+b[0]))
        result['support']=int(len(v)>=8 and result['span_days']>=90 and result['latest_age_days']<=60 and result['max_gap_days']<=90)
    return result

def main():
    features=[];decisions=[];models=[];heldout=[];epochs=[]
    for site in SITES:
        print('Background',site,flush=True)
        bank=model_bank(site,True);linear=model_bank(site,False)
        for (track,zone,ref),model in bank.items():
            if model:
                models.append(dict(site=site,track=track,zone=zone,reference=ref,scale_mm=model['scale'],training_n=model['n'],training_span_days=model['span_days'],
                  intercept=model['coef'][0],trend_mm_y=model['coef'][1],sin_coefficient=model['coef'][2],cos_coefficient=model['coef'][3],training_mae=model['training_mae']))
        for mode in ['prefix','full']:
            for date in [d for d in score_dates(site) if d>='2022-01-01']:
                packed={t:load_cube(site,t,date if mode=='prefix' else 'full') for t in ['asc','desc']}
                for zone in ZONE_NAMES:
                    if zone not in packed['asc'][2]:continue
                    rows=[]
                    for track,(cube,dt,g,rms) in packed.items():
                        for ref in REFERENCES:
                            f=departure(cube,dt,g,zone,date,ref,bank[(track,zone,ref)])
                            f.update(site=site,track=track,zone=zone,date=date,mode=mode);features.append(f);rows.append(f)
                    out=joint(rows);out.update(site=site,label=SITES[site][1],zone=zone,zone_label=ZONE_NAMES[zone],date=date,mode=mode);decisions.append(out)
        # Model selection is reported on temporally held-out acquisitions; no tuning on test errors.
        for track in ['asc','desc']:
            cube,dt,g,rms=load_cube(site,track,'full')
            for zone in ZONE_NAMES:
                if zone not in g:continue
                v,counts,rc,_=regional_series(cube,dt,g,zone);v=causal_median(v)
                for key,bank_ in [('trend',linear),('trend_annual',bank)]:
                    m=bank_[(track,zone,'all')]
                    if m is None:continue
                    for year in [2022,2023]:
                        ix=(dt.year==year)&np.isfinite(v)
                        if ix.sum():
                            err=v[ix]-design(dt[ix],m['annual'])@m['coef']
                            heldout.append(dict(site=site,track=track,zone=zone,year=year,model=key,epochs=int(ix.sum()),mae_mm=float(np.mean(abs(err))),rmse_mm=float(np.sqrt(np.mean(err**2)))))
                m=bank[(track,zone,'all')]
                if m:
                    pred=design(dt,m['annual'])@m['coef']
                    for k in range(1,len(dt)):epochs.append(dict(site=site,track=track,zone=zone,date=str(dt[k].date()),los_mm=v[k],predicted_mm=pred[k],residual_mm=v[k]-pred[k],pixel_count=int(counts[k])))
    save('background_models.csv',models);f=save('departure_features.csv',features);d=save('departure_decisions.csv',decisions)
    save('background_holdout.csv',heldout);save('background_epoch_curves.csv',epochs)
    save('departure_action_counts.csv',d.groupby(['mode','site','zone','action']).size().reset_index(name='windows'))
    sensitivity=[]
    for thr in [.25,.30,.35]:
        for (site,zone,date),group in f[f['mode'].eq('prefix')].groupby(['site','zone','date']):
            decision=joint(group.to_dict('records'),thr);sensitivity.append(dict(site=site,zone=zone,date=date,threshold=thr,action=decision['action']))
    save('departure_threshold_sensitivity.csv',sensitivity)
    runs=[]
    for (site,zone),group in d[d['mode'].eq('prefix')].groupby(['site','zone']):
        groups=[]
        for date in group[group.action.eq('优先复查')].sort_values('date').date:
            if not groups or pd.Timestamp(date)!=pd.Timestamp(groups[-1][-1])+pd.DateOffset(months=1):groups.append([])
            groups[-1].append(date)
        for a in groups:runs.append(dict(site=site,zone=zone,start=a[0],end=a[-1],months=len(a)))
    save('departure_review_periods.csv',runs)
    print(d[d['mode'].eq('prefix')].groupby(['site','zone','action']).size().to_string(),flush=True)

if __name__=='__main__':main()
