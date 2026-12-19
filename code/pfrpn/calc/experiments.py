"""Declared synthetic interventions, graph ablation and support sensitivity.

Interventions are explicitly synthetic. Edge-consistent interventions are
validated on original pixel networks before applying their equivariant node
representation to the cached cutoff-specific solutions.
"""
from concurrent.futures import ProcessPoolExecutor,as_completed
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from common import ROOT,BASE,DATA,CACHE,SITES,REFERENCES,PARAMS,score_dates,save,write_json,pf_mean,pf_score,orbit_truth,unique_evidence
from analysis import load_cube,feature,joint
from inversion import load,invert
from background import model_bank,departure

def scale(a,lam):
    u,v=a;pi=np.sqrt(max(0,1-u*u-v*v));b=np.array([u*lam,min(1,v+(1-lam)*pi/2)])
    if np.sum(b*b)>1:b/=np.linalg.norm(b)
    return tuple(b)
def merge(items):return np.sqrt(1-np.prod([1-u*u for u,v in items])),np.prod([v for u,v in items])
def repeated_path_truth(rate,jump):
    from common import encode,logistic
    a=encode(logistic(abs(rate),3,.35));b=encode(logistic(jump,2,.6))
    p6=scale(pf_mean([a,b]),.9)
    p7=merge([scale(a,.8),scale(b,.75)])
    return merge([scale(pf_mean([p6,p7]),.92),scale(p6,.65)])

def graph_ablation():
    f=pd.read_csv(DATA/'regional_features.csv');f=f[f['mode'].eq('prefix')&f.reference.eq('all')]
    output=[]
    for (site,zone,date),group in f.groupby(['site','zone','date']):
        rows=group[np.isfinite(group.score)]
        if len(rows)!=2:continue
        a=pf_score(pf_mean([orbit_truth(r.rate,r.jump) for r in rows.itertuples()]))
        b=pf_score(pf_mean([repeated_path_truth(r.rate,r.jump) for r in rows.itertuples()]))
        pairs=[orbit_truth(r.rate,r.jump) for r in rows.itertuples()]
        # Explicit source-key duplicates are removed in the proposed graph.
        unique=unique_evidence([('asc',pairs[0]),('desc',pairs[1]),('asc',pairs[0])])
        assert abs(a-pf_score(pf_mean(unique)))<1e-12
        unguarded=pf_score(merge([pf_mean(pairs),pf_mean(pairs)]))
        output.append(dict(site=site,zone=zone,date=date,unique_score=a,repeated_path_score=b,
                           linear=float(rows.linear.mean()),source_duplicate_difference=0.,unguarded_duplicate_score=unguarded))
    frame=save('graph_ablation.csv',output)
    records=[]
    for site,group in frame[frame.zone.eq('core')].groupby('site'):
        quota=int((group.unique_score>=.3).sum())
        def top(col):return set(group.sort_values([col,'date'],ascending=[False,True]).head(quota).date)
        records.append(dict(site=site,windows=len(group),quota=quota,overlap_linear=len(top('unique_score')&top('linear')),
                            overlap_repeated=len(top('unique_score')&top('repeated_path_score')),
                            median_repeated_minus_unique=float(np.median(group.repeated_path_score-group.unique_score)),
                            median_unguarded_duplicate_gain=float(np.median(group.unguarded_duplicate_score-group.unique_score))))
    save('graph_quota_comparison.csv',records)

def edge_validation():
    output=[]
    for site in SITES:
        for track in ['asc','desc']:
            src,files,stems,times,i,j,coh,y,aff,crs=load(site,track)
            cube,dt,g,rms=load_cube(site,track,'full');cy,cx=y.shape[1]//2,y.shape[2]//2
            count=0
            for r,c in zip(*np.where(g['core'])):
                base=invert(y[:,r,c],coh[:,r,c],i,j,len(times))
                if base is None:continue
                nodes,sol,error=base
                dates=pd.DatetimeIndex([pd.Timestamp(t[:8]) for t in times])
                for kind in ['step','ramp','spike']:
                    if kind=='step':signal=-.020*(dates>=pd.Timestamp('2022-01-01')).astype(float)
                    elif kind=='ramp':signal=-.020*np.clip((dates-pd.Timestamp('2022-01-01')).days.to_numpy()/365.25,0,1)
                    else:signal=-.020*(np.arange(len(times))==int(len(times)*.6))
                    injected=invert(y[:,r,c]+signal[j]-signal[i],coh[:,r,c],i,j,len(times))
                    assert injected is not None
                    nd,sn,_=injected;assert np.array_equal(nd,nodes)
                    diff=float(np.max(abs(sn-sol-(signal[nodes]-signal[0])))*1000)
                    assert diff<1e-5,(site,track,kind,diff)
                    output.append(dict(site=site,track=track,row=int(r),col=int(c),kind=kind,max_equivariance_error_mm=diff))
                count+=1
                if count==3:break
    save('edge_consistency_validation.csv',output)

def simulation_site(site,background=False):
    packed={d:{t:load_cube(site,t,d) for t in ['asc','desc']} for d in score_dates(site) if not background or d>='2022-01-01'}
    bank=model_bank(site) if background else None
    results=[];detail=[]
    onsets=['2022-01-01','2022-07-01','2023-01-01'] if background else ['2021-07-01','2022-01-01','2022-07-01']
    scenarios=['target_step','target_ramp','north_reference_step','all_reference_step','target_spike','target_gap','sampling_change']
    base={}
    for date,tracks in packed.items():
        rows=[]
        for track,(cube,dt,g,rms) in tracks.items():
            for ref in REFERENCES:
                f=departure(cube,dt,g,'core',date,ref,bank[(track,'core',ref)]) if background else feature(cube,dt,g,'core',date,ref,spatial_check=False)
                f.update(track=track,reference=ref);rows.append(f)
        base[date]=joint(rows)
    for onset in onsets:
        for amplitude in [5,20]:
            for kind in scenarios:
                if kind in ['target_gap','sampling_change'] and amplitude==20:continue
                recorded_amplitude=0 if kind in ['target_gap','sampling_change'] else amplitude
                observed=[]
                for date,tracks in packed.items():
                    lag=(pd.Timestamp(date).year-pd.Timestamp(onset).year)*12+pd.Timestamp(date).month-pd.Timestamp(onset).month
                    if not 0<=lag<=12:continue
                    rows=[]
                    for track,(original,dt,g,rms) in tracks.items():
                        cube=original.copy();after=dt>=pd.Timestamp(onset)
                        mask=g['core'];reference=g['reference']
                        if kind=='target_step':cube[:,mask]-=after[:,None]*amplitude
                        elif kind=='target_ramp':
                            signal=amplitude*np.clip((dt-pd.Timestamp(onset)).days.to_numpy()/365.25,0,1)
                            cube[:,mask]-=signal[:,None]
                        elif kind=='all_reference_step':cube[:,reference]+=after[:,None]*amplitude
                        elif kind=='north_reference_step':
                            north=reference&(np.indices(reference.shape)[0]<reference.shape[0]//2)
                            cube[:,north]+=after[:,None]*amplitude
                        elif kind=='target_spike':
                            indices=np.flatnonzero(after)
                            if len(indices):cube[indices[0],mask]-=amplitude
                        elif kind=='target_gap':
                            missing=after&(dt<pd.Timestamp(onset)+pd.Timedelta(days=120));cube[:,mask]=np.where(missing[:,None],np.nan,cube[:,mask])
                        elif kind=='sampling_change':
                            left=mask&(np.indices(mask.shape)[1]<=mask.shape[1]//2)
                            cube[:,left]=np.where(after[:,None],np.nan,cube[:,left])
                        for ref in REFERENCES:
                            f=departure(cube,dt,g,'core',date,ref,bank[(track,'core',ref)]) if background else feature(cube,dt,g,'core',date,ref,spatial_check=False)
                            f.update(track=track,reference=ref);rows.append(f)
                    decision=joint(rows);gain=decision['score']-base[date]['score']
                    observed.append(dict(lag=lag,gain=gain,score=decision['score'],support=decision['support'],action=decision['action'],base_score=base[date]['score']))
                    detail.append(dict(site=site,onset=onset,amplitude=recorded_amplitude,scenario=kind,date=date,**observed[-1]))
                gains=[x['gain'] for x in observed if np.isfinite(x['gain'])]
                results.append(dict(site=site,onset=onset,amplitude=recorded_amplitude,scenario=kind,
                     peak_gain=max(gains) if gains else np.nan,
                     reached_gain_010=int(any(x['gain']>=.10 for x in observed)),
                     first_gain_lag=next((x['lag'] for x in observed if x['gain']>=.10),np.nan),
                     supported_gain_010=int(any(x['gain']>=.10 and x['support'] for x in observed)),
                     reference_check_months=sum(x['action']=='复核参考' for x in observed),
                     insufficient_months=sum(not x['support'] for x in observed),
                     review_months=sum(x['action']=='优先复查' for x in observed),evaluated_months=len(observed)))
    return results,detail

def sensitivity():
    f=pd.read_csv(DATA/'regional_features.csv');f=f[f['mode'].eq('prefix')]
    rows=[]
    for threshold in [.25,.30,.35]:
        for (site,zone,date),group in f.groupby(['site','zone','date']):
            decision=joint(group.to_dict('records'),threshold)
            rows.append(dict(site=site,zone=zone,date=date,threshold=threshold,action=decision['action']))
    save('threshold_sensitivity.csv',rows)
    # A separate subset isolates spatial-coverage requirements without refitting thresholds.
    output=[]
    for site in SITES:
        for date in score_dates(site):
            for fraction in [.05,.10,.20]:
                rows=[]
                for track in ['asc','desc']:
                    cube,dt,g,rms=load_cube(site,track,date)
                    for ref in REFERENCES:
                        row=feature(cube,dt,g,'core',date,ref,min_fraction=fraction,spatial_check=False)
                        row.update(track=track,reference=ref);rows.append(row)
                d=joint(rows);output.append(dict(site=site,date=date,min_fraction=fraction,**d))
    save('coverage_sensitivity.csv',output)

def main():
    print('Graph ablation',flush=True);graph_ablation()
    print('Actual pixel edge validation',flush=True);edge_validation()
    rows=[];detail=[]
    with ProcessPoolExecutor(3) as pool:
        for f in as_completed([pool.submit(simulation_site,s) for s in SITES]):
            a,b=f.result();rows.extend(a);detail.extend(b);print('Synthetic cases complete',len(rows),flush=True)
    save('synthetic_scenarios.csv',rows);frame=save('synthetic_months.csv',detail)
    a=frame[frame.scenario.eq('target_step')].merge(frame[frame.scenario.eq('all_reference_step')],on=['site','onset','amplitude','date'],suffixes=('_target','_reference'))
    difference=float(np.nanmax(abs(a.score_target-a.score_reference)))
    assert difference<1e-5
    write_json(DATA/'gauge_equivalence.json',dict(paired_windows=len(a),max_score_difference=difference,meaning='Equal target displacement and opposite common reference displacement are not identifiable from relative observations alone.'))
    print('Sensitivity',flush=True);sensitivity()

def background_experiments():
    rows=[];detail=[]
    with ProcessPoolExecutor(3) as pool:
        for f in as_completed([pool.submit(simulation_site,s,True) for s in SITES]):
            a,b=f.result();rows.extend(a);detail.extend(b);print('Background synthetic cases complete',len(rows),flush=True)
    save('departure_synthetic_scenarios.csv',rows);frame=save('departure_synthetic_months.csv',detail)
    a=frame[frame.scenario.eq('target_step')].merge(frame[frame.scenario.eq('all_reference_step')],on=['site','onset','amplitude','date'],suffixes=('_target','_reference'))
    diff=float(np.nanmax(abs(a.score_target-a.score_reference)));assert diff<1e-5
    write_json(DATA/'departure_gauge_equivalence.json',dict(paired_windows=len(a),max_score_difference=diff))

def departure_ablation():
    from common import encode,logistic
    f=pd.read_csv(DATA/'departure_features.csv');f=f[f['mode'].eq('prefix')&f.reference.eq('all')]
    rows=[]
    for (site,zone,date),group in f.groupby(['site','zone','date']):
        g=group[np.isfinite(group.score)]
        if len(g)!=2:continue
        pairs=[];repeat=[]
        for r in g.itertuples():
            a=encode(logistic(r.level_z,2,1.2));b=encode(logistic(r.drift_z,2,1.2));p6=scale(pf_mean([a,b]),.9)
            p7=merge([scale(a,.8),scale(b,.75)]);repeat.append(merge([scale(pf_mean([p6,p7]),.92),scale(p6,.65)]))
            pairs.append(pf_mean([a,b]))
        score=pf_score(pf_mean(pairs));copied=unique_evidence([('asc',pairs[0]),('desc',pairs[1]),('asc',pairs[0])])
        assert abs(pf_score(pf_mean(copied))-score)<1e-12
        rows.append(dict(site=site,zone=zone,date=date,unique_score=score,repeated_path_score=pf_score(pf_mean(repeat)),
                         linear=float(g.linear.mean()),duplicate_score=pf_score(merge([pf_mean(pairs),pf_mean(pairs)]))))
    save('departure_graph_ablation.csv',rows)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--background',action='store_true');args=p.parse_args()
    if args.background:background_experiments();departure_ablation()
    else:main()
