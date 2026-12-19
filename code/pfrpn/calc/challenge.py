from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from common import BASE, DATA, SITES, REFERENCES, save,score_dates,logistic,encode,pf_score,pf_mean
from analysis import load_cube,joint
from background import model_bank,departure

METHODS=['offset','drift','mean','flat','net']
ID=['site','onset','scenario','amplitude']

def features(cubes,models,date):
    rows=[];x=[];detail={}
    for t,(cube,dt,g,_) in cubes.items():
        for ref in REFERENCES:
            f=departure(cube,dt,g,'core',date,ref,models[t,'core',ref]);rows.append(f)
            if ref=='all':
                for k in ('scale_mm','level_z','drift_z','n','rate'):
                    detail[t+'_'+k]=f[k]
                x.extend([logistic(f[k],2.,1.2) for k in ['level_z','drift_z']])
    dec=joint(rows)
    detail.update(support=dec['support'],net=dec['score'],action=dec['action'],north=dec['north_score'],south=dec['south_score'])
    if dec['support']:
        # Map arithmetic comparisons to the same [-1,1] range before computing gains.
        detail.update(offset=x[0]+x[2]-1,drift=x[1]+x[3]-1,mean=2*np.mean(x)-1,flat=pf_score(pf_mean([encode(v) for v in x])))
        assert abs(detail['flat']-detail['net'])<1e-12
    return detail

def perturb(data,onset,kind,amp):
    cube,dt,g,rms=data;cube=cube.copy();after=dt>=onset;core=g['core'];ref=g['reference']
    rows,cols=np.indices(core.shape)
    if kind=='target_step':cube[:,core]-=after[:,None]*amp
    elif kind=='target_ramp':cube[:,core]-=amp*np.clip((dt-onset).days.to_numpy()/365.25,0,1)[:,None]
    elif kind=='target_spike':
        if after.any():cube[np.flatnonzero(after)[0],core]-=amp
    elif kind=='target_gap':cube[(after&(dt<onset+pd.Timedelta(days=120)))[:,None,None]&core]=np.nan
    elif kind=='sampling_change':cube[after[:,None,None]&core&(cols<=core.shape[1]//2)]=np.nan
    elif kind=='north_reference_step':cube[:,ref&(rows<core.shape[0]//2)]+=after[:,None]*amp
    elif kind=='all_reference_step':cube[:,ref]+=after[:,None]*amp
    else:raise ValueError(kind)
    return cube,dt,g,rms

def simulate(site):
    models=model_bank(site);out=[]
    cases=[(k,m) for k in ['target_step','target_ramp','target_spike','all_reference_step','north_reference_step'] for m in [5,20]]
    cases.extend([('target_gap',0),('sampling_change',0)])
    cases.extend((k,m) for k in ['target_step','target_ramp'] for m in [10,15,30,40,50])
    for date in score_dates(site):
        if date<'2022-01-01':continue
        cubes={t:load_cube(site,t,date) for t in ['asc','desc']}
        base=features(cubes,models,date)
        for onset in ['2022-01-01','2022-07-01','2023-01-01']:
            start=pd.Timestamp(onset);end=pd.Timestamp(date)
            lag=(end.year-start.year)*12+end.month-start.month
            if not 0<=lag<=12:continue
            for kind,m in cases:
                changed={t:perturb(v,start,kind,m) for t,v in cubes.items()}
                test=features(changed,models,date)
                row=dict(site=site,onset=onset,scenario=kind,amplitude=m,date=date,lag=lag,**test)
                row.update({'base_'+k:v for k,v in base.items()})
                for method in METHODS:
                    row['gain_'+method]=test[method]-base[method] if test['support'] else np.nan
                out.append(row)
    return out

def metrics(months):
    original=months[months.amplitude.isin([0,5,20])].copy()
    prior=pd.read_csv(next(BASE.glob('17_*csv')));prior.site=prior.site.replace({f'Site {i}':s for i,s in enumerate(SITES,1)})
    comp=original.merge(prior[ID+['date','gain','support']],on=ID+['date'],validate='1:1',suffixes=('','_old'))
    assert len(comp)==1368 and (comp.support==comp.support_old).all()
    supported=comp[comp.support==1];assert np.allclose(supported.gain_net,supported.gain,atol=1e-7)
    out=[];detail=[]
    for method in METHODS:
        col='gain_'+method
        for exclude in [False,True]:
            df=original[original.scenario!='all_reference_step'] if exclude else original
            peaks=df.groupby(ID)[col].max().reset_index();assert peaks[col].notna().all()
            peaks['positive']=peaks.scenario.isin(['target_step','target_ramp'])
            for site in SITES:
                train=peaks[peaks.site!=site];test=peaks[peaks.site==site].copy()
                def objective(t):
                    hit=train[col]>=t;pos=train.positive
                    return (sum(hit&pos)*sum(~pos)+sum(~hit&~pos)*sum(pos),-round(abs(t-.10),3),-t)
                cutoff=max([.05,.10,.15,.20,.25,.30],key=objective)
                hit=test[col]>=cutoff;pos=test.positive
                first=df[(df.site==site)&(df[col]>=cutoff)].groupby(ID).lag.min().rename('delay')
                test['outcome']=np.select([hit&pos,~hit&pos,hit&~pos],['TP','FN','FP'],default='TN')
                test=test.join(first,on=ID);test['cutoff']=cutoff;test['method']=method;test['exclude']=exclude
                detail.append(test.rename(columns={col:'peak'}))
                out.append(dict(method=method,exclude=exclude,site=site,cutoff=cutoff,tp=sum(hit&pos),tn=sum(~hit&~pos),fn=sum(~hit&pos),fp=sum(hit&~pos),ba=(hit[pos].mean()+(~hit[~pos]).mean())/2,lag=test.loc[test.outcome=='TP','delay'].median()))
    perf=save('method_performance.csv',out);print(perf[~perf.exclude].to_string(index=False))
    details=save('classified.csv',pd.concat(detail));net=details[(details.method=='net')&~details.exclude]
    paired=original.merge(net[ID+['outcome','cutoff','peak','delay']],on=ID)
    problems=paired[paired.outcome.isin(['FP','FN'])]
    summary=problems.groupby(ID).agg(missing=('support',lambda v:(v==0).sum()),limited=('base_net',lambda v:(v>.9).sum()),negative=('gain_net',lambda v:(v<0).sum()),min_background=('base_net','min'),max_background=('base_net','max')).reset_index()
    at_peak=problems.loc[problems.groupby(ID).gain_net.idxmax()].merge(summary,on=ID)
    save('error_cases.csv',at_peak)
    print(at_peak.groupby(['site','outcome','scenario','amplitude']).size())
    tests=months[months.scenario.isin(['target_step','target_ramp'])].copy()
    tests['hit']=tests.gain_net>=.10
    tests['delay']=tests.lag.where(tests.hit)
    tests['new']=(tests.action=='优先复查')&(tests.base_action!='优先复查')
    z=tests.groupby(ID).agg(hit=('hit','any'),delay=('delay','min'),new=('new','any')).reset_index()
    print(save('amplitudes.csv',z.groupby(['scenario','amplitude']).agg(n=('hit','size'),responses=('hit','sum'),median_delay=('delay','median'),new=('new','sum')).reset_index()).to_string(index=False))

if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        m=save('experiments.csv',[r for rows in pool.map(simulate,SITES) for r in rows])
    metrics(m)
