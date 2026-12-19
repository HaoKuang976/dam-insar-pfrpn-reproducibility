from common import BASE, CACHE, DATA, SITES, REFERENCES, score_dates, save
from background import design, fit_background, departure, causal_median
from analysis import load_cube,regional_series,joint
import pandas as pd
import numpy as np

PERIODS={'A':('2020-01-01','2021-12-31'),'B':('2020-07-01','2021-12-31'),'C':('2021-07-01','2022-12-31')}
TRACKS=['asc','desc']

def compare():
    fits=[];actions=[];prediction=[]
    for site in SITES:
        for label,(first,last) in PERIODS.items():
            models={}
            for track in TRACKS:
                cube,dates,g,_=load_cube(site,track,last)
                assert dates.max()<=pd.Timestamp(last)
                cube[dates<pd.Timestamp(first)]=np.nan
                for ref in REFERENCES:
                    m=fit_background(cube,dates,g,'core',ref,fit_end=last)
                    assert m is not None and m['n']>=24 and m['span_days']>=365
                    models[track,ref]=m
                    fits.append(dict(site=site,track=track,ref=ref,model=label,start=first,end=last,n=m['n'],days=m['span_days'],scale=m['scale'],slope=m['training_rate']))
            for date in score_dates(site):
                if date<=last:continue
                rows=[];end=pd.Timestamp(date)
                for track in TRACKS:
                    cube,dates,g,_=load_cube(site,track,date)
                    assert dates.max()<=end
                    raw=regional_series(cube,dates,g,'core')[0]
                    use=np.flatnonzero((dates>pd.Timestamp(last)) & ((end-dates).days<=60) & np.isfinite(raw))
                    if len(use):
                        j=use[-1];y=causal_median(raw)[j]
                        yhat=(design(dates[[j]])@models[track,'all']['coef'])[0]
                        prediction.append(dict(site=site,track=track,date=date,acquisition=str(dates[j].date()),model=label,observed=y,forecast=yhat,error=abs(y-yhat)))
                    for ref in REFERENCES:
                        rows.append(departure(cube,dates,g,'core',date,ref,models[track,ref]))
                for reset in [False,True]:
                    if reset:
                        rows=[]
                        for track in TRACKS:
                            cube,dates,g,_=load_cube(site,track,date)
                            cube[dates<=pd.Timestamp(last)]=np.nan
                            for ref in REFERENCES:
                                rows.append(departure(cube,dates,g,'core',date,ref,models[track,ref]))
                    actions.append(dict(site=site,model=label,date=date,reset=reset,**joint(rows)))
    fits=save('fits.csv',fits);a=save('baseline_decisions.csv',actions);p=save('predictions.csv',prediction)
    prior=pd.read_csv(next(BASE.glob('20_*.csv')))
    mapping={s:'Site '+str(i) for i,s in enumerate(SITES,1)}
    for model,col in [('A','action'),('B','short')]:
        sub=a[(a.model==model)&~a.reset].copy();sub.site=sub.site.map(mapping)
        z=sub.merge(prior[['site','date',col]].rename(columns={col:'published'}),on=['site','date'],validate='1:1')
        assert len(z)==72 and (z.action.eq('优先复查')==z.published.eq('Priority')).all()
    summary=[]
    for start,configs in [('2022-07-01','AB'),('2023-07-01','ABC')]:
        for reset in [False,True]:
            for label in configs:
                part=a[(a.model==label)&(a.reset==reset)&(a.date>=start)]
                assert part.support.min()==1
                chosen=part[part.action=='优先复查'];current=set(zip(chosen.site,chosen.date))
                if label=='A':base=current
                sel=p[(p.model==label)&(p.date>=start)].drop_duplicates(['site','track','acquisition'])
                if label=='A':keys=list(zip(sel.site,sel.track,sel.date,sel.acquisition))
                assert list(zip(sel.site,sel.track,sel.date,sel.acquisition))==keys
                summary.append(dict(start=start,reset=reset,model=label,n=len(part),priority=len(current),intersection=len(base&current),union=len(base|current),jaccard=len(base&current)/len(base|current) if base|current else np.nan,added=len(current-base),lost=len(base-current),scale=fits[(fits.model==label)&(fits.ref=='all')].scale.median(),n_mae=len(sel),mae_continuous=sel.error.mean()))
    print(save('common_period.csv',summary).to_string(index=False))
    print(fits.groupby('model').agg({'days':['min','max'],'n':['min','max'],'scale':['min','max']}))
if __name__=='__main__':compare()
