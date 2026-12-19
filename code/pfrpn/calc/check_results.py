from audit import read,results
import numpy as np
import pandas as pd
from common import CACHE,SITES
from analysis import load_cube

a=results('baseline_decisions')
for r in results('common_period').itertuples():
    part=a[(a.date>=r.start)&(a.reset==r.reset)]
    def selected(model):
        df=part[(part.model==model)&(part.action=='优先复查')]
        return set(zip(df.site,df.date))
    b=selected('A');c=selected(r.model)
    assert (len(c),len(b&c),len(b|c))==(r.priority,r.intersection,r.union)
    p=results('predictions');p=p[(p.model==r.model)&(p.date>=r.start)].drop_duplicates(['site','track','acquisition'])
    assert len(p)==r.n_mae and np.isclose(abs(p.observed-p.forecast).mean(),r.mae_continuous)
assert len(results('error_cases'))==51
for r in results('method_performance').itertuples():
    cases=results('classified');cases=cases[(cases.method==r.method)&(cases.site==r.site)&(cases.exclude==r.exclude)]
    assert all((cases.outcome==label).sum()==getattr(r,label.lower()) for label in ['TP','FN','TN','FP'])
    assert np.isclose((r.tp/(r.tp+r.fn)+r.tn/(r.tn+r.fp))/2,r.ba)
    assert np.isclose(cases.loc[cases.outcome=='TP','delay'].median(),r.lag)
observed=read(24)
for i,site in enumerate(SITES,1):
    for (date,t),part in observed[observed.site==f'Site {i}'].groupby(['date','track']):
        cube,dt,g,_=load_cube(site,t,date)
        mask=(dt>=pd.Timestamp(date)-pd.DateOffset(months=6))&(dt<=pd.Timestamp(date))
        v=np.isfinite(cube[mask]).sum(0)
        assert (part.epochs==mask.sum()).all()
        assert np.array_equal(v[31+part.row_offset.to_numpy(),31+part.column_offset.to_numpy()],part.valid_epochs)
print('Common-period metrics, matched sampling, errors and classification checks passed.')
