"""Check the numbered CSV tables in an external reproduction archive."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path, help="Directory containing the numbered CSV tables")
folder = parser.parse_args().archive
if not (folder / "10_review_decisions.csv").is_file():
    parser.error("archive must contain the numbered reference tables at its root")
if not __debug__:
    raise RuntimeError("Run without -O so assertions remain active.")

def load(number):
    return pd.read_csv(next(folder.glob(f'{number:02}_*.csv')))

series=load(3)
assert (series.acquisition>'2021-12-31').all()
assert (series.acquisition<=series.cutoff).all()
assert (pd.to_datetime(series.cutoff)-pd.to_datetime(series.acquisition)).dt.days.max()<=60
assert not series.duplicated(['site','track','zone','acquisition']).any()
core=series[series.zone=='core'].copy()
assert len(core)==140
for term in ['trend','annual']:
    core[term]=(core.observed_mm-core[term+'_mm']).abs()
means=core.groupby(['site','track'])[['trend','annual']].mean().sort_index()
assert np.allclose(means,load(4).set_index(['site','track']).sort_index()[['trend','annual']])
print('Paired MAE, mm\n',means.round(3))

monthly=load(10);five=monthly[monthly.zone.isin(['core','north','east','south','west'])]
assert len(five)==360 and (five.action!=five.post_action).sum()==64
scores=five[['all_score','north_score','south_score']]
lo=scores.min(axis=1);hi=scores.max(axis=1)
actions=np.select([five.support.eq(0),lo.ge(.30),hi.ge(.30)|(hi-lo).gt(.15)],['Add data','Priority','Check reference'],default='Routine')
assert np.array_equal(actions,five.action)
assert ((five.action=='Priority')&(five.spread>.15)).sum()==44
print('Five zones\n',five.action.value_counts())

features=load(6)
assert len(features)==72*3*2
features['u1']=1/(1+np.exp(-1.2*(features.level_z-2)))
features['u2']=1/(1+np.exp(-1.2*(features.drift_z-2)))
# Four equally weighted inputs. Calculate the product directly, without the layered graph.
features['p']=(1-features.u1**2)*(1-features.u2**2)
features['q']=(1-features.u1)*(1-features.u2)
feature_product=features.groupby(['site','date','reference'])[['p','q']].prod()
flat=1-feature_product.p**.25-feature_product.q**.5
net=load(15).set_index(['site','date','ref']).sort_index()
assert np.allclose(flat.values,net.network.values,rtol=0,atol=1e-7)
assert np.allclose(net.network,net.duplicate,rtol=0,atol=1e-10)

months=load(20)
assert len(months)==72
assert np.allclose(months.both/months.either,months.jaccard)
assert np.array_equal(months.action.eq('Priority'),months[['all_score','north_score','south_score']].min(axis=1)>=.30)
priority=months[months.action=='Priority']
assert len(priority)==13 and priority.sensitive.sum()==8
assert (priority.asc_min>=.30).all() and (priority.desc_min<.30).all()
s2=priority[priority.site=='Site 2']
assert len(s2)==10 and (s2.both==1).all() and (s2.either==18).all()
alt=['trend','short','dry','common','common_dry']
repeat=priority[priority[alt].eq('Priority').all(axis=1)]
assert repeat.date.tolist()==['2022-10-01','2022-11-01'] and repeat.site.eq('Site 3').all()
print('Retained across five alternatives\n',repeat[['site','date','both','spread']])
print('Changes by setting\n',months[alt].ne(months.action,axis=0).sum())
assert load(12).groupby('min_fraction').changed.sum().tolist()==[0,0,39]
water=load(9)
assert (water.n==water.no_data+water.land+water.water).all()
subset=water[(water.site=='Site 3')&(water.subset=='shared_wc80')]
assert len(subset)==24 and subset.water.sum()==183 and subset.land.sum()==16

synthetic=load(17)
keys=['site','amplitude','onset','date']
matched=synthetic[synthetic.scenario=='target_step'].merge(synthetic[synthetic.scenario=='all_reference_step'],on=keys,validate='1:1')
assert len(matched)==228 and matched.score_x.eq(matched.score_y).all()
for limit in [10,12]:
    frame=synthetic[synthetic.lag<=limit].copy()
    frame['hit']=(frame.gain>=.10)&(frame.support==1)
    groups=frame.groupby(['scenario','amplitude','site','onset'])
    assert groups.ngroups==108
    if limit==10:assert (groups.size()==11).all()
    counts=groups.hit.any().groupby(level=[0,1]).sum()
    assert counts['target_step',20]==9 and counts['target_ramp',20]==8
    print('Last lag',limit,'target step/ramp at 20 mm',counts['target_step',20],counts['target_ramp',20])
calendar = pd.date_range('2022-01-01', '2023-12-01', freq='MS').strftime('%Y-%m-%d')
sites = ['Site 1', 'Site 2', 'Site 3']
expected = pd.MultiIndex.from_product([sites, calendar], names=['site', 'date'])
paired = load(21).set_index(['site', 'date']).sort_index()
assert paired.index.equals(expected)
assert months.set_index(['site', 'date']).sort_index().index.equals(expected)
assert len(monthly) == 408 and len(synthetic) == 1368
zones = ['core', 'north', 'east', 'south', 'west']
wide = five.pivot(index=['site', 'date'], columns='zone', values='action')[zones]
assert wide.equals(paired[zones])
priority = wide.eq('Priority')
count = priority[zones[1:]].sum(axis=1)
assert count.eq(paired.adjacent_count).all()
assert wide.ne('Add data').all(axis=1).eq(paired.all_supported).all()
assert paired.all_supported.sum() == 38
only_adjacent = ~priority.core & count.gt(0)
assert only_adjacent.sum() == 27 and (only_adjacent & paired.all_supported).sum() == 19
assert wide.core[only_adjacent].eq('Check reference').all()
assert priority.core.sum() == 13 and (priority.core & count.gt(0)).sum() == 11
assert (priority.core & ~priority.core.groupby(level='site').shift(fill_value=False)).sum() == 4
assert np.isclose((paired.core_score - paired.post_score).abs().median(), .0918549385)
assert paired.loc[('Site 1','2023-12-01'), zones].tolist() == ['Check reference','Add data','Priority','Check reference','Priority']
for threshold, counts in [(.25,[13,52,7]), (.30,[13,51,8]), (.35,[12,52,8])]:
    main = five[five.zone=='core']
    assert main.support.eq(1).all()
    selected = main.min_score.ge(threshold)
    review = ~selected & (main.max_score.ge(threshold) | main.spread.gt(.15))
    assert [selected.sum(),review.sum(),(~(selected|review)).sum()] == counts
keys = ['site','date','track','reference']
observations = load(22)
assert len(observations) == 432
joined = observations.merge(features, on=keys, validate='1:1', suffixes=('', '_feature'))
assert len(joined) == 432 and joined.support.eq(1).all()
for field in ['n','span_days','latest_age_days','max_gap_days']:
    assert joined[field].eq(joined[field+'_feature']).all()
for row in observations.itertuples():
    dates = pd.to_datetime(row.valid_dates.split('|'))
    end = pd.Timestamp(row.date)
    assert row.first == str(dates.min().date()) and row.last == str(dates.max().date())
    assert dates.is_unique and dates.is_monotonic_increasing
    assert dates[0] >= end - pd.DateOffset(months=6)
    assert dates[-1] <= pd.Timestamp(row.latest_input) <= end
    assert len(dates) == row.n >= 8
    assert (dates[-1]-dates[0]).days == row.span_days >= 90
    assert (end-dates[-1]).days == row.latest_age_days <= 60
    assert (dates[1:]-dates[:-1]).days.max() == row.max_gap_days <= 90
print('72 site-months, 360 region-months, 432 core feature records. Summary checks passed.')

# Reconstruct overlap from the cell counts in each cutoff-specific inversion.
cell = load(24)
index = ['site','date','row_offset','column_offset']
assert len(cell)==72*2*49 and not cell.duplicated(index+['track']).any()
assert cell.valid_epochs.between(0,cell.epochs).all()
assert cell.groupby(['site','date','track']).size().eq(49).all()
cell['repeated'] = 2*cell.valid_epochs >= cell.epochs
mask = cell.pivot(index=index,columns='track',values='repeated')
assert mask.notna().all().all()
mask['both'] = mask.asc & mask.desc
mask['either'] = mask.asc | mask.desc
counts = mask.groupby(['site','date'])[['asc','desc','both','either']].sum()
expected = load(20).set_index(['site','date']).sort_index()
assert np.array_equal(counts.values,expected[['asc_centres','desc_centres','both','either']].values)
inside = cell[cell.inside_mapped_dam==1]
assert len(inside)==24*2*12 and inside.site.eq('Site 3').all()
assert inside.valid_epochs.eq(0).all()
dagu = load(10).query("site=='Site 3'").pivot(index='date',columns='zone',values='action')
assert dagu.mapped_dam.eq('Add data').all() and dagu.core.eq(dagu.outside_mapped).all()
patterns=load(21)
assert patterns.pattern.ne('None selected').sum()==40
adjacent=patterns[patterns.pattern=='Adjacent only']
assert adjacent.groupby('site').size().tolist()==[5,7,15]
assert adjacent.core.eq('Check reference').all() and adjacent.all_supported.sum()==19
# Equal review quotas at Zangmu. Rank by the lowest value across references.
zangmu=load(15).query("site=='Site 2'").groupby('date')[['network','drift','level']].min()
ranks=zangmu.drift.rank(ascending=False,method='first')
assert ranks.loc['2022-07-01']==8 and ranks.loc['2022-12-01']==13
assert set(zangmu.index[(ranks<=10) != (zangmu.network>=.30)])=={'2022-07-01','2022-12-01'}
assert np.allclose(zangmu.loc[['2022-07-01','2022-12-01'],'network'],[.234,.406],atol=.0005)
offsets=load(6).query("site=='Site 2' and track=='asc' and reference=='all'").set_index('date')
assert np.allclose(offsets.loc[['2022-07-01','2022-12-01'],'level_z'],[1.52,4.86],atol=.005)
print('All 72 overlap ratios, 48 Dagu track windows, zone comparisons and equal-quota rankings verified.')

# Link each priority cutoff to the last contributing acquisition, not the last network edge.
priority = load(20).query("action == 'Priority'")[['site','date']]
selected = load(22).merge(priority, on=['site','date'], validate='many_to_one')
assert selected.groupby(['site','date']).size().eq(6).all()
assert not selected.duplicated(['site','date','track','reference']).any()
assert pd.to_datetime(selected.date).dt.day.eq(1).all()
selected['latest_valid'] = pd.to_datetime(selected.valid_dates.str.split('|',regex=False).map(max))
selected['days_before'] = (pd.to_datetime(selected.date) - selected.latest_valid).dt.days
lags = selected.groupby(['site','date']).days_before.min()
assert len(lags)==13 and lags.between(3,5).sum()==10 and lags.eq(0).sum()==3
example = selected.query("site == 'Site 3' and date == '2022-10-01'")
for track, n, first, last in [('asc',15,'2022-04-12','2022-09-27'),('desc',13,'2022-04-07','2022-09-10')]:
    rows = example[example.track == track]
    assert len(rows)==3 and rows.n.eq(n).all() and rows['first'].eq(first).all() and rows['last'].eq(last).all()
print('Latest valid acquisitions for 13 priority core cutoffs, lag in days:',lags.value_counts().sort_index().to_dict())

# Expand the interval list independently and match it to every monthly decision.
monthly = load(10)
monthly = monthly[monthly.zone.isin(['core','north','east','south','west'])]
assert len(monthly)==360 and not monthly.duplicated(['site','zone','date']).any()
assert monthly.action.value_counts().to_dict()=={'Priority':107,'Check reference':176,'Routine':43,'Add data':34}
assert monthly.query("action == 'Add data'").groupby(['site','zone']).size().to_dict()=={('Site 1','north'):24,('Site 2','north'):10}
priority = monthly[monthly.action.eq('Priority')]
assert len(priority[['site','date']].drop_duplicates())==40
assert priority.groupby(['site','date']).size().gt(1).sum()==32
intervals = load(25)
assert len(intervals)==20 and intervals.groupby('site').size().tolist()==[4,6,10]
assert intervals.zone.eq('core').sum()==4 and intervals.sensitive_months.sum()==44
keys = ['site','zone','date']
expected = set(priority[keys].itertuples(index=False,name=None))
expanded = []
for row in intervals.itertuples():
    first, last = pd.Timestamp(row.first_cutoff), pd.Timestamp(row.last_cutoff)
    assert first-pd.DateOffset(months=6)==pd.Timestamp(row.window_start)
    assert last==pd.Timestamp(row.window_end)
    assert (row.site,row.zone,(first-pd.DateOffset(months=1)).date().isoformat()) not in expected
    cutoffs = pd.date_range(first,last,freq='MS').strftime('%Y-%m-%d')
    assert len(cutoffs)==row.priority_months
    group = priority[(priority.site==row.site) & (priority.zone==row.zone) & priority.date.isin(cutoffs)]
    assert group.spread.gt(.15).sum()==row.sensitive_months
    expanded.extend((row.site,row.zone,date) for date in cutoffs)
assert len(expanded)==107 and set(expanded)==expected
print('20 site-specific zone intervals recover all 107 priority zone-months across 40 site-months.')

# Source inventory and a direct aggregation of all supported zone-months.
inv=load(26)
assert len(inv)==1185 and inv.product_id.nunique()==790
assert len(inv[['earlier','later']].drop_duplicates())==790
assert set(inv.query('site=="Dagu"').product_id)==set(inv.query('site=="Zangmu"').product_id)
z=load(27)
assert len(z)==2160 and not z.duplicated(keys+['track','reference']).any()
adequate=(z.baseline_fit==1)&(z.n>=8)&(z.span_days>=90)&(z.latest_age_days<=60)&(z.max_gap_days<=90)
assert (adequate==z.support).all()
five=monthly.set_index(keys).sort_index()
assert z.groupby(keys).support.min().eq(five.support).all()
assert z.query('site=="Site 1" and zone=="north" and track=="asc"').baseline_epochs.eq(18).all()
assert z.query('site=="Site 2" and zone=="north" and support==0').date.nunique()==10
v=z[z.support==1].copy()
a,b=[1/(1+np.exp(-1.2*(v[k]-2))) for k in ['level_z','drift_z']]
v['p']=(1-a*a)*(1-b*b)
v['q']=(1-a)*(1-b)
terms=v.groupby(keys+['reference'])[['p','q']].prod()
reconstructed=(1-terms.p**.25-terms.q**.5).unstack('reference')
valid=five.query('support==1')
for ref in ['all','north','south']:
    assert np.allclose(reconstructed.loc[valid.index,ref],valid[ref+'_score'],atol=1e-7,rtol=0)
reset=load(28).set_index(keys).sort_index()
assert len(reset)==270 and reset.original.eq(five.loc[reset.index,'action']).all()
assert five.loc[five.index.get_level_values('date')<'2022-07-01','action'].ne('Priority').all()
low=reset[['full','north','south']].min(axis=1)
high=reset[['full','north','south']].max(axis=1)
labels=np.select([reset.support.eq(0),low.ge(.30),high.ge(.30)|(high-low).gt(.15)],['Add data','Priority','Check reference'],default='Routine')
assert np.array_equal(reset.reset,labels)
assert reset.reset.eq('Priority').sum()==107 and reset.original.eq('Priority').equals(reset.reset.eq('Priority'))
assert reset[reset.original!=reset.reset].index.tolist()==[('Site 1','core','2022-07-01'),('Site 2','core','2022-07-01')]
print('Inventory, support, all supported scores and 270 smoothing checks verified.')
for trial in load(19).itertuples():
 frame=load(17);frame=frame[(frame.support==1)&(frame.lag<=trial.last_lag)]
 if trial.exclude_common:frame=frame[frame.scenario!='all_reference_step']
 maxs=frame.groupby(['site','scenario','amplitude','onset']).gain.max().reset_index();train=maxs[maxs.site!=trial.site];test=maxs[maxs.site==trial.site];assert len(train)==trial.train and len(test)==trial.test
 def ba(g,t):
  pos=g.scenario.isin(['target_step','target_ramp']);return (g[pos].gain.ge(t).mean()+g[~pos].gain.lt(t).mean())/2
 cutoff=max([.05,.1,.15,.2,.25,.30],key=lambda t:(ba(train,t),-abs(t-.1),-t));assert abs(ba(test,cutoff)-trial.ba)<1e-8 and abs(cutoff-trial.threshold)<1e-8,(cutoff,trial)
print('all nested threshold tests verified')
