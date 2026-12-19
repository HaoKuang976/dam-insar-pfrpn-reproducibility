"""Recheck manuscript calculations from cutoff-specific grids and sampled ancillary data."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from analysis import load_cube, regional_series, joint, feature
from background import departure, fit_background, causal_median, design
from common import BASE, SITES, REFERENCES, encode, logistic, token_transition, pf_score, pf_mean, score_dates
from audit import read, results

TRACKS = ['asc', 'desc']
END = '2021-12-31'
LABELS = {'优先复查':'Priority', '常规跟踪':'Routine', '补充观测':'Add data', '复核参考':'Check reference'}


def check_land(site, label, training):
    core = training['asc'][2]['core']
    classes = np.load(BASE / 'inputs' / f'{site}_classes.npy')
    fractions = [np.isfinite(training[t][0][1:]).mean(axis=0) for t in TRACKS]
    for row in read(13).query('site == @label').itertuples():
        a, d = [core & (v >= row.fraction) for v in fractions]
        assert [a.sum(), d.sum(), (a & d).sum(), (a | d).sum()] == [row.asc, row.desc, row.both, row.either]
    a, d = [core & (v >= .5) for v in fractions]
    for row in read(1).query('site == @label').itertuples():
        cells = core & (classes == row.code) if row.code else core
        assert [cells.sum(), (cells & a).sum(), (cells & d).sum(), (cells & a & d).sum(), (cells & (a | d)).sum()] == [row.centres, row.asc, row.desc, row.both, row.either]
    common = a & d
    water = core & (classes == 80)
    masks = {'all':core, 'shared':common, 'shared_wc80':common & water, 'shared_other':common & ~water}
    tile = '90E_40N' if site == 'Pangduo' else '90E_30N'
    for row in read(9).query('site == @label').itertuples():
        file = BASE / 'inputs' / 'JRC' / f'{tile}_{row.month}.json'
        codes = np.array(json.loads(file.read_text())['values'][site])[masks[row.subset][core]]
        assert np.bincount(codes, minlength=3).tolist() == [row.no_data, row.land, row.water]
    empty = np.zeros_like(core)
    return {'main':empty, 'short':empty, 'trend':empty, 'common':core & ~common, 'dry':water, 'common_dry':(core & ~common) | water}


def check_decision(rows, expected):
    actual = joint(rows)
    assert LABELS[actual['action']] == expected.action
    for col in ['min_score','max_score','all_score','north_score','south_score']:
        assert np.isclose(actual[col], expected[col], rtol=0, atol=1e-8, equal_nan=True)


def run():
    alternatives = read(7).set_index(['site','date','config'])
    coverage = read(12).set_index(['site','date','min_fraction'])
    legacy = read(11).set_index(['site','date'])
    target = read(3).query('zone == "core"').set_index(['site','track','acquisition'])
    epochs = read(22).set_index(['site','date','track','reference'])
    seen = set()
    for index,site in enumerate(SITES, 1):
        label = f'Site {index}'
        training = {t:load_cube(site,t,END) for t in TRACKS}
        masks = check_land(site, label, training)
        fits = {}
        for setting, mask in masks.items():
            for t,(cube,dates,geo,_) in training.items():
                train = cube.copy()
                train[:,mask] = np.nan
                if setting == 'short':
                    train[dates < '2020-07-01'] = np.nan
                for ref in REFERENCES:
                    fits[setting,t,ref] = fit_background(train,dates,geo,'core',ref,annual=setting!='trend')
        for date in score_dates(site):
            if date <= END:
                continue
            end = pd.Timestamp(date)
            packed = {t:load_cube(site,t,date) for t in TRACKS}
            older = []
            for t,(cube,dates,geo,_) in packed.items():
                assert dates.max() <= end
                for ref in REFERENCES:
                    raw = regional_series(cube,dates,geo,'core',ref)[0]
                    selected = np.isfinite(raw) & (dates >= end-pd.DateOffset(months=6))
                    assert '|'.join(dates[selected].strftime('%Y-%m-%d')) == epochs.loc[(label,date,t,ref),'valid_dates']
                    old = feature(cube,dates,geo,'core',date,ref,spatial_check=False)
                    older.append(dict(old,reference=ref))
                valid = regional_series(cube,dates,geo,'core')[0]
                chosen = np.flatnonzero(np.isfinite(valid) & (dates > END) & ((end-dates).days <= 60))
                if not len(chosen):
                    continue
                k = chosen[-1]
                key = (label,t,dates[k].date().isoformat())
                if key in seen:
                    continue
                seen.add(key)
                original = target.loc[key]
                assert date == original.cutoff
                assert abs(causal_median(valid)[k] - original.observed_mm) < 1e-7
                for cfg,field in [('main','annual_mm'),('trend','trend_mm')]:
                    estimate = (design(dates[[k]],cfg=='main') @ fits[cfg,t,'all']['coef'])[0]
                    assert abs(estimate - original[field]) < 1e-7
            assert LABELS[joint(older)['action']] == legacy.loc[(label,date),'action_y']
            for setting,mask in masks.items():
                rows = []
                for t,(cube,dates,geo,_) in packed.items():
                    masked = cube.copy()
                    masked[:,mask] = np.nan
                    for ref in REFERENCES:
                        rows.append(departure(masked,dates,geo,'core',date,ref,fits[setting,t,ref]))
                check_decision(rows, alternatives.loc[label,date,setting])
            for fraction in [.05,.10,.20]:
                rows = []
                for t,(cube,dates,geo,_) in packed.items():
                    for ref in REFERENCES:
                        rows.append(departure(cube,dates,geo,'core',date,ref,fits['main',t,ref],fraction))
                check_decision(rows,coverage.loc[label,date,fraction])
                if fraction == .10:
                    for track_rows in (rows[:3],rows[3:]):
                        assert joint(track_rows)['action'] == '补充观测'
        print(site, 'land cover, monthly water, timing, fits, coverage, reference scores, comparator and missing-track checks passed.')
    assert len(seen) == len(target) == 140
    comparisons = read(15).set_index(['site','date','ref'])
    for key, group in read(6).groupby(['site','date','reference']):
        pairs = [encode(logistic(z,2,1.2)) for z in group.sort_values('track')[['level_z','drift_z']].values.ravel()]
        items = list(enumerate(pairs))
        dedup = pf_score(token_transition(items + [items[0]]))
        flat = pf_score(pf_mean(pairs))
        nested = pf_score(pf_mean([pf_mean(pairs[:2]),pf_mean(pairs[2:])]))
        assert max(abs(dedup-flat),abs(nested-flat)) < 1e-12
        assert abs(pf_score(pf_mean(pairs + [pairs[0]]))-comparisons.loc[key,'unkeyed']) < 1e-8
    opt = results('optical_regional_context')
    opt['site'] = opt.site.map({s:f'Site {i}' for i,s in enumerate(SITES,1)})
    assert opt.delta_common_km2.isna().equals(opt.common_fraction.eq(0))
    assert opt.delta_common_km2.isna().sum() == 65
    key = ['site','date','archive','region']
    joined = opt.merge(read(14),on=key,validate='1:1',suffixes=('','_archive'))
    assert len(joined) == 240
    for col in ['delta_common_km2','direction','comparable','common_fraction','lower_km2','upper_km2','median_age_early','median_age_late']:
        np.testing.assert_allclose(joined[col], joined[col+'_archive'], rtol=0,atol=1e-8,equal_nan=True)
    print('All 140 prediction targets, 432 feature windows, 144 single-track tests, 216 PFWA comparisons and 240 optical rows verified.')


if __name__=='__main__':
    run()
