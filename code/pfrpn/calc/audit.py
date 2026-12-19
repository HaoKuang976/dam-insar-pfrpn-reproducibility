from common import BASE,CACHE,SITES,DATA,save
import pandas as pd
import numpy as np
from shapely.geometry import shape,Point
from shapely.ops import transform
from pyproj import Transformer
import json

def read(n):return pd.read_csv(next(BASE.glob(f'{n:02}_*.csv')))
def results(n):return pd.read_csv(DATA/(n+'.csv'))

def verify():
    names={s:f'Site {k}' for k,s in enumerate(SITES,1)}
    actions={'优先复查':'Priority','复核参考':'Check reference','常规跟踪':'Routine','补充观测':'Add data'}
    actual=results('departure_decisions').query('mode=="prefix"').copy()
    actual.site=actual.site.map(names);actual.action=actual.action.map(actions)
    merged=actual.merge(read(10),on=['site','date','zone'],validate='1:1',suffixes=('','_published'))
    assert len(merged)==408 and (merged.action==merged.action_published).all()
    for field in ['score','min_score','max_score','support','north_score','south_score']:
        assert np.allclose(merged[field],merged[field+'_published'],equal_nan=True,atol=1e-8)
    priority=actual.query('zone=="core" and action=="Priority"')[['site','date']]
    opt=results('optical_regional_context');opt.site=opt.site.map(names)
    compare=opt.merge(read(14),on=['site','date','archive','region'],validate='1:1',suffixes=('','_old'))
    assert len(compare)==240
    for field in ['common_fraction','lower_km2','upper_km2','median_age_early','median_age_late','comparable']:
        assert np.allclose(compare[field],compare[field+'_old'],equal_nan=True)
    chosen=priority.merge(opt.query('archive=="augmented" and region=="near_circle"'),on=['site','date'],validate='1:1')
    assert len(chosen)==13 and chosen.comparable.sum()==0
    save('priority_optical.csv',chosen)
    grid=read(23).query('site=="Site 3"').iloc[0]
    raw=json.loads((BASE/'inputs/dam_area_osm_2023.geojson').read_text(encoding='utf8'))
    poly=transform(Transformer.from_crs(4326,32646,always_xy=True).transform,shape(raw['geometry']))
    points=read(24);points['ok']=points.valid_epochs*2>=points.epochs
    points=points.pivot(index=['site','date','row_offset','column_offset'],columns='track',values=['ok','valid_epochs']).reset_index()
    points.columns=['_'.join(c).strip('_') for c in points.columns]
    tab=[];buffers=[]
    for (site,date),sub in points.groupby(['site','date']):
        a=sub.ok_asc.astype(bool);d=sub.ok_desc.astype(bool);assert len(sub)==49
        record=dict(site=site,date=date,asc=a.sum(),desc=d.sum(),shared=(a&d).sum(),either=(a|d).sum(),common_below_five=(a&d).sum()<5)
        if site=='Site 3':
            xy=[Point(grid.grid_easting_m+80*c,grid.grid_northing_m-80*r) for c,r in zip(sub.column_offset,sub.row_offset)]
            for radius in [-40,0,40,80]:
                inside=np.array([poly.buffer(radius).covers(pt) for pt in xy]);shared=(a&d).to_numpy()
                active=((sub.valid_epochs_asc+sub.valid_epochs_desc)>0).to_numpy()
                buffers.append(dict(date=date,buffer_m=radius,candidates=inside.sum(),any_valid=(active&inside).sum(),shared_inside=(inside&shared).sum(),shared_outside=(~inside&shared).sum(),total_shared=shared.sum()))
                if radius==0:assert inside.sum()==12 and not (inside&active).any()
        tab.append(record)
    b=save('boundary.csv',buffers);print(b.query('date=="2022-10-01"').to_string(index=False))
    positions=save('track_coverage.csv',pd.DataFrame(tab).merge(read(20)[['site','date','action','both','either']],on=['site','date','either'],validate='1:1'))
    assert len(positions)==72 and (positions.shared==positions.both).all()
    print(positions.groupby('site')[['asc','desc','shared']].agg(['min','max']))
    m=results('method_performance');print(m[~m.exclude].groupby('method').agg({'tp':'sum','fp':'sum','ba':'mean'}))
    old=read(19).query('last_lag==12');new=m[m.method=='net'].copy();new.site=new.site.map(names)
    pairs=old.merge(new,left_on=['site','exclude_common'],right_on=['site','exclude'],validate='1:1')
    assert len(pairs)==6
    for col in ['tp','tn','ba']:assert np.allclose(pairs[col+'_x'],pairs[col+'_y'])
    err=results('error_cases');print(err.query('site=="Dagu" and outcome=="FN"')[['scenario','onset','amplitude','missing','limited','negative','peak','base_net','asc_scale_mm','desc_scale_mm']].to_string(index=False))
    print('408 decisions, 240 optical comparisons and six synthetic folds reproduced.')
if __name__=='__main__':verify()
