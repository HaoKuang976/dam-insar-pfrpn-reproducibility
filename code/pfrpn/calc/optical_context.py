"""Offline, matched-support optical context from real archived observations."""
from datetime import date
import json
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import shape,mapping
from shapely.ops import transform,unary_union
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from common import ROOT,DATA,SITES,score_dates,save

def scene(path,row):
    with np.load(path) as f:
        x,y,epsg=f['x'],f['y'],int(f['epsg']);g,n,scl=f['green'],f['nir'],f['scl']
    green=g.astype(float)*float(row.green_scale)+float(row.green_offset)
    nir=n.astype(float)*float(row.nir_scale)+float(row.nir_offset)
    valid=np.isin(scl,[4,5,6])&(g!=0)&(n!=0)&(green+nir>0)
    ndwi=np.full(g.shape,np.nan);np.divide(green-nir,green+nir,out=ndwi,where=valid)
    return x,y,epsg,ndwi

def composite(scenes,end):
    values=np.full_like(scenes[0][1],np.nan);ages=values.copy();end=pd.Timestamp(end)
    for when,img in reversed(scenes):
        age=(end-when).days
        if 0<=age<=44:
            use=~np.isfinite(values)&np.isfinite(img);values[use]=img[use];ages[use]=age
    return values,ages

def main():
    old=pd.read_csv(ROOT/'24_可追溯输入复核/401个站点日期的影像测量.csv')
    added=pd.read_csv(ROOT/'41_新增影像与机器学习试验/补充影像来源.csv')
    records=[]
    pixel_dates=[]
    for site,(cn,label,lon,lat) in SITES.items():
        archive=[]
        for row in old[old.site.eq(cn)].sort_values('date').itertuples(index=False):
            x,y,epsg,img=scene(ROOT/'24_可追溯输入复核/波段窗口'/f'{cn}_{row.id}.npz',row)
            archive.append((pd.Timestamp(row.date),img))
        candidates={}
        xx,yy=Transformer.from_crs(4326,epsg,always_xy=True).transform(lon,lat)
        circle=(x[None,:]-xx)**2+(y[:,None]-yy)**2<=1000**2
        for row in added[added.site.eq(cn)&added.status.eq('ok')].itertuples(index=False):
            xa,ya,crs,img=scene(ROOT/'41_新增影像与机器学习试验/补充波段窗口'/row.filename,row)
            assert epsg==crs and np.array_equal(x,xa) and np.array_equal(y,ya)
            when=pd.Timestamp(row.date)
            if when not in candidates or np.isfinite(img[circle]).sum()>np.isfinite(candidates[when][circle]).sum():candidates[when]=img
        assert not(set(candidates)&{d for d,v in archive})
        augmented=sorted(archive+list(candidates.items()))
        regions={'near_circle':circle}
        obj=json.loads((ROOT/'23_投稿数值溯源与重算/公开来源'/f'{site}_GDW_1.geojson').read_text(encoding='utf8'))
        if obj['features']:
            geom=unary_union([shape(f['geometry']) for f in obj['features']]);geom=transform(Transformer.from_crs(4326,epsg,always_xy=True).transform,geom)
            mask=geometry_mask([mapping(geom)],out_shape=circle.shape,transform=from_origin(x[0]-5,y[0]+5,10,10),invert=True)
            regions['mapped_reservoir']=circle&mask
        for end in [d for d in score_dates(site) if d>='2022-01-01']:
            early=pd.Timestamp(end)-pd.DateOffset(months=3)
            for version,scenes in [('archive',archive),('augmented',augmented)]:
                a,age_a=composite(scenes,early);b,age_b=composite(scenes,end)
                for region,mask in regions.items():
                    va=mask&np.isfinite(a);vb=mask&np.isfinite(b);common=va&vb;n=int(mask.sum())
                    miss_a=int((mask&~np.isfinite(a)).sum());miss_b=int((mask&~np.isfinite(b)).sum())
                    if version=='augmented' and region=='near_circle' and common.any():
                        age_pairs=np.column_stack([age_a[common],age_b[common]]).astype(int)
                        pairs,numbers=np.unique(age_pairs,axis=0,return_counts=True)
                        for (left,right),count in zip(pairs,numbers):
                            before=early-pd.Timedelta(days=int(left))
                            after=pd.Timestamp(end)-pd.Timedelta(days=int(right))
                            pixel_dates.append(dict(site=site,date=end,actual_early=before.date(),
                                                    actual_late=after.date(),pixels=int(count)))
                    changes=[];bounds=[]
                    for threshold in [.05,.10,.15]:
                        ca=int((va&(a>threshold)).sum());cb=int((vb&(b>threshold)).sum())
                        changes.append(int((common&(b>threshold)).sum())-int((common&(a>threshold)).sum()))
                        bounds.append((cb-ca-miss_a,cb-ca+miss_b))
                    lo=min(z[0] for z in bounds)*.0001;hi=max(z[1] for z in bounds)*.0001
                    records.append(dict(site=site,label=label,date=end,early=str(early.date()),archive=version,region=region,
                        nominal_pixels=n,common_fraction=float(common.sum()/n) if n else 0,
                        comparable=int(n>0 and common.sum()/n>=.8),delta_common_km2=changes[1]*.0001 if common.any() else np.nan,
                        lower_km2=lo,upper_km2=hi,direction=int(n>0 and common.sum()/n>=.8 and (lo>0 or hi<0)),
                        median_age_early=float(np.median(age_a[common])) if common.any() else np.nan,
                        median_age_late=float(np.median(age_b[common])) if common.any() else np.nan))
    frame=save('optical_regional_context.csv',records)
    pairs=save('optical_date_pairs.csv',pixel_dates)
    near=frame[(frame.archive=='augmented') & (frame.region=='near_circle')].set_index(['site','date'])
    observed=pairs.groupby(['site','date']).pixels.sum().reindex(near.index,fill_value=0)
    expected=(near.common_fraction*near.nominal_pixels).round().astype(int)
    assert np.array_equal(observed,expected)
    save('optical_context_summary.csv',frame.groupby(['archive','region','site']).agg(windows=('date','size'),comparable=('comparable','sum'),direction=('direction','sum')).reset_index())
    radar=pd.read_csv(DATA/'departure_decisions.csv');radar=radar[radar['mode'].eq('prefix')&radar.zone.eq('core')]
    joined=frame[frame.archive.eq('augmented')].merge(radar[['site','date','action','score','support']],on=['site','date'],how='left')
    save('radar_optical_context_join.csv',joined)
    print(frame.groupby(['archive','region','site']).comparable.sum().to_string(),flush=True)

if __name__=='__main__':main()
