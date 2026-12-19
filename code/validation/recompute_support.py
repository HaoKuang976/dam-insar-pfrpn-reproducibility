"""Regenerate tables 26–28 from an external reproduction archive."""
import argparse
import os
from pathlib import Path, PureWindowsPath
import sys
import pandas as pd
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path)
parser.add_argument("output", type=Path, help="New directory for the three regenerated tables")
args = parser.parse_args()
src = args.archive.resolve()
folder = args.output.resolve()
if not (src / "10_review_decisions.csv").is_file() or not (src / "cache").is_dir():
    parser.error("archive must contain the numbered reference tables and cache")
folder.mkdir(parents=True,exist_ok=False)
os.environ["DAM_ARCHIVE"] = str(src)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pfrpn" / "calc"))
from background import model_bank,departure,load_cube,joint,regional_series
from common import SITES,REFERENCES
records=pd.concat([pd.read_csv(p) for p in src.glob('cache/*/source_manifest.csv')]);records['product_id']=records.los_file.map(lambda s:PureWindowsPath(s).name.removesuffix('_los_disp.tif'));records[['earlier','later']]=records.product_id.str.split('_',expand=True)[[1,2]]
col=['site','track','product_id','earlier','later','coherence_sha256','los_sha256'];records[col].sort_values(col[:3]).to_csv(folder/'26_radar_inventory.csv',index=False)
check=pd.read_csv(src/'10_review_decisions.csv');check=check[check.zone.isin(['core','north','south','east','west'])];details=[];changes=[];names={'优先复查':'Priority','复核参考':'Check reference','常规跟踪':'Routine','补充观测':'Add data'}
for i,site in enumerate(SITES):
 label='Site '+str(i+1);bank=model_bank(site)
 base={t:load_cube(site,t,'2021-12-31') for t in ['asc','desc']}
 fitcount={(t,z,r):sum(np.isfinite(regional_series(c,d,g,z,r)[0])) for t,(c,d,g,_) in base.items() for z in ['core','north','south','east','west'] for r in REFERENCES}
 for date,rows in check[check.site==label].groupby('date'):
  packed={t:load_cube(site,t,date) for t in ['asc','desc']}
  for row in rows.itertuples():
   test=[];primary=[]
   for t,(cube,dt,geom,rms) in packed.items():
    for ref in REFERENCES:
     model=bank[t,row.zone,ref];feat=departure(cube,dt,geom,row.zone,date,ref,model);primary.append(feat)
     details.append(dict(site=label,zone=row.zone,date=date,track=t,reference=ref,baseline_epochs=fitcount[t,row.zone,ref],baseline_fit=int(model is not None),**{k:feat[k] if model is not None else None for k in ['n','span_days','latest_age_days','max_gap_days','level_z','drift_z','scale_mm','score']},support=feat['support']))
     if date>='2022-07-01':
      # Keep the inversion datum but remove all other pre-2022 records from the smoothing history.
      keep=(dt>=pd.Timestamp('2022-01-01'))|(dt==dt[0]);test.append(departure(cube[keep],dt[keep],geom,row.zone,date,ref,model))
   assert names[joint(primary)['action']]==row.action
   if test:
    r=joint(test);changes.append(dict(site=label,zone=row.zone,date=date,original=row.action,reset=names[r['action']],full=r['all_score'],north=r['north_score'],south=r['south_score'],support=r['support']))
pd.DataFrame(details).to_csv(folder/'27_zone_support.csv',index=False,float_format='%.12g');a=pd.DataFrame(changes);a.to_csv(folder/'28_smoothing_reset.csv',index=False,float_format='%.12g');print(pd.crosstab(a.original,a.reset));print(a[a.original!=a.reset]);print('priority',sum(a.reset=='Priority'))
