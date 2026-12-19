"""Shared, explicit configuration for the dam-site retrospective experiment.

Distances are metres in source rasters and millimetres in inverted arrays.
No observation or event label is generated from a model score.
"""
from pathlib import Path
import json, hashlib
import os
import numpy as np
import pandas as pd

BASE = Path(os.environ.get('DAM_ARCHIVE', 'data')).resolve()
ROOT = Path(os.environ.get('DAM_PROJECT', BASE.parent / 'source')).resolve()
DATA=BASE/'results';CACHE=BASE/'cache';FIG=BASE/'figures'
for p in [DATA,CACHE,FIG]:p.mkdir(exist_ok=True,parents=True)
SITES={'Pangduo':('旁多','工程1',91.3533585,30.1831305),
       'Zangmu':('藏木','工程2',92.5168515,29.1846411),
       'Dagu':('大古','工程3',92.3972907,29.2465382)}
ZONE_NAMES={'core':'核心窗口','north':'北侧邻近区','east':'东侧邻近区',
            'south':'南侧邻近区','west':'西侧邻近区',
            'mapped_dam':'公开坝区中心','outside_mapped':'核心窗界外中心'}
REFERENCES=['all','north','south']
PARAMS=dict(coherence=.30,min_edges=4,iterations=6,huber=2.5,residual_m=.030,
            reference_stride=4,window_months=18,min_epoch_pixels=3,
            min_pixel_fraction=.10,min_epochs=12,min_span_days=365,
            max_latest_age_days=60,max_gap_days=90,threshold=.30,
            reference_score_spread=.15,rate_midpoint_mm_y=3.,rate_k=.35,
            change_midpoint_mm_month=2.,change_k=.60)

def save(name,records):
    frame=records if isinstance(records,pd.DataFrame) else pd.DataFrame(records)
    frame.to_csv(DATA/name,index=False,encoding='utf-8-sig',float_format='%.9g')
    return frame

def write_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def score_dates(site):
    return pd.date_range('2021-05-01','2023-12-01',freq='MS').strftime('%Y-%m-%d').tolist()

def pf_mean(items,weights=None):
    a=np.asarray(items,float)
    if not len(a):return (np.nan,np.nan)
    assert np.all(a>=0) and np.all(a<=1) and np.all(np.sum(a*a,axis=1)<=1+1e-12)
    w=np.ones(len(a))/len(a) if weights is None else np.asarray(weights)/np.sum(weights)
    return float(np.sqrt(max(0,1-np.prod((1-a[:,0]**2)**w)))),float(np.prod(a[:,1]**w))

def encode(x):return float(x),1-float(x)
def logistic(z,mid,k):return float(1/(1+np.exp(-np.clip(k*(z-mid),-700,700))))
def pf_score(a):return float(a[0]**2-a[1]**2)

def unique_evidence(items):
    """Repeated source keys cannot create extra input weight."""
    out={}
    for key,pair in items:
        if key in out and not np.allclose(out[key],pair):raise ValueError('Conflicting repeated source '+key)
        out[key]=pair
    return list(out.values())

def orbit_truth(rate,jump):
    pairs=unique_evidence([('rate',encode(logistic(abs(rate),3,.35))),
                           ('adjacent_change',encode(logistic(jump,2,.60)))])
    return pf_mean(pairs)

def token_transition(inputs):
    """A weighted-mean transition, with explicit provenance keys and idempotent source reuse."""
    return pf_mean(unique_evidence(inputs)) if inputs else (np.nan,np.nan)

def combine_tracks(truths):
    return pf_score(token_transition([(f'orbit_{i}',a) for i,a in enumerate(truths)])) if truths else np.nan
