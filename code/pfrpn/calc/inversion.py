"""Pixel inversion using only edges available at each declared cutoff.

The equations match the archived robust graph inversion. This module is
self-contained and does not import historical code with mutable globals.
"""
import argparse,json,time,warnings,hashlib,os
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import rasterio
from scipy.linalg import solveh_banded
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from pyproj import Transformer
from shapely.geometry import shape,Point,mapping
from shapely.ops import transform
from common import ROOT,BASE,DATA,CACHE,SITES,ZONE_NAMES,PARAMS,score_dates,save,write_json,sha

def read(path):
    with rasterio.open(path) as ds:return ds.read(1,masked=True).astype('float64').filled(np.nan)

def invert(y,coh,i,j,n):
    ok=np.isfinite(y)&np.isfinite(coh)&(coh>0)
    if ok.sum()<PARAMS['min_edges']:return None
    a,b=i[ok],j[ok]
    g=coo_matrix((np.ones(len(a)),(a,b)),shape=(n,n))
    _,labels=connected_components(g,directed=False)
    nodes=np.flatnonzero(labels==labels[0]);edges=labels[a]==labels[0]
    if len(nodes)<2 or edges.sum()<4:return None
    a=np.searchsorted(nodes,a[edges]);b=np.searchsorted(nodes,b[edges]);obs=y[ok][edges]
    base=coh[ok][edges]**4;weights=base.copy();k=len(nodes);width=int(max(b-a))
    for iteration in range(6):
        diag=np.bincount(a,weights,k)+np.bincount(b,weights,k)
        band=np.zeros((width+1,k-1));band[0]=diag[1:]
        nz=a>0;np.add.at(band,(b[nz]-a[nz],a[nz]-1),-weights[nz])
        rhs=(np.bincount(b,weights*obs,k)-np.bincount(a,weights*obs,k))[1:]
        try:sol=np.r_[0.,solveh_banded(band,rhs,lower=True,check_finite=False)]
        except np.linalg.LinAlgError:return None
        residual=obs-(sol[b]-sol[a]);scale=1.4826*np.median(abs(residual-np.median(residual)))+1e-9
        weights=base*np.minimum(1,2.5*scale/np.maximum(abs(residual),1e-30))
    rms=float(np.sqrt(np.average(residual**2,weights=base)))
    if rms>=PARAMS['residual_m']:return None
    return nodes,sol,rms

def load(site,track):
    cn=SITES[site][0];folder='裁剪数据' if track=='asc' else '裁剪数据降轨'
    src=ROOT/'03_数据与结果/原始栅格'/folder/cn
    files=sorted((src/'corr').glob('*.tif'));stems=[p.name[:-9] for p in files]
    pairs=[s.split('_')[1:3] for s in stems];times=sorted({t for e in pairs for t in e})
    lookup={t:k for k,t in enumerate(times)};i,j=np.array([[lookup[a],lookup[b]] for a,b in pairs]).T
    coh=np.stack([read(p) for p in files]);y=np.stack([read(src/'los_disp'/(s+'_los_disp.tif')) for s in stems])
    with rasterio.open(files[0]) as ds:aff=ds.transform;crs=ds.crs
    return src,files,stems,np.array(times,dtype='U32'),i,j,coh,y,aff,crs

def masks(shape_,aff,crs,site):
    h,w=shape_;rr,cc=np.indices((h,w));dr=rr-h//2;dc=cc-w//2
    core=np.maximum(abs(dr),abs(dc))<=3
    outer=np.maximum(abs(dr),abs(dc))<=8;ring=outer&~core
    zones={'core':core,'north':ring&(dr<0)&(abs(dr)>=abs(dc)),
           'south':ring&(dr>=0)&(abs(dr)>=abs(dc)),
           'east':ring&(dc>0)&(abs(dc)>abs(dr)),
           'west':ring&(dc<=0)&(abs(dc)>abs(dr))}
    # Deterministic geometric sampling independent of coherence/observations.
    reference=~outer&(rr%4==0)&(cc%4==0)
    if site=='Dagu':
        boundary=BASE/'inputs/dam_area_osm_2023.geojson'
        if boundary.exists():obj=json.loads(boundary.read_text(encoding='utf8'))
        else:
            archive=next(ROOT.glob('21*/作者留存/*.zip'))
            with ZipFile(archive) as z:obj=json.loads(z.read('Supplement/dagu_spatial/dam_area_osm_2023.geojson'))
            boundary.parent.mkdir(exist_ok=True);write_json(boundary,obj)
        geom=shape(obj['features'][0]['geometry'] if 'features' in obj else obj.get('geometry',obj))
        project=Transformer.from_crs(4326,crs,always_xy=True).transform;geom=transform(project,geom)
        inside=np.zeros_like(core)
        for r,c in zip(*np.where(core)):inside[r,c]=geom.covers(Point(aff*(c+.5,r+.5)))
        zones['mapped_dam']=inside;zones['outside_mapped']=core&~inside
        dest=DATA/'工程3_公开坝区投影边界.geojson'
        write_json(dest,{'type':'FeatureCollection','crs':{'type':'name','properties':{'name':str(crs)}},'features':[{'type':'Feature','properties':{'source':'OSM way 684314668 version 2, historical 2023'},'geometry':mapping(geom)}]})
    return zones,reference

def solve_cube(y,coh,i,j,n,spatial):
    cube=np.full((n,*spatial.shape),np.nan,dtype='float32');rms=np.full(spatial.shape,np.nan,dtype='float32')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);eligible=spatial&(np.nanmean(coh,axis=0)>=.3)
    for row,col in zip(*np.where(eligible)):
        result=invert(y[:,row,col],coh[:,row,col],i,j,n)
        if result is not None:
            nodes,sol,res=result;cube[nodes,row,col]=sol*1000;rms[row,col]=res*1000
    return cube,rms

def task(site,track):
    started=time.time();src,files,stems,times,i,j,coh,y,aff,crs=load(site,track)
    zones,ref=masks(y.shape[1:],aff,crs,site)
    spatial=ref.copy()
    for z in zones.values():spatial|=z
    folder=CACHE/f'{site}_{track}';folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/'geometry.npz',**zones,reference=ref,selected=spatial,affine=np.array(aff)[:6],epsg=crs.to_epsg())
    manifest=[]
    for stem,p in zip(stems,files):
        v=src/'los_disp'/(stem+'_los_disp.tif')
        manifest.append(dict(site=site,track=track,coherence_file=str(p.relative_to(ROOT)),coherence_sha256=sha(p),los_file=str(v.relative_to(ROOT)),los_sha256=sha(v)))
    pd.DataFrame(manifest).to_csv(folder/'source_manifest.csv',index=False,encoding='utf-8-sig')
    signature_payload=dict(input_hashes=[(v['coherence_sha256'],v['los_sha256']) for v in manifest],
                           parameters=PARAMS,implementation=sha(Path(__file__)),
                           boundary=sha(BASE/'inputs/dam_area_osm_2023.geojson') if site=='Dagu' else None)
    signature=hashlib.sha256(json.dumps(signature_payload,sort_keys=True).encode()).hexdigest()
    signature_file=folder/'cache_signature.json'
    reusable=os.environ.get('DAM_REBUILD')!='1' and signature_file.exists() and json.loads(signature_file.read_text(encoding='utf8')).get('signature')==signature
    cutoffs=['full','2021-12-31','2022-12-31',*score_dates(site)]
    diag=[]
    for k,cutoff in enumerate(cutoffs):
        dest=folder/(cutoff+'.npz')
        days=np.array([t[:8] for t in times]);datekey=cutoff.replace('-','')
        n=len(times) if cutoff=='full' else int(np.sum(days<=datekey))
        keep=(i<n)&(j<n)
        if not dest.exists() or not reusable:
            cube,rms=solve_cube(y[keep],coh[keep],i[keep],j[keep],n,spatial)
            np.savez_compressed(dest,displacement_mm=cube,rms_mm=rms,times=times[:n],edges=int(keep.sum()),cutoff=cutoff)
        with np.load(dest) as f:
            cube=f['displacement_mm'];diag.append(dict(site=site,track=track,cutoff=cutoff,epochs=n,edges=int(keep.sum()),selected_pixels=int(spatial.sum()),solved_pixels=int(np.isfinite(cube[-1]).sum())))
        if k%8==0:print(site,track,cutoff,'elapsed',round(time.time()-started,1),flush=True)
    pd.DataFrame(diag).to_csv(folder/'inversion_diagnostics.csv',index=False,encoding='utf-8-sig')
    write_json(signature_file,dict(signature=signature,**signature_payload))
    return dict(site=site,track=track,seconds=round(time.time()-started,2),cutoffs=len(cutoffs))

def main(workers=3):
    write_json(BASE/'inversion_and_legacy_settings.json',PARAMS)
    jobs=[(s,t) for s in SITES for t in ['asc','desc']]
    results=[]
    with ProcessPoolExecutor(workers) as pool:
        fs={pool.submit(task,*job):job for job in jobs}
        for f in as_completed(fs):results.append(f.result());print('Completed',results[-1],flush=True)
    write_json(DATA/'inversion_run.json',results)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=3);args=parser.parse_args();main(args.workers)
