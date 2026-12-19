from common import *
from analysis import load_cube
from inversion import load
from scipy.stats import spearmanr
import warnings
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix

def network(site,track):
    src,files,stems,times,a,b,coh,y,aff,crs=load(site,track)
    meta=pd.read_csv(next(BASE.glob('26_*.csv')))
    checks=meta[(meta.site==site)&(meta.track==track)].set_index('product_id')
    assert len(stems)==len(checks)
    for p,stem in zip(files,stems):
        assert sha(p)==checks.loc[stem,'coherence_sha256']
        assert sha(src/'los_disp'/(stem+'_los_disp.tif'))==checks.loc[stem,'los_sha256']
    cube,dates,g,rms=load_cube(site,track,'full')
    topo=np.load(CACHE/(site+'_terrain.npz'))['elevation_m']
    edges={(i,j):k for k,(i,j) in enumerate(zip(a,b))}
    assert len(edges)==len(a)
    triangles=[(k,l,edges[i,h]) for (i,j),k in edges.items() for (u,h),l in edges.items() if u==j and (i,h) in edges]
    components=connected_components(coo_matrix((np.ones(len(a)),(a,b)),shape=(len(times),len(times))),directed=False)[0]
    ref=g['reference']&np.isfinite(rms)
    refvals=y[:,ref]*1000
    refvals[(coh[:,ref]<=0)|~np.isfinite(coh[:,ref])]=np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        offset=np.nanmedian(refvals,axis=1)
    offset[np.isfinite(refvals).sum(axis=1)<20]=np.nan
    for name in ['core','reference']:
        mask=g[name]&np.isfinite(rms)
        v=y[:,mask]*1000
        v[(coh[:,mask]<=0)|~np.isfinite(coh[:,mask])]=np.nan
        closures=np.array([v[k]+v[l]-v[m] for k,l,m in triangles])
        adjusted=v-offset[:,None]
        centered=np.array([adjusted[k]+adjusted[l]-adjusted[m] for k,l,m in triangles])
        centered=np.abs(centered[np.isfinite(centered)])
        finite=np.abs(closures[np.isfinite(closures)])
        print(site,track,name,len(triangles),len(finite),flush=True)
        yield dict(site=site,track=track,zone=name,vertices=len(times),edges=len(a),components=components,cycle_rank=len(a)-len(times)+components,triangles=len(triangles),accepted_centers=mask.sum(),closure_n=len(finite),centered_n=len(centered),centered_median_mm=np.median(centered),centered_p95_mm=np.percentile(centered,95),median_abs_closure_mm=np.median(finite) if len(finite) else np.nan,p95_abs_closure_mm=np.percentile(finite,95) if len(finite) else np.nan,median_edge_rms_mm=np.median(rms[mask]))

def seasonal(site,track):
    from background import design
    cube,dates,g,rms=load_cube(site,track,'full')
    topo=np.load(CACHE/(site+'_terrain.npz'))['elevation_m']
    mask=g['reference']&np.isfinite(rms)
    z=topo[mask];values=cube[1:,mask];dates=dates[1:];X=design(dates)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        values=values-np.nanmedian(values,axis=1)[:,None]
    residual=np.full_like(values,np.nan)
    for j in range(len(z)):
        ok=np.isfinite(values[:,j]); t=dates[ok]
        if len(t)>=24 and (t[-1]-t[0]).days>=365:
            residual[ok,j]=values[ok,j]-X[ok]@np.linalg.lstsq(X[ok],values[ok,j],rcond=None)[0]
    for d,e in zip(dates,residual):
        ok=np.isfinite(e)
        if ok.sum()<20:continue
        yield dict(site=site,track=track,date=str(d.date()),season=['DJF','MAM','JJA','SON'][d.month%12//3],n=ok.sum(),rho=spearmanr(z[ok],e[ok]).statistic,mad_mm=np.median(abs(e[ok]-np.median(e[ok]))))

if __name__=='__main__':
    save('network.csv',[row for site in SITES for t in ['asc','desc'] for row in network(site,t)])
    df=save('reference_epochs.csv',[row for site in SITES for t in ['asc','desc'] for row in seasonal(site,t)])
    save('seasonal.csv',df.groupby(['site','track','season']).agg(epochs=('date','size'),median_rho=('rho','median'),median_abs_rho=('rho',lambda v:v.abs().median()),median_mad_mm=('mad_mm','median')).reset_index())
    import experiments,background,optical_context
    experiments.edge_validation()
    background.main()
    optical_context.main()
