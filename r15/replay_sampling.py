"""Replays recorded linear interpolants, not physical energy. No fit to held-out powers."""
import argparse,itertools,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from design import costs,optimal,uniform,adaptive,radius
def arr(f):
    d=pd.read_csv(f);t=d['Timestamp (ms)'].to_numpy(float)*.001;p=d.gpu_power.to_numpy(float)
    t=t-t[0]
    if len(t)<2 or np.any(np.diff(t)<=0) or not np.all(np.isfinite(np.r_[t,p])) or np.any(p<0):raise ValueError(str(f))
    return t,p
def posterior(t,p,idx,breaks,rates,M):
    S=np.r_[0,np.cumsum(np.diff(breaks)*rates)];st=np.interp(t[idx],breaks,S)
    if np.any(np.abs(np.diff(p[idx]))>np.diff(st)+1e-7) or np.any(p[idx]>M+1e-7): return np.nan,np.nan
    low=high=0.
    for j,(a,z) in enumerate(zip(idx[:-1],idx[1:])):
        pa,pz=p[a],p[z];sa,sz=st[j:j+2]
        cross=[(pz-pa+sa+sz)/2,(pa-pz+sa+sz)/2,sa+M-pa,sz-M+pz,sa+pa,sz-pz]
        times=np.unique(np.r_[t[a],t[z],breaks[(breaks>t[a])&(breaks<t[z])],np.interp([s for s in cross if sa<s<sz],S,breaks)])
        u=np.interp(times,breaks,S)
        l=np.maximum.reduce([np.zeros(len(u)),pa-(u-sa),pz-(sz-u)])
        h=np.minimum.reduce([np.full(len(u),M),pa+(u-sa),pz+(sz-u)])
        low+=np.trapezoid(l,times);high+=np.trapezoid(h,times)
    return low,high
def phase_max(t,p):
    br=np.linspace(0,t[-1],4);sl=np.abs(np.diff(p)/np.diff(t));return np.array([max(sl[(t[:-1]<z)&(t[1:]>a)],default=0.) for a,z in zip(br[:-1],br[1:])])
def fit(files):
    M=0.;rates=np.zeros(3)
    for f in files:
        t,p=arr(f); M=max(M,p.max());rates=np.maximum(rates,phase_max(t,p))
    return M,np.maximum(rates,1e-12)
def run(root,out):
    files=sorted(Path(root).glob('*/traces/*.csv'));models=sorted({f.parent.parent.name for f in files})
    # Prespecified deterministic alternating model ID split; no held-out powers used in prior.
    dev=[f for f in files if f.parent.parent.name in models[::2]]
    test=[f for f in files if f.parent.parent.name in models[1::2]]
    M,L=fit(dev);print('prior',M,L,len(dev),len(test),flush=True)
    rows=[];audit=[]
    for f in test:
        t,p=arr(f);br=np.linspace(0,t[-1],4);truth=np.trapezoid(p,t)
        actual=phase_max(t,p);valid=p.max()<=M+1e-8 and np.all(actual<=L+1e-8)
        ix=uniform(t,min(65,len(t)));u=t[ix];v=p[ix];C=costs(u,br,L,M)
        audit.append(dict(trace=str(f.relative_to(root)),n=len(t),duration_s=t[-1],reference_integral_J=truth,prior_compatible=valid,model=f.parent.parent.name))
        for k in (5,9,17):
            if len(ix)<k:continue
            o,rad=optimal(C,k);un=uniform(u,k);ad=adaptive(u,v,k);eq=uniform(np.arange(len(u)),k)
            for method,chosen in [('optimal_phase',o),('uniform_time',un),('uniform_index',eq),('adaptive_endpoint',ad)]:
                sel=ix[chosen];est=np.trapezoid(p[sel],t[sel]);lo,hi=posterior(t,p,sel,br,L,M);r=radius(C,chosen)
                if valid:
                    assert lo-1e-6<=truth<=hi+1e-6 and hi-lo<=2*r+1e-6
                assert r+1e-7>=rad
                rows.append(dict(trace=str(f.relative_to(root)),model=f.parent.parent.name,n=len(t),reads=k,method=method,prior_compatible=valid,duration_s=t[-1],reference_integral_J=truth,trap_J=est,trap_abs_rel=abs(est-truth)/truth if truth>0 else np.nan,design_radius_J=r,design_radius_relative=r/truth if truth>0 else np.nan,posterior_lower_J=lo,posterior_upper_J=hi,posterior_contains=bool(lo-1e-6<=truth<=hi+1e-6) if np.isfinite(lo) else False,posterior_mid_abs_rel=abs((lo+hi)/2-truth)/truth if truth>0 and np.isfinite(lo) else np.nan))
    out=Path(out);df=pd.DataFrame(rows);df.to_csv(out/'sweetspot_replay.csv',index=False);pd.DataFrame(audit).to_csv(out/'sweetspot_trace_audit.csv',index=False)
    stat=df.groupby(['reads','method']).agg(traces=('trace','size'),prior_compatible=('prior_compatible','sum'),posterior_contains=('posterior_contains','sum'),median_trap_relative=('trap_abs_rel','median'),p95_trap_relative=('trap_abs_rel',lambda x:x.quantile(.95)),median_radius_relative=('design_radius_relative','median'),median_mid_relative=('posterior_mid_abs_rel','median')).reset_index()
    stat.to_csv(out/'sweetspot_summary.csv',index=False)
    pv=df.pivot(index=['trace','reads'],columns='method',values='design_radius_J')
    rel=1-pv['optimal_phase']/pv['uniform_time']
    paired=pd.DataFrame({'relative_reduction':rel}).reset_index().groupby('reads').relative_reduction.agg(['count','median','max',lambda x:(x>1e-10).sum()]);paired.to_csv(out/'sweetspot_paired_radius.csv')
    st=dict(all_traces=len(files),all_models=len(models),development_traces=len(dev),test_traces=len(test),dev_models=models[::2],test_models=models[1::2],M_W=float(M),L_W_per_s=L.tolist(),compatible_test_traces=int(sum(x['prior_compatible'] for x in audit)),rows=len(df),protocol="Retrospective fixed recorded support; first/last reads compulsory; 65-node catalogue; trained maximum recorded slope by equal-duration phase, not physical bounds. Adaptive is sequential but noncausal replay.")
    (out/'sweetspot_status.json').write_text(json.dumps(st,indent=2))
    print(stat.to_string(index=False),paired.to_string(),st,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('out');a=p.parse_args();run(a.root,a.out)
