#!/usr/bin/env python3
"""R09 WP3: finite-record comparisons, not instrument calibration.

Run: python window_audit.py --raw RAW_ROOT --manifest ACQUISITION_MANIFEST.json --out OUTPUT
Add --flat for the temporary RUN_ID/results.json layout. Uses only results.json
from the fixed manifest; no prompts, generated text, or original traces are exported.
"""
from pathlib import Path
import argparse, csv, hashlib, json, math
import numpy as np
import pandas as pd

REV = "f4db020a045a92cc212199f889e57d55f9fa6391"
HORIZONS = [0.1, 0.25, 0.5, 1., 2., 5., 10.]
SHIFTS = np.array([-.1,-.05,0.,.05,.1])
D = .1
GAP = .5

def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def run_id(path):
    return f"{path.split('/')[1].upper()}_{'GPQA' if '/gpqa/' in path else 'IMAGE'}_{path.split('max_num_seqs+')[1].split('+')[0]}"

class Trace:
    def __init__(self, t, v):
        self.t=np.asarray(t,dtype=float); self.v=np.asarray(v,dtype=float)
        if len(self.t)<2 or not np.isfinite(self.t).all() or not np.isfinite(self.v).all() or not (np.diff(self.t)>0).all():
            raise ValueError("Invalid original trace; no repair or sorting")
        self.dt=np.diff(self.t)
        self.slope=np.diff(self.v)/self.dt
        self.bad=np.r_[0,np.cumsum(self.dt>GAP)]
        self.cum={
            "pwl":np.r_[0.,np.cumsum(self.dt*(self.v[:-1]+self.v[1:])/2)],
            "left":np.r_[0.,np.cumsum(self.dt*self.v[:-1])],
            "right":np.r_[0.,np.cumsum(self.dt*self.v[1:])]
        }
    def support(self,a,b):
        bracket=(a>=self.t[0])&(b<=self.t[-1])&(b>a)
        i=np.clip(np.searchsorted(self.t,a,side="right")-1,0,len(self.t)-2)
        j=np.clip(np.searchsorted(self.t,b,side="left"),0,len(self.t)-1)
        gap=(self.bad[j]-self.bad[i])>0
        return bracket, gap
    def primitive(self,x,rule="pwl"):
        x=np.asarray(x)
        if np.any(x<self.t[0]-1e-10) or np.any(x>self.t[-1]+1e-10):
            raise ValueError("Extrapolation forbidden")
        i=np.clip(np.searchsorted(self.t,x,side="right")-1,0,len(self.t)-2)
        dx=x-self.t[i]
        if rule=="pwl": return self.cum[rule][i]+dx*self.v[i]+.5*self.slope[i]*dx**2
        if rule=="left":return self.cum[rule][i]+dx*self.v[i]
        if rule=="right":return self.cum[rule][i]+dx*self.v[i+1]
        raise ValueError(rule)
    def integral(self,a,b,rule="pwl"):
        return self.primitive(b,rule)-self.primitive(a,rule)
    def extrema(self,a,b):
        """Candidate-complete continuous extrema over [-D,D] of a translated PWL integral.
        Exact in real arithmetic: extrema at endpoint crossings or derivative zero
        between crossings. Computed in float64; not outward-rounded certificates.
        a,b are same-length 1-D arrays with expanded support already checked.
        """
        a=np.asarray(a);b=np.asarray(b)
        if len(a)==0:return np.array([]),np.array([])
        parts=[np.full((len(a),1),-D),np.full((len(a),1),D)]
        for x in [a,b]:
            lo=np.searchsorted(self.t,x-D,side="right")
            hi=np.searchsorted(self.t,x+D,side="left")
            k=int(np.max(hi-lo))
            if k:
                ix=lo[:,None]+np.arange(k)
                valid=ix<hi[:,None]
                ix=np.minimum(ix,len(self.t)-1)
                parts.append(np.where(valid,np.clip(self.t[ix]-x[:,None],-D,D),D))
        points=np.sort(np.concatenate(parts,axis=1),axis=1)
        aa=a[:,None]+points;bb=b[:,None]+points
        v=self.integral(aa,bb)
        deriv=np.interp(bb,self.t,self.v)-np.interp(aa,self.t,self.v)
        l=points[:,:-1];u=points[:,1:]
        dl=deriv[:,:-1];du=deriv[:,1:]
        cross=((dl<0)&(du>0))|((dl>0)&(du<0))
        frac=np.divide(-dl,du-dl,out=np.zeros_like(dl),where=cross)
        root=l+(u-l)*frac
        vr=self.integral(a[:,None]+root,b[:,None]+root)
        vals=np.concatenate([v, np.where(cross,vr,v[:,:-1])],axis=1)
        return vals.min(axis=1),vals.max(axis=1)

def direct(t,v,a,b,rule="pwl"):
    """Independent clipped segment summation (scalar test oracle)."""
    i=np.where((t[:-1]<b)&(t[1:]>a))[0]
    lo=np.maximum(t[i],a);hi=np.minimum(t[i+1],b)
    if rule=="pwl": w=v[i]+(v[i+1]-v[i])/(t[i+1]-t[i])*((lo+hi)/2-t[i])
    elif rule=="left":w=v[i]
    elif rule=="right":w=v[i+1]
    return float(np.sum((hi-lo)*w))

def summary_numbers(x):
    return dict(median=float(np.median(x)),p95=float(np.quantile(x,.95)),maximum=float(np.max(x))) if len(x) else dict(median=None,p95=None,maximum=None)

def analyze(r,run,expected_sha,source_bytes):
    tl=r["timeline"]; s=tl["steady_state_start_time"]; e=tl["steady_state_end_time"]-s
    if r["num_gpus"]!=1:raise ValueError("Pilot assumes single device")
    ts={}
    for n in ("device_average","device_instant"):
        channels=tl["power"][n]
        if set(channels)!={"0"}:raise ValueError("Unexpected device identifiers")
        ar=np.asarray(channels["0"],dtype=float)
        ts[n]=Trace(ar[:,0]-s,ar[:,1])
    av,it=ts["device_average"],ts["device_instant"]
    audit=[]; rows=[]; rules=[]; decisions=[]; test_errors=[]
    rng=np.random.default_rng(9283)
    for h in HORIZONS:
        # Use actual arithmetic to prevent including a final partial window.
        n=int(np.floor(e/h))
        a=np.arange(n)*h;b=a+h
        inside=(a-D>=0)&(b+D<=e)
        avbr,avbad=av.support(a,b)
        itbr,itbad=it.support(a-D,b+D)
        bracket=avbr&itbr
        ok=inside&bracket&~avbad&~itbad
        denom=av.integral(a[ok],b[ok])
        pos=denom>0
        ids=np.where(ok)[0][pos]
        aa=a[ids];bb=b[ids];ref=denom[pos]
        boundary_excluded=int((~inside).sum())
        support_excluded=int((inside&~bracket).sum())
        gap_excluded=int((inside&bracket&(avbad|itbad)).sum())
        nonpositive=int((~pos).sum())
        assert n==boundary_excluded+support_excluded+gap_excluded+nonpositive+len(ids)
        audit.append(dict(run=run,window_s=h,attempted=n,excluded_steady_boundary=boundary_excluded,excluded_unbracketed=support_excluded,excluded_gap=gap_excluded,excluded_nonpositive_ref=nonpositive,supported=len(ids)))
        if not len(ids):continue
        # Same retained windows for all shifts and interpolation rules.
        for tau in SHIFTS:
            ee=it.integral(aa+tau,bb+tau)
            diff=ee-ref
            stats=summary_numbers(100*np.abs(diff)/ref); js=summary_numbers(np.abs(diff))
            rows.append(dict(run=run,window_s=h,shift_s=tau,n=len(ids),median_abs_relative_pct=stats["median"],p95_abs_relative_pct=stats["p95"],max_abs_relative_pct=stats["maximum"],median_abs_J=js["median"],p95_abs_J=js["p95"],max_abs_J=js["maximum"],mean_signed_relative_pct=float(np.mean(100*diff/ref))))
        for rule in ["pwl","left","right"]:
            ar=av.integral(aa,bb,rule);ir=it.integral(aa,bb,rule)
            positive=ar>0;diff=ir[positive]-ar[positive]
            stats=summary_numbers(100*np.abs(diff)/ar[positive])
            rules.append(dict(run=run,window_s=h,rule=rule,n=int(positive.sum()),median_abs_relative_pct=stats["median"],p95_abs_relative_pct=stats["p95"],max_abs_relative_pct=stats["maximum"]))
        mn,mx=it.extrema(aa,bb); l=mn-ref; u=mx-ref; nominal=it.integral(aa,bb)-ref
        tol=1e-6 + 1e-8*np.maximum(np.abs(mn),np.maximum(np.abs(mx),np.abs(ref)))
        pos_stable=l>tol;neg_stable=u< -tol
        flips=(l < -tol)&(u > tol)
        indet=~(pos_stable|neg_stable)
        shift_grid=it.integral(aa[:,None]+SHIFTS,bb[:,None]+SHIFTS)
        # Check candidate enclosure of all fixed shift scenarios numerically.
        assert np.all(shift_grid>=mn[:,None]-tol[:,None]) and np.all(shift_grid<=mx[:,None]+tol[:,None])
        grmin=shift_grid.min(axis=1)-ref;grmax=shift_grid.max(axis=1)-ref
        gridstable=(grmin>tol)|(grmax< -tol)
        assert not np.any((pos_stable|neg_stable)&~gridstable)
        decisions.append(dict(run=run,window_s=h,n=len(ids),strict_positive=int(pos_stable.sum()),strict_negative=int(neg_stable.sum()),unresolved=int(indet.sum()),strict_sign_flip=int(flips.sum()),nominal_strict=int((np.abs(nominal)>tol).sum()),grid_strict=int(gridstable.sum()),grid_strict_continuous_unresolved=int((gridstable&indet).sum()),median_range_J=float(np.median(mx-mn)),p95_range_J=float(np.quantile(mx-mn,.95)),median_nominal_relative_pct=float(np.median(100*np.abs(nominal)/ref)),median_shift_envelope_pct=float(np.median(100*(mx-mn)/ref))))
        # Independently evaluate random retained windows using direct summation and
        # a dense grid of 201 shifts, never interpreting grid extrema as exact.
        for k in rng.choice(len(ids),size=min(12,len(ids)),replace=False):
            for tr in [av,it]:
                for rule in ["pwl","left","right"]:
                    z=float(tr.integral(aa[k],bb[k],rule))
                    q=direct(tr.t,tr.v,aa[k],bb[k],rule)
                    test_errors.append(abs(z-q))
            grid=np.linspace(-D,D,201)
            d=it.integral(aa[k]+grid,bb[k]+grid)
            assert d.min()>=mn[k]-tol[k] and d.max()<=mx[k]+tol[k]
    return audit,rows,rules,decisions,test_errors

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--raw",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--flat",action="store_true")
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    m=json.loads(a.manifest.read_text());assert m["revision"]==REV and m["summary_verified"] is True and len(m["files"])==16
    inp=[f for f in m["files"] if f["path"].endswith("/results.json")]
    assert len(inp)==8 and len({run_id(f["path"]) for f in inp})==8
    source=[];support=[];shift=[];rules=[];dec=[];errors=[]
    for f in inp:
        path=f["path"]; run=run_id(path); local=a.raw/run/"results.json" if a.flat else a.raw/path
        h=sha(local);assert h==f["sha256"]==f["lfs_sha256"] and local.stat().st_size==f["bytes"]
        source.append(dict(run=run,path=path,bytes=f["bytes"],sha256=h,status="PASS"))
        r=json.loads(local.read_text()); q,w,e,t,err=analyze(r,run,h,f["bytes"])
        support+=q;shift+=w;rules+=e;dec+=t;errors+=err
        print(run,len(q),"scales; admitted windows",sum(z["supported"] for z in q),flush=True)
        del r
    assert max(errors)<1e-5
    for name,data in [("SOURCE_VERIFICATION",source),("WINDOW_SUPPORT",support),("SHIFT_COMPARISONS",shift),("INTERPOLATION_SENSITIVITY",rules),("CONTINUOUS_SHIFT_SIGN",dec)]:
        pd.DataFrame(data).to_csv(a.out/(name+".csv"),index=False,float_format="%.12g")
    status=dict(runs=len(source),files_verified=len(source),comparisons=len(shift),support_rows=len(support),attempted=sum(x["attempted"] for x in support),supported=sum(x["supported"] for x in support),direct_scalar_tests=len(errors),max_direct_absolute_error_J=max(errors),dense_shift_grid_tests=len(errors)//6,status="PASS",role="finite-record numerical comparison; no calibrated physical validation")
    (a.out/"STATUS.json").write_text(json.dumps(status,indent=2)+"\n")
    print(status)
if __name__=="__main__":main()
