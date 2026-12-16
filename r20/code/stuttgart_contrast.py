#!/usr/bin/env python3
"""Fixed-target recorded-channel sensitivity. No calibration or counter data.
Usage: python stuttgart_contrast.py SOURCE_DIR OUTPUT_DIR
"""
import sys, json, hashlib, math
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy.integrate import trapezoid

HORIZONS = [0.1, 0.5, 1.0]
SHIFTS = [0., 0.02, 0.1]
MARGINS = [0., 0.1, 1.]
PAD = max(SHIFTS)
GAP = 0.1
TOL = 1e-8 # numerical sign tolerance in J; not metrological uncertainty

class Trace:
    def __init__(self,t,p):
        self.t=np.asarray(t,dtype=float); self.p=np.asarray(p,dtype=float)
        assert len(t)>1 and np.all(np.diff(t)>0) and np.isfinite(p).all() and (p>=0).all()
        self.a=np.r_[0,np.cumsum(np.diff(t)*(p[:-1]+p[1:])/2)]
    def support(self,a,b):
        if a < self.t[0] or b > self.t[-1]: return False
        i=max(0,np.searchsorted(self.t,a,side='right')-1)
        j=min(len(self.t)-1,np.searchsorted(self.t,b,side='left'))
        return bool(np.max(np.diff(self.t[i:j+1]),initial=0.)<=GAP+1e-12)
    def F(self,t):
        t=np.asarray(t); i=np.clip(np.searchsorted(self.t,t,side='right')-1,0,len(self.t)-2)
        d=t-self.t[i]; slope=(self.p[i+1]-self.p[i])/(self.t[i+1]-self.t[i]); return self.a[i]+self.p[i]*d+0.5*slope*d*d
    def D(self,t,h,s):
        return self.F(t+2*h+s)-2*self.F(t+h+s)+self.F(t+s)
    def dD(self,t,h,s):
        return np.interp(t+2*h+s,self.t,self.p)-2*np.interp(t+h+s,self.t,self.p)+np.interp(t+s,self.t,self.p)
    def hull(self,t,h,delta):
        if delta==0:
            d=float(self.D(t,h,0.)); return d,d
        knots=[-delta,delta]
        for a in (t,t+h,t+2*h):
            v=self.t[np.searchsorted(self.t,a-delta):np.searchsorted(self.t,a+delta,side='right')]-a
            knots.extend(v[(v>-delta)&(v<delta)])
        s=np.unique(knots); d=self.dD(t,h,s); roots=[]
        for i in np.where(d[:-1]*d[1:]<0)[0]:
            roots.append(s[i]-(s[i+1]-s[i])*d[i]/(d[i+1]-d[i]))
        v=self.D(t,h,np.r_[s,roots]);return float(v.min()),float(v.max())
    def direct(self,a,b):
        v=self.t[(self.t>a)&(self.t<b)]; tt=np.r_[a,v,b];return float(trapezoid(np.interp(tt,self.t,self.p),tt))

def direct_hull(trace,t,h,delta):
    # Independent integration and quadratic interpolation on each shift segment.
    def contrast(s): return trace.direct(t+h+s,t+2*h+s)-trace.direct(t+s,t+h+s)
    if delta == 0:
        d=contrast(0.);return d,d
    breaks=sorted(set([-delta,delta]+[float(x-a) for a in (t,t+h,t+2*h) for x in trace.t if -delta < x-a < delta]))
    values=[]
    for l,u in zip(breaks[:-1],breaks[1:]):
        f0,fm,f1=contrast(l),contrast((l+u)/2),contrast(u)
        values.extend((f0,fm,f1))
        # q(v)=A*v*v+B*v+C, v in [0,1].
        A=2*(f0+f1-2*fm);B=f1-f0-A
        if abs(A)>1e-13:
            v=-B/(2*A)
            if 0<v<1: values.append(contrast(l+v*(u-l)))
    return min(values),max(values)

def sign(lo,hi,m=0): return 1 if lo>m+TOL else -1 if hi<-m-TOL else 0

def run(src,out):
    src,out=Path(src),Path(out);out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((src/'stuttgart_6516_checksum_manifest.json').read_text())['originals']; hash_rows=[]
    for row in manifest:
        f=src/row['filename'];sha=hashlib.sha256(f.read_bytes()).hexdigest();md5=hashlib.md5(f.read_bytes()).hexdigest()
        assert sha==row['sha256'] and md5==row['md5'] and f.stat().st_size==row['size_bytes'];hash_rows.append({'filename':f.name,'sha256':sha,'md5':md5,'bytes':f.stat().st_size})
    result=[]; ledger=[]; checks=0; maxerr=0.; densechecks=0; hullchecks=0; hullerr=0.
    for f in sorted(src.glob('*.h5')):
        tag=f.name[:14];capture={'20261002120643':'D3D11','20261002121122':'D3D12'}[tag]
        csv=pd.read_csv(next(src.glob(tag+'*csv')),sep='\t');assert set(csv.power_uid)==set(range(1,17)) and len(csv)==16
        with h5py.File(f) as hf:
            a=hf['samples'][:];sensors={int(x['source']):x for x in hf['sensors'][:]}
        assert sensors[24]['name']==b'BenchLab PCIE1 power' and sensors[33]['name']==b'BenchLab HPWR1 power' and b'NVML' in sensors[44]['name']
        for idx in [24,33,44]: assert sensors[idx]['reading_unit']==b'W'
        r1=a[a['source']==24];r2=a[a['source']==33];nv=a[a['source']==44];mark=a[a['source']==38]; assert np.array_equal(r1['timestamp'],r2['timestamp'])
        assert np.array_equal(mark['reading'], np.r_[0,np.column_stack((np.arange(1,17),np.zeros(16))).ravel()])
        for uid,start,end in zip(range(1,17),mark['timestamp'][1::2],mark['timestamp'][2::2]):
            dur=(int(end)-int(start))/1e7
            def trace(rows,p):
                keep=(rows['timestamp']>=start)&(rows['timestamp']<end)
                return Trace((rows['timestamp'][keep]-start).astype(float)/1e7,p[keep])
            rail=trace(r1,r1['reading'].astype(float)+r2['reading'].astype(float));gpu=trace(nv,nv['reading'].astype(float))
            for h in HORIZONS:
                n=max(0,int(math.floor((dur-2*PAD)/(2*h)+1e-12)));retained=0
                for j in range(n):
                    t=PAD+j*2*h;lo=t-PAD;hi=t+2*h+PAD
                    if not (rail.support(lo,hi) and gpu.support(lo,hi)): continue
                    retained+=1
                    dr=float(rail.D(t,h,0));dg=float(gpu.D(t,h,0));
                    for delta in SHIFTS:
                        lr,ur=rail.hull(t,h,delta);lg,ug=gpu.hull(t,h,delta)
                        assert lr<=dr+TOL and ur>=dr-TOL and lg<=dg+TOL and ug>=dg-TOL
                        result.append(dict(capture=capture,scope=uid,h_s=h,pair=j,delta_s=delta,rail_D_J=dr,nvml_D_J=dg,rail_lo_J=lr,rail_hi_J=ur,nvml_lo_J=lg,nvml_hi_J=ug))
                        if retained==1:
                            for tr,l,u in [(rail,lr,ur),(gpu,lg,ug)]:
                                for shift in (-delta,0.,delta):
                                    d=tr.direct(t+h+shift,t+2*h+shift)-tr.direct(t+shift,t+h+shift);err=abs(d-float(tr.D(t,h,shift)));maxerr=max(maxerr,err);assert err<TOL;checks+=1
                                dense=tr.D(t,h,np.linspace(-delta,delta,257));assert dense.min()>=l-TOL and dense.max()<=u+TOL;densechecks+=1
                                dl,du=direct_hull(tr,t,h,delta);he=max(abs(dl-l),abs(du-u));hullerr=max(hullerr,he);assert he<TOL;hullchecks+=1
                ledger.append(dict(capture=capture,scope=uid,h_s=h,duration_s=dur,attempted=n,retained=retained,excluded=n-retained))
    df=pd.DataFrame(result);ld=pd.DataFrame(ledger);assert len(df)==len(SHIFTS)*ld.retained.sum()
    rows=[]
    for (h,delta),g in df.groupby(['h_s','delta_s']):
        for m in MARGINS:
            a=np.array([sign(x,x,m) for x in g.rail_D_J]);b=np.array([sign(x,x,m) for x in g.nvml_D_J]);ar=np.array([sign(l,u,m) for l,u in zip(g.rail_lo_J,g.rail_hi_J)]);br=np.array([sign(l,u,m) for l,u in zip(g.nvml_lo_J,g.nvml_hi_J)])
            # Opposite strict signs after permitting both channels to move independently.
            opp=(a*b==-1);robust=(ar*br==-1);same=(a*b==1);assert not np.any(robust&~opp)
            rows.append(dict(h_s=h,delta_s=delta,margin_J=m,retained=len(g),nominal_opposite=int(opp.sum()),nominal_same=int(same.sum()),nominal_unresolved=int((a*b==0).sum()),persistent_opposite=int(robust.sum()),persistent_same=int((ar*br==1).sum()),either_unresolved=int((ar*br==0).sum()),opposite_becomes_unresolved=int((opp&~robust).sum()),rail_unresolved=int((ar==0).sum()),nvml_unresolved=int((br==0).sum())))
    summary=pd.DataFrame(rows)
    df.to_csv(out/'stuttgart_pairs.csv',index=False);ld.to_csv(out/'stuttgart_scope_ledger.csv',index=False);summary.to_csv(out/'stuttgart_summary.csv',index=False)
    # Whole-scope diagnostics are grouped in the prior R15; do not use pairs as independent trials.
    byscope=[]
    for (capture,scope,h,delta),g in df.groupby(['capture','scope','h_s','delta_s']):
        a=np.array([sign(x,x) for x in g.rail_D_J]);b=np.array([sign(x,x) for x in g.nvml_D_J]);ar=np.array([sign(l,u) for l,u in zip(g.rail_lo_J,g.rail_hi_J)]);br=np.array([sign(l,u) for l,u in zip(g.nvml_lo_J,g.nvml_hi_J)])
        byscope.append(dict(capture=capture,scope=scope,h_s=h,delta_s=delta,n=len(g),nominal_opposite=int((a*b==-1).sum()),persistent_opposite=int((ar*br==-1).sum()),either_unresolved=int((ar*br==0).sum())))
    pd.DataFrame(byscope).to_csv(out/'stuttgart_by_scope.csv',index=False)
    status=dict(status='PASS',original_files=hash_rows,scopes=32,attempted=int(ld.attempted.sum()),retained_pairs=int(ld.retained.sum()),excluded=int(ld.excluded.sum()),scenario_rows=len(df),direct_integral_checks=checks,max_abs_direct_error_J=maxerr,dense_grid_containment_checks=densechecks,independent_quadratic_hull_checks=hullchecks,max_abs_hull_error_J=hullerr,physical_counter_validation=False)
    (out/'stuttgart_QA.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status,indent=2));print(summary.to_string(index=False))
if __name__=='__main__':run(*sys.argv[1:])
