#!/usr/bin/env python3
"""R18 cross-source recorded-channel contrast persistence, not physical calibration.
Reproduce: python yang_transfer.py PATH_TO_R01_ZIP OUTPUT_DIR
All cases follow a fixed rule inherited from R17. Re-decode the pinned R01 originals.
"""
import argparse, csv, hashlib, json, math, subprocess, sys, tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from stuttgart_contrast import Trace, sign, TOL

ARCHIVE_SHA='fdb7f114d148e65c181f5ac2367b7b30a2c83cc9cca1200c97bbb190c5cf9cfd'
BASE='AI_Energy_Measurement_R01/literature/yang_pilot/'
H=[0.1,0.5,1.0]; DELTA=[0.,0.02,0.1]; MARGINS=[0.,0.1,1.]; PAD=0.1
MODES=('linear','left','right'); GPU=('instant','reported_draw')

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

class Curve(Trace):
    def __init__(self,t,p,mode):
        super().__init__(np.asarray(t),np.asarray(p)); self.mode=mode
        if mode!='linear':
            values=self.p[:-1] if mode=='left' else self.p[1:]
            self.values=values
            self.a=np.r_[0,np.cumsum(np.diff(self.t)*values)]
    def F(self,t):
        if self.mode=='linear': return super().F(t)
        t=np.asarray(t); i=np.clip(np.searchsorted(self.t,t,side='right')-1,0,len(self.t)-2)
        return self.a[i]+(t-self.t[i])*self.values[i]
    def breaks(self,t,h,d):
        knots=[-d,d]
        for a in (t,t+h,t+2*h):
            v=self.t[np.searchsorted(self.t,a-d):np.searchsorted(self.t,a+d,side='right')]-a
            knots.extend(v[(v>-d)&(v<d)])
        return np.unique(knots)
    def hull(self,t,h,d):
        if self.mode=='linear': return super().hull(t,h,d)
        v=self.D(t,h,self.breaks(t,h,d)); return float(v.min()),float(v.max())
    def direct(self,a,b):
        # Local integration using original knots; no cumulative-sum reuse.
        i=np.searchsorted(self.t,a,side='right'); j=np.searchsorted(self.t,b,side='left')
        tt=np.r_[a,self.t[i:j],b]
        if self.mode=='linear': return float(trapezoid(np.interp(tt,self.t,self.p),tt))
        mid=(tt[:-1]+tt[1:])/2
        k=np.clip(np.searchsorted(self.t,mid,side='right')-1,0,len(self.t)-2)
        return float(np.dot(np.diff(tt),self.values[k]))
    def direct_D(self,t,h,s): return self.direct(t+h+s,t+2*h+s)-self.direct(t+s,t+h+s)
    def direct_hull(self,t,h,d):
        if d==0:
            v=self.direct_D(t,h,0.);return v,v
        ss=self.breaks(t,h,d); vals=[self.direct_D(t,h,s) for s in ss]
        if self.mode=='linear':
            for l,u,f0,f1 in zip(ss[:-1],ss[1:],vals[:-1],vals[1:]):
                fm=self.direct_D(t,h,(l+u)/2); A=2*(f0+f1-2*fm);B=f1-f0-A
                if abs(A)>1e-13:
                    q=-B/(2*A)
                    if 0<q<1: vals.append(self.direct_D(t,h,l+q*(u-l)))
        return min(vals),max(vals)

def replay(archive,out):
    archive=Path(archive);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    assert sha(archive)==ARCHIVE_SHA
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(tmp)/'source';src.mkdir()
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if name.startswith(BASE) and not name.endswith('/'):
                    sub=Path(name[len(BASE):]); assert '..' not in sub.parts
                    f=src/sub;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(z.read(name))
        manifest=pd.read_csv(src/'SOURCE_MANIFEST.csv'); originals=[]
        for row in manifest.to_dict('records'):
            f=src/row['relative_path']; assert f.stat().st_size==row['bytes'] and sha(f)==row['sha256']; originals.append(row)
        before=pd.read_csv(src/'DERIVED_MANIFEST.csv')
        subprocess.run([sys.executable,str(src/'decode_paired_pilot.py')],check=True,stdout=subprocess.DEVNULL)
        after=pd.read_csv(src/'DERIVED_MANIFEST.csv');pd.testing.assert_frame_equal(before,after)
        for row in after.to_dict('records'):
            f=src/row['relative_path']; assert f.stat().st_size==row['bytes'] and sha(f)==row['sha256']
        rows=[]; ledger=[]; checks=0; direct_max=0.; hullchecks=0; hull_max=0.; densechecks=0
        for capture in ('A100_transient','A100_5050'):
            s=src/'decoded'/capture
            ref=pd.read_csv(s/'pmd_reference.csv.gz');gpu=pd.read_csv(s/'gpu_telemetry.csv.gz');events=pd.read_csv(s/'workload_events.csv')
            start,end=float(events.time_s.iloc[0]),float(events.time_s.iloc[-1]);dur=end-start
            assert start==0 and dur>0
            # Match R17: no samples outside the source's overall event interval.
            ref=ref.loc[(ref.time_s>=start)&(ref.time_s<end)];gpu=gpu.loc[(gpu.time_s>=start)&(gpu.time_s<end)]
            traces={}
            for mode in MODES:
                traces[('pmd',mode)]=Curve(ref.time_s,ref.power_w,mode)
                traces[('instant',mode)]=Curve(gpu.time_s,gpu.power_instant_w,mode)
                traces[('reported_draw',mode)]=Curve(gpu.time_s,gpu.power_draw_w,mode)
            for h in H:
                n=max(0,math.floor((dur-2*PAD)/(2*h)+1e-12));retained=0
                for j in range(n):
                    t=PAD+2*h*j
                    if not all(traces[(c,'linear')].support(t-PAD,t+2*h+PAD) for c in ('pmd','instant','reported_draw')):continue
                    retained+=1; row0=dict(capture=capture,h_s=h,pair=j,t_s=t)
                    for d in DELTA:
                        row=row0|dict(delta_s=d)
                        for c in ('pmd','instant','reported_draw'):
                            for m in MODES:
                                tr=traces[(c,m)];nom=float(tr.D(t,h,0.));lo,hi=tr.hull(t,h,d)
                                assert lo<=nom+TOL and hi>=nom-TOL
                                row.update({f'{c}_{m}_nom_J':nom,f'{c}_{m}_lo_J':lo,f'{c}_{m}_hi_J':hi})
                                if retained==1:
                                    for sh in (-d,0.,d):
                                        err=abs(tr.direct_D(t,h,sh)-float(tr.D(t,h,sh)));checks+=1;direct_max=max(direct_max,err);assert err<TOL
                                    dl,du=tr.direct_hull(t,h,d);err=max(abs(dl-lo),abs(du-hi));hullchecks+=1;hull_max=max(hull_max,err);assert err<TOL
                                    dense=tr.D(t,h,np.linspace(-d,d,257));densechecks+=1;assert dense.min()>=lo-TOL and dense.max()<=hi+TOL
                        rows.append(row)
                ledger.append(dict(capture=capture,h_s=h,duration_s=dur,attempted=n,retained=retained,excluded=n-retained,reference_rows=len(ref),gpu_rows=len(gpu)))
        pairs=pd.DataFrame(rows);led=pd.DataFrame(ledger); assert len(pairs)==3*led.retained.sum()
        summary=[]
        for group_cols in [['capture','h_s','delta_s'],['h_s','delta_s'],['delta_s']]:
            for key,g in pairs.groupby(group_cols):
                if not isinstance(key,tuple): key=(key,)
                meta={'capture':'ALL','h_s':'ALL'}|dict(zip(group_cols,key))
                for channel in GPU:
                    for margin in MARGINS:
                        for mode in (*MODES,'all_modes'):
                            def S(c):
                                if mode=='all_modes':
                                    lo=g[[f'{c}_{m}_lo_J' for m in MODES]].min(axis=1);hi=g[[f'{c}_{m}_hi_J' for m in MODES]].max(axis=1)
                                    ln=g[[f'{c}_{m}_nom_J' for m in MODES]].min(axis=1);hn=g[[f'{c}_{m}_nom_J' for m in MODES]].max(axis=1)
                                else:
                                    lo=g[f'{c}_{mode}_lo_J'];hi=g[f'{c}_{mode}_hi_J'];ln=hn=g[f'{c}_{mode}_nom_J']
                                return np.array([sign(l,u,margin) for l,u in zip(ln,hn)]),np.array([sign(l,u,margin) for l,u in zip(lo,hi)])
                            a,ar=S('pmd');b,br=S(channel);opp=a*b==-1;persistent=ar*br==-1
                            assert not np.any(persistent&~opp)
                            summary.append(meta|dict(channel=channel,margin_J=margin,interpolation=mode,retained=len(g),nominal_opposite=int(opp.sum()),nominal_same=int((a*b==1).sum()),nominal_unresolved=int((a*b==0).sum()),persistent_opposite=int(persistent.sum()),persistent_same=int((ar*br==1).sum()),either_unresolved=int((ar*br==0).sum())))
        su=pd.DataFrame(summary)
        for (_,_,c,margin,mode),g in su.groupby(['capture','h_s','channel','margin_J','interpolation']):
            g=g.sort_values('delta_s'); assert g.retained.nunique()==1 and np.all(np.diff(g.persistent_opposite)<=0) and np.all(np.diff(g.persistent_same)<=0)
        for _,row in su[su.interpolation=='all_modes'].iterrows():
            sub=su[(su.capture==row.capture)&(su.h_s==row.h_s)&(su.delta_s==row.delta_s)&(su.channel==row.channel)&(su.margin_J==row.margin_J)&(su.interpolation!='all_modes')]
            assert len(sub)==3 and row.persistent_opposite<=sub.persistent_opposite.min() and row.persistent_same<=sub.persistent_same.min()
        pairs.to_csv(out/'yang_pairs.csv',index=False);led.to_csv(out/'yang_support.csv',index=False);su.to_csv(out/'yang_summary.csv',index=False)
        (out/'yang_source_manifest.csv').write_text((src/'SOURCE_MANIFEST.csv').read_text())
        (out/'yang_decode_summary.json').write_text((src/'DECODE_SUMMARY.json').read_text())
        qa=dict(status='PASS',archive_sha256=ARCHIVE_SHA,original_files_verified=len(originals),decoded_files_verified=len(after),captures=2,attempted=int(led.attempted.sum()),retained=int(led.retained.sum()),excluded=int(led.excluded.sum()),pair_scenario_rows=len(pairs),direct_checks=checks,direct_max_abs_J=direct_max,independent_hull_checks=hullchecks,hull_max_abs_J=hull_max,dense_checks=densechecks,physical_counter_validation=False)
        (out/'yang_QA.json').write_text(json.dumps(qa,indent=2)+'\n');print(json.dumps(qa,indent=2));print(su[(su.capture=='ALL')&(su.h_s=='ALL')&(su.margin_J.isin([0.,1.]))&(su.interpolation.isin(['linear','all_modes']))].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('out');a=p.parse_args();replay(a.archive,a.out)
