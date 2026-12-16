#!/usr/bin/env python3
"""PowerSensor3 archive transfer: recorded power comparisons, not calibrated counter tests.
python code/ps3_transfer.py ORIGINAL_ZIP OUTPUT_DIR
"""
import sys, hashlib, zipfile, json, math, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from yang_transfer import Curve, MODES
from stuttgart_contrast import HORIZONS, SHIFTS, MARGINS, PAD, TOL, sign
SHA='a9370c5953ec7b059fb30b09709811f08bc1aa4f1dace4ba63bff99b9b54a97b'
PREFIX='nlesc-recruit-powersensor3-results-9d55bab/'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load_pmt(z,n):
    data=[];marks=[];pending=[]
    for l in z.read(n).decode().splitlines()[1:]:
        a=l.split()
        if a[0]=='M':pending.append((a[2].strip('"'),float(a[1]),float(data[-1][0]) if data else None))
        else:
            row=list(map(float,a));data.append(row)
            for m,r,p in pending:marks.append((m,r,p,row[0]))
            pending=[]
    for m,r,p in pending:marks.append((m,r,p,None))
    a=np.array(data);assert np.all(np.diff(a[:,0])>0) and np.isfinite(a).all()
    return a,marks
# Independent cumulative quadrature evaluator plus quadratic interpolation at all shift knots.
def oracle(tr,t,h,d):
    knots=tr.breaks(t,h,d)
    if tr.mode=='linear':y=tr.p;c=cumulative_trapezoid(y,tr.t,initial=0.)
    else:y=tr.p[:-1] if tr.mode=='left' else tr.p[1:];c=np.r_[0,np.cumsum(y*np.diff(tr.t))]
    def F(x):
        x=np.asarray(x);j=np.clip(np.searchsorted(tr.t,x,side='right')-1,0,len(tr.t)-2);dt=x-tr.t[j]
        if tr.mode=='linear':return c[j]+0.5*dt*(y[j]+np.interp(x,tr.t,y))
        return c[j]+dt*y[j]
    def D(s):return F(t+2*h+s)-2*F(t+h+s)+F(t+s)
    f=D(knots);lo=float(f.min());hi=float(f.max())
    if tr.mode=='linear' and len(knots)>1:
        fm=D((knots[:-1]+knots[1:])/2);a=2*(f[:-1]+f[1:]-2*fm);b=f[1:]-f[:-1]-a
        q=np.divide(-b,2*a,out=np.zeros_like(b),where=np.abs(a)>1e-12);k=(q>0)&(q<1)
        if k.any():v=D(knots[:-1][k]+q[k]*np.diff(knots)[k]);lo=min(lo,float(v.min()));hi=max(hi,float(v.max()))
    return lo,hi

def main(archive,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);assert sha(archive)==SHA
    rows=[];ledger=[];marks=[];meta=[];manifest=[];qa=dict(direct_checks=0,oracle_checks=0,dense_checks=0,direct_max_abs_J=0.,oracle_max_abs_J=0.)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for f in [x for x in z.namelist() if '/PMT/' in x and x.endswith('.log')]+[PREFIX+'PMT/plot.py',PREFIX+'CITATION.cff',PREFIX+'LICENSE',PREFIX+'README.md']:
            b=z.read(f);manifest.append(dict(member=f,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
        for capture,files in [('ad4000',['nvml']),('w7700',['rocm','amdsmi'])]:
            root=PREFIX+'PMT/'+capture+'/';a=pd.read_csv(z.open(root+'pmt-powersensor3.log'),sep=r'\s+',usecols=['marker','time','power_total'])
            assert a.marker.isin(['S','s','e']).all() and np.all(np.diff(a.time)>0)
            rt=a.time.to_numpy();rp=a.power_total.to_numpy();assert np.isfinite(rp).all() and (rp>=0).all()
            origin=math.floor(rt[0]);data={'ps3':(rt-origin,rp)};rm=a[a.marker!='S']
            for i,(m,t) in enumerate(zip(rm.marker,rm.time)):marks.append(dict(capture=capture,channel='ps3',index=i,label=m,source_relative_s='',preceding_host_s=t,following_host_s=t))
            meta.append(dict(capture=capture,channel='ps3',samples=len(rt),markers=len(rm),first_host_s=rt[0],last_host_s=rt[-1],max_gap_s=np.diff(rt).max(),median_gap_s=np.median(np.diff(rt))))
            for f in files:
                a,m=load_pmt(z,root+'pmt-'+f+'.log');assert (a[:,1:]>=0).all()
                for i,(label,r,p,n) in enumerate(m):marks.append(dict(capture=capture,channel=f,index=i,label=label,source_relative_s=r,preceding_host_s=p,following_host_s=n))
                meta.append(dict(capture=capture,channel=f,samples=len(a),markers=len(m),first_host_s=a[0,0],last_host_s=a[-1,0],max_gap_s=np.diff(a[:,0]).max(),median_gap_s=np.median(np.diff(a[:,0]))))
                if f=='nvml':data['nvml_instant']=(a[:,0]-origin,a[:,1]);data['nvml_average']=(a[:,0]-origin,a[:,2])
                else:data[f]=(a[:,0]-origin,a[:,1])
            start=max(t[0] for t,p in data.values());end=min(t[-1] for t,p in data.values());traces={(c,m):Curve(t,p,m) for c,(t,p) in data.items() for m in MODES}
            for h in HORIZONS:
                n=max(0,math.floor((end-start-2*PAD)/(2*h)+1e-12));retained=0
                for j in range(n):
                    t=start+PAD+2*h*j
                    if not all(tr.support(t-PAD,t+2*h+PAD) for (c,m),tr in traces.items() if m=='linear'):continue
                    retained+=1
                    for d in SHIFTS:
                        row=dict(capture=capture,h_s=h,pair=j,t_host_s=t+origin,delta_s=d)
                        for (c,m),tr in traces.items():
                            nom=float(tr.D(t,h,0));lo,hi=tr.hull(t,h,d);assert lo<=nom+TOL and hi>=nom-TOL
                            row.update({f'{c}_{m}_nom_J':nom,f'{c}_{m}_lo_J':lo,f'{c}_{m}_hi_J':hi})
                            if retained==1 or j==n-1:
                                for s in [-d,0.,d]:
                                    er=abs(tr.direct_D(t,h,s)-float(tr.D(t,h,s)));assert er<TOL;qa['direct_checks']+=1;qa['direct_max_abs_J']=max(qa['direct_max_abs_J'],er)
                                a,b=oracle(tr,t,h,d);er=max(abs(a-lo),abs(b-hi));assert er<TOL;qa['oracle_checks']+=1;qa['oracle_max_abs_J']=max(qa['oracle_max_abs_J'],er)
                                v=tr.D(t,h,np.linspace(-d,d,257));assert v.min()>=lo-TOL and v.max()<=hi+TOL;qa['dense_checks']+=1
                        rows.append(row)
                ledger.append(dict(capture=capture,h_s=h,first_common_host_s=start+origin,last_common_host_s=end+origin,attempted=n,retained=retained,excluded=n-retained))
    pairs=pd.DataFrame(rows);led=pd.DataFrame(ledger);assert len(pairs)==3*led.retained.sum()
    summaries=[]
    for (capture,d),g in pairs.groupby(['capture','delta_s']):
        channels=['nvml_instant','nvml_average'] if capture=='ad4000' else ['rocm','amdsmi']
        for h,gg in [('ALL',g),*list(g.groupby('h_s'))]:
            for scale in ([1.] if capture=='ad4000' else [1.,150/175]):
                for ch in channels:
                    for mode in (*MODES,'all_modes'):
                        for margin in MARGINS:
                            def s(c):
                                ms=MODES if mode=='all_modes' else [mode];sc=scale if c=='ps3' else 1.
                                lo=gg[[f'{c}_{m}_lo_J' for m in ms]].min(axis=1)*sc;hi=gg[[f'{c}_{m}_hi_J' for m in ms]].max(axis=1)*sc
                                return np.array([sign(l,u,margin) for l,u in zip(lo,hi)])
                            a,b=s('ps3'),s(ch);opp=int((a*b==-1).sum());same=int((a*b==1).sum());und=int((a*b==0).sum());assert opp+same+und==len(gg)
                            summaries.append(dict(capture=capture,channel=ch,h_s=h,delta_s=d,ps3_scale=scale,interpolation=mode,margin_J=margin,retained=len(gg),opposite=opp,same=same,unresolved=und))
    su=pd.DataFrame(summaries)
    for _,g in su.groupby(['capture','channel','h_s','ps3_scale','interpolation','margin_J']):
        g=g.sort_values('delta_s');assert g.retained.nunique()==1 and np.all(np.diff(g.opposite)<=0) and np.all(np.diff(g.same)<=0)
    for _,row in su[su.interpolation=='all_modes'].iterrows():
        g=su[(su.capture==row.capture)&(su.channel==row.channel)&(su.h_s==row.h_s)&(su.delta_s==row.delta_s)&(su.ps3_scale==row.ps3_scale)&(su.margin_J==row.margin_J)&(su.interpolation!='all_modes')];assert len(g)==3 and row.opposite<=g.opposite.min() and row.same<=g.same.min()
    # Within-software comparison on exactly the same supported pairs; no new reference assumptions.
    cross=[]
    for (cap,d),g in pairs.groupby(['capture','delta_s']):
        c1,c2=('nvml_instant','nvml_average') if cap=='ad4000' else ('rocm','amdsmi')
        for h,gg in [('ALL',g),*list(g.groupby('h_s'))]:
            for mode in (*MODES,'all_modes'):
                for margin in MARGINS:
                    def classify(c):
                        ms=MODES if mode=='all_modes' else [mode]
                        lo=gg[[f'{c}_{m}_lo_J' for m in ms]].min(axis=1);hi=gg[[f'{c}_{m}_hi_J' for m in ms]].max(axis=1)
                        return np.array([sign(l,u,margin) for l,u in zip(lo,hi)])
                    a,b=classify(c1),classify(c2);opp=int((a*b==-1).sum());same=int((a*b==1).sum());und=int((a*b==0).sum())
                    assert opp+same+und==len(gg)
                    cross.append(dict(capture=cap,channel1=c1,channel2=c2,h_s=h,delta_s=d,interpolation=mode,margin_J=margin,retained=len(gg),opposite=opp,same=same,unresolved=und,different_ternary=int((a!=b).sum())))
    cross=pd.DataFrame(cross)
    for _,g in cross.groupby(['capture','h_s','interpolation','margin_J']):
        g=g.sort_values('delta_s');assert g.retained.nunique()==1 and np.all(np.diff(g.opposite)<=0) and np.all(np.diff(g.same)<=0)
    for frame,name in [(cross,'ps3_within_software'),(pairs,'ps3_pairs'),(led,'ps3_support'),(su,'ps3_summary'),(pd.DataFrame(marks),'ps3_marker_ledger'),(pd.DataFrame(meta),'ps3_capture_metadata'),(pd.DataFrame(manifest),'ps3_source_manifest')]:frame.to_csv(out/(name+'.csv'),index=False)
    qa.update(status='PASS',archive_sha256=SHA,original_members_hashed=len(manifest),attempted=int(led.attempted.sum()),retained=int(led.retained.sum()),excluded=int(led.excluded.sum()),pair_scenario_rows=len(pairs),summary_rows=len(su),physical_counter_validation=False)
    (out/'ps3_QA.json').write_text(json.dumps(qa,indent=2)+'\n');print(json.dumps(qa,indent=2));print(su[(su.h_s=='ALL')&(su.margin_J.isin([0.,1.]))&(su.interpolation.isin(['linear','all_modes']))].to_string(index=False))
if __name__=='__main__':main(*sys.argv[1:])
