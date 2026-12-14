"""Private same-record replay; all comparisons are recorded-channel diagnostics.
No raw redistribution, calibrated counter validation, or live measurement claim.
"""
from pathlib import Path
import argparse,io,zipfile,json,hashlib
import pandas as pd,numpy as np,h5py
from design import costs,optimal,uniform,adaptive,radius
from replay_sampling import phase_max,posterior

class Trace:
    def __init__(self,t,p,gap):
        self.t=np.asarray(t,float);self.p=np.asarray(p,float);self.dt=np.diff(self.t);self.gap=gap
        assert len(self.t)>1 and np.all(self.dt>0) and np.all(np.isfinite(np.r_[self.t,self.p]))
        self.c=np.r_[0,np.cumsum(self.dt*(self.p[:-1]+self.p[1:])/2)]
        self.bad=np.r_[0,np.cumsum(self.dt>gap)]
    def integ(self,a,b):
        if not self.t[0]<=a<b<=self.t[-1]:return np.nan
        i=max(0,min(len(self.t)-2,np.searchsorted(self.t,a,side='right')-1));j=np.searchsorted(self.t,b,side='left')
        if self.bad[j]!=self.bad[i]:return np.nan
        def f(x):
            k=max(0,min(len(self.t)-2,np.searchsorted(self.t,x,side='right')-1));h=x-self.t[k]
            return self.c[k]+h*self.p[k]+h*h*(self.p[k+1]-self.p[k])/(2*self.dt[k])
        return float(f(b)-f(a))
    def fixed(self,a,b):
        if not np.isfinite(self.integ(a,b)):return None
        idx=np.flatnonzero((self.t>=a)&(self.t<=b))
        if len(idx)<5:return None
        return self.t[idx]-self.t[idx[0]],self.p[idx]

def main(rawdir,yang,ml,mlmanifest,out):
    rawdir=Path(rawdir);yang=Path(yang);out=Path(out);cmp=[];paths=[];source=[];mlmeta=[]
    def compare(source_name,run,ref,other,scope,a,b,other_label,scale=1.0):
        E=ref.integ(a,b)*scale;P=other.integ(a,b)
        cmp.append(dict(source=source_name,run=run,scope=scope,other=other_label,external_or_baseline_scale=scale,start_s=a,end_s=b,baseline_integral_J=E,other_integral_J=P,relative_difference=(P-E)/E if np.isfinite(E) and E>0 and np.isfinite(P) else np.nan,supported=bool(np.isfinite(E) and np.isfinite(P))))
    def replay_scopes(source_name,run,tr,scopes):
        for uid,a,b in scopes:
            vals=tr.fixed(a,b)
            if vals is not None:
                t,p=vals
                if np.min(p)>=0:paths.append((source_name,run,str(uid),t,p))
    def grid(tr1,tr2,dt=5):
        a=max(tr1.t[0],tr2.t[0]);b=min(tr1.t[-1],tr2.t[-1]);return [(str(i),a+i*dt,a+(i+1)*dt) for i in range(int((b-a)//dt))]
    # Yang original-byte decoder outputs reproduced by separately invoked archived code.
    for d in sorted((yang/'decoded').iterdir()):
        if not d.is_dir():continue
        e=pd.read_csv(d/'pmd_reference.csv.gz');t=pd.read_csv(d/'gpu_telemetry.csv.gz')
        ref=Trace(e.time_s,e.power_w,.01);ch=Trace(t.time_s,t.power_draw_w,.25)
        sc=grid(ref,ch,1.0)
        for uid,a,b in sc:compare('Yang',d.name,ref,ch,uid,a,b,'NVML power_draw')
        replay_scopes('Yang',d.name,ref,sc);source.append(dict(source='Yang',run=d.name,rows_ref=len(e),rows_software=len(t),scopes=len(sc)))
    # Stuttgart: original channel readings + timestamp-marker and matching TSV UID.
    for f in sorted(rawdir.glob('*power-power2-rayspheres.h5')):
        d=pd.read_csv(rawdir/f.name.replace('power-power2','timings-power2').replace('.h5','.csv'),sep='\t')
        with h5py.File(f) as hh:
            raw=hh['samples'][:];sensors=hh['sensors'][:];origin=int(raw['timestamp'].min())
            def tr(sid,gap):
                ar=raw[raw['source']==sid];return Trace((ar['timestamp']-origin)/1e7,ar['reading'],gap)
            p24=tr(24,.1);p33=tr(33,.1);assert np.array_equal(p24.t,p33.t)
            ref=Trace(p24.t,p24.p+p33.p,.1);nv=tr(44,.1);api=tr(43,.25)
            marks=raw[raw['source']==38];assert np.array_equal(marks['reading'],[0]+[i for k in range(1,17) for i in(k,0)]) and set(d.power_uid)==set(range(1,17))
            scopes=[(int(marks['reading'][i]),(int(marks['timestamp'][i])-origin)/1e7,(int(marks['timestamp'][i+1])-origin)/1e7) for i in range(1,33,2)]
            run='D3D11' if '120643' in f.name else 'D3D12'
            for uid,a,b in scopes:
                for name,ch in [('NVML',nv),('NVAPI',api)]:compare('Stuttgart',run,ref,ch,uid,a,b,name)
            replay_scopes('Stuttgart_candidate_rails',run,ref,scopes)
            source.append(dict(source='Stuttgart',run=run,rows_ref=len(ref.t),rows_software=len(nv.t)+len(api.t),scopes=len(scopes),raw_rows=len(raw),sha256=hashlib.file_digest(f.open('rb'),'sha256').hexdigest()))
    # PS3 original PMT log, all rows retained for recorded interpolation as in archived upstream method.
    with zipfile.ZipFile(rawdir/'powersensor3-results-v1.0.0.zip') as z:
        def nam(s):return next(x for x in z.namelist() if x.endswith(s))
        for run,channels in [('ad4000',['nvml']),('w7700',['rocm','amdsmi'])]:
            with z.open(nam(f'/PMT/{run}/pmt-powersensor3.log')) as f:
                ext=pd.read_csv(f,sep=r'\s+',usecols=['marker','time','power_total'])
            origin=float(ext.time.iloc[0]);ref=Trace(ext.time-origin,ext.power_total,.01);sw=0;sc=[]
            for cname in channels:
                lines=z.read(nam(f'/PMT/{run}/pmt-{cname}.log')).decode().splitlines()
                df=pd.read_csv(io.StringIO('\n'.join(l for l in lines if not l.startswith('M '))),sep=r'\s+')
                sw+=len(df)
                for col in df.columns[1:]:
                    ch=Trace(df.timestamp-origin,df[col],.25 if run=='ad4000' else .1);sc0=grid(ref,ch,5)
                    if not sc:sc=sc0
                    for uid,a,b in sc0:
                        compare('PowerSensor3',run,ref,ch,uid,a,b,cname+':'+col)
                        if run=='w7700':compare('PowerSensor3',run,ref,ch,uid,a,b,cname+':'+col,150/175)
            replay_scopes('PowerSensor3_raw',run,ref,sc);source.append(dict(source='PowerSensor3',run=run,rows_ref=len(ext),rows_software=sw,scopes=len(sc)))
    # Original ML.ENERGY results.json only, not raw request-level power labels.
    m=pd.read_csv(mlmanifest);seen=set()
    for f in sorted(Path(ml).glob('*.json')):
        dg=hashlib.file_digest(f.open('rb'),'sha256').hexdigest();match=m[m.sha256==dg];assert len(match)==1 and dg not in seen;seen.add(dg)
        d=json.load(f.open());tl=d['timeline'];origin=tl['benchmark_start_time'];run=f"{d['gpu_model']}_{'GPQA' if 'gpqa' in match.path.iloc[0] else 'IMAGE'}_{d['max_num_seqs']}"
        ch={}
        for key in ('device_average','device_instant'):
            a=np.array(tl['power'][key]['0']);ch[key]=Trace(a[:,0]-origin,a[:,1],.5)
        ref,ins=ch['device_average'],ch['device_instant']
        phases=[('presteady',0,tl['steady_state_start_time']-origin),('steady',tl['steady_state_start_time']-origin,tl['steady_state_end_time']-origin),('poststeady',tl['steady_state_end_time']-origin,tl['benchmark_end_time']-origin)]
        scopes=[]
        for phase,a,b in phases:
            # Fixed complete 5 s tiles; no extrapolation. At most 20 uniformly selected tiles per phase.
            n=int((b-a)//5);inds=np.unique(np.linspace(0,n-1,min(20,n),dtype=int)) if n>0 else []
            for i in inds:
                s=a+5*i;e=s+5;uid=f'{phase}:{i}';compare('ML.ENERGY',run,ref,ins,uid,s,e,'device_instant');scopes.append((uid,s,e))
        replay_scopes('ML.ENERGY_device_average',run,ref,scopes)
        source.append(dict(source='ML.ENERGY',run=run,rows_ref=len(ref.t),rows_software=len(ins.t),scopes=len(scopes),sha256=dg))
        mlmeta.append(dict(run=run,source_path=match.path.iloc[0],sha256=dg,model=d['model_id'],gpu=d['gpu_model'],duration_s=d['duration'],steady_s=d['steady_state_duration'],power_samples_avg=len(ref.t),power_samples_inst=len(ins.t)))
    pd.DataFrame(mlmeta).to_csv(out/'mlenergy_raw_scope.csv',index=False)
    pd.DataFrame(source).to_csv(out/'additional_source_inventory.csv',index=False)
    pd.DataFrame(cmp).to_csv(out/'additional_channel_integrals.csv',index=False)
    # Within each source/run, alternate supported scopes for a separate development/test replay.
    rows=[];priors=[]
    for key in sorted({(a,b) for a,b,_,_,_ in paths}):
        seq=[(uid,t,p) for a,b,uid,t,p in paths if (a,b)==key]
        if len(seq)<2:continue
        dev=seq[::2];test=seq[1::2];M=max(p.max() for _,t,p in dev);L=np.maximum(np.max([phase_max(t,p) for _,t,p in dev],axis=0),1e-12)
        priors.append(dict(source=key[0],run=key[1],dev_scopes=len(dev),test_scopes=len(test),M=M,L1=L[0],L2=L[1],L3=L[2]))
        for uid,t,p in test:
            br=np.linspace(0,t[-1],4);valid=p.max()<=M+1e-8 and np.all(phase_max(t,p)<=L+1e-8);truth=np.trapezoid(p,t);ix=uniform(t,min(65,len(t)));u=t[ix];v=p[ix];C=costs(u,br,L,M)
            for k in (5,9,17):
                if len(ix)<k:continue
                o,rr=optimal(C,k)
                for method,sel in [('optimal_phase',o),('uniform_time',uniform(u,k)),('adaptive_endpoint',adaptive(u,v,k))]:
                    j=ix[sel];r=radius(C,sel);lo,hi=posterior(t,p,j,br,L,M);est=np.trapezoid(p[j],t[j]);assert r>=rr-1e-7
                    if valid:assert lo-1e-5<=truth<=hi+1e-5 and hi-lo<=2*r+1e-5
                    rows.append(dict(source=key[0],run=key[1],scope=uid,reads=k,method=method,prior_compatible=valid,reference_J=truth,trap_relative=abs(est-truth)/truth if truth>0 else np.nan,design_radius_J=r,posterior_contains=bool(lo-1e-6<=truth<=hi+1e-6) if np.isfinite(lo) else False))
    frame=pd.DataFrame(rows);frame.to_csv(out/'additional_sampling_replay.csv',index=False);pd.DataFrame(priors).to_csv(out/'additional_sampling_priors.csv',index=False)
    summary=frame.groupby(['source','reads','method']).agg(n=('scope','size'),compatible=('prior_compatible','sum'),median_trap_rel=('trap_relative','median'),median_radius_J=('design_radius_J','median'),contains=('posterior_contains','sum')).reset_index()
    summary.to_csv(out/'additional_sampling_summary.csv',index=False)
    print(pd.DataFrame(source).to_string(index=False));print(summary.to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('rawdir');p.add_argument('yang');p.add_argument('ml');p.add_argument('manifest');p.add_argument('out');a=p.parse_args();main(a.rawdir,a.yang,a.ml,a.manifest,a.out)
