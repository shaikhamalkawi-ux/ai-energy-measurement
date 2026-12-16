"""Retrospective conditional replay; exact integer arithmetic for observed counter.
Zero effective-timing uncertainty is a hypothetical scenario, not calibration.
Same R12 support and GPU-0 selection. No source bytes are republished.
"""
import argparse,hashlib,json,zipfile,io
from pathlib import Path
import numpy as np,pandas as pd
from numba import njit
from counter_geometry_r12 import scaled,nearest,HORIZONS
from known_time import triple_extrema,uniform_error_min
from fractions import Fraction
# Frozen before replay; raw cap = g_u M; g_u=1.1, for example 1200/600 W.
SCENARIOS=((1320,250_000_000),(1320,1_000_000_000),(1320,5_000_000_000),(660,1_000_000_000))
@njit
def stats(t,c,left,mid,right,cap,b):
    N=len(left);o=np.zeros((N,3,8),dtype=np.int64)
    for q in range(N):
        l,m,r=left[q],mid[q],right[q];A=cap*(t[m]-t[l]);B=cap*(t[r]-t[m]);ts=(t[l],t[m],t[r]);base=c[l]
        # Choose at most one internal reading by longest span, nearest temporal midpoint, ties earlier.
        a,z=l,m
        if t[r]-t[m]>t[m]-t[l]:a,z=m,r
        if z-a<2:a,z=(m,r) if a==l else (l,m)
        extra=-1
        if z-a>=2:
            best=2**62
            for j in range(a+1,z):
                d=abs(2*(t[j]-t[a])-(t[z]-t[a]))
                if d<best:best=d;extra=j
        for mode in range(3):
            L=np.full(3,-2**62,np.int64);U=np.full(3,2**62,np.int64)
            max_c=-2**62;min_v=2**62;violation=0;reads=0
            for j in range(l,r+1):
                if mode!=2 and j!=l and j!=m and j!=r and not(mode==1 and j==extra):continue
                v=c[j]-base;K=cap*(t[j]-t[l]);reads+=1
                max_c=max(max_c,v);min_v=min(min_v,v-K);violation=max(violation,max_c-v,v-K-min_v)
                for a0 in range(3):
                    delta=cap*(t[j]-ts[a0]);L[a0]=max(L[a0],v-b-max(delta,0));U[a0]=min(U[a0],v+b+max(-delta,0))
            o[q,mode,0]=violation;o[q,mode,1]=reads
            if violation>2*b:continue
            # Attaining raw extrema, stored as nonnegative span energies for exact mean comparisons.
            x=U[1];o[q,mode,2]=x-max(L[0],x-A);o[q,mode,3]=max(L[2],x)-x
            x=L[1];o[q,mode,4]=x-min(U[0],x);o[q,mode,5]=min(U[2],x+B)-x
            o[q,mode,6]=1
    return o

def summarize(o,a,b,err,estimand):
    # status 0=inconsistent, 1=unresolved, 2=positive, 3=negative
    f=o[:,:,6]==1
    if estimand=='energy':lo=o[:,:,3]-o[:,:,2];hi=o[:,:,5]-o[:,:,4]
    else:
        # Python bigint cross multiplication keeps signs and endpoint comparisons exact.
        A=a.astype(object)[:,None];B=b.astype(object)[:,None]
        lo=o[:,:,3].astype(object)*A-o[:,:,2].astype(object)*B
        hi=o[:,:,5].astype(object)*A-o[:,:,4].astype(object)*B
    assert np.all(~f | (lo<=hi));strict=f&((lo>0)|(hi<0));s=np.where(~f,0,np.where(lo>0,2,np.where(hi<0,3,1)))
    d={"pairs":len(a),"four_available":int((o[:,1,1]==4).sum()),"all_extra_available":int((o[:,2,1]>3).sum()),"all_read_count_sum":int(o[:,2,1].sum()),"nominal_all_cap_compatible":int((o[:,2,0]==0).sum())}
    for k,n in enumerate(('three','four','all')):
        d.update({n+'_admitted':int(f[:,k].sum()),n+'_strict':int(strict[:,k].sum()),n+'_unresolved':int((s[:,k]==1).sum()),n+'_inconsistent':int((~f[:,k]).sum())})
        if k:
            common=f[:,0]&f[:,k];assert np.all(~f[:,k]|f[:,0]);assert np.all(~common|((lo[:,k]>=lo[:,0])&(hi[:,k]<=hi[:,0])));assert np.all(~(common&strict[:,0])|(s[:,k]==s[:,0]));
            d[n+'_extra_rejections']=int((f[:,0]&~f[:,k]).sum());d[n+'_new_strict']=int((common&~strict[:,0]&strict[:,k]).sum());d[n+'_narrower']=int((common&((lo[:,k]>lo[:,0])|(hi[:,k]<hi[:,0]))).sum());d[n+'_base_strict_common']=int((common&strict[:,0]).sum());d[n+'_bmin_increased']=int((o[:,k,0]>o[:,0,0]).sum())
    good=(o[:,2,0]==0);assert np.all(~good|((lo[:,0]==lo[:,2])&(hi[:,0]==hi[:,2])));assert np.all(~f[:,2]|f[:,1]);assert np.all(~f[:,1]|f[:,0]);return d

def replay(archive,out):
    out=Path(out);out.mkdir(exist_ok=True);rows=[];count=0;series=0;retained=0;equal=0;maxv=0;crosschecks=0
    with zipfile.ZipFile(archive) as z:
        man=next(n for n in z.namelist() if n.endswith('DATA_MANIFEST_GPU_ALL.json'));root=man.rsplit('/',1)[0];entries=json.loads(z.read(man))
        for e in entries:
            raw=z.read(root+'/'+e['path']);assert hashlib.sha256(raw).hexdigest()==e['sha256'];df=pd.read_csv(io.BytesIO(raw),usecols=['TimestampNanoSeconds','GPU Index','Name','Energy (J)'],converters={'Energy (J)':lambda s:scaled(s,6)})
            count+=len(df);series+=df['GPU Index'].nunique();d=df[df['GPU Index']==0];t=d.TimestampNanoSeconds.to_numpy(np.int64);t=t-t[0];c=d['Energy (J)'].to_numpy(np.int64);assert int(c.max())*1000+1320*int(t[-1])+10_000_000_000<2**61;c=(c-c[0])*1000;dt=np.diff(t);assert (dt>0).all() and (np.diff(c)>=0).all()
            run=Path(e['path']).parent.name;hw=d.Name.iloc[0]
            for h in HORIZONS:
                start=np.arange(t[-1]//(2*h),dtype=np.int64)*2*h;l,m,r=nearest(t,start),nearest(t,start+h),nearest(t,start+2*h);gap=np.r_[0,np.cumsum(dt>h)];ok=(l<m)&(m<r)&(np.maximum.reduce([abs(t[l]-start),abs(t[m]-start-h),abs(t[r]-start-2*h)])<=h//10)&(gap[r]==gap[l]);l,m,r=l[ok],m[ok],r[ok];a,b=t[m]-t[l],t[r]-t[m];retained+=len(l);equal+=int((a==b).sum());
                if not len(l):continue
                for cap,err in SCENARIOS:
                    o=stats(t,c,l,m,r,cap,err);maxv=max(maxv,int(o[:,:,0].max()))
                    # First, middle and last eligible pairs, fixed by indices, independently checked
                    # with pure-Python exact envelopes, not the compiled replay implementation.
                    for q in sorted(set((0,len(l)//2,len(l)-1))):
                        i,j,k=map(int,(l[q],m[q],r[q]));aa,zz=(i,j) if t[j]-t[i]>=t[k]-t[j] else (j,k)
                        if zz-aa<2:aa,zz=(j,k) if aa==i else (i,j)
                        extra=min(range(aa+1,zz),key=lambda e:(abs(2*int(t[e])-int(t[aa])-int(t[zz])),e),default=None)
                        for mode,ids in enumerate(([i,j,k],sorted([i,j,k]+([extra] if extra is not None else [])),list(range(i,k+1)))):
                            K=[cap*int(t[e]-t[i]) for e in ids];rr=[int(c[e]-c[i]) for e in ids];idx=tuple(ids.index(e) for e in (i,j,k));raw=triple_extrema(K,rr,[err]*len(ids),idx)
                            assert 2*uniform_error_min(K,rr)==int(o[q,mode,0]);assert (raw is not None)==bool(o[q,mode,6]);assert len(ids)==int(o[q,mode,1])
                            if raw is not None:
                                assert raw[0]==int(o[q,mode,3])-int(o[q,mode,2]) and raw[1]==int(o[q,mode,5])-int(o[q,mode,4])
                                a0,b0=int(t[j]-t[i]),int(t[k]-t[j]);raw_mean=triple_extrema(K,rr,[err]*len(ids),idx,b0,a0)
                                assert raw_mean[0]==int(o[q,mode,3])*a0-int(o[q,mode,2])*b0 and raw_mean[1]==int(o[q,mode,5])*a0-int(o[q,mode,4])*b0
                            crosschecks+=1
                    for est in ('energy','mean'):
                        result=summarize(o,a,b,err,est);rows.append(dict(run=run,hardware=hw,horizon_ms=h/1e6,raw_cap_W=cap,read_error_J=err/1e9,estimand=est,**result))
        assert len(entries)==336 and count==5049604 and series==462 and retained==205524 and equal==713
    df=pd.DataFrame(rows);df.to_csv(out/'by_run.csv',index=False);keys=['raw_cap_W','read_error_J','estimand'];metrics=list(df.columns[6:]);df.groupby(keys)[metrics].sum().reset_index().to_csv(out/'summary.csv',index=False);df.groupby(keys+['horizon_ms'])[metrics].sum().reset_index().to_csv(out/'by_horizon.csv',index=False);df.groupby(keys+['hardware'])[metrics].sum().reset_index().to_csv(out/'by_hardware.csv',index=False);status=dict(source_runs=len(entries),all_source_rows=count,gpu_series=series,retained_pairs=retained,equal_duration=equal,raw_sha256_verified=len(entries),scenarios=len(SCENARIOS),pair_scenario_estimand_evaluations=retained*len(SCENARIOS)*2,maximum_required_common_error_J=maxv/2e9,arithmetic='exact integer nJ and ns; bigint mean contrast',integer_replay_crosschecks=crosschecks,status='PASS');(out/'replay_status.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status,indent=2));print(df.groupby(keys)[['pairs','three_admitted','three_strict','four_extra_rejections','four_new_strict','all_admitted','all_strict','all_extra_rejections','all_new_strict','all_narrower','nominal_all_cap_compatible']].sum().to_string())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('out');a=p.parse_args();replay(a.archive,a.out)
