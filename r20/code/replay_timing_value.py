"""Frozen retrospective panel. Select all action times before revealing candidate values."""
import argparse,hashlib,io,json,time,zipfile,re
from pathlib import Path
import numpy as np,pandas as pd
from counter_geometry_r12 import scaled,nearest,HORIZONS,R01_HASH
from timing_value import hull,prospective,timing_floor,disclosed_shift_width,SCALE
from known_time import triple_extrema
CAP=1320; ERR=10**9; DELTAS=(0,20_000_000); RATES=('10ms','50ms','500ms'); WEIGHTS=(1,-2,1)
def j(x):return float(x/SCALE)
def cls(x):return 'INCONSISTENT' if x is None else ('POSITIVE' if x[0]>0 else 'NEGATIVE' if x[1]<0 else 'UNRESOLVED')
def pick_panel(archive,out):
    cases=[];frozen=[];seen=set();total=0
    with zipfile.ZipFile(archive) as z:
        man=next(n for n in z.namelist() if n.endswith('DATA_MANIFEST_GPU_ALL.json'));root=man.rsplit('/',1)[0];entries=json.loads(z.read(man))
        for e in sorted(entries,key=lambda a:a['path']):
            p=e['path'];host=p.split('/')[2];m=re.search(r'GPU_luD_([^_]+)_',p)
            if not m or m.group(1) not in RATES or (host,m.group(1)) in seen:continue
            rate=m.group(1);seen.add((host,rate));raw=z.read(root+'/'+p);assert hashlib.sha256(raw).hexdigest()==e['sha256'];total+=1
            df=pd.read_csv(io.BytesIO(raw),usecols=['TimestampNanoSeconds','GPU Index','Name','Energy (J)'],converters={'Energy (J)':lambda s:scaled(s,6)});d=df[df['GPU Index']==0];t=d.TimestampNanoSeconds.to_numpy(np.int64);t=t-t[0];c=d['Energy (J)'].to_numpy(np.int64);dt=np.diff(t);assert np.all(dt>0)
            for h in HORIZONS:
                starts=np.arange(t[-1]//(2*h),dtype=np.int64)*2*h;l,m,r=nearest(t,starts),nearest(t,starts+h),nearest(t,starts+2*h);gap=np.r_[0,np.cumsum(dt>h)];ok=(l<m)&(m<r)&(np.maximum.reduce([abs(t[l]-starts),abs(t[m]-starts-h),abs(t[r]-starts-2*h)])<=h//10)&(gap[r]==gap[l]);eligible=np.flatnonzero(ok)
                ident=dict(source_path=p,source_sha256=e['sha256'],hardware=str(d.Name.iloc[0]),rate=rate,horizon_ms=h//10**6)
                if not len(eligible):frozen.append(dict(**ident,status='NO_RETAINED_PAIR'));continue
                q=int(eligible[len(eligible)//2]);i,k,z0=map(int,(l[q],m[q],r[q]));cand=set()
                for a,b in ((i,k),(k,z0)):
                    for f in (1,2,3):
                        if b-a>1:cand.add(min(range(a+1,b),key=lambda idx:(abs(4*(int(t[idx])-int(t[a]))-f*(int(t[b])-int(t[a]))),idx)))
                cand=sorted(cand);a,b=(i,k) if t[k]-t[i]>=t[z0]-t[k] else (k,z0)
                if b-a<2:a,b=(k,z0) if a==i else (i,k)
                mid=min(range(a+1,b),key=lambda idx:(abs(2*(int(t[idx])-int(t[a]))-(int(t[b])-int(t[a]))),idx),default=None);assert mid is None or mid in cand
                row=dict(**ident,status='SELECTED' if cand else 'NO_INTERIOR_READ',pair_index=q,old_indices=[i,k,z0],candidate_indices=cand,midpoint_index=mid,old_ns=[int(t[v]-t[i]) for v in (i,k,z0)],candidate_ns=[int(t[v]-t[i]) for v in cand]);frozen.append(row);cases.append((row,[int(c[v]-c[i])*1000 for v in (i,k,z0)],{v:int(c[v]-c[i])*1000 for v in cand}))
    assert total==12 and len(frozen)==36
    (out/'panel_manifest.json').write_text(json.dumps(frozen,indent=2)+'\n');return cases,total

def replay(archive,out):
    start=time.perf_counter();out=Path(out);out.mkdir(exist_ok=True,parents=True);assert hashlib.sha256(Path(archive).read_bytes()).hexdigest()==R01_HASH
    cases,n=pick_panel(archive,out);rows=[];acts=[];count=0;certs=0
    for num,(case,y,hidden) in enumerate(cases):
        tt=[CAP*v for v in case['old_ns']];bb=[ERR]*3;can=[CAP*v for v in case['candidate_ns']];ids=case['candidate_indices'];idx=case['midpoint_index'];mid=ids.index(idx) if idx is not None else None
        for d in DELTAS:
            de=CAP*d;base=hull(tt,y,bb,tt,WEIGHTS,de);common=dict(panel_id=num+1,hardware=case['hardware'],rate=case['rate'],horizon_ms=case['horizon_ms'],delta_ms=d//10**6,candidates=len(can))
            if base is None:rows.append(dict(**common,status='BASE_INCONSISTENT'));continue
            lo,hi,nlp=base;certs+=nlp;W=hi-lo;F=timing_floor(tt,y,bb,tt,WEIGHTS,de);certs+=2;disclose,nlp=disclosed_shift_width(tt,y,bb,tt,WEIGHTS,de);certs+=nlp;assert 0<=F<=W and 0<=disclose<=W
            if d==0:assert (lo,hi)==triple_extrema(tt,y,bb,(0,1,2))[:2]
            if not can:rows.append(dict(**common,status='NO_INTERIOR_READ',base_width_J=j(W),floor_J=j(F),timing_disclosed_width_J=j(disclose),base_class=cls(base)));continue
            scores=[]
            for a in can:
                v,nlp=prospective(tt,y,bb,tt,WEIGHTS,de,[a],[ERR]);certs+=nlp;assert F<=v<=W
                if d==0:assert v==W
                scores.append(v)
            best=min(range(len(can)),key=lambda k:(scores[k],can[k]));assert scores[best]<=scores[mid]
            post={}
            for label,k in [('best',best),('midpoint',mid)]:
                tnew,ynew,bnew=zip(*sorted(list(zip(tt,y,bb))+[(can[k],hidden[ids[k]],ERR)]));p=hull(tnew,ynew,bnew,tt,WEIGHTS,de);post[label]=p
                if p is not None:certs+=p[2];assert lo<=p[0]<=p[1]<=hi and p[1]-p[0]<=scores[k]
                if d==0:
                    oracle=triple_extrema(list(tnew),list(ynew),list(bnew),tuple(tnew.index(x) for x in tt));assert (p is None)==(oracle is None);assert p is None or p[:2]==oracle[:2]
            rec=dict(**common,status='EVALUATED',base_width_J=j(W),floor_J=j(F),timing_disclosed_width_J=j(disclose),best_width_J=j(scores[best]),midpoint_width_J=j(scores[mid]),best_candidate_ns=case['candidate_ns'][best],midpoint_candidate_ns=case['candidate_ns'][mid],guaranteed_gain_J=j(W-scores[best]),advantage_over_midpoint_J=j(scores[mid]-scores[best]),base_class=cls(base))
            for name,p in post.items():rec[name+'_post_class']=cls(p);rec[name+'_post_width_J']=None if p is None else j(p[1]-p[0])
            rows.append(rec)
            for k,v in enumerate(scores):acts.append(dict(**common,candidate_ns=case['candidate_ns'][k],exact_width_nJ=str(v),width_J=j(v),selected=k==best,midpoint=k==mid))
            count+=1
        if (num+1)%6==0:print('panel',num+1,'of',len(cases),'certified LPs',certs,flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'panel_results.csv',index=False);pd.DataFrame(acts).to_csv(out/'candidate_results.csv',index=False)
    res=dict(archive_sha256=R01_HASH,source_files=n,planned_panel_cells=36,retained_panel_cells=len(cases),scenario_rows=len(rows),evaluated_rows=count,exact_primal_dual_certified_LPs=certs,runtime_s=time.perf_counter()-start,cap_raw_W=CAP,error_raw_J=ERR/SCALE,delta_ms=[d//10**6 for d in DELTAS],status='PASS',groups=[])
    for d,g in df.groupby('delta_ms'):
        e=g[g.status=='EVALUATED'];v=g[g.status!='BASE_INCONSISTENT'];rec=dict(delta_ms=int(d),retained=len(g),base_inconsistent=int((g.status=='BASE_INCONSISTENT').sum()),no_interior=int((g.status=='NO_INTERIOR_READ').sum()),evaluated=len(e),positive_guaranteed_gain=int((e.guaranteed_gain_J>0).sum()),better_than_midpoint=int((e.advantage_over_midpoint_J>0).sum()),timing_floor_positive=int((v.floor_J>0).sum()),timing_disclosure_reduces_width=int((v.timing_disclosed_width_J<v.base_width_J-1e-10).sum()),median_base_width_J=float(v.base_width_J.median()),median_best_width_J=float(e.best_width_J.median()),median_floor_J=float(v.floor_J.median()),median_timing_disclosed_width_J=float(v.timing_disclosed_width_J.median()),max_guaranteed_gain_J=float(e.guaranteed_gain_J.max()),max_advantage_over_midpoint_J=float(e.advantage_over_midpoint_J.max()))
        for label in ('best','midpoint'):
            rec[label+'_new_rejections']=int((e[label+'_post_class']=='INCONSISTENT').sum());rec[label+'_new_strict']=int(((e.base_class=='UNRESOLVED') & e[label+'_post_class'].isin(['POSITIVE','NEGATIVE'])).sum());rec[label+'_narrower']=int((e[label+'_post_width_J']<e.base_width_J-1e-10).sum())
        res['groups'].append(rec)
    (out/'replay_status_R16B.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('out');a=p.parse_args();replay(a.archive,a.out)
