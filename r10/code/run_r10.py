#!/usr/bin/env python3
"""R10 fixed pilot; --flat accepts RUN_ID/results.json layout."""
import argparse,bisect,json,time
from pathlib import Path
from fractions import Fraction as F
import pandas as pd
from window_audit import run_id,sha,REV
from contrast import M,PAD,ERR,SCENARIOS,model,poly,generate_certificate,check,baselines,sign
from shift_gain import val
from gain_span_r05 import q,dot,valid
H=(F(1,10),F(1,2),F(1))
def exact_trace(r):
    tl=r['timeline'];s=q(tl['steady_state_start_time']);e=q(tl['steady_state_end_time'])-s
    assert r['num_gpus']==1 and set(tl['power']['device_average'])=={'0'}
    ar=tl['power']['device_average']['0'];t=[q(a)-s for a,b in ar];v=[q(b) for a,b in ar]
    assert len(t)>1 and all(a<b for a,b in zip(t,t[1:])) and all(z>=0 for z in v)
    return t,v,e
def support(t,v,a,b):
    if a<t[0] or b>t[-1] or b<=a:return 'unbracketed'
    l=bisect.bisect_right(t,a)-1;r=bisect.bisect_left(t,b)
    if any(t[i+1]-t[i]>F(1,2) for i in range(l,r)):return 'gap'
    if any(z<0 or z>M for z in v[l:r+1]):return 'virtual_band'
    return 'PASS'
def integ(t,v,a,b):
    if a==b:return F(0)
    assert t[0]<=a<b<=t[-1]
    l=bisect.bisect_right(t,a)-1;r=bisect.bisect_left(t,b);z=F(0)
    for i in range(l,r):
        x=max(a,t[i]);y=min(b,t[i+1]);assert x<y
        p=v[i];slope=(v[i+1]-p)/(t[i+1]-t[i]);z+=(y-x)*(p+slope*((x+y)/2-t[i]))
    return z
def select(t,v,e,h):
    counts={'boundary':0,'unbracketed':0,'gap':0,'virtual_band':0,'PASS':0};eligible=[];n=int(e//(2*h))
    for k in range(n):
        a=2*h*k;b=a+2*h
        reason='boundary' if a-PAD<0 or b+PAD>e else support(t,v,a-PAD,b+PAD)
        counts[reason]+=1
        if reason=='PASS':eligible.append(k)
    assert sum(counts.values())==n
    take=min(8,len(eligible));ids=[] if not take else [eligible[j*(len(eligible)-1)//(take-1)] for j in range(take)] if take>1 else [eligible[0]]
    assert len(ids)==len(set(ids));return ids,dict(attempted=n,**counts,selected=take)
def virtual(t,v,a,h,k,scenario):
    d,gl,gh=SCENARIOS[scenario];s=1 if k%2==0 else -1
    tau=s*F(1,100) if d else F(0);g=1+s*F(1,20) if gl!=gh else F(1)
    raw=[g*integ(t,v,a+j*h+tau,a+(j+1)*h+tau)+s*((-1)**j)*F(1,4) for j in range(2)]
    y=[F(round(z*10**6),10**6) for z in raw];m=model(h,scenario);i=next(i for i,(L,U) in enumerate(m.regions) if L<=tau<=U)
    A,b,box,objs,nodes=poly(m,i,y)
    x=[integ(t,v,a+val(l,tau),a+val(u,tau)) for l,u in zip(nodes,nodes[1:])]+[tau,1/g]
    assert valid(x,A,b,box)
    assert all(abs(yy-g*integ(t,v,a+j*h+tau,a+(j+1)*h+tau))<=ERR for j,yy in enumerate(y))
    assert dot(objs['D_max'],x)==integ(t,v,a+h,a+2*h)-integ(t,v,a,a+h)
    return y,i,x
def write_json(path,x):path.write_text(json.dumps(x,default=lambda z:str(z) if isinstance(z,F) else TypeError(),indent=2)+'\n')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--raw',type=Path,required=True);ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--flat',action='store_true');ap.add_argument('--run-index',type=int);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    m=json.loads(a.manifest.read_text());assert m['revision']==REV and m['summary_verified'] and len(m['files'])==16
    files=[f for f in m['files'] if f['path'].endswith('/results.json')];assert len(files)==8 and len({run_id(f['path']) for f in files})==8
    if a.run_index is not None:files=[files[a.run_index]]
    supportrows=[];rows=[];certs=[];sources=[];start=time.monotonic()
    for f in files:
        rid=run_id(f['path']);p=a.raw/rid/'results.json' if a.flat else a.raw/f['path'];hs=sha(p)
        assert hs==f['sha256']==f['lfs_sha256'] and p.stat().st_size==f['bytes']
        sources.append(dict(run=rid,path=f['path'],bytes=f['bytes'],sha256=hs,status='PASS'))
        r=json.loads(p.read_text());t,v,e=exact_trace(r);del r
        for h in H:
            ids,ledger=select(t,v,e,h);supportrows.append(dict(run=rid,horizon_s=float(h),**ledger))
            for k in ids:
                origin=2*h*k
                for scenario in SCENARIOS:
                    y,i,x=virtual(t,v,origin,h,k,scenario);c=generate_certificate(h,scenario,y)
                    out,inner,truth,qa=check(h,scenario,y,c,i,x);bounds=baselines(h,scenario,y,out)
                    for name,(L,U) in bounds.items():assert L<=truth<=U,(rid,h,k,scenario,name,L,truth,U)
                    J=bounds['joint'];B=bounds['combined'];assert J[0]<=J[1]
                    assert J[0]>=B[0]-F(1,10**6) and J[1]<=B[1]+F(1,10**6)
                    if scenario=='gain_only':assert sign(J)==sign(bounds['simple']), (y,J,bounds['simple'])
                    decisions={name:sign(bd) for name,bd in bounds.items()};actual=sign((truth,truth));nominal=sign((y[1]-y[0],y[1]-y[0]))
                    assert all(d=='unresolved' or d==actual for d in decisions.values())
                    row=dict(run=rid,horizon_s=float(h),pair_index=k,scenario=scenario,truth_delta_J=float(truth),nominal_sign=nominal,truth_sign=actual,inner_lower_J=float(inner[0]),inner_upper_J=float(inner[1]),both_signs_witnessed=inner[0]<0<inner[1],max_endpoint_gap_J=float(qa['max_gap']),all_objectives_exact=qa['exact_all'],regions=qa['regions'],empty_regions=qa['empty_regions'])
                    for name,(L,U) in bounds.items():row.update({name+'_lower_J':float(L),name+'_upper_J':float(U),name+'_width_J':float(U-L),name+'_sign':decisions[name]})
                    rows.append(row);certs.append(dict(run=rid,h=str(h),pair_index=k,scenario=scenario,y=y,truth_region=i,truth_witness=x,regions=c))
        print(rid,'cumulative cases',len(rows),'elapsed',round(time.monotonic()-start,1),flush=True)
    for name,rs in [('PAIR_SUPPORT',supportrows),('SOURCE_VERIFICATION',sources),('CONTRAST_RESULTS',rows)]:pd.DataFrame(rs).to_csv(a.out/(name+'.csv'),index=False,float_format='%.12g')
    write_json(a.out/'CERTIFICATES.json',certs);print('PASS',len(rows),'cases',flush=True)
if __name__=='__main__':main()
