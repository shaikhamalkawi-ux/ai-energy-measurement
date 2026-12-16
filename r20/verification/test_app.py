#!/usr/bin/env python3
"""Cross-language check of the actual embedded browser engine against preserved R19 solvers."""
import json, random, subprocess, sys
from fractions import Fraction as F
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'cli'))
from known_time import triple_extrema, uniform_error_min, margin
from generalized_r15 import recover

rng=random.Random(192020);cases=[];expected=[]
# Exact decimal chain cases; compare to the independent preserved Python engine.
for q in range(600):
 n=rng.randrange(3,14);t=[F(0)];x=[F(rng.randrange(-100,100),10)];M=F(rng.randrange(0,80),10);gu=F(rng.choice([5,10,15,20]),10);gl=gu if q%2 else gu/2
 for i in range(n-1):
  dt=F(rng.randrange(1,8),10);t.append(t[-1]+dt);x.append(x[-1]+M*gu*dt*F(rng.randrange(0,11),10))
 b=[F(rng.randrange(0,6),10) for _ in t];r=[z+d*F(rng.randrange(-1,2)) for z,d in zip(x,b)]
 if q%4==0:r[rng.randrange(n)]+=F(rng.randrange(10,60),10)
 idx=sorted(rng.sample(range(n),3));target='energy' if q%2 else 'mean_power';m=F(rng.randrange(0,9),10)
 def dec(x):
  return f'{float(x):.10f}'.rstrip('0').rstrip('.') or '0'
 csv='time_s,counter_J,error_J\n'+'\n'.join(','.join(dec(z) for z in row) for row in zip(t,r,b))
 cases.append(dict(mode='chain',csv=csv,M=dec(M),gl=dec(gl),gu=dec(gu),margin=dec(m),target=target,knots=[dec(t[i]) for i in idx]))
 # Decimal text is authoritative, not binary float.
 t,r,b=[[F(dec(z)) for z in p] for p in (t,r,b)];K=[gu*M*(z-t[0]) for z in t];a,c=(F(1),F(1)) if target=='energy' else (1/(t[idx[1]]-t[idx[0]]),1/(t[idx[2]]-t[idx[1]]));v=triple_extrema(K,r,b,idx,a,c);base=triple_extrema([K[i] for i in idx],[r[i] for i in idx],[b[i] for i in idx],[0,1,2],a,c)
 status='CONTRACT_INCONSISTENT' if v is None else 'CERTIFIED_B_GT_A' if v[0]>gu*m else 'CERTIFIED_A_GT_B' if v[1]<-gu*m else 'UNRESOLVED'
 expected.append(dict(status=status,minimum_common_raw_read_error_J=str(uniform_error_min(K,r)),three_read_status='FEASIBLE' if base else 'CONTRACT_INCONSISTENT',three_read_raw_interval_at_upper_gain=[str(z) for z in base[:2]] if base else None,**({} if v is None else dict(raw_interval_at_upper_gain=[str(z) for z in v[:2]],min_abs_physical_contrast=str(margin(v,gu)),physical_interval=[str(z/gu) for z in v[:2]] if gl==gu else None))))
# Sharp rule: 180 cases with original read errors and independent regional LP.
for q in range(180):
 h=F(1);d=F(rng.randrange(0,11),10);M=F(rng.randrange(0,11));gl=F(1,2);gu=F(2);b=[F(rng.randrange(0,5),2) for i in range(3)];y=[F(rng.randrange(-4,25),2) for i in range(2)];r=[F(10),10+y[0],10+y[0]+y[1]];m=F(rng.randrange(0,5),2)
 cases.append(dict(mode='sharp',h=dec(h),delta=dec(d),M=dec(M),gl=dec(gl),gu=dec(gu),margin=dec(m),r=list(map(dec,r)),b=list(map(dec,b))))
 lp=recover([0,1,2],list(map(float,y)),list(map(float,b)),[-float(d),1-float(d),2-float(d)],[float(d),1+float(d),2+float(d)],gain=(float(gl),float(gu)),bands=[(-float(d),2+float(d),0,float(M))],weights=[-1,1],shared=True)
 if lp['status']=='INCONSISTENT':expected.append(dict(status='CONTRACT_INCONSISTENT'));continue
 status='CERTIFIED_B_GT_A' if lp['lower']>float(m)+1e-7 else 'CERTIFIED_A_GT_B' if lp['upper']<-float(m)-1e-7 else 'UNRESOLVED'
 expected.append(dict(status=status,rho_lp=lp['rho']))
# The identical engine.js is embedded, not an independently retyped implementation.
engine=ROOT/'app/engine.js';assert engine.read_text() in (ROOT/'app/index.html').read_text()
js='const E=require(process.argv[1]);let s="";process.stdin.on("data",c=>s+=c);process.stdin.on("end",()=>console.log(JSON.stringify(JSON.parse(s).map(x=>{try{return E.run(x)}catch(e){return {error:e.message}}}))));'
rr=json.loads(subprocess.check_output(['node','-e',js,str(engine)],input=json.dumps(cases).encode()))
for i,(a,e) in enumerate(zip(rr,expected)):
 for k,v in e.items():
  if k=='rho_lp':assert abs(float(F(a['min_abs_physical_contrast']))-v)<1e-7,(i,k,a,v)
  else:assert a[k]==v,(i,k,a[k],v)
res=dict(status='PASS',chain_cases=600,sharp_independent_region_LP_cases=180,total=len(rr),embedded_engine_exact_match=True,chain_inconsistent=sum(x['status']=='CONTRACT_INCONSISTENT' for x in rr[:600]),sharp_inconsistent=sum(x['status']=='CONTRACT_INCONSISTENT' for x in rr[600:]))
(ROOT/'verification/app_engine_test.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2))
