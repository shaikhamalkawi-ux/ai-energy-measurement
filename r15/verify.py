import json,itertools
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.integrate import quad
from generalized import recover,simple
from counter_margin import certify
from design import costs,optimal,radius
rng=np.random.default_rng(15152026)
def verify(out):
 count=0; maxgap=0.; infeasible=0; witnesschecks=0
 # Exact rational R14 reference compared with finite-region floating LP.
 for j in range(160):
    h=float(rng.choice([.05,.1,.2,1.]));M=float(rng.choice([0,100,400,800]));delta=float(rng.choice([0,.1,.5,1.]))*h
    gl,gu=0.8,1.2;b=rng.choice([0,.1,.5,1.],3).tolist()
    y=rng.uniform(-1,1.4*M*h+1,2).round(4).tolist()
    a=certify(y,h,M,delta,gl,gu,b)
    r=recover([0,h,2*h],y,b,[-delta,h-delta,2*h-delta],[delta,h+delta,2*h+delta],(gl,gu),[(-delta,2*h+delta,0,M)],[-1,1],True)
    assert a['feasible']==(r['status']=='FEASIBLE'),(a,r)
    if a['feasible']:
      gap=abs(float(a['guaranteed_abs_margin'])-r['rho']);maxgap=max(maxgap,gap);assert gap<1e-6,(a,r)
      witnesschecks+=1
    else:infeasible+=1
    count+=1
 # Independently formulated zero-jitter LP directly in nominal window energies and original scaled errors.
 maxgap2=0.;unequal=0;strict_extra=0;counterexamples=[]
 for j in range(200):
    t=np.r_[0,np.cumsum(rng.uniform(.03,1,2))];M=300.;g=(.9,1.1);b=rng.uniform(0,1,3);x=rng.uniform(0,1,2)*M*np.diff(t);y=1.02*x+np.diff(rng.uniform(-1,1,3)*b)
    weights=np.array([-1,1]) if j%2==0 else np.array([-1,1])/np.diff(t)
    r=recover(t,y,b,t,t,g,[(0,t[-1],0,M)],weights,False)
    A=[];B=[];E=[]
    # x1,x2,epsilon0..2,q
    for i in range(3):
     for sign in (-1,1):
      v=np.zeros(6);v[2+i]=sign;v[5]=-b[i];A.append(v);B.append(0)
    for i in range(2):
      v=np.zeros(6);v[i]=1;v[2+i]=-1;v[3+i]=1;v[5]=-y[i];E.append(v)
    obj=np.r_[weights,0,0,0,0]
    for sign,key in [(1,'lower'),(-1,'upper')]:
      opt=linprog(sign*obj,A_ub=A,b_ub=B,A_eq=E,b_eq=[0,0],bounds=[(0,M*(t[1]-t[0])),(0,M*(t[2]-t[1]))]+[(None,None)]*3+[(1/g[1],1/g[0])],method='highs')
      assert opt.success
      gap=abs(obj@opt.x-r[key]);maxgap2=max(maxgap2,gap);assert gap<1e-6
    unequal+=1
 # Unequal shifted cases: check simple lower bound never exceeds sharp absolute distance, search for missed strict decisions.
 for j in range(240):
    t=np.r_[0,np.cumsum(rng.uniform(.02,.3,2))];M=400.;g=(.9,1.1);b=rng.uniform(0,.6,3);delta=.35*min(np.diff(t))
    y=1.02*rng.uniform(0,1,2)*M*np.diff(t)+np.diff(rng.uniform(-1,1,3)*b)
    weights=np.array([-1.,1.]) if j%2==0 else np.array([-1.,1.])/np.diff(t)
    r=recover(t,y,b,t-delta,t+delta,g,[(-delta,t[-1]+delta,0,M)],weights,True)
    s=simple(t,y,b,M,delta,g[1],weights)
    assert r['status']=='FEASIBLE' and s<=r['rho']+1e-6
    if s<=1e-9 and (r['lower']>1e-7 or r['upper']<-1e-7):
      strict_extra+=1
      if len(counterexamples)<5:counterexamples.append(dict(t=t.tolist(),y=y.tolist(),b=b.tolist(),delta=delta,g=g,weights=weights.tolist(),lower=r['lower'],upper=r['upper'],simple=s))
 # Independent timestamp boxes: inclusion of shared model. Variable bands, >=4 readings.
 general=0;inclusion=0
 for j in range(60):
    t=np.r_[0,np.cumsum(rng.uniform(.1,.4,3))];delta=.05; b=rng.uniform(0,.3,4);g=(.9,1.1);y=np.diff(t)*100+np.diff(rng.uniform(-1,1,4)*b); bands=[(-delta,t[1],0,200),(t[1],t[-1]+delta,50,300)];weights=[-1,2,-1]
    a=recover(t,y,b,t-delta,t+delta,g,bands,weights,True)
    z=recover(t,y,b,t-delta,t+delta,g,bands,weights,False)
    assert a['status']==z['status']=='FEASIBLE'
    assert z['lower']<=a['lower']+1e-6 and z['upper']>=a['upper']-1e-6
    inclusion+=1
 # DP compared with complete combinatorial enumeration and independent quadrature.
 gapdp=0.;gapquad=0.;checks=0
 for j in range(100):
    t=np.r_[0,np.sort(rng.uniform(0,1,8)),1]; br=np.array([0,.25,.7,1]);rates=rng.uniform(.1,15,3);M=float(rng.uniform(.2,8));C=costs(t,br,rates,M);k=int(rng.integers(2,8))
    idx,v=optimal(C,k)
    v0=min(radius(C,np.r_[0,c,len(t)-1].astype(int)) for c in itertools.combinations(range(1,len(t)-1),k-2))
    gapdp=max(gapdp,abs(v-v0));assert abs(v-v0)<1e-9
    S=np.r_[0,np.cumsum(np.diff(br)*rates)]
    i,j=sorted(rng.choice(len(t),2,replace=False));a,z=t[i],t[j];sa,sz=np.interp([a,z],br,S)
    q=quad(lambda x:min(np.interp(x,br,S)-sa,sz-np.interp(x,br,S),M/2),a,z,epsabs=1e-10,points=[v for v in br if a<v<z]+[np.interp((sa+sz)/2,S,br)]+[np.interp(sa+min((sz-sa)/2,M/2),S,br),np.interp(sz-min((sz-sa)/2,M/2),S,br)])[0]
    gapquad=max(gapquad,abs(q-C[i,j]));assert abs(q-C[i,j])<1e-8
    checks+=1
 data=dict(equal_r14_cases=count,equal_feasible=witnesschecks,equal_inconsistent=infeasible,equal_max_abs_gap_J=maxgap,unequal_zero_shift_oracle_cases=unequal,unequal_max_abs_gap=maxgap2,unequal_shift_cases=240,extra_strict_vs_simple=strict_extra,examples=counterexamples,independent_jitter_inclusion_cases=inclusion,design_exhaustive_cases=checks,design_max_objective_gap=gapdp,design_max_quadrature_gap=gapquad)
 Path(out).write_text(json.dumps(data,indent=2));print(json.dumps(data,indent=2))
if __name__=='__main__':verify('results/verification.json')
