"""Separate implementation in physical coordinates and exact zero-shift controls."""
import json,sys,random,itertools,time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from timing_value import hull,prospective,timing_floor,disclosed_shift_width,SCALE as S
from known_time import triple_extrema
from generalized_r15 import recover

def physical_cells(t,y,b,target,w,delta,extra=()):
    # Independent oracle: merge moving read times t+tau with fixed target knots.
    # Variables are tau, free intercept at first merged node, nonnegative cell energies.
    reads=sorted(set(t+list(extra))); cuts=sorted(set([-delta,delta]+[f-r for f in target for r in reads if -delta<f-r<delta])); rr=list(zip(cuts,cuts[1:])) or [(cuts[0],cuts[0])]
    res=[]
    for lo,hi in rr:
        nodes=sorted([(x,1,'r') for x in reads]+[(x,0,'t') for x in target],key=lambda x:(x[0]+x[1]*(lo+hi)/2,x[2])); n=len(nodes)+1; A=[]; B=[]
        def row():return np.zeros(n)
        def add(r,rhs):A.append(r);B.append(rhs)
        def value(x,role):
            k=next(i for i,v in enumerate(nodes) if v[0]==x and v[2]==role); r=row();r[1]=1;r[2:2+k]=1;return r
        r=row();r[0]=1;add(r,hi);add(-r,-lo)
        for k,(a,z) in enumerate(zip(nodes,nodes[1:])):
            r=row();r[2+k]=1;add(-r,0);r[0]=a[1]-z[1];add(r,z[0]-a[0])
        for x,z,e in zip(t,y,b):r=value(x,'r');add(r,z+e);add(-r,-z+e)
        obj=sum((k*value(x,'t') for k,x in zip(w,target)),row());res.append((np.array(A),np.array(B),obj,[value(x,'r') for x in extra]))
    return res

def oracle(t,y,b,target,w,delta,extra=(),extra_b=()):
    p=physical_cells(t,y,b,target,w,delta,extra);best=-np.inf
    for a,z in itertools.product(p,repeat=2):
        A,B,c,ar=a;D,E,d,zr=z;n=len(c);m=len(d);M=np.zeros((len(B)+len(E)+2*len(ar),n+m));M[:len(B),:n]=A;M[len(B):len(B)+len(E),n:]=D;rhs=np.r_[B,E,np.repeat(2*np.array(extra_b),2)]
        for k,(x,q) in enumerate(zip(ar,zr)):
            M[len(B)+len(E)+2*k]=np.r_[x,-q];M[len(B)+len(E)+2*k+1]=-M[len(B)+len(E)+2*k]
        r=linprog(-np.r_[c,-d],A_ub=M,b_ub=rhs,bounds=[(None,None)]*(n+m),method='highs');assert r.success;best=max(best,-r.fun)
    return best

def run(out):
    rng=random.Random(161216);start=time.perf_counter();err=[];hull_err=[];n0=0;reduction=0
    for k in range(100):
        t=[0,rng.randint(2,10),0];t[2]=t[1]+rng.randint(2,10);y=[rng.randint(-3,3),0,0];y[1]=y[0]+rng.randint(0,t[1]);y[2]=y[1]+rng.randint(0,t[2]-t[1]);b=[rng.randint(0,3) for _ in t];w=[1,-2,1];d=rng.randint(0,6);extra=[t[1]//2,t[1]+(t[2]-t[1])//2];eb=[rng.randint(0,3),rng.randint(0,3)];
        T=[x*S for x in t];Y=[x*S for x in y];B=[x*S for x in b];D=d*S;X=[x*S for x in extra];EB=[x*S for x in eb]
        h=hull(T,Y,B,T,w,D);assert h is not None
        old=recover(t,np.diff(y),b,np.array(t)-d,np.array(t)+d,gain=(1,1),bands=[(-d,t[-1]+d,0,1)],weights=[-1,1],shared=True);assert old['status']=='FEASIBLE';hull_err.extend([abs(float(h[0]/S)-old['lower']),abs(float(h[1]/S)-old['upper'])]);assert max(hull_err)<1e-7
        v=prospective(T,Y,B,T,w,D,X,EB)[0];ref=oracle(t,y,b,t,w,d,extra,eb);err.append(abs(float(v/S)-ref));assert err[-1]<1e-7
        W=h[1]-h[0];F=timing_floor(T,Y,B,T,w,D);assert F<=v<=W;assert disclosed_shift_width(T,Y,B,T,w,D)[0]<=W;reduction+=v<W
        # No same-precision finite-read minimax contraction at exact time, even with nonuniform old radii.
        h0=hull(T,Y,B,T,w,0);v0=prospective(T,Y,B,T,w,0,X,[max(B)]*len(X))[0];assert v0==h0[1]-h0[0];n0+=1
    # Positive precision control and infeasibility; two exact-time radii and shifted counterpart.
    t=[0,10*S,20*S];y=[0,4*S,10*S];b=[S]*3;w=[1,-2,1];h=hull(t,y,b,t,w,2*S);v=prospective(t,y,b,t,w,2*S,[t[1]],[0])[0];assert (h[1]-h[0],v)==(16*S,12*S)
    assert hull(t,[0,100*S,100*S],b,t,w,2*S) is None
    assert prospective(t,[0,100*S,100*S],b,t,w,2*S,[5*S],[S]) is None
    res=dict(status='PASS',seed=161216,independent_physical_cell_pair_oracle_cases=100,max_pair_oracle_gap_J=max(err),R15_hull_comparisons=100,max_R15_endpoint_gap_J=max(hull_err),exact_time_two_read_redundancy_checks=n0,constructed_two_action_cases_with_positive_guaranteed_contraction=int(reduction),precise_repeat_control_before_J=16,precise_repeat_control_after_J=12,inconsistent_controls=2,runtime_s=time.perf_counter()-start);Path(out).write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2))
if __name__=='__main__':run(sys.argv[1])
