"""R15: exact polyhedral fixed-target recovery, in mathematical real arithmetic.
Numerical solver is floating point. Time in s, power W, increments J.
"""
import itertools
import numpy as np
from scipy.optimize import linprog

def recover(t,y,b,lo,hi,gain=(1.,1.),bands=None,weights=None,shared=False):
    t=np.asarray(t,float); y=np.asarray(y,float); b=np.asarray(b,float); lo=np.asarray(lo,float);hi=np.asarray(hi,float)
    n=len(t); gl,gu=gain
    if len(y)!=n-1 or any(len(v)!=n for v in (b,lo,hi)) or n<2 or not np.all(np.isfinite(np.r_[t,y,b,lo,hi,gl,gu])) or np.any(np.diff(t)<=0) or np.any(lo>hi) or np.any(b<0) or not 0<gl<=gu: raise ValueError('Invalid contract')
    if bands is None: raise ValueError('Explicit piecewise power bands required')
    # Fixed boundaries cover all possible observation and target supports.
    f=np.unique(np.r_[t,[v for a,z,_,_ in bands for v in (a,z)]])
    if min(lo)<f[0] or max(hi)>f[-1]: raise ValueError('Power bands do not cover timestamp bounds')
    caps=[]
    for a,z in zip(f[:-1],f[1:]):
        matches=[(p,P) for x,w,p,P in bands if x<=a and z<=w]
        if len(matches)!=1 or not 0<=matches[0][0]<=matches[0][1]<np.inf: raise ValueError('Bands must tile the full support, with nonnegative finite bounds')
        caps.append(matches[0])
    w=np.asarray(weights,float) if weights is not None else np.ones(n-1)
    if len(w)!=n-1 or not np.all(np.isfinite(w)): raise ValueError('Weights')
    # assign each ordered effective read to a fixed cell; repeated assignments allowed
    choices=[np.where((f[:-1]<=hi[j])&(f[1:]>=lo[j]))[0] for j in range(n)]
    low=np.inf; high=-np.inf; num=0; feasible=0; intervals=[]; witnesses=[]
    for cells in itertools.product(*choices):
        if any(a>z for a,z in zip(cells,cells[1:])): continue
        # vector [q,u[0:n],epsilon_scaled[0:n],cell energies]
        order=[('f',0)]
        for j in range(len(f)-1):
            order.extend(('u',i) for i,c in enumerate(cells) if c==j);order.append(('f',j+1))
        k=len(order)-1; d=1+2*n+k
        def affine(o):
            v=np.zeros(d)
            if o[0]=='u':v[1+o[1]]=1;return v,0.
            return v,float(f[o[1]])
        A=[];B=[];Eq=[];R=[]
        def ub(v,r): A.append(v);B.append(r)
        def eq(v,r): Eq.append(v);R.append(r)
        for i in range(n):
            for s in (-1,1):
                v=np.zeros(d);v[0]=-b[i];v[1+n+i]=s;ub(v,0.)
            if shared and i:
                v=np.zeros(d);v[1+i]=1;v[1]=-1;eq(v,t[i]-t[0])
        for j,(a,z) in enumerate(zip(order[:-1],order[1:])):
            av,ac=affine(a);zv,zc=affine(z);dv=zv-av;dc=zc-ac
            c=next(i for i in range(len(f)-1) if order.index(('f',i))<=j<order.index(('f',i+1)))
            p,P=caps[c]; ub(-dv,dc)
            v=-P*dv;v[1+2*n+j]+=1;ub(v,P*dc)
            v=p*dv;v[1+2*n+j]-=1;ub(v,-p*dc)
        for i in range(n-1):
            v=np.zeros(d);v[0]=-y[i];v[1+n+i]=-1;v[1+n+i+1]=1
            a=order.index(('u',i));z=order.index(('u',i+1));v[1+2*n+a:1+2*n+z]=1;eq(v,0.)
        obj=np.zeros(d)
        for i in range(n-1):
            a=order.index(('f',int(np.searchsorted(f,t[i]))));z=order.index(('f',int(np.searchsorted(f,t[i+1]))));obj[1+2*n+a:1+2*n+z]=w[i]
        bd=[(1/gu,1/gl)]+list(zip(lo,hi))+[(None,None)]*n+[(0,None)]*k
        rr=[];sol=[];num+=1
        for s in (1,-1):
            r=linprog(s*obj,A_ub=A,b_ub=B,A_eq=Eq,b_eq=R,bounds=bd,method='highs')
            if r.status==2:break
            if not r.success:raise RuntimeError(r.message)
            assert np.max(np.asarray(A)@r.x-np.asarray(B))<1e-6 and np.max(np.abs(np.asarray(Eq)@r.x-np.asarray(R)))<1e-6
            rr.append(float(obj@r.x));sol.append({'order':order,'fixed':f.tolist(),'x':r.x.tolist()})
        if len(rr)==2:
            feasible+=1; intervals.append(rr)
            if rr[0]<low:low=rr[0];wl=sol[0]
            if rr[1]>high:high=rr[1];wh=sol[1]
    if not feasible:return dict(status='INCONSISTENT',regions=num,feasible_regions=0)
    rho=min(0. if a<=0<=z else min(abs(a),abs(z)) for a,z in intervals)
    return dict(status='FEASIBLE',lower=low,upper=high,rho=rho,regions=num,feasible_regions=feasible,intervals=intervals,witnesses=[wl,wh])

def simple(t,y,b,M,delta,gu,weights):
    """Sufficient shared-translation bound only, conditional on feasibility."""
    a,c=map(abs,weights);z=float(np.dot(y,weights));E=a*b[0]+(a+c)*b[1]+c*b[2]
    return max(0.,(abs(z)-E)/gu-(a+c)*M*delta)
