"""R16B: shared-shift, known-gain (or raw-contrast) conditional minimax read design.
Inputs: cap-scaled times in integer nanojoules (cap W * time ns), readings and
error radii in integer nJ; contrast in raw nJ. The solver is floating point;
all accepted optima carry exact rational primal/dual equality certificates.
No physical calibration or live polling is inferred. See THEORY_R16B.md.
"""
from fractions import Fraction as F
from itertools import product
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from known_time import envelopes

SCALE=10**9

@dataclass
class LP:
    A: np.ndarray
    b: list
    d: np.ndarray
    aidx: list
    nodes: list
    region: tuple


def regions(old_t, target_t, extra_t, delta):
    fixed=sorted(set(old_t+extra_t))
    cut=sorted(set([-delta,delta]+[t-f for t in target_t for f in fixed if -delta<t-f<delta]))
    return list(zip(cut,cut[1:])) if len(cut)>1 else [(cut[0],cut[0])]


def make_lp(old_t, old_y, old_b, target_t, weights, delta, region, extra_t=()):
    # Shifted target coordinate t-s; all old/candidate read positions are fixed.
    fixed=sorted(set(old_t+list(extra_t))); nodes=[(t,0,'f',i) for i,t in enumerate(fixed)]
    nodes += [(t,-1,'m',i) for i,t in enumerate(target_t)]
    l,u=region; nodes.sort(key=lambda v:(2*v[0]+v[1]*(l+u), v[2],v[3]))
    n=len(nodes)+1; A=[]; B=[]
    def add(co, rhs):
        r=[0]*n
        for i,v in co.items():r[i]+=v
        A.append(r);B.append(int(rhs))
    add({0:1},u);add({0:-1},-l)
    fi={v[0]:i for i,v in enumerate(nodes,1) if v[2]=='f'}
    mi={v[3]:i for i,v in enumerate(nodes,1) if v[2]=='m'}
    for i,(a,z) in enumerate(zip(nodes,nodes[1:]),1):
        add({i:1,i+1:-1},0)
        add({i:-1,i+1:1,0:a[1]-z[1]},z[0]-a[0])
    for t,y,b in zip(old_t,old_y,old_b):
        add({fi[t]:1},y+b);add({fi[t]:-1},-y+b)
    d=np.zeros(n,dtype=np.int64)
    for i,w in enumerate(weights):d[mi[i]]+=w
    return LP(np.array(A,dtype=np.int64),B,d,[fi[t] for t in extra_t],nodes,region)


def rat(x, lim=128):return F(float(x)).limit_denominator(lim)

def exact_dot(a,x):return sum((int(v)*z for v,z in zip(a,x) if v),F(0))


def certified_max(A,b,d):
    """Certify optimality in exact rational nJ units, not merely a tolerance.
    A is integer, b integer, objective integer. Regions known feasible by
    exact admission and shift invariance. On certificate failure raise error.
    """
    r=linprog(-d.astype(float), A_ub=A, b_ub=np.array(b,dtype=float)/SCALE,
              bounds=[(None,None)]*len(d),method='highs', options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not r.success:raise RuntimeError('solver: '+r.message)
    # Exact rationalization; verify every inequality and dual equality.
    z=[F(round(v*SCALE)) for v in r.x];lam=[rat(-v,1024) for v in r.ineqlin.marginals]
    def check(z):return all(exact_dot(row,z)<=rhs for row,rhs in zip(A,b))
    val=exact_dot(d,z);upper=sum((l*rhs for l,rhs in zip(lam,b)),F(0))
    if not check(z) or val!=upper:
        z=[rat(v*SCALE,128) for v in r.x];val=exact_dot(d,z)
    if not check(z) or val!=upper:
        # Recover a rational vertex from the numerical active constraints.
        import sympy as sp
        slack=np.array(b,dtype=float)/SCALE-A@r.x
        ix=np.argsort(np.abs(slack));basis=[];rank=0
        for i in ix:
            if abs(slack[i])>1e-6:break
            trial=basis+[int(i)];rr=np.linalg.matrix_rank(A[trial].astype(float))
            if rr>rank:basis=trial;rank=rr
            if rank==len(d):break
        if rank==len(d):
            zz=sp.Matrix(A[basis].tolist()).inv()*sp.Matrix([b[i] for i in basis])
            z=[F(int(v.p),int(v.q)) for v in zz];val=exact_dot(d,z)
    assert all(l>=0 for l in lam), 'negative dual'
    assert all(exact_dot(A[:,j],lam)==int(d[j]) for j in range(len(d))), 'dual stationarity'
    if not check(z) or val!=upper:raise ArithmeticError(f'No exact matching certificate: primal {val}, dual {upper}')
    return val,z


def base_lp(old_t,old_y,old_b,target_t,weights,delta,extra_t=()):
    old_t=list(map(int,old_t));old_y=list(map(int,old_y));old_b=list(map(int,old_b));target_t=list(map(int,target_t));weights=list(map(int,weights));extra_t=list(map(int,extra_t));delta=int(delta)
    if (not old_t or len(old_t)!=len(old_y) or len(old_t)!=len(old_b) or len(target_t)!=len(weights) or delta<0 or any(b<0 for b in old_b) or any(z<=a for a,z in zip(old_t,old_t[1:])) or any(z<=a for a,z in zip(target_t,target_t[1:])) or sum(weights)!=0):raise ValueError('bad inputs')
    if not envelopes(old_t,old_y,old_b)[2]:return None
    return [make_lp(old_t,old_y,old_b,target_t,weights,delta,rg,extra_t) for rg in regions(old_t,target_t,extra_t,delta)]


def hull(old_t,old_y,old_b,target_t,weights,delta):
    pp=base_lp(old_t,old_y,old_b,target_t,weights,delta)
    if pp is None:return None
    lo=min(-certified_max(p.A,p.b,-p.d)[0] for p in pp)
    hi=max(certified_max(p.A,p.b,p.d)[0] for p in pp)
    return lo,hi,2*len(pp)


def prospective(old_t,old_y,old_b,target_t,weights,delta,extra_t,extra_b):
    """Worst residual diameter given a future shared outcome (one or more reads).
    In each world the offset is absorbed in H; each additional error may vary
    independently inside its stated box. Return exact optimum + region count.
    """
    extra_t=list(extra_t);extra_b=list(extra_b)
    if len(extra_t)!=len(extra_b) or any(b<0 for b in extra_b):raise ValueError('bad extra bounds')
    pp=base_lp(old_t,old_y,old_b,target_t,weights,delta,extra_t)
    if pp is None:return None
    best=F(-1);calls=0
    for p,q in product(pp,repeat=2):
        n,m=len(p.d),len(q.d); A=np.zeros((len(p.b)+len(q.b)+2*len(extra_t),n+m),dtype=np.int64);A[:len(p.b),:n]=p.A;A[len(p.b):len(p.b)+len(q.b),n:]=q.A;rhs=p.b+q.b
        for k,(i,j,b) in enumerate(zip(p.aidx,q.aidx,extra_b)):
            ii=len(rhs);A[ii,i]=1;A[ii,n+j]=-1;A[ii+1,i]=-1;A[ii+1,n+j]=1;rhs.extend([2*int(b),2*int(b)])
        val,_=certified_max(A,rhs,np.r_[p.d,-q.d]);calls+=1;best=max(best,val)
    assert best>=0
    return best,calls


def timing_floor(old_t,old_y,old_b,target_t,weights,delta):
    """All-query lower bound: SAME observed-coordinate curve H, shifts +/-delta.
    For the endpoint pair, the bound is attained by a piecewise linear H.
    This need not equal the global all-query residual. Raw/known-gain scope.
    """
    if not envelopes(old_t,old_y,old_b)[2]:return None
    a=[int(t)-delta for t in target_t];b=[int(t)+delta for t in target_t]
    tt=sorted(set(list(old_t)+a+b));n=len(tt);idx={t:i for i,t in enumerate(tt)};A=[];rhs=[]
    def add(co,v):
        r=[0]*n
        for i,k in co.items():r[i]+=k
        A.append(r);rhs.append(int(v))
    for i in range(n-1):add({i:1,i+1:-1},0);add({i:-1,i+1:1},tt[i+1]-tt[i])
    for t,y,e in zip(old_t,old_y,old_b):add({idx[t]:1},y+e);add({idx[t]:-1},-y+e)
    d=np.zeros(n,dtype=np.int64)
    for x,y,w in zip(a,b,weights):d[idx[x]]+=w;d[idx[y]]-=w
    A=np.array(A,dtype=np.int64)
    return max(certified_max(A,rhs,d)[0],certified_max(A,rhs,-d)[0])

def disclosed_shift_width(old_t,old_y,old_b,target_t,weights,delta):
    """Worst residual width when an independent instrument discloses the true shift."""
    pp=base_lp(old_t,old_y,old_b,target_t,weights,delta)
    if pp is None:return None
    vals=[]
    for p in pp:
        n=len(p.d);m=len(p.b);A=np.zeros((2*m+2,2*n),dtype=np.int64);A[:m,:n]=p.A;A[m:2*m,n:]=p.A
        A[-2,0]=1;A[-2,n]=-1;A[-1,0]=-1;A[-1,n]=1
        vals.append(certified_max(A,p.b+p.b+[0,0],np.r_[p.d,-p.d])[0])
    return max(vals),len(vals)
