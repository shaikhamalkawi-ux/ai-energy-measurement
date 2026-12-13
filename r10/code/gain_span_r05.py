"""R05: shared stable positive gain, known span supports, rational enclosures.
Floating LP is a proposal only; verify primal witnesses and compute exact box-residual upper bounds.
No physical sensor calibration is implied. Units: physical cell energy J, raw integrated reading J.
"""
from fractions import Fraction as F
from heapq import heappush, heappop
import math
from dataclasses import dataclass
if not __debug__: raise RuntimeError("Run without -O: exact validation checks must remain enabled")


def q(x): return x if isinstance(x,F) else F(str(x))
def dot(a,b): return sum((x*y for x,y in zip(a,b)),F(0))
def box_max(c,box): return sum((v*(u if v>=0 else l) for v,(l,u) in zip(c,box)),F(0))
def rat(x): return F(float(x)).limit_denominator(10**9)
def valid(x,A,b,box): return len(x)==len(box) and all(l<=v<=u for v,(l,u) in zip(x,box)) and all(dot(a,x)<=z for a,z in zip(A,b))
def upper(c,A,b,box,lam):
    assert len(lam)==len(b)==len(A) and all(z>=0 for z in lam)
    residual=[v-sum((w*a[i] for w,a in zip(lam,A)),F(0)) for i,v in enumerate(c)]
    return dot(lam,b)+box_max(residual,box)

def recover_vertex(x,A,b,box):
    """Recover exact feasible point, never accept tolerance as feasibility."""
    import numpy as np
    approx=[rat(v) for v in x]
    if valid(approx,A,b,box):return approx
    n=len(box); rows=[(list(a),rhs) for a,rhs in zip(A,b)]
    for j,(l,u) in enumerate(box):
        a=[F(0)]*n; a[j]=F(1);rows.append((a,u));rows.append(([-v for v in a],-l))
    # nearest active constraints first. Rational elimination; final feasibility is exact.
    rows.sort(key=lambda rr:abs(float(rr[1])-float(np.dot(np.array(rr[0],float),x)))/(1+max(map(abs,map(float,rr[0])))))
    piv={}
    for a,rhs in rows:
        row=a+[rhs]
        for j,pr in sorted(piv.items()):
            if row[j]:
                z=row[j];row=[v-z*w for v,w in zip(row,pr)]
        j=next((i for i in range(n) if row[i]),None)
        if j is None:continue
        z=row[j];row=[v/z for v in row]
        for i,pr in list(piv.items()):
            z=pr[j]
            if z:piv[i]=[v-z*w for v,w in zip(pr,row)]
        piv[j]=row
        if len(piv)==n:
            w=[piv[i][-1] for i in range(n)]
            return w if valid(w,A,b,box) else None
    return None

def proposal(c,A,b,box):
    """Maximize c*x. Solver success is not a certificate. Rational bound always checked."""
    import numpy as np
    from scipy.optimize import linprog
    n=len(c); res=linprog(-np.asarray(c,float), A_ub=np.asarray(A,float) if A else None,b_ub=np.asarray(b,float) if A else None,bounds=[(float(l),float(u)) for l,u in box],method='highs')
    if res.success:
        lam=[max(F(0),rat(-v)) for v in res.ineqlin.marginals] if A else []
        ub=upper(c,A,b,box,lam)
        w=recover_vertex(res.x,A,b,box)
        if w is not None: assert dot(c,w)<=ub
        return {'status':'bounded','upper':ub,'lambda':lam,'witness':w}
    if res.status==2 and A:
        # Phase I: relax every row by one common nonnegative slack; prove min slack >0.
        M=max([F(0)]+[box_max(a,box)-z for a,z in zip(A,b)])
        pA=[list(a)+[-F(1)] for a in A]; pc=[F(0)]*n+[-F(1)]
        pbox=box+[(F(0),M)];ph=linprog(-np.asarray(pc,float),A_ub=np.asarray(pA,float),b_ub=np.asarray(b,float),bounds=[(float(l),float(u)) for l,u in pbox],method='highs')
        if ph.success:
            lam=[max(F(0),rat(-v)) for v in ph.ineqlin.marginals]
            # On original box, lambda^T(Ax-b) must be nonpositive if feasible.
            farkas=upper([F(0)]*n,A,b,box,lam)
            if farkas<0:return {'status':'empty','lambda':lam,'upper':farkas,'witness':None}
    # Fail closed: return a potentially loose valid bound; no unsupported emptiness or witness.
    lam=[F(0)]*len(A)
    return {'status':'bounded','upper':upper(c,A,b,box,lam),'lambda':lam,'witness':None}

@dataclass
class Model:
    lower:list; upper:list; spans:list; target:list; gl:F; gh:F
    def __post_init__(self):
        self.lower=list(map(q,self.lower)); self.upper=list(map(q,self.upper));self.target=list(map(q,self.target));self.gl=q(self.gl);self.gh=q(self.gh)
        self.spans=[(list(map(q,row)),q(d)) for row,d in self.spans]
        n=len(self.lower);assert n and len(self.upper)==len(self.target)==n and all(0<=l<=u for l,u in zip(self.lower,self.upper)) and all(c in (0,1) for c in self.target) and any(self.target) and 0<self.gl<=self.gh
        assert all(len(row)==n and all(v in (0,1) for v in row) and any(row) and d>=0 for row,d in self.spans)
        # This finite cell formulation permits arbitrary subsets; callers use contiguous spans/target.
    @property
    def A(self):return dot(self.target,self.lower)
    @property
    def B(self):return dot(self.target,self.upper)
    @property
    def ratio(self):return self.gh/self.gl
    def record(self):return {'lower':self.lower,'upper':self.upper,'spans':self.spans,'target':self.target,'gl':self.gl,'gh':self.gh}
    def pair_poly(self,L,U):
        n=len(self.lower);A=[];b=[];box=list(zip(self.lower,self.upper))+[(L*l,U*u) for l,u in zip(self.lower,self.upper)]+[(L,U)]
        for i,(l,u) in enumerate(zip(self.lower,self.upper)):
            row=[F(0)]*(2*n+1);row[n+i]=F(1);row[-1]=-u;A.append(row);b.append(F(0))
            row=[F(0)]*(2*n+1);row[n+i]=-F(1);row[-1]=l;A.append(row);b.append(F(0))
        for row,d in self.spans:
            a=row+[-z for z in row]+[F(0)]; A.extend([a,[-z for z in a]]);b.extend([2*d/self.gl]*2)
        return A,b,box
    def obj(self,L,U,sign):
        c=self.target
        return (c+[-v/U for v in c]+[F(0)]) if sign==1 else ([-v for v in c]+[v/L for v in c]+[F(0)])
    def difference(self,w):
        n=len(self.lower);return abs(dot(self.target,w[:n])-dot(self.target,w[n:2*n])/w[-1])
    def observation(self,w):
        n=len(self.lower);return [self.gl*(dot(a,w[:n])+dot(a,w[n:2*n]))/2 for a,d in self.spans]
    def posterior_poly(self,y):
        assert len(y)==len(self.spans);n=len(self.lower);A=[];b=[];box=list(zip(self.lower,self.upper))+[(1/self.gh,1/self.gl)]
        for (a,d),yy in zip(self.spans,map(q,y)):
            A.extend([a+[-(yy+d)],[-v for v in a]+[yy-d]]);b.extend([F(0),F(0)])
        return A,b,box

def bound_cell(model,L,U):
    A,b,box=model.pair_poly(L,U);parts=[];best=None
    for sign in (1,-1):
        sol=proposal(model.obj(L,U,sign),A,b,box)
        if sol['status']=='empty': return {'L':L,'U':U,'empty':sol['lambda']},None,F(-1)
        parts.append(sol['lambda'])
        w=sol['witness']
        if w is not None and (best is None or model.difference(w)>model.difference(best)):best=w
    ub=min(model.B-model.A,max(upper(model.obj(L,U,s),A,b,box,la) for s,la in zip((1,-1),parts)))
    assert ub>=0
    if best is not None:assert model.difference(best)<=ub
    return {'L':L,'U':U,'dual':parts},best,ub

def solve_width(model,tol=F(1,1000),max_splits=2000):
    """Return a finite exact rational enclosure of the global width and a checkable cover.
    The proof of validity is independent of the floating LP solver. Tolerance exhaustion is explicit.
    """
    tol=q(tol); assert tol>=0
    start=[*model.lower,*model.lower,F(1)]; A,b,box=model.pair_poly(F(1),model.ratio);assert valid(start,A,b,box)
    best=start;lb=F(0);heap=[];seq=0;leaves={};splits=0;stalled=[]
    def add(L,U):
        nonlocal best,lb,seq
        cell,w,ub=bound_cell(model,L,U)
        if w is not None and model.difference(w)>lb:best=w;lb=model.difference(w)
        seq+=1;leaves[seq]=cell
        if ub>=0:heappush(heap,(-ub,seq))
    add(F(1),model.ratio)
    while heap and -heap[0][0]-lb>tol and splits<max_splits:
        neg,i=heappop(heap);cell=leaves[i];L,U=cell['L'],cell['U']
        if L==U:stalled.append((-neg,i));break
        del leaves[i];M=(L+U)/2;add(L,M);add(M,U);splits+=1
    cert={'model':model.record(),'tolerance':tol,'witness':best,'cells':sorted(leaves.values(),key=lambda v:(v['L'],v['U'])),'splits':splits}
    return verify_width(cert),cert

def verify_width(cert):
    """Recompute bounds using rational arithmetic only; no solver result is trusted."""
    m=Model(**cert['model']);w=list(map(q,cert['witness']));A,b,box=m.pair_poly(F(1),m.ratio);assert valid(w,A,b,box);lb=m.difference(w);ub=lb;cursor=F(1);assert cert['cells']
    for cell in cert['cells']:
        L,U=q(cell['L']),q(cell['U']);assert L==cursor and L<=U<=m.ratio;cursor=U;A,b,box=m.pair_poly(L,U)
        if 'empty' in cell:
            lam=list(map(q,cell['empty']));assert upper([F(0)]*len(box),A,b,box,lam)<0
        else:
            assert len(cell['dual'])==2
            v=min(m.B-m.A,max(upper(m.obj(L,U,s),A,b,box,list(map(q,la))) for s,la in zip((1,-1),cell['dual'])));assert v>=0;ub=max(ub,v)
    assert cursor==m.ratio
    # Explicit common observation witness for both worlds.
    n=len(m.lower);r=w[-1];x=w[:n];z=[v/r for v in w[n:2*n]];y=m.observation(w)
    assert all(l<=v<=u for v,l,u in zip(z,m.lower,m.upper)); assert m.gl*r<=m.gh
    assert all(abs(yy-m.gl*dot(a,x))<=d and abs(yy-m.gl*r*dot(a,z))<=d for yy,(a,d) in zip(y,m.spans))
    assert lb<=ub<=m.B-m.A
    return {'width_lower':lb,'width_upper':ub,'radius_lower':lb/2,'radius_upper':ub/2,'gap':ub-lb,'within_tolerance':ub-lb<=q(cert['tolerance']),'cells':len(cert['cells']),'splits':cert['splits']}

def posterior(model,y):
    A,b,box=model.posterior_poly(y);c=model.target+[F(0)];cert={'model':model.record(),'y':list(map(q,y))}
    for name,sign in [('upper',1),('neg_lower',-1)]:
        sol=proposal([v*sign for v in c],A,b,box)
        if sol['status']=='empty':cert['empty']=sol['lambda'];return verify_posterior(cert),cert
        cert[name]={'dual':sol['lambda'],'witness':sol['witness']}
    return verify_posterior(cert),cert

def verify_posterior(cert):
    m=Model(**cert['model']);A,b,box=m.posterior_poly(cert['y']);c=m.target+[F(0)]
    if 'empty' in cert:
        assert upper([F(0)]*len(box),A,b,box,list(map(q,cert['empty'])))<0
        return {'status':'inconsistent'}
    sol={}
    for name,sign in [('upper',1),('neg_lower',-1)]:
        a=[v*sign for v in c];d=cert[name];ub=upper(a,A,b,box,list(map(q,d['dual'])));w=d['witness'];lb=None
        if w is not None:w=list(map(q,w));assert valid(w,A,b,box);lb=dot(a,w);assert lb<=ub
        sol[name]=(lb,ub)
    L=max(m.A,-sol['neg_lower'][1]);U=min(m.B,sol['upper'][1])
    if L>U:return {'status':'inconsistent_bounds'}
    return {'status':'bounded' if any(v[0] is not None for v in sol.values()) else 'outer_only_feasibility_unverified','lower':L,'upper':U,'width':U-L,'min_witness':-sol['neg_lower'][0] if sol['neg_lower'][0] is not None else None,'max_witness':sol['upper'][0],'witnesses_both':all(v[0] is not None for v in sol.values())}

def anchor_ratio(gl,gh,anchors):
    gl,gh=map(q,(gl,gh));r=gh/gl
    for l,u,d in anchors:
        l,u,d=map(q,(l,u,d));assert 0<=l<=u and d>=0
        if l:r=min(r,(u+2*d/gl)/l)
    return r

def direct_width(A,B,gl,gh,d,anchors=()):
    A,B,gl,gh,d=map(q,(A,B,gl,gh,d));r=anchor_ratio(gl,gh,anchors)
    return min(B-A,(1-1/r)*B+2*d/(gl*r))


def disjoint_posterior(gl,gh,groups):
    """Groups are disjoint, each (physical lower, upper, raw y, error, target flag).
    Returns exact physical target interval and feasible inverse-gain interval; raises on inconsistency.
    No use if groups overlap or do not partition the target.
    """
    gl,gh=q(gl),q(gh); h0,h1=1/gh,1/gl; assert 0<gl<=gh
    G=[]
    for l,u,y,d,target in groups:
        l,u,y,d=map(q,(l,u,y,d));assert 0<=l<=u and d>=0 and target in (0,1)
        v,w=y-d,y+d
        if w<0 or (w==0 and l>0):raise ValueError('inconsistent')
        if w>0:h0=max(h0,l/w)
        if v>0:h1=min(h1,u/v)
        G.append((l,u,v,w,target))
    if h0>h1:raise ValueError('inconsistent')
    # Lower at smallest h, upper at largest h: max(l,h*v) is nondecreasing (l>=0).
    return sum((max(l,h0*v) for l,u,v,w,t in G if t),F(0)),sum((min(u,h1*w) for l,u,v,w,t in G if t),F(0)),h0,h1


def ratio_requirement(A,B,gl,d,eps):
    """Exact disjoint-reference/direct-read criterion. None denotes impossible by gain alone."""
    A,B,gl,d,eps=map(q,(A,B,gl,d,eps));assert 0<=A<=B and gl>0 and d>=0 and eps>=0
    if B-A<=2*eps:return {'status':'prior_suffices'}
    K=2*d/gl
    if K>2*eps:return {'status':'impossible_by_gain_alone'}
    return {'status':'ratio_required','max_ratio':(B-K)/(B-2*eps)}
