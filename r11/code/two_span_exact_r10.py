"""Exact contrast hull for two adjacent equal-length translated spans.
Uniform prior 0<=P<=M, common stable gain, common |shift|<=delta<=h,
independent bounded additive errors. Rational piecewise-affine arithmetic.
No physical measurement assumptions are inferred. See THEORY_R10.md.
"""
from fractions import Fraction as F
from bisect import bisect_right

def q(x):return x if isinstance(x,F) else F(str(x))
class PL:
    def __init__(self,points):
        self.points=sorted(dict(points).items());self.x=[p[0] for p in self.points]
        assert self.points
    def __call__(self,x):
        assert self.x[0]<=x<=self.x[-1]
        j=bisect_right(self.x,x)-1
        if j==len(self.x)-1:return self.points[j][1]
        l,a=self.points[j];r,b=self.points[j+1]
        return a+(b-a)*(x-l)/(r-l)
    def const(self,z):return PL([(self.x[0],q(z)),(self.x[-1],q(z))])
    def aspl(self,p):return p if isinstance(p,PL) else self.const(p)
    def linear(self,p,sgn=1):
        p=self.aspl(p);assert self.x[0]==p.x[0] and self.x[-1]==p.x[-1]
        return PL([(x,self(x)+sgn*p(x)) for x in sorted(set(self.x+p.x))])
    def __add__(self,p):return self.linear(p)
    def __sub__(self,p):return self.linear(p,-1)
    def scale(self,k):return PL([(x,q(k)*y) for x,y in self.points])
    def extreme(self,p,fn):
        p=self.aspl(p);assert self.x[0]==p.x[0] and self.x[-1]==p.x[-1]
        xs=sorted(set(self.x+p.x));cross=[]
        for l,r in zip(xs,xs[1:]):
            a=self(l)-p(l);b=self(r)-p(r)
            if a*b<0:cross.append(l+(r-l)*(-a)/(b-a))
        return PL([(x,fn(self(x),p(x))) for x in sorted(set(xs+cross))])
    def minimum(self,p):return self.extreme(p,min)
    def maximum(self,p):return self.extreme(p,max)
    def minval(self):return min(y for x,y in self.points)
    def maxval(self):return max(y for x,y in self.points)

def exact_hull(y,h,M,delta,glo,ghi,errors=(F(1,2),F(1,2))):
    y=list(map(q,y));h,M,delta,glo,ghi=map(q,(h,M,delta,glo,ghi));e=list(map(q,errors))
    assert len(y)==len(e)==2 and all(x>=0 for x in e) and h>0 and M>=0 and 0<=delta<=h and 0<glo<=ghi
    H=M*h;K=M*delta;l=1/ghi;u=1/glo
    for yy,ee in zip(y,e):
        if yy+ee<0:return None
        if yy-ee>0:u=min(u,H/(yy-ee))
    if l>u:return None
    Q=PL([(l,l),(u,u)]);L=[Q.scale(yy-ee).maximum(0) for yy,ee in zip(y,e)];U=[Q.scale(yy+ee).minimum(H) for yy,ee in zip(y,e)]
    def positive(i,j):
        # Fixed inverse gain; extrema at clamped first-window energies.
        S=L[i].const(K).maximum(L[i]).minimum(U[i]);T=U[j];C=S.minimum(K)
        upper=T-S+C.scale(2)-(T+C-H).maximum(0)
        S=L[i].const(H-K).maximum(L[i]).minimum(U[i]);T=L[j];C=S.scale(-1).__add__(H).minimum(K)
        lower=T-S-C.minimum(T)-C
        return lower.minval(),upper.maxval()
    a,b=positive(0,1);c,d=positive(1,0)
    return min(a,-d),max(b,-c)
