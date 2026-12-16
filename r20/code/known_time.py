"""Exact chain envelopes for known effective read times, zero lower power bound.
K_i is integrated raw cap at maximum gain; use int or Fraction inputs.
"""
from fractions import Fraction as F

def envelopes(K,r,b):
    n=len(K)
    if n<1 or len(r)!=n or len(b)!=n or any(x<0 for x in b) or any(a>z for a,z in zip(K,K[1:])):raise ValueError('invalid chain')
    L=[x-d for x,d in zip(r,b)];U=[x+d for x,d in zip(r,b)]
    for i in range(1,n):
        L[i]=max(L[i],L[i-1]);U[i]=min(U[i],U[i-1]+K[i]-K[i-1])
    for i in range(n-2,-1,-1):
        L[i]=max(L[i],L[i+1]-(K[i+1]-K[i]));U[i]=min(U[i],U[i+1])
    return L,U,all(a<=z for a,z in zip(L,U))

def triple_extrema(K,r,b,idx,alpha=1,beta=1):
    if not(0<=idx[0]<idx[1]<idx[2]<len(K) and alpha>0 and beta>0):raise ValueError('invalid target')
    L,U,ok=envelopes(K,r,b)
    if not ok:return None
    i,j,k=idx;A=K[j]-K[i];B=K[k]-K[j]
    m=U[j];xmin=(max(L[i],m-A),m,max(L[k],m))
    m=L[j];xmax=(min(U[i],m),m,min(U[k],m+B))
    fun=lambda x:alpha*(x[0]-x[1])+beta*(x[2]-x[1])
    return fun(xmin),fun(xmax),xmin,xmax

def witness(K,r,b,idx,x):
    rr=list(r);bb=list(b)
    for i,v in zip(idx,x):
        assert abs(v-r[i])<=b[i];rr[i]=v;bb[i]=0
    L,U,ok=envelopes(K,rr,bb);assert ok
    assert all(abs(v-y)<=d for v,y,d in zip(L,r,b))
    assert all(0<=z-a<=v-u for a,z,u,v in zip(L,L[1:],K,K[1:]))
    assert tuple(L[i] for i in idx)==tuple(x)
    return L

def uniform_error_min(K,r):
    prev_max=r[0];prev_min=r[0]-K[0];v=0
    for k,x in zip(K,r):
        v=max(v,prev_max-x,x-k-prev_min);prev_max=max(prev_max,x);prev_min=min(prev_min,x-k)
    return F(v,2)

def margin(raw,gu):
    if raw is None:return None
    lo,hi=raw[:2];return max(F(0),F(lo)/gu,-F(hi)/gu)
