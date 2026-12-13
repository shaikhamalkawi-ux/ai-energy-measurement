#!/usr/bin/env python3
"""Independent exact-rational test oracle for the R09 recorded-interpolant diagnostic.
Constructed cases only; not validation of a hardware sensor.
"""
import random,json
from fractions import Fraction as F
import numpy as np
from window_audit import Trace

D=F(1,10)

def at(t,v,x):
    for k in range(len(t)-1):
        if t[k]<=x<=t[k+1]:
            return v[k]+(v[k+1]-v[k])*(x-t[k])/(t[k+1]-t[k])
    raise ValueError("outside")
def integ(t,v,a,b):
    z=F(0)
    for l,u,y,w in zip(t[:-1],t[1:],v[:-1],v[1:]):
        x=max(l,a);h=min(u,b)
        if x<h:
            vx=y+(w-y)*(x-l)/(u-l)
            vh=y+(w-y)*(h-l)/(u-l)
            z+=(h-x)*(vx+vh)/2
    return z
def oracle(t,v,a,b):
    knots=sorted({-D,D}|{x-z for x in t for z in [a,b] if -D<x-z<D})
    candidates=set(knots)
    for x,y in zip(knots[:-1],knots[1:]):
        dx=at(t,v,b+x)-at(t,v,a+x)
        dy=at(t,v,b+y)-at(t,v,a+y)
        if dx*dy<0:
            candidates.add(x+(y-x)*(-dx)/(dy-dx))
    val=[integ(t,v,a+x,b+x) for x in candidates]
    return min(val),max(val)

def main():
    rng=random.Random(4928)
    n=0;err=0.
    for _ in range(250):
        t=[F(0)]
        for k in range(15):t.append(t[-1]+F(rng.randrange(1,11),100))
        if t[-1]<F(4,10):continue
        a=F(rng.randrange(10,int(100*t[-1])-20),100)
        b=F(rng.randrange(int(100*a)+1,int(100*t[-1])-10+1),100)
        v=[F(rng.randrange(0,901)) for _ in t]
        L,U=oracle(t,v,a,b)
        tr=Trace([float(x) for x in t],[float(x) for x in v])
        l,u=tr.extrema(np.array([float(a)]),np.array([float(b)]))
        e=max(abs(l[0]-float(L)),abs(u[0]-float(U)))
        assert e<1e-8,(e,t,v,a,b)
        err=max(err,e);n+=1
    tr=Trace([0.,.5,1.],[10.,10.,10.])
    l,u=tr.extrema(np.array([.3]),np.array([.7]))
    assert np.allclose([l[0],u[0]],[4.,4.],rtol=0,atol=1e-10)
    tr=Trace([0.,.5,1.],[0.,5.,10.])
    l,u=tr.extrema(np.array([.3]),np.array([.7]))
    assert np.allclose([l[0],u[0]],[1.6,2.4],rtol=0,atol=1e-10)
    # A triangular peak gives an interior maximum for a fixed-width translated window.
    tr=Trace([0.,.5,1.],[0.,10.,0.])
    l,u=tr.extrema(np.array([.4]),np.array([.6]))
    assert np.allclose([l[0],u[0]],[1.6,1.8],rtol=0,atol=1e-10)
    # Gap intersections and exact boundary tests.
    tr=Trace([0.,.1,.8,.9],[1.,2.,3.,4.])
    assert tr.support(np.array([.0,.1,.8,-.01]),np.array([.1,.8,.9,.09]))[0].tolist()==[True,True,True,False]
    assert tr.support(np.array([.0,.1,.8]),np.array([.1,.8,.9]))[1].tolist()==[False,True,False]
    print(json.dumps({"random_fraction_oracle_cases":n,"max_abs_error_J":err,"constructed_extrema_cases":3,"support_boundary_case_groups":2,"status":"PASS"},indent=2))

if __name__=="__main__":main()
