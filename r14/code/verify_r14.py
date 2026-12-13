"""Independent direct-original-error LP oracle and exact witness tests.
Only constructed and previously locked virtual observations; no new sensor calibration.
"""
import argparse, json, itertools, random
from pathlib import Path
from fractions import Fraction as F
from counter_margin import certify,q,verify_witness
from two_span_exact import exact_hull
from shift_gain import ShiftModel,neg
from gain_span_r05 import valid,upper,proposal,dot
from contrast import poly
if not __debug__: raise RuntimeError("Do not disable verification")

def oracle(y,h,M,d,gl,gu,b):
    y=tuple(map(q,y));h,M,d,gl,gu=map(q,(h,M,d,gl,gu));b=tuple(map(q,b))
    # zero span errors in ShiftModel placeholder; ignore generated observation rows.
    m=ShiftModel([(-h,0,0,M),(0,h,0,M),(h,2*h,0,M),(2*h,3*h,0,M)],(0,h),[(0,h,0),(h,2*h,0)],(-d,d),gl,gu)
    # Explicit v_j=q*epsilon_j; original epsilon_j in box, no zonotope projection.
    bounds=[]; ws=[]
    for i,(L,U,cs,_,ms) in enumerate(m.cells):
        A0,b0,box0,objs,nodes=poly(m,i,y)
        n=len(cs); N=n+5
        A=[a+[F(0)]*3 for a in A0[:2*n]];B=list(b0[:2*n])
        box=list(box0)+[(-bb/gl,bb/gl) for bb in b]
        for j,bb in enumerate(b):
            for sgn in (1,-1):
                a=[F(0)]*N;a[n+1]=-bb;a[n+2+j]=sgn
                A.append(a);B.append(F(0))
        for j in range(2):
            a=ms[j]+[F(0),-y[j]]+[F(0)]*3
            a[n+2+j]=-1;a[n+3+j]=1
            A.extend([a,neg(a)]);B.extend([F(0)]*2)
        c=objs['D_max']+[F(0)]*3
        results=[]
        for obj in (neg(c),c):
            sol=proposal(obj,A,B,box)
            if sol['status']=='empty':
                assert upper([F(0)]*N,A,B,box,sol['lambda'])<0
                results=[];break
            assert sol['witness'] is not None,("witness failed",y,h,M,d,gl,gu,b,i)
            assert valid(sol['witness'],A,B,box)
            w=dot(obj,sol['witness']);ub=upper(obj,A,B,box,sol['lambda'])
            assert w<=ub and ub-w<F(1,10**7),("gap",ub-w)
            results.append((w,ub))
        if results:
            bounds.append((-results[0][1],results[1][1]))
            ws.append((-results[0][0],results[1][0]))
    if not bounds:return None
    return ((min(x[0] for x in bounds),max(x[1] for x in bounds)),
            (min(x[0] for x in ws),max(x[1] for x in ws)))

def original_feasible(y,h,M,gu,b):
    # Direct elimination of the original endpoint errors, not the sum-strip test.
    A,B=map(q,y);b0,b1,b2=map(q,b);R=q(gu)*q(h)*q(M)
    return max(-b1,A-b0-R,-B-b2)<=min(b1,A+b0,R-B+b2)

def compare(y,h,M,d,gl,gu,b,counts,use_lp=False):
    r=certify(y,h,M,d,gl,gu,b)
    e=(b[0]+b[1],b[1]+b[2])
    independent=certify(y,h,M,d,gl,gu,e)
    old=exact_hull(y,h,M,d,gl,gu,e)
    assert (old is not None)==independent["feasible"]
    assert r["feasible"]==original_feasible(y,h,M,gu,b)
    if r["feasible"]:
        assert independent["feasible"]
        assert r["status"]==independent["status"]
        assert r["guaranteed_abs_margin"]==independent["guaranteed_abs_margin"]
        assert verify_witness(r["witness"],y,h,M,d,gl,gu,b,r["witness_contrast"])
        assert r["guaranteed_abs_margin"]==max(F(0),old[0],-old[1])
        # At the attained margin strict certification must fail.
        at=certify(y,h,M,d,gl,gu,b,r["guaranteed_abs_margin"])
        assert at["status"]=="unresolved"
        counts["attained_witnesses"]+=1
        if r["status"]=="unresolved":counts["ties"]+=1
        else:
            assert r["guaranteed_abs_margin"]>0
            below=certify(y,h,M,d,gl,gu,b,r["guaranteed_abs_margin"]/2)
            assert below["status"]==r["status"]
            counts["nonzero_margin_checks"]+=1
    elif independent["feasible"]:counts["rectangle_false_admission"]+=1
    counts[r["status"]]+=1
    if use_lp:
        o=oracle(y,h,M,d,gl,gu,b)
        assert (o is not None)==r["feasible"]
        if o:
            (l,u),(lw,uw)=o
            dist=max(F(0),l,-u);distw=max(F(0),lw,-uw)
            assert dist<=r["guaranteed_abs_margin"]<=distw
            counts["max_oracle_distance_gap_J"]=max(counts["max_oracle_distance_gap_J"],float(distw-dist))
        counts["direct_original_error_LP"]+=1

def new():
    return dict(positive=0,negative=0,unresolved=0,inconsistent=0,attained_witnesses=0,ties=0,nonzero_margin_checks=0,rectangle_false_admission=0,direct_original_error_LP=0,max_oracle_distance_gap_J=0.)

def main():
    p=argparse.ArgumentParser();p.add_argument("--r10-certificates",type=Path);p.add_argument("--out",type=Path,required=True);p.add_argument("--group",choices=["grid","random","replay"],required=True);a=p.parse_args()
    c=new()
    if a.group=="grid":
        ygrid=[F(-1,4),F(0),F(1,4),F(1,2),F(3,4),F(1),F(3,2),F(2)]
        bs=[(0,0,0),(F(1,4),0,0),(0,F(1,4),0),(0,0,F(1,4)),(F(1,4),F(1,4),F(1,4)),(F(1,4),F(1,2),0)]
        for i,(d,g,b,y) in enumerate(itertools.product([F(0),F(1,4),F(1,2),F(1)],[(F(1),F(1)),(F(1,2),F(3,2)),(F(1),F(2))],bs,itertools.product(ygrid,repeat=2))):
            compare(y,1,1,d,*g,b,c,use_lp=(i%32==0))
    elif a.group=="random":
        rng=random.Random(12814)
        for i in range(1200):
            h=F(rng.randrange(1,21),10);M=F(rng.randrange(0,21)*50);d=h*F(rng.randrange(9),8);gl=F(rng.randrange(1,11),10);gu=gl+F(rng.randrange(11),10);b=tuple(F(rng.randrange(11),10) for _ in range(3));R=gu*M*h
            if i%2:
                g=gl+(gu-gl)*F(rng.randrange(9),8);s,t=[g*M*h*F(rng.randrange(21),20) for _ in range(2)]
                es=[v*F(rng.randrange(-4,5),4) for v in b];y=(s+es[1]-es[0],t+es[2]-es[1])
            else:y=tuple(R*F(rng.randrange(-2,13),10)+F(rng.randrange(-2,3),4) for _ in range(2))
            compare(y,h,M,d,gl,gu,b,c,use_lp=i%3==0)
    else:
        cs=json.loads(a.r10_certificates.read_text())
        sc={"gain_only":(F(0),F(9,10),F(11,10)),"clock_only":(F(1,50),F(1),F(1)),"joint":(F(1,50),F(9,10),F(11,10))}
        assert len(cs)==576
        for row in cs:
            d,gl,gu=sc[row["scenario"]]
            compare(row["y"],q(row["h"]),1200,d,gl,gu,(F(1,4),)*3,c,use_lp=True)
    c["total"]=sum(c[k] for k in ("positive","negative","unresolved","inconsistent"));c["status"]="PASS";c["group"]=a.group
    a.out.write_text(json.dumps(c,indent=2)+"\n");print(json.dumps(c))
if __name__=="__main__":main()
