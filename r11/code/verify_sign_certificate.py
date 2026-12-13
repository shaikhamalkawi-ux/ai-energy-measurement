"""Compare R11 sign decisions to protected R10 hulls and check explicit witnesses."""
import argparse, itertools, json, random
from pathlib import Path
from fractions import Fraction as F
from sign_certificate import sign_certificate, verify_tie, q
from two_span_exact_r10 import exact_hull

def sign_of(hull):
    return "inconsistent" if hull is None else "positive" if hull[0]>0 else "negative" if hull[1]<0 else "unresolved"

def test_case(y,h,M,d,gl,gu,e,counts):
    result=sign_certificate(y,h,M,d,gl,gu,e)
    old=exact_hull(y,h,M,d,gl,gu,e)
    status=result["status"]
    assert status==sign_of(old),(y,h,M,d,gl,gu,e,result,old)
    counts[status]+=1
    if status=="unresolved":
        assert old[0]<=0<=old[1]
        assert verify_tie(result["tie_witness"],y,h,M,d,gl,gu,e)
        counts["ties_verified"]+=1
    if status!="inconsistent" and abs(result["raw_difference"])==result["strict_threshold"]:
        assert status=="unresolved"
        counts["exact_threshold_equalities"]+=1

def new_counts():
    return dict(positive=0,negative=0,unresolved=0,inconsistent=0,ties_verified=0,exact_threshold_equalities=0)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--r10-certificates",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    summary={}
    if a.r10_certificates:
        cs=json.loads(a.r10_certificates.read_text())
        c=new_counts();scenarios={"gain_only":(F(0),F(9,10),F(11,10)),"clock_only":(F(1,50),F(1),F(1)),"joint":(F(1,50),F(9,10),F(11,10))}
        seen=set()
        for row in cs:
            key=(row["run"],row["h"],row["pair_index"],row["scenario"]);assert key not in seen;seen.add(key)
            d,gl,gu=scenarios[row["scenario"]]
            test_case(row["y"],q(row["h"]),1200,d,gl,gu,(F(1,2),F(1,2)),c)
        assert len(seen)==576 and c["positive"]+c["negative"]==125 and c["unresolved"]==451
        summary["locked_r10_replay"]=c
    c=new_counts()
    ygrid=[F(-1,4),F(0),F(1,4),F(1,2),F(3,4),F(1),F(3,2),F(2)]
    for d,g,e,y in itertools.product([F(0),F(1,4),F(1,2),F(1)],[(F(1),F(1)),(F(1,2),F(3,2)),(F(1),F(2))],[(0,0),(F(1,4),0),(0,F(1,2)),(F(1,4),F(1,4))],itertools.product(ygrid,repeat=2)):
        test_case(y,1,1,d,*g,e,c)
    summary["exhaustive_finite_grid"]=c
    c=new_counts();rng=random.Random(12811)
    for i in range(1200):
        h=F(rng.randint(1,20),10);M=F(rng.randint(0,20)*50);d=h*F(rng.randint(0,8),8);gl=F(rng.randint(1,10),10);gu=gl+F(rng.randint(0,10),10)
        e=tuple(F(rng.randint(0,10),10) for _ in range(2));H=M*h
        if i%3==0:
            y=[gu*H*F(rng.randint(-2,12),10)+err*F(rng.randint(-2,2)) for err in e]
        else:
            g=gl+(gu-gl)*F(rng.randint(0,8),8)
            y=[g*H*F(rng.randint(0,20),20)+err*F(rng.randint(-4,4),4) for err in e]
        test_case(y,h,M,d,gl,gu,e,c)
    summary["seeded_variable_contracts"]=c
    # Explicit exact threshold and epsilon tests (both orientations).
    c=new_counts()
    for orientation,epsilon in itertools.product([1,-1],[F(-1,1000),F(0),F(1,1000)]):
        h,M,d,gl,gu,e=F(1),F(10),F(1,10),F(9,10),F(11,10),(F(1,10),F(1,5))
        z=sum(e)+2*gu*M*d+epsilon
        y=(F(2),F(2)+z) if orientation==1 else (F(2)+z,F(2))
        test_case(y,h,M,d,gl,gu,e,c)
    summary["boundary_cases"]=c
    summary["status"]="PASS"
    s=json.dumps(summary,indent=2)+"\n"
    if a.out:a.out.write_text(s)
    print(s)
if __name__=="__main__":main()
