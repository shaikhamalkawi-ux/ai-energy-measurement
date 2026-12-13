#!/usr/bin/env python3
"""Rational certificate readback and separate constructed boundary cases."""
import argparse,json,random,copy
from pathlib import Path
from fractions import Fraction as F
from contrast import M,PAD,ERR,SCENARIOS,model,poly,generate_certificate,check,baselines,sign
from gain_span_r05 import q,dot,valid
from two_span_exact import exact_hull

def formula(y,h,s):
    d,gl,gh=SCENARIOS[s];return exact_hull(y,h,M,d,gl,gh,(ERR,ERR))
def replay(c):
    h=q(c['h']);s=c['scenario'];y=list(map(q,c['y']));o,i,t,qa=check(h,s,y,c['regions'],c['truth_region'],c['truth_witness']);r=formula(y,h,s)
    assert r is not None and o['D'][0]<=r[0]<=i[0]<=t<=i[1]<=r[1]<=o['D'][1]
    b=baselines(h,s,y,o);assert all(L<=r[0]<=r[1]<=U for L,U in b.values())
    return r,o,i,t,qa,b

def synthetic():
    rng=random.Random(12810);n=0;gap=F(0)
    for s in SCENARIOS:
        d,gl,gh=SCENARIOS[s]
        for j in range(80):
            h=[F(1,10),F(1,2),F(1)][j%3];m=model(h,s)
            tau=d*F(rng.randint(-4,4),4);g=gl+(gh-gl)*F(rng.randint(0,4),4)
            r=next(k for k,(l,u) in enumerate(m.regions) if l<=tau<=u)
            L,U,cs,c,ms=m.cells[r];xs=[(a+b*tau)*M*F(rng.choice([0,0,1,2,3,4,4]),4) for a,b,p,P in cs]
            y=[g*dot(z,xs)+ERR*F(rng.choice([-2,-1,0,1,2]),2) for z in ms]
            w=xs+[tau,1/g];c=generate_certificate(h,s,y);rec=dict(h=h,scenario=s,y=y,truth_region=r,truth_witness=w,regions=c)
            res,o,i,t,qa,b=replay(rec);gap=max(gap,qa['max_gap']);n+=1
    # Deliberate impossible observations, zero power, exact zero-width clock and gain.
    assert exact_hull([-1,0],1,10,0,1,1) is None
    assert exact_hull([12,0],1,10,0,1,1) is None
    assert exact_hull([0,0],1,0,1,1,1)==(0,0)
    assert exact_hull([2,3],1,10,0,1,1,(0,0))==(1,1)
    assert exact_hull([0,0],1,10,F(1,2),1,1,(0,0))==(-5,5)
    return n,gap

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--certificates',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--synthetic',action='store_true');a=ap.parse_args()
    cs=json.loads(a.certificates.read_text());seen=set();maxgap=F(0);maxformulaerr=F(0);exact_count=0;signs=0;ambiguous=0;extra=0;strict_count=0;width_tight=0
    for c in cs:
        key=(c['run'],c['h'],c['pair_index'],c['scenario']);assert key not in seen;seen.add(key)
        r,o,i,t,qa,b=replay(c);maxgap=max(maxgap,qa['max_gap']);maxformulaerr=max(maxformulaerr,r[0]-o['D'][0],o['D'][1]-r[1]);exact_count+=qa['exact_all'];signs+=sign(r)==sign(o['D']);ambiguous+=i[0]<0<i[1];extra+=(sign(r)!='unresolved' and sign(b['combined'])=='unresolved');strict_count+=sign(r)!='unresolved';width_tight+=b['combined'][1]-b['combined'][0]-(r[1]-r[0])>F(1,10**6)
    # Mutation tests ensure a missing region and negative dual do not pass.
    first=cs[0];bad=copy.deepcopy(first);bad['regions']=bad['regions'][:-1];rejected=0
    try:replay(bad)
    except AssertionError:rejected+=1
    bad=copy.deepcopy(first);next(iter(bad['regions'][0].values()))['dual'][0]='-1'
    try:replay(bad)
    except AssertionError:rejected+=1
    assert rejected==2
    n=0;g=F(0)
    if a.synthetic:n,g=synthetic()
    summary=dict(status='PASS',unique_certificate_cases=len(seen),max_endpoint_gap_J=float(maxgap),all_six_objectives_exact=exact_count,analytic_matches_certified_sign=signs,max_analytic_to_outer_endpoint_difference_J=float(maxformulaerr),witnessed_both_signs=ambiguous,analytic_strict=strict_count,analytic_additional_decisions_over_combined=extra,analytic_width_tighter_than_combined_1e_6J=width_tight,malformed_certificates_rejected=rejected,constructed_cases=n,constructed_max_gap_J=float(g),constructed_special_cases=5 if a.synthetic else 0)
    a.out.write_text(json.dumps(summary,indent=2)+'\n');print(summary)
if __name__=='__main__':main()
