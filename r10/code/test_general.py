#!/usr/bin/env python3
"""Check the two-span formula outside the frozen replay settings; constructed tests."""
import random,json
from fractions import Fraction as F
from shift_gain import ShiftModel,neg
from contrast import poly
from gain_span_r05 import dot,valid,upper,proposal
from two_span_exact import exact_hull

def main():
    rng=random.Random(1208128);n=0;witnessed=0;gap=F(0)
    for j in range(120):
        h=F(rng.randint(1,20),10);M=F(rng.randint(0,20)*50);d=h*F(rng.randint(0,4),4);gl=F(rng.randint(5,10),10);gh=gl+F(rng.randint(0,5),10);err=(F(rng.randint(0,5),5),F(rng.randint(0,5),5))
        bands=[(-h,0,0,M),(0,h,0,M),(h,2*h,0,M),(2*h,3*h,0,M)]
        m=ShiftModel(bands,(0,h),[(0,h,err[0]),(h,2*h,err[1])],(-d,d),gl,gh)
        tau=d*F(rng.randint(-4,4),4);g=gl+(gh-gl)*F(rng.randint(0,4),4);r=next(i for i,(a,b) in enumerate(m.regions) if a<=tau<=b)
        L,U,cs,c,ms=m.cells[r];xs=[(a+b*tau)*M*F(rng.randint(0,4),4) for a,b,p,P in cs]
        y=[g*dot(z,xs)+e*F(rng.randint(-4,4),4) for z,e in zip(ms,err)]
        result=exact_hull(y,h,M,d,gl,gh,err);assert result is not None
        A,b,box,objs,_=poly(m,r,y);tw=xs+[tau,1/g];assert valid(tw,A,b,box)
        truth=dot(objs['D_max'],tw);assert result[0]<=truth<=result[1]
        for key,answer in [('D_max',result[1]),('D_min',-result[0])]:
            bounds=[];wits=[]
            for i in range(len(m.regions)):
                A,b,box,objs,_=poly(m,i,y);c=objs[key];p=proposal(c,A,b,box)
                if p['status']=='empty':assert upper([F(0)]*len(c),A,b,box,p['lambda'])<0;continue
                bounds.append(upper(c,A,b,box,p['lambda']))
                if p['witness'] is not None:assert valid(p['witness'],A,b,box);wits.append(dot(c,p['witness']))
            assert bounds and answer<=max(bounds)
            if wits:assert max(wits)<=answer;gap=max(gap,answer-max(wits));witnessed+=1
            assert max(bounds)-answer<F(1,10**7)
        n+=1
    print(json.dumps(dict(status='PASS',constructed_general_cases=n,endpoint_witness_checks=witnessed,max_analytic_to_witness_gap_J=float(gap),scope='vary h, M, delta/h, both error bounds, and gains; includes zero power and endpoint shifts'),indent=2))
if __name__=='__main__':main()
