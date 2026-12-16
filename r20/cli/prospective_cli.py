#!/usr/bin/env python3
"""Validated one-read finite-catalogue interface for the R16B certified solver.
All numeric inputs are decimal strings, in seconds and raw counter J / W.
No physical calibration is inferred. Do not run Python with assertions disabled.
"""
from fractions import Fraction as F
import argparse, json, re, sys
from pathlib import Path
from timing_value import hull, prospective, timing_floor, disclosed_shift_width

S=10**9
MAX=10**13  # conservative bound on input nJ/cap-scaled knots for numerical proposals

def num(x,label,nonnegative=False):
    if not isinstance(x,str) or not re.fullmatch(r'[-+]?\d{1,18}(?:\.\d{1,12})?',x.strip()):
        raise ValueError(f'{label}: decimal string required')
    v=F(x)
    if nonnegative and v<0: raise ValueError(f'{label}: nonnegative required')
    return v

def scaled(x,label):
    y=x*S
    if y.denominator!=1 or abs(y)>MAX:
        raise ValueError(f'{label}: requires exact integer nanojoules within +/-{MAX}')
    return int(y)

def arr(obj,k,n=None):
    a=obj.get(k)
    if not isinstance(a,list) or (n is not None and len(a)!=n):raise ValueError(f'{k}: invalid array')
    return a

def solve(c):
    if not __debug__: raise RuntimeError('Assertions must remain enabled')
    if not isinstance(c,dict):raise ValueError('JSON object required')
    K=num(c.get('raw_cap_W'),'raw_cap_W',True)
    if K<=0: raise ValueError('Positive raw cap required for this LP interface')
    ot=[num(x,'old time') for x in arr(c,'old_times_s')]
    if not 3<=len(ot)<=12 or any(a>=b for a,b in zip(ot,ot[1:])): raise ValueError('3-12 strictly ordered old times required')
    y=[num(x,'old read') for x in arr(c,'old_counter_J',len(ot))]
    b=[num(x,'old error',True) for x in arr(c,'old_error_J',len(ot))]
    tt=[num(x,'target time') for x in arr(c,'target_times_s',3)]
    if not tt[0]<tt[1]<tt[2]:raise ValueError('Three ordered fixed target times required')
    delta=num(c.get('delta_s'),'delta_s',True)
    cand=arr(c,'candidates')
    if len(cand)>8:raise ValueError('At most eight one-read candidates')
    cand=[(num(a.get('time_s'),'candidate time'),num(a.get('error_J'),'candidate error',True)) if isinstance(a,dict) else (_ for _ in ()).throw(ValueError('Candidate object required')) for a in cand]
    ts=lambda v:scaled(K*(v-ot[0]),'cap-scaled time')
    T=[ts(x) for x in ot];Y=[scaled(x-y[0],'relative counter read') for x in y];B=[scaled(x,'read radius') for x in b]
    target=[ts(x) for x in tt];D=scaled(K*delta,'cap-scaled shift');w=[1,-2,1];X=[(ts(x),scaled(z,'candidate error')) for x,z in cand]
    fmt=lambda x:str(F(x,S))
    h=hull(T,Y,B,target,w,D)
    if h is None:return {'status':'CONTRACT_INCONSISTENT','reason':'No monotone raw-cap-bounded counter chain fits old readings.'}
    width=h[1]-h[0];floor=timing_floor(T,Y,B,target,w,D);disc,calls=disclosed_shift_width(T,Y,B,target,w,D)
    outcomes=[];opt=width;best=None;count=h[2]+calls+2
    for i,(x,bx) in enumerate(X):
        res,n=prospective(T,Y,B,target,w,D,[x],[bx]);count+=n
        assert floor<=res<=width
        outcomes.append({'candidate_index':i,'time_s':str(cand[i][0]),'error_J':str(cand[i][1]),'worst_width_raw_J':fmt(res),'guaranteed_contraction_raw_J':fmt(width-res)})
        if res<opt or (res==opt and best is not None and (cand[i][0],i)<(cand[best][0],best)):
            best=i;opt=res
    assert floor<=width and disc<=width
    return {'status':'GUARANTEED_CONTRACTION' if best is not None else 'NO_GUARANTEED_CONTRACTION','target':'Energy of B minus energy of A; raw units','current_raw_interval_J':[fmt(h[0]),fmt(h[1])],'no_read_width_raw_J':fmt(width),'endpoint_shift_floor_raw_J':fmt(floor),'perfect_shift_disclosure_worst_width_raw_J':fmt(disc),'chosen_candidate_index':best,'best_width_raw_J':fmt(opt),'guaranteed_contraction_raw_J':fmt(width-opt),'candidates':outcomes,'regional_lp_maximizations':count,'certificate':'Exact rational primal-dual equality checked for every accepted regional optimum','policy':'No read if tied with no-read width; otherwise earliest time breaks ties. Retrospective or predeclared admissible catalogue only.'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('case',type=Path);p.add_argument('--output',type=Path);args=p.parse_args()
    rc=0
    try:
        if args.case.stat().st_size>200000:raise ValueError('Input too large')
        res=solve(json.loads(args.case.read_text()))
    except (ValueError,KeyError,TypeError,OSError) as e:res={'status':'INVALID_INPUT','reason':str(e)};rc=2
    except (ArithmeticError,AssertionError,RuntimeError) as e:res={'status':'NUMERICAL_VERIFICATION_FAILED','reason':str(e)};rc=3
    s=json.dumps(res,indent=2)+'\n';print(s,end='')
    if args.output:args.output.write_text(s)
    return rc
if __name__=='__main__':sys.exit(main())
