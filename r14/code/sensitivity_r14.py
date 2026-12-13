"""Fixed R10 virtual-observation reanalysis. Alternate contracts are scenarios, not calibration."""
import argparse,json,itertools,csv
from pathlib import Path
from fractions import Fraction as F
from counter_margin import certify,q,original_errors
from contrast import model,poly,SCENARIOS
from gain_span_r05 import dot,valid

BASE=(1200,F(1,50),F(9,10),F(11,10),F(1,4))
MARGINS=(F(0),F(1,2),F(1),F(2),F(5))
def classify(y,h,M,d,gl,gu,b):
    # Exact arithmetic, with same feasibility test as theorem.
    R=gu*M*h;E=4*b;B=2*b;Y=sum(y)
    L=[max(F(0),v-2*b) for v in y];U=[min(R,v+2*b) for v in y]
    if d>h:return "outside_contract",None
    if any(a>v for a,v in zip(L,U)) or max(sum(L),Y-B)>min(sum(U),Y+B):
        return "inconsistent",None
    return "feasible",max(F(0),(abs(y[1]-y[0])-E)/gu-2*M*d)
def write(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument("--certificates",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    cs=json.loads(a.certificates.read_text());assert len(cs)==576
    rows=[];sc={k:v for k,v in SCENARIOS.items()};truths=0
    for r in cs:
        h=q(r["h"]);y=tuple(map(q,r["y"]));d,gl,gu=sc[r["scenario"]]
        m=model(h,r["scenario"]);i=r["truth_region"];x=list(map(q,r["truth_witness"]))
        A,B,box,objs,_=poly(m,i,y);assert valid(x,A,B,box)
        n=len(m.cells[i][2]);g=1/x[-1];ms=m.cells[i][4]
        eta=[yy-g*dot(mm,x[:n]) for mm,yy in zip(ms,y)]
        assert original_errors(eta,(F(1,4),)*3) is not None;truths+=1
        state,dist=classify(y,h,1200,d,gl,gu,F(1,4))
        rr=certify(y,h,1200,d,gl,gu,(F(1,4),)*3)
        assert state=="feasible" and dist==rr["guaranteed_abs_margin"]
        truth=dot(objs["D_max"],x);assert dist<=abs(truth)
        rows.append(dict(run=r["run"],device=r["run"].split("_")[0],h_s=float(h),pair_index=r["pair_index"],scenario=r["scenario"],guaranteed_margin_J=float(dist),**{f"strict_gt_{float(m):g}J":int(dist>m) for m in MARGINS}))
    write(a.out/"MARGIN_CASES.csv",rows)
    joint=[r for r in cs if r["scenario"]=="joint"];assert len(joint)==192
    inputs=[(r["run"],q(r["h"]),tuple(map(q,r["y"]))) for r in joint]
    # One-factor sweeps around unchanged joint baseline; full factorial uses the same inputs.
    axes=[("power_W",[400,800,1200,1600,2000]),("shift_ms",[0,1,5,10,20,50,100]),("gain_radius_pct",[0,2,5,10,20]),("counter_error_J",[0,F(1,8),F(1,4),F(1,2),1])]
    def conf(M,dm,gr,b): return q(M),q(dm)/1000,1-q(gr)/100,1+q(gr)/100,q(b)
    def evaluate(vals):
        M,d,gl,gu,b=conf(*vals);count={"inconsistent":0,"outside_contract":0,"feasible":0};by={run:[0,0,0] for run,_,_ in inputs};strict=[0]*len(MARGINS)
        for run,h,y in inputs:
            state,v=classify(y,h,M,d,gl,gu,b);count[state]+=1
            if v is not None:
                by[run][0]+=1;by[run][1]+=int(v>0);by[run][2]+=int(v>1)
                for j,m in enumerate(MARGINS):strict[j]+=int(v>m)
        return dict(power_W=vals[0],shift_ms=vals[1],gain_radius_pct=vals[2],counter_error_J=float(vals[3]),cases=len(inputs),**count,**{f"strict_gt_{float(m):g}J":n for m,n in zip(MARGINS,strict)},min_run_strict_pct=100*min(v[1]/24 for v in by.values()),max_run_strict_pct=100*max(v[1]/24 for v in by.values()))
    baseline=[1200,20,10,F(1,4)];sweep=[]
    for i,(name,values) in enumerate(axes):
        for val in values:
            vs=list(baseline);vs[i]=val;sweep.append(dict(axis=name,**evaluate(vs)))
    write(a.out/"SENSITIVITY_ONE_FACTOR.csv",sweep)
    factorial=[evaluate(v) for v in itertools.product(*[x[1] for x in axes])]
    write(a.out/"SENSITIVITY_FACTORIAL.csv",factorial)
    summary=dict(status="PASS",locked_original_cases=len(rows),original_generating_worlds_counter_admissible=truths,one_factor_rows=len(sweep),factorial_contracts=len(factorial),factorial_case_contracts=len(factorial)*len(inputs),fixed_joint_observations=len(inputs),role="Fixed observations; altered assumptions are not hardware bounds or held-out trials.")
    (a.out/"SENSITIVITY_STATUS.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)
if __name__=="__main__":main()
