"""R10: fixed-data contrast on protected R06 translated-span feasible sets."""
from fractions import Fraction as F
from shift_gain import ShiftModel, neg, val
from gain_span_r05 import q, dot, valid, upper, proposal
M=F(1200); PAD=F(1,50); ERR=F(1,2)
SCENARIOS={'gain_only':(F(0),F(9,10),F(11,10)), 'clock_only':(PAD,F(1),F(1)), 'joint':(PAD,F(9,10),F(11,10))}
KEYS=('A_min','A_max','B_min','B_max','D_min','D_max')
def model(h,scenario):
    h=q(h); d,gl,gh=SCENARIOS[scenario]
    bands=[(-PAD,F(0),F(0),M),(F(0),h,F(0),M),(h,2*h,F(0),M),(2*h,2*h+PAD,F(0),M)]
    return ShiftModel(bands,(0,h),[(0,h,ERR),(h,2*h,ERR)],(-d,d),gl,gh)
def poly(m,i,y):
    A,b,box,cA=m.posterior_poly(i,y)
    L,U,cs,_,_=m.cells[i];mid=(L+U)/2
    nodes=sorted(set([(a,F(0)) for a in m.fixed]+[(a,F(1)) for a in m.moving]),key=lambda x:(val(x,mid),x))
    pos={v:j for j,v in enumerate(nodes)};h=m.target[1]
    cB=[F(pos[(h,F(0))]<=j<pos[(2*h,F(0))]) for j in range(len(cs))]+[F(0),F(0)]
    cD=[b-a for a,b in zip(cA,cB)]
    return A,b,box,dict(zip(KEYS,[neg(cA),cA,neg(cB),cB,neg(cD),cD])),nodes
def generate_certificate(h,scenario,y):
    m=model(h,scenario);regions=[]
    for i in range(len(m.regions)):
        A,b,box,objs,_=poly(m,i,y);row={}
        for k,c in objs.items():
            s=proposal(c,A,b,box)
            if s['status']=='empty':row={'empty':s['lambda']};break
            row[k]={'dual':s['lambda'],'witness':s['witness']}
        regions.append(row)
    return regions
def check(h,scenario,y,regions,truth_region,truth_witness):
    h=q(h); y=list(map(q,y));m=model(h,scenario)
    assert len(regions)==len(m.regions) and 0<=truth_region<len(regions)
    A,b,box,objs,_=poly(m,truth_region,y);tw=list(map(q,truth_witness))
    assert valid(tw,A,b,box), 'Generating world infeasible'
    truth=dot(objs['D_max'],tw);u={k:[] for k in KEYS};w={k:[] for k in KEYS};r_empty=0
    for k in KEYS:w[k].append(dot(objs[k],tw))
    for i,row in enumerate(regions):
        A,b,box,objs,_=poly(m,i,y)
        if 'empty' in row:
            assert set(row)=={'empty'} and i!=truth_region
            assert upper([F(0)]*len(box),A,b,box,list(map(q,row['empty'])))<0;r_empty+=1;continue
        assert set(row)==set(KEYS)
        for k,c in objs.items():
            r=row[k];ub=upper(c,A,b,box,list(map(q,r['dual'])))
            if r['witness'] is not None:
                x=list(map(q,r['witness']));assert valid(x,A,b,box)
                z=dot(c,x);assert z<=ub;w[k].append(z)
            u[k].append(ub)
    lim={'A_min':F(0),'A_max':M*h,'B_min':F(0),'B_max':M*h,'D_min':M*h,'D_max':M*h}
    u={k:min(max(u[k]),lim[k]) for k in KEYS};w={k:max(w[k]) for k in KEYS}
    assert all(w[k]<=u[k] for k in KEYS)
    out={'A':(-u['A_min'],u['A_max']),'B':(-u['B_min'],u['B_max']),'D':(-u['D_min'],u['D_max'])}
    innerD=(-w['D_min'],w['D_max']); assert out['D'][0]<=innerD[0]<=truth<=innerD[1]<=out['D'][1]
    return out,innerD,truth,dict(empty_regions=r_empty,regions=len(regions),max_gap=max(u[k]-w[k] for k in KEYS),exact_all=all(u[k]==w[k] for k in KEYS))
def sign(interval):
    a,b=interval;assert a<=b
    return 'positive' if a>0 else 'negative' if b<0 else 'unresolved'
def baselines(h,scenario,y,out):
    h=q(h);d,gl,gh=SCENARIOS[scenario]; y=list(map(q,y));raw=y[1]-y[0];p=(-M*h,M*h)
    # |d/dtau (E_B(tau)-E_A(tau))| <= 2M; common gain, additive difference <=2ERR.
    lo=min((raw-2*ERR)/g for g in (gl,gh))-2*M*d
    hi=max((raw+2*ERR)/g for g in (gl,gh))+2*M*d
    simple=(max(p[0],lo),min(p[1],hi))
    a,b=out['A'],out['B'];ind=(b[0]-a[1],b[1]-a[0]);combined=(max(simple[0],ind[0]),min(simple[1],ind[1]))
    assert combined[0]<=combined[1]
    return {'prior':p,'simple':simple,'marginal':ind,'combined':combined,'joint':out['D']}
