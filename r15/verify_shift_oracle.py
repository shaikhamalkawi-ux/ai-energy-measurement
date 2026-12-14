import json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linprog
from generalized import recover,simple

def oracle(a,b,y,err,M,d,gl,gu,w):
    if d>min(a,b):raise ValueError('oracle restricted to small shifts')
    regions=[]
    for flip in (False,True):
        A,B=(b,a) if flip else (a,b);Y=y[::-1] if flip else y;E=err[::-1] if flip else err;W=w[::-1] if flip else w
        # variables [q, shift, e0, e1, e2, 5 physical cell energies].
        ub=[];rhs=[];eq=[]
        for i in range(3):
            for sign in (-1,1):
                v=np.zeros(10);v[2+i]=sign;v[0]=-E[i];ub.append(v);rhs.append(0)
        for i,(constant,slope) in enumerate([(0,1),(A,-1),(0,1),(B,-1),(0,1)]):
            v=np.zeros(10);v[5+i]=1;v[1]=-M*slope;ub.append(v);rhs.append(M*constant)
        for i in (0,1):
            v=np.zeros(10);v[0]=-Y[i];v[2+i]=-1;v[3+i]=1;v[6+2*i:8+2*i]=1;eq.append(v)
        obj=np.zeros(10);obj[5:7]=W[0];obj[7:9]=W[1]
        bound=[(1/gu,1/gl),(0,d)]+[(None,None)]*3+[(0,None)]*5
        ans=[]
        for s in (1,-1):
            r=linprog(s*obj,A_ub=ub,b_ub=rhs,A_eq=eq,b_eq=[0,0],bounds=bound,method='highs')
            if r.status==2:break
            assert r.success
            ans.append(obj@r.x)
        if len(ans)==2:regions.append(ans)
    if not regions:return None
    return min(x[0] for x in regions),max(x[1] for x in regions),min(0 if x[0]<=0<=x[1] else min(abs(x[0]),abs(x[1])) for x in regions)

def run():
    rng=np.random.default_rng(159)
    maxerr=0.;valid=0;invalid=0
    for i in range(240):
        a,b=rng.uniform(.03,.7,2);t=np.array([0,a,a+b]);M=float(rng.choice([0,100,400,1200]));d=min(a,b)*rng.uniform(0,1);gl,gu=.9,1.1;err=rng.uniform(0,1,3);y=rng.uniform(-1,1.4*M*np.diff(t)+1);w=np.array([-1.,1.]) if i%2==0 else np.array([-1.,1.])/np.diff(t)
        ans=oracle(a,b,y,err,M,d,gl,gu,w)
        r=recover(t,y,err,t-d,t+d,(gl,gu),[(-d,t[-1]+d,0,M)],w,True)
        assert (ans is None)==(r['status']=='INCONSISTENT')
        if ans is not None:
            gap=np.max(abs(np.array(ans)-[r['lower'],r['upper'],r['rho']]));maxerr=max(maxerr,gap);assert gap<1e-6;valid+=1
        else:invalid+=1
    Path('results/shift_oracle.json').write_text(json.dumps(dict(cases=240,feasible=valid,inconsistent=invalid,max_abs_gap=maxerr),indent=2))
    # First retained pair in each original run/horizon group, then systematic 12 groups per horizon.
    df=pd.read_csv('results/hot_panel.csv');sel=[]
    for hz,gp in df.groupby('horizon_ms'):
        gp=gp.sort_values(['hardware','rate_ms','run']);sel.append(gp.iloc[np.unique(np.linspace(0,len(gp)-1,12,dtype=int))])
    rows=[]
    for row in pd.concat(sel).itertuples():
        a,b=row.a_s,row.b_s;t=np.array([0,a,a+b]);d=min(.02,a,b);M=1200.;gain=(.9,1.1);err=[.25]*3;y=[row.yA,row.yB]
        for target,w in [('energy',[-1.,1.]),('mean_power',[-1/a,1/b])]:
            for shared in [True,False]:
                r=recover(t,y,err,t-d,t+d,gain,[(-d,t[-1]+d,0,M)],w,shared)
                state='inconsistent' if r['status']!='FEASIBLE' else 'positive' if r['lower']>1e-7 else 'negative' if r['upper']<-1e-7 else 'unresolved'
                rows.append(dict(run=row.run,hardware=row.hardware,rate_ms=row.rate_ms,horizon_ms=row.horizon_ms,target=target,contract='shared' if shared else 'independent',a_s=a,b_s=b,yA=y[0],yB=y[1],delta=d,status=state,lower=r.get('lower'),upper=r.get('upper'),rho=r.get('rho'),simple_bound=simple(t,y,err,M,d,gain[1],w) if shared and state!='inconsistent' else None))
    pd.DataFrame(rows).to_csv('results/hot_hypothetical_lp.csv',index=False)
    print(pd.DataFrame(rows).groupby(['target','contract','status']).size().to_string())
if __name__=='__main__':run()
