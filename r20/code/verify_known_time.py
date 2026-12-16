import json,random,sys
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
from known_time import *
def check(seed=61215,ncases=600):
 rng=random.Random(seed);feasible=0;errors=[];gain_err=[];redundant=0;rejected=0;extra=0;ties=0
 for z in range(ncases):
  n=rng.randint(3,12);K=[0];path=[rng.randint(-20,20)]
  for i in range(n-1):
   cap=rng.randint(0,30);K.append(K[-1]+cap);path.append(path[-1]+rng.randint(0,cap))
  b=[rng.randint(0,8) for _ in K];r=[x+rng.randint(-d,d) for x,d in zip(path,b)]
  if z%4==0:r[rng.randrange(n)]+=rng.randint(10,80)
  idx=sorted(rng.sample(range(n),3));a=F(rng.randint(1,6),rng.randint(1,4));c=F(rng.randint(1,6),rng.randint(1,4));w=np.zeros(n);i,j,k=idx;w[i]=float(a);w[j]=-float(a+c);w[k]=float(c)
  A=[];B=[]
  for ii in range(n-1):
   row=np.zeros(n);row[ii+1]=1;row[ii]=-1;A.extend([row,-row]);B.extend([K[ii+1]-K[ii],0])
  raw=triple_extrema(K,r,b,idx,a,c)
  res=linprog(w,A_ub=A,b_ub=B,bounds=[(x-d,x+d) for x,d in zip(r,b)],method='highs');assert (raw is None)==(res.status==2)
  if raw is not None:
   feasible+=1;res2=linprog(-w,A_ub=A,b_ub=B,bounds=[(x-d,x+d) for x,d in zip(r,b)],method='highs');assert res.success and res2.success
   errors.extend([abs(float(raw[0])-res.fun),abs(float(raw[1])+res2.fun)]);assert max(errors)<1e-7
   witness(K,r,b,idx,raw[2]);witness(K,r,b,idx,raw[3]);assert raw[0]<=raw[1]
   base=triple_extrema([K[i] for i in idx],[r[i] for i in idx],[b[i] for i in idx],(0,1,2),a,c);assert base[0]<=raw[0]<=raw[1]<=base[1];extra+=int(margin(raw,F(2))>margin(base,F(2)))
   AA=[];BB=[]
   for row,v in zip(A,B):AA.append(np.r_[row,0.]);BB.append(v/2)
   for ii,(x,d) in enumerate(zip(r,b)):
    row=np.zeros(n+1);row[ii]=1;row[-1]=-(x+d);AA.append(row);BB.append(0)
    row=np.zeros(n+1);row[ii]=-1;row[-1]=(x-d);AA.append(row);BB.append(0)
   L=linprog(np.r_[w,0],A_ub=AA,b_ub=BB,bounds=[(None,None)]*n+[(.5,2)],method='highs');U=linprog(np.r_[-w,0],A_ub=AA,b_ub=BB,bounds=[(None,None)]*n+[(.5,2)],method='highs');assert L.success and U.success
   err=abs(max(0,L.fun,U.fun)-float(margin(raw,F(2))));gain_err.append(err);assert err<1e-7;ties+=int(margin(raw,F(2))==0)
  else:rejected+=1
  AA=[np.r_[row,0] for row in A];BB=list(B)
  for ii,x in enumerate(r):
   row=np.zeros(n+1);row[ii]=1;row[-1]=-1;AA.append(row);BB.append(x)
   row=np.zeros(n+1);row[ii]=-1;row[-1]=-1;AA.append(row);BB.append(-x)
  opt=linprog(np.r_[np.zeros(n),1],A_ub=AA,b_ub=BB,bounds=[(None,None)]*n+[(0,None)],method='highs');assert opt.success and abs(opt.fun-float(uniform_error_min(K,r)))<1e-7
  d=rng.randint(0,10);full=triple_extrema(K,path,[d]*n,idx,a,c);base=triple_extrema([K[i] for i in idx],[path[i] for i in idx],[d]*3,(0,1,2),a,c);assert full[:2]==base[:2];redundant+=1
 return dict(seed=seed,cases=ncases,feasible=feasible,inconsistent=rejected,attaining_endpoint_witnesses=2*feasible,exact_ties=ties,uniform_error_lp=ncases,variable_gain_lp=feasible,strict_margin_improvements=extra,nominal_feasible_equal_error_redundancy=redundant,max_raw_LP_error=max(errors),max_physical_margin_LP_error=max(gain_err),status='PASS')
if __name__=='__main__':
 out=check();print(json.dumps(out,indent=2));open(sys.argv[1],'w').write(json.dumps(out,indent=2)+'\n')
