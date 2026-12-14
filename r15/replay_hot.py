import argparse,hashlib,json,zipfile,io
from pathlib import Path
import numpy as np,pandas as pd
from counter_geometry_r12 import scaled,nearest,HORIZONS

def replay(archive,out):
 rows=[];panel=[];counts=0;series=0
 with zipfile.ZipFile(archive) as z:
  man=next(n for n in z.namelist() if n.endswith('DATA_MANIFEST_GPU_ALL.json'));root=man.rsplit('/',1)[0];entries=json.loads(z.read(man))
  for e in entries:
   raw=z.read(root+'/'+e['path']);assert hashlib.sha256(raw).hexdigest()==e['sha256'];df=pd.read_csv(io.BytesIO(raw),usecols=['TimestampNanoSeconds','GPU Index','Name','Power Draw (W)','Energy (J)'],converters={'Power Draw (W)':lambda s:scaled(s,3),'Energy (J)':lambda s:scaled(s,6)})
   counts+=len(df);series+=df['GPU Index'].nunique();d=df[df['GPU Index']==0];t=d.TimestampNanoSeconds.to_numpy(np.int64);t=t-t[0];c=d['Energy (J)'].to_numpy(np.int64);p=d['Power Draw (W)'].to_numpy(np.int64);dt=np.diff(t);assert (dt>0).all() and (np.diff(c)>=0).all();assert 2*int(p.max())*int(t[-1])<2**63
   integ=np.r_[np.int64(0),np.cumsum((p[:-1]+p[1:])*dt,dtype=np.int64)];run=Path(e['path']).parent.name;rate=run.split('_')[2];rate=float(rate[:-2]) if rate.endswith('ms') else 1000*float(rate[:-1]);hw=d.Name.iloc[0]
   for h in HORIZONS:
    a=np.arange(t[-1]//(2*h),dtype=np.int64)*2*h;l,m,r=nearest(t,a),nearest(t,a+h),nearest(t,a+2*h);gap=np.r_[0,np.cumsum(dt>h)];ok=(l<m)&(m<r)&(np.maximum.reduce([abs(t[l]-a),abs(t[m]-a-h),abs(t[r]-a-2*h)])<=h//10)&(gap[r]==gap[l]);l,m,r=l[ok],m[ok],r[ok];a,b=t[m]-t[l],t[r]-t[m];x,v=c[m]-c[l],c[r]-c[m];u,w=integ[m]-integ[l],integ[r]-integ[m];
    ec=np.sign(v-x);ep=np.sign(w-u)
    def signprod(X,V,A,B):
     return np.array([int(int(v)*int(a)>int(x)*int(b))-int(int(v)*int(a)<int(x)*int(b)) for x,v,a,b in zip(X,V,A,B)],dtype=int)
    ac=signprod(x,v,a,b);ap=signprod(u,w,a,b)
    rows.append(dict(run=run,hardware=hw,rate_ms=rate,horizon_ms=h/1e6,retained=len(l),equal=int((a==b).sum()),counter_energy_vs_mean_opposite=int((ec*ac<0).sum()),power_energy_vs_mean_opposite=int((ep*ap<0).sum()),counter_energy_vs_mean_changed=int((ec!=ac).sum()),power_energy_vs_mean_changed=int((ep!=ap).sum()),counter_power_energy_opposite=int((ec*ep<0).sum()),counter_power_mean_opposite=int((ac*ap<0).sum()),mean_same_strict=int(((ac==ap)&(ac!=0)).sum()),mean_counter_tie_only=int(((ac==0)&(ap!=0)).sum()),mean_power_tie_only=int(((ap==0)&(ac!=0)).sum()),mean_both_tie=int(((ac==0)&(ap==0)).sum())))
    assert np.all(ec[a==b]==ac[a==b]) and np.all(ep[a==b]==ap[a==b])
    if len(a):panel.append(dict(run=run,hardware=hw,rate_ms=rate,horizon_ms=h/1e6,a_s=a[0]/1e9,b_s=b[0]/1e9,yA=x[0]/1e6,yB=v[0]/1e6,pA=u[0]/2e12,pB=w[0]/2e12))
 out=Path(out);out.mkdir(exist_ok=True);df=pd.DataFrame(rows);assert len(entries)==336 and counts==5049604 and series==462 and df.retained.sum()==205524 and df.equal.sum()==713 and df.counter_power_energy_opposite.sum()==94355
 df.to_csv(out/'hot_by_run.csv',index=False);pd.DataFrame(panel).to_csv(out/'hot_panel.csv',index=False);cols=list(df.columns[4:]);
 for group in [['horizon_ms'],['hardware','horizon_ms'],['hardware','rate_ms','horizon_ms']]:df.groupby(group)[cols].sum().reset_index().to_csv(out/('hot_by_'+'_'.join(group)+'.csv'),index=False)
 print(df.groupby('horizon_ms')[cols].sum().to_string());print('rows',counts,'series',series)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('out');a=p.parse_args();replay(a.archive,a.out)
