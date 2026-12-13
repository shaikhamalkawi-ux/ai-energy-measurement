"""Descriptive margin-conditioned recorded-counter/power disagreement, not metrology."""
import argparse, json, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from fractions import Fraction as F
import counter_geometry_r12 as r12

MARGINS=(F(0),F(1,10),F(1,2),F(1),F(2),F(5))
original_windows=r12.windows
def windows(t,c,p,h):
    row=original_windows(t,c,p,h)
    n=int(t[-1]//(2*h));a=np.arange(n,dtype=np.int64)*2*h;b=a+h;d=b+h
    ia,ib,ic=r12.nearest(t,a),r12.nearest(t,b),r12.nearest(t,d)
    gaps=np.r_[np.int64(0),np.cumsum(np.diff(t)>h,dtype=np.int64)]
    miss=np.maximum.reduce([abs(t[ia]-a),abs(t[ib]-b),abs(t[ic]-d)])
    ok=(ia<ib)&(ib<ic)&(miss<=h//10)&((gaps[ic]-gaps[ia])==0)
    l,m,r=ia[ok],ib[ok],ic[ok]
    dt=np.diff(t);cum=np.r_[np.int64(0),np.cumsum((p[:-1]+p[1:])*dt,dtype=np.int64)]
    dc=(c[r]-c[m])-(c[m]-c[l]);dp=(cum[r]-cum[m])-(cum[m]-cum[l])
    assert len(l)==row['retained'] and (np.sign(dc)*np.sign(dp)<0).sum()==row['opposite_strict']
    prev=len(l)
    for mar in MARGINS:
        # Opposite strict signs after BOTH absolute contrasts exceed the margin.
        okm=(np.abs(dc)>int(mar*10**6))&(np.abs(dp)>int(mar*2*10**12))
        opposite=okm&(np.sign(dc)*np.sign(dp)<0)
        n=int(okm.sum());assert n<=prev;prev=n
        row[f"both_gt_{float(mar):g}J"]=n
        row[f"opposite_gt_{float(mar):g}J"]=int(opposite.sum())
    return row
def main():
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--r12-contrast",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    with a.archive.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==r12.R01_HASH
    r12.windows=windows
    result=[]
    with zipfile.ZipFile(a.archive) as z:
        m=next(n for n in z.namelist() if n.endswith("DATA_MANIFEST_GPU_ALL.json"));root=m.rsplit("/",1)[0];items=json.loads(z.read(m));assert len(items)==336
        for i,e in enumerate(items,1):
            _,r=r12.analyze_one(z,root,e);result+=r
            if i%84==0:print(i,flush=True)
    d=pd.DataFrame(result);old=pd.read_csv(a.r12_contrast)
    keys=["run","hardware","horizon_ms"]
    cols=["retained","opposite_strict","exact_equal_logged_duration"]
    pd.testing.assert_frame_equal(d.sort_values(keys)[keys+cols].reset_index(drop=True),old.sort_values(keys)[keys+cols].reset_index(drop=True),check_dtype=False,check_exact=True)
    assert len(d)==1008 and d.retained.sum()==205524
    keep=keys+["retained"]+[c for c in d if c.startswith(("both_gt_","opposite_gt_"))]
    d[keep].to_csv(a.out/"HOTCARBON_MARGIN_BY_RUN.csv",index=False)
    out=[]
    for key,g in d.groupby("horizon_ms"):
        for mar in MARGINS:
            bc=f"both_gt_{float(mar):g}J";oc=f"opposite_gt_{float(mar):g}J"
            eligible=g[g[bc]>0]
            out.append(dict(horizon_ms=key,margin_J=float(mar),retained=int(g.retained.sum()),both_above=int(g[bc].sum()),opposite_above=int(g[oc].sum()),runs_with_both=len(eligible),opposite_pct_all=100*g[oc].sum()/g.retained.sum(),opposite_pct_conditional=100*g[oc].sum()/g[bc].sum() if g[bc].sum() else None,median_run_conditional_pct=float(np.median(100*eligible[oc]/eligible[bc])) if len(eligible) else None))
    pd.DataFrame(out).to_csv(a.out/"HOTCARBON_MARGIN_BY_HORIZON.csv",index=False,float_format="%.12g")
    print("PASS: 336 files; R12 row accounting identical",flush=True)
if __name__=="__main__":main()
