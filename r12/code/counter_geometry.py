#!/usr/bin/env python3
"""R12 audit of original recorded counter increments and reported power.
No inference of physical reference, timing calibration, or energy accuracy.
Run: python counter_geometry.py --archive R01.zip --out results
"""
import argparse, csv, hashlib, io, json, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

R01_HASH="fdb7f114d148e65c181f5ac2367b7b30a2c83cc9cca1200c97bbb190c5cf9cfd"
COMMIT="f3afadc52ab9b79a745bc17034f3f4393cc24176"
HORIZONS=(100_000_000,500_000_000,1_000_000_000)
COLS=["TimestampNanoSeconds","GPU Index","Name","Power Draw (W)","Energy (J)"]
if not __debug__:
    raise RuntimeError("Run without -O; verification checks must remain enabled")
I64MAX=np.iinfo(np.int64).max
EXPECTED_HEADER="EpochTimestampMilliSeconds;TimestampNanoSeconds;Name;GPU Index;Power Draw (W);Energy (J);Temperature (C);Memory Used (MiB);Memory Utilization (%);GPU Utilization (%);Pstate".split(";")

def scaled(s, places):
    # Preserve exact decimal values as integers; never round invalid precision.
    s=str(s)
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]{1,"+str(places)+r"})?",s):
        raise ValueError("Unsupported or negative decimal: "+s[:40])
    a,_,b=s.partition(".")
    n=int(a)*10**places+int(b.ljust(places,"0") or "0")
    if n>I64MAX: raise OverflowError("Integer field out of range")
    return n

def nearest(t,x):
    r=np.searchsorted(t,x,side="left")
    r=np.minimum(r,len(t)-1)
    l=np.maximum(r-1,0)
    return np.where(x-t[l]<=t[r]-x,l,r)

def categories(c,p):
    cs,ps=np.sign(c),np.sign(p)
    return {
        "same_strict":int(((cs==ps)&(cs!=0)).sum()),
        "opposite_strict":int(((cs*ps)<0).sum()),
        "counter_tie_only":int(((cs==0)&(ps!=0)).sum()),
        "power_tie_only":int(((cs!=0)&(ps==0)).sum()),
        "both_tie":int(((cs==0)&(ps==0)).sum()),
    }

def windows(t,c,p,h):
    # t is int64 nanoseconds from the first original logged timestamp;
    # c is integer microjoules, p integer milliwatts.
    dt=np.diff(t)
    if 2*int(p.max())*int(t[-1])>I64MAX:
        raise OverflowError("Trapezoidal cumulative numerator may overflow")
    cum=np.r_[np.int64(0),np.cumsum((p[:-1]+p[1:])*dt,dtype=np.int64)]
    n=int(t[-1]//(2*h))
    a=np.arange(n,dtype=np.int64)*2*h
    b=a+h;d=b+h
    ia,ib,ic=nearest(t,a),nearest(t,b),nearest(t,d)
    ordered=(ia<ib)&(ib<ic)
    miss=np.maximum.reduce([abs(t[ia]-a),abs(t[ib]-b),abs(t[ic]-d)])
    near=miss<=h//10
    gaps=np.r_[np.int64(0),np.cumsum(dt>h,dtype=np.int64)]
    gap=(gaps[ic]-gaps[ia])>0
    ok=ordered&near&~gap
    l,m,r=ia[ok],ib[ok],ic[ok]
    c1,c2=c[m]-c[l],c[r]-c[m]
    p1,p2=cum[m]-cum[l],cum[r]-cum[m]
    dc=c2-c1;dp=p2-p1
    eq=t[m]-t[l]==t[r]-t[m]
    counts=categories(dc,dp)
    assert sum(counts.values())==len(l)
    row=dict(horizon_ms=h/1e6,attempted=n,excluded_nonordered=int((~ordered).sum()),
             excluded_endpoint_mismatch=int((ordered&~near).sum()),
             excluded_gap=int((ordered&near&gap).sum()),retained=len(l),
             exact_equal_logged_duration=int(eq.sum()),**counts)
    assert n==row["excluded_nonordered"]+row["excluded_endpoint_mismatch"]+row["excluded_gap"]+len(l)
    eq_counts=categories(dc[eq],dp[eq])
    assert sum(eq_counts.values())==row["exact_equal_logged_duration"]
    row.update({"equal_"+k:v for k,v in eq_counts.items()})
    errors=np.abs(dc.astype(float)/1e6-dp.astype(float)/2e12)
    length_diff=abs((t[m]-t[l])-(t[r]-t[m]))/1e6
    opposite=(np.sign(dc)*np.sign(dp)<0)
    for name,values in [("abs_disagreement_J",errors),("logged_duration_difference_ms",length_diff),("endpoint_deviation_ms",miss[ok]/1e6),
                        ("opposite_abs_counter_contrast_J",abs(dc[opposite].astype(float))/1e6),
                        ("opposite_abs_power_contrast_J",abs(dp[opposite].astype(float))/2e12)]:
        row[name+"_median"]=float(np.median(values)) if len(values) else None
        row[name+"_p95"]=float(np.quantile(values,.95)) if len(values) else None
        row[name+"_max"]=float(np.max(values)) if len(values) else None
    # Exact scalar check using independent direct sums at first, middle, last pairs.
    tests=0
    for j in sorted(set([0,len(l)//2,len(l)-1])) if len(l) else []:
        aa,bb,cc=map(int,(l[j],m[j],r[j]))
        exact1=sum((int(p[i])+int(p[i+1]))*(int(t[i+1])-int(t[i])) for i in range(aa,bb))
        exact2=sum((int(p[i])+int(p[i+1]))*(int(t[i+1])-int(t[i])) for i in range(bb,cc))
        assert exact1==int(p1[j]) and exact2==int(p2[j])
        assert int(c[cc])-2*int(c[bb])+int(c[aa])==int(dc[j])
        tests+=1
    row["direct_integer_pair_checks"]=tests
    return row

def analyze_one(z,root,entry):
    path=entry["path"]
    raw=z.read(root+"/"+path)
    assert len(raw)==entry["bytes"] and hashlib.sha256(raw).hexdigest()==entry["sha256"]
    assert entry["source_commit"]==COMMIT
    header=next(csv.reader(io.StringIO(raw[:raw.index(b"\n")+1].decode("utf-8-sig"))))
    assert header==EXPECTED_HEADER, "Unexpected source schema; reassess bracket admission"
    frame=pd.read_csv(io.BytesIO(raw),usecols=COLS,dtype={"TimestampNanoSeconds":"int64","GPU Index":"int64","Name":"string"},
                     converters={"Power Draw (W)":lambda s:scaled(s,3),"Energy (J)":lambda s:scaled(s,6)})
    name=Path(path).parent.name
    parts=name.split("_")
    rate=parts[2]
    requested_ms=float(rate[:-2]) if rate.endswith("ms") else 1000*float(rate[:-1])
    geometry=[];contrasts=[]
    for gpu,df in frame.groupby("GPU Index",sort=True):
        assert df["Name"].nunique()==1
        hardware=str(df["Name"].iloc[0])
        t=df["TimestampNanoSeconds"].to_numpy(dtype=np.int64)
        t=t-t[0]
        c=df["Energy (J)"].to_numpy(dtype=np.int64)
        p=df["Power Draw (W)"].to_numpy(dtype=np.int64)
        dt=np.diff(t)
        assert len(t)>=2 and (dt>0).all() and (np.diff(c)>=0).all() and (c>=0).all() and (p>=0).all()
        meta=dict(run=name,hardware=hardware,workload=parts[1],requested_interval_ms=requested_ms,gpu=int(gpu))
        geometry.append(dict(**meta,samples=len(t),native_triples=max(0,len(t)-2),equal_native_triples=int((dt[1:]==dt[:-1]).sum()),
                             actual_duration_s=float(t[-1]/1e9),median_logged_gap_ms=float(np.median(dt)/1e6),
                             max_logged_gap_ms=float(dt.max()/1e6),source_sha256=entry["sha256"],source_bytes=entry["bytes"],
                             header=";".join(header),per_counter_call_brackets_present=False))
        if gpu==0:
            for h in HORIZONS:
                contrasts.append(dict(**meta,**windows(t,c,p,h)))
    assert len([x for x in geometry if x["gpu"]==0])==1
    return geometry,contrasts

def aggregate(frame,group_keys):
    countcols=["attempted","excluded_nonordered","excluded_endpoint_mismatch","excluded_gap","retained","exact_equal_logged_duration",
               "same_strict","opposite_strict","counter_tie_only","power_tie_only","both_tie","equal_same_strict","equal_opposite_strict",
               "equal_counter_tie_only","equal_power_tie_only","equal_both_tie","direct_integer_pair_checks"]
    results=[]
    for key,g in frame.groupby(group_keys,sort=True):
        key=key if isinstance(key,tuple) else (key,)
        r=dict(zip(group_keys,key));r.update({k:int(g[k].sum()) for k in countcols})
        r["runs"]=len(g);v=g[g.retained>0];r["runs_with_pairs"]=len(v)
        r["opposite_strict_pct_window_weighted"]=100*r["opposite_strict"]/r["retained"] if r["retained"] else None
        r["same_strict_pct_window_weighted"]=100*r["same_strict"]/r["retained"] if r["retained"] else None
        r["opposite_strict_pct_median_run"]=float(np.median(100*v.opposite_strict/v.retained)) if len(v) else None
        r["median_run_p95_abs_disagreement_J"]=float(v.abs_disagreement_J_p95.median()) if len(v) else None
        r["median_run_p95_duration_difference_ms"]=float(v.logged_duration_difference_ms_p95.median()) if len(v) else None
        results.append(r)
    return pd.DataFrame(results)

def finalize(geometry,contrasts,out):
    g=pd.DataFrame(geometry);d=pd.DataFrame(contrasts)
    assert len(g)==462 and len(d)==336*3
    assert int(g.samples.sum())==5049604
    primary=g[g.gpu==0];assert len(primary)==336 and int(primary.samples.sum())==4361615
    assert not d.duplicated(["run","hardware","horizon_ms"]).any()
    out.mkdir(parents=True,exist_ok=True)
    g.to_csv(out/"COUNTER_GEOMETRY.csv",index=False,float_format="%.12g")
    d.to_csv(out/"ADJACENT_CONTRAST.csv",index=False,float_format="%.12g")
    for cols,name in [(["horizon_ms"],"SUMMARY_BY_HORIZON"),(["hardware","horizon_ms"],"SUMMARY_BY_DEVICE"),
                      (["hardware","requested_interval_ms","horizon_ms"],"SUMMARY_BY_DEVICE_RATE")]:
        aggregate(d,cols).to_csv(out/(name+".csv"),index=False,float_format="%.12g")
    stats=dict(status="PASS",files_verified=336,gpu_series=len(g),all_rows=int(g.samples.sum()),
               primary_runs=len(primary),primary_rows=int(primary.samples.sum()),
               native_triples_all=int(g.native_triples.sum()),equal_native_triples_all=int(g.equal_native_triples.sum()),
               native_triples_primary=int(primary.native_triples.sum()),equal_native_triples_primary=int(primary.equal_native_triples.sum()),
               primary_runs_with_equal_native=int((primary.equal_native_triples>0).sum()),
               unique_csv_headers=int(g.header.nunique()),individual_counter_brackets_present_in_any_csv=False,
               paired_summary_rows=len(d),attempted_pairs=int(d.attempted.sum()),retained_pairs=int(d.retained.sum()),
               exact_equal_logged_pairs=int(d.exact_equal_logged_duration.sum()),
               same_strict=int(d.same_strict.sum()),opposite_strict=int(d.opposite_strict.sum()),
               counter_tie_only=int(d.counter_tie_only.sum()),power_tie_only=int(d.power_tie_only.sum()),both_tie=int(d.both_tie.sum()),
               direct_integer_pair_checks=int(d.direct_integer_pair_checks.sum()),
               role="Recorded counter and power telemetry only; dependent pairs and overlapping horizons. No physical validation.")
    (out/"STATUS.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats,indent=2))
    return stats

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--archive",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    with args.archive.open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()==R01_HASH
    with zipfile.ZipFile(args.archive) as z:
        manifest=next(n for n in z.namelist() if n.endswith("DATA_MANIFEST_GPU_ALL.json"))
        root=manifest.rsplit("/",1)[0]
        data=json.loads(z.read(manifest));assert len(data)==336
        geom=[];contr=[]
        for i,entry in enumerate(data,1):
            a,b=analyze_one(z,root,entry);geom+=a;contr+=b
            if i%48==0:print("verified",i,"files",flush=True)
    finalize(geom,contr,args.out)
if __name__=="__main__": main()
