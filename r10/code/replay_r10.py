#!/usr/bin/env python3
"""Reconstruct the frozen cases from original records and verify saved certificates."""
import argparse,json,hashlib
from pathlib import Path
from fractions import Fraction as F
from run_r10 import exact_trace,select,virtual,H
from window_audit import run_id,sha,REV
from contrast import SCENARIOS,sign
from verify_r10 import replay
from gain_span_r05 import q

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--flat',action='store_true');p.add_argument('--manifest',type=Path,required=True);p.add_argument('--certificates',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    m=json.loads(a.manifest.read_text());assert m['revision']==REV and m['summary_verified'] and len(m['files'])==16
    certs=json.loads(a.certificates.read_text());lookup={(c['run'],c['h'],c['pair_index'],c['scenario']):c for c in certs};assert len(lookup)==len(certs)
    seen=set();n=0;runs=0;resolved=0;ambiguous=0
    for f in m['files']:
        if not f['path'].endswith('/results.json'):continue
        run=run_id(f['path']);path=a.raw/run/'results.json' if a.flat else a.raw/f['path'];assert sha(path)==f['sha256']==f['lfs_sha256'] and path.stat().st_size==f['bytes'];runs+=1
        record=json.loads(path.read_text());t,v,e=exact_trace(record);del record
        for h in H:
            ids,_=select(t,v,e,h)
            for k in ids:
                for s in SCENARIOS:
                    key=(run,str(h),k,s);c=lookup[key];assert key not in seen;seen.add(key)
                    y,i,x=virtual(t,v,2*h*k,h,k,s);assert y==list(map(q,c['y'])) and i==c['truth_region'] and x==list(map(q,c['truth_witness']))
                    r,o,w,truth,qa,b=replay(c);resolved+=sign(r)!='unresolved';ambiguous+=w[0]<0<w[1];n+=1
        print(run,n,flush=True)
    assert seen==set(lookup) and runs==8
    a.out.write_text(json.dumps(dict(status='PASS',runs=runs,exactly_reconstructed_cases=n,verified_observations_and_generating_witnesses=n,resolved=resolved,both_signs_witnessed=ambiguous),indent=2)+'\n')
if __name__=='__main__':main()
