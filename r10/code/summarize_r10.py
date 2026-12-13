#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);a=p.parse_args();d=pd.read_csv(a.results/'CONTRAST_RESULTS.csv');s=pd.read_csv(a.results/'PAIR_SUPPORT.csv')
    assert len(d)==576 and d[['run','horizon_s','pair_index','scenario']].drop_duplicates().shape[0]==576
    rows=[]
    for keys,kind in [(['scenario'],'scenario'),(['scenario','horizon_s'],'scenario_horizon'),(['run','scenario'],'run_scenario')]:
        for k,g in d.groupby(keys):
            k=k if isinstance(k,tuple) else (k,);r=dict(group=kind,**dict(zip(keys,k)),cases=len(g),nominal_wrong=int((g.nominal_sign!=g.truth_sign).sum()),both_signs_witnessed=int(g.both_signs_witnessed.sum()))
            for m in ['prior','simple','marginal','combined','joint']:
                r[m+'_resolved']=int((g[m+'_sign']!='unresolved').sum());r[m+'_median_width_J']=float(g[m+'_width_J'].median())
                assert ((g[m+'_sign']=='unresolved')|(g[m+'_sign']==g.truth_sign)).all()
            r['joint_extra_combined']=int(((g.joint_sign!='unresolved')&(g.combined_sign=='unresolved')).sum());r['joint_extra_marginal']=int(((g.joint_sign!='unresolved')&(g.marginal_sign=='unresolved')).sum());r['joint_tighter_combined_1e_6J']=int((g.joint_width_J<g.combined_width_J-1e-6).sum());rows.append(r)
    pd.DataFrame(rows).to_csv(a.results/'SUMMARY.csv',index=False,float_format='%.12g')
    summary=dict(status='PASS',pairs=d[['run','horizon_s','pair_index']].drop_duplicates().shape[0],cases=len(d),runs=d.run.nunique(),attempted_pairs=int(s.attempted.sum()),eligible_pairs=int(s.PASS.sum()),selected_pairs=int(s.selected.sum()),nominal_wrong=int((d.nominal_sign!=d.truth_sign).sum()),joint_resolved=int((d.joint_sign!='unresolved').sum()),simple_resolved=int((d.simple_sign!='unresolved').sum()),marginal_resolved=int((d.marginal_sign!='unresolved').sum()),combined_resolved=int((d.combined_sign!='unresolved').sum()),witnessed_both_signs=int(d.both_signs_witnessed.sum()),joint_extra_over_combined=int(((d.joint_sign!='unresolved')&(d.combined_sign=='unresolved')).sum()),joint_tighter_combined_1e_6J=int((d.joint_width_J<d.combined_width_J-1e-6).sum()),max_joint_width_reduction_vs_combined_J=float((d.combined_width_J-d.joint_width_J).max()),max_endpoint_gap_J=float(d.max_endpoint_gap_J.max()))
    (a.results/'STATUS.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary)
if __name__=='__main__':main()
