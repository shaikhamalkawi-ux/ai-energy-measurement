import copy,json,sys
from pathlib import Path
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str(p/'cli'))
from prospective_cli import solve
x=json.loads((p/'cli/example_prospective.json').read_text());y=solve(x);assert y['best_width_raw_J']=='12' and y['no_read_width_raw_J']=='16'; tests=['precision control']
a=copy.deepcopy(x);a['delta_s']='0';a['candidates']=[{'time_s':'5','error_J':'1'}];assert solve(a)['status']=='NO_GUARANTEED_CONTRACTION';tests.append('exact time no contraction')
a=copy.deepcopy(x);a['old_counter_J']=['0','100','100'];assert solve(a)['status']=='CONTRACT_INCONSISTENT';tests.append('inconsistent')
a=copy.deepcopy(x);a['candidates']=[];assert solve(a)['chosen_candidate_index'] is None;tests.append('no available candidate')
for key,v in [('delta_s','-1'),('raw_cap_W','0'),('old_times_s',['0','0','20']),('old_error_J',['1','-1','1']),('target_times_s',['0','20','10']),('delta_s',2)]:
 a=copy.deepcopy(x);a[key]=v
 try:solve(a)
 except ValueError:tests.append('reject '+key+' '+str(v))
 else:raise AssertionError(key)
(p/'verification/cli_tests.json').write_text(json.dumps(dict(status='PASS',tests=len(tests),passed=tests),indent=2)+'\n');print(tests)
