"""Insert an ACTUALLY learned skill at a known outer-agent error checkpoint."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from benchmark import ROOT,tasks,answers,execute,clear,save,engine
from v4_harness import recover_in_place


def main(run,out):
    frozen=json.loads((run/'frozen.json').read_text(encoding='utf8'))
    task=deepcopy(tasks()['multi_turn_base_98']);model='outer_regression4';oracle='outer_gold4'
    old=json.loads((ROOT/'reference/v3-dev1/initial-validation/multi_turn_base_98.json').read_text(encoding='utf8'))
    clear(model);clear(oracle)
    try:
        for turn in old['calls'][:2]:
            for step in turn:execute(step,task,model)
        root=next(t['call'] for t in old['trace'] if t['turn']==2 and t['call'])
        error=execute([root],task,model)[0]
        before={k:{a:deepcopy(v) for a,v in vars(obj).items() if not a.startswith('_')}
          for k,obj in vars(engine).items() if k.startswith(model+'_') and k.endswith('_instance')}
        pending=['Return the requested distance to the main controller']
        result=recover_in_place(task,root,error,frozen['library'],
            lambda call:execute([call],task,model)[0],pending)
        after={k:{a:deepcopy(v) for a,v in vars(obj).items() if not a.startswith('_')}
          for k,obj in vars(engine).items() if k.startswith(model+'_') and k.endswith('_instance')}
        ref=answers()[task['id']]
        for turn in ref[:2]:execute(turn,task,oracle)
        gold=json.loads(execute(ref[2],task,oracle)[-1])
        checks={'applied_learned_skill':result['applied'],'matches_original_reference_query':result['target_result']==gold,
          'outer_state_preserved':before==after,'pending_goals_preserved':result['pending_goals']==pending,
          'returns_to_main':result['resume_main'],
          'no_fuel_or_other_suffix':all(c.split('(')[0] in ['get_zipcode_based_on_city','estimate_distance'] for c in result['calls'])}
        assert all(checks.values()),checks
        payload={'scope':'Known-checkpoint integration regression; NOT a full-episode BFCL score.',
          'source_case':task['id'],'source_skill_run':run.name,'checks':checks,'result':result,
          'limitation':'The outer language-model continuation is not evaluated here. The repair subprogram returns only actual output.'}
        save(out,payload);print(checks)
    finally:clear(model);clear(oracle)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=ROOT/'reference/v4-seed17')
    p.add_argument('--out',type=Path,default=ROOT/'v4_integration.json');a=p.parse_args();main(a.run,a.out)
