"""Predeclared engineering REGRESSION on known V5 cases, not new generalization."""
import argparse
import json
from pathlib import Path
import time
from benchmark import ROOT,save,sha
from backend import server,DEFAULT_HOME
from v3_client import CoupledClient
from v5_experiment import hashes as previous_hashes
from v5_data import verify_external,public_bank,public_answers
from v6_agent import run_case
from v6_full import rollout

FILES=('v6_guard.py','v6_agent.py','v6_harness.py','v6_full.py','v6_experiment.py')


def hashes():return {**previous_hashes(),**{n:sha((ROOT/n).read_bytes()) for n in FILES}}


def evaluate(out,client,protocol,cases,stage):
    plan=protocol['design'];result={};library=protocol['frozen_library']
    assert protocol['sources']==hashes()
    assert protocol['cases_sha256']==sha((ROOT/'v5_cases.json').read_bytes())
    if stage in ('all','local'):
        with (out/'local.jsonl').open('x',encoding='utf8') as f:
            for i,uid in enumerate(plan['local_ids'],1):
                item={'id':uid,'rows':{}}
                for arm in ('baseline','skills'):
                    item['rows'][arm]=run_case(cases[uid],library if arm=='skills' else {},client,f'v6/local/{arm}/{uid}')
                print(json.dumps(item,ensure_ascii=False),file=f,flush=True)
                print('V6 LOCAL',i,'/',len(plan['local_ids']),uid,
                    {a:r['correct'] for a,r in item['rows'].items()},flush=True)
        result['local_completed']=len(plan['local_ids'])
    if stage in ('all','full'):
        bank,refs=public_bank(),public_answers()
        with (out/'full.jsonl').open('x',encoding='utf8') as f:
            for i,uid in enumerate(plan['full_ids'],1):
                item={'id':uid,'rows':{}}
                for arm in ('baseline','skills'):
                    item['rows'][arm]=rollout(bank[uid],library,client,f'v6/full/{arm}/{uid}',refs[uid],arm=='skills')
                print(json.dumps(item,ensure_ascii=False,default=str),file=f,flush=True)
                print('V6 FULL',i,'/',len(plan['full_ids']),uid,
                    {a:r['ok'] for a,r in item['rows'].items()},flush=True)
        result['full_completed']=len(plan['full_ids'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--home',type=Path,default=DEFAULT_HOME)
    p.add_argument('--stage',choices=['all','local','full'],default='all')
    a=p.parse_args()
    previous=json.loads((ROOT/'v5_design.json').read_text(encoding='utf8'))
    assert verify_external()==previous['external_manifest_sha256']
    source=ROOT/previous['frozen_skill_file']
    assert sha(source.read_bytes())==previous['frozen_skill_sha256']
    library=json.loads(source.read_text(encoding='utf8'))['library']
    design={k:previous[k] for k in ('local_ids','full_ids','public_audit','full_selection_groups',
        'frozen_skill_file','frozen_skill_sha256','external_manifest_sha256','context')}
    design.update(version='v6-conservative-engineering-regression',no_learning=True,
      evidence_scope='All cases previously exposed by V5. Measures engineering repair and regression, NOT independent generalization.',
      human_changes=['identifier-shaped input defers the fixed program before execution',
        'shared lookup result validation with unchanged raw API feedback',
        'bounded fallback with prior actual trace'],
      comparator='Same guards, tool/model budgets and agent, with an empty or unchanged V4 learned library.',
      budgets={'local_actual_tools':4,'local_model_requests':4,'full_decisions_per_turn':10},
      no_seed_cache=True,decoding='temperature0, seed17; identical requests within this run share first output')
    cases=json.loads((ROOT/'v5_cases.json').read_text(encoding='utf8'))
    protocol={'design':design,'sources':hashes(),'cases_sha256':sha((ROOT/'v5_cases.json').read_bytes()),
      'stage':a.stage,'frozen_library':library,'no_learning':True}
    a.out.mkdir(parents=True,exist_ok=False);save(a.out/'protocol.json',protocol)
    start=time.perf_counter()
    with server(a.out/'transport',a.home,design['context']) as transport:
        client=CoupledClient(transport,a.out/'responses.jsonl')
        try:result=evaluate(a.out,client,protocol,cases,a.stage)
        finally:client.close()
    save(a.out/'complete.json',{'result':result,'logical_requests':client.count,
      'new_physical_inferences':client.physical_count,'seconds':round(time.perf_counter()-start,2),
      'files':{p.relative_to(a.out).as_posix():sha(p.read_bytes()) for p in a.out.rglob('*.json*')}})
    print('V6 FINISHED',result,flush=True)
