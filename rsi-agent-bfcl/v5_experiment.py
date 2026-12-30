"""Frozen V4 skills: expanded local shifts plus complete public stress episodes."""
import argparse
import json
from pathlib import Path
import shutil
import time
from benchmark import ROOT,sha,save
from backend import server,DEFAULT_HOME
from v3_client import CoupledClient
from v4_experiment import hashes as old_hashes
from v5_data import verify_external,public_bank,public_answers
from v5_local import run_case
from v5_full import rollout

FILES=('v5_data.py','v5_local.py','v5_full.py','v5_experiment.py','v4_harness.py')


def hashes():return {**old_hashes(),**{n:sha((ROOT/n).read_bytes()) for n in FILES}}


def evaluate(out,client,protocol,cases,library,stage):
    plan=protocol['design'];result={}
    assert protocol['sources']==hashes()
    assert protocol['cases_sha256']==sha((ROOT/'v5_cases.json').read_bytes())
    assert plan['frozen_skill_sha256']==sha((ROOT/plan['frozen_skill_file']).read_bytes())
    if stage in ('all','local'):
        with (out/'local.jsonl').open('x',encoding='utf8') as f:
            for i,uid in enumerate(plan['local_ids'],1):
                item={'id':uid,'rows':{}}
                for arm in plan['local_arms']:
                    row=run_case(cases[uid],arm,library if arm=='persistent' else {},client,f'v5/local/{arm}/{uid}')
                    item['rows'][arm]=row
                print(json.dumps(item,ensure_ascii=False),file=f,flush=True)
                print('V5 LOCAL',i,'/',len(plan['local_ids']),uid,
                      {a:r['correct'] for a,r in item['rows'].items()},flush=True)
        result['local_completed']=len(plan['local_ids'])
    if stage in ('all','full'):
        bank,refs=public_bank(),public_answers()
        with (out/'full.jsonl').open('x',encoding='utf8') as f:
            for i,uid in enumerate(plan['full_ids'],1):
                item={'id':uid,'rows':{}}
                for arm in plan['full_arms']:
                    row=rollout(bank[uid],library,client,f'v5/full/{arm}/{uid}',refs[uid],arm=='skills')
                    item['rows'][arm]=row
                print(json.dumps(item,ensure_ascii=False,default=str),file=f,flush=True)
                print('V5 FULL',i,'/',len(plan['full_ids']),uid,
                      {a:r['ok'] for a,r in item['rows'].items()},flush=True)
        result['full_completed']=len(plan['full_ids'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--home',type=Path,default=DEFAULT_HOME)
    p.add_argument('--stage',choices=['all','local','full'],default='all')
    p.add_argument('--seed-cache',type=Path,help='Resume identical frozen requests; not an independent repetition')
    a=p.parse_args();design=json.loads((ROOT/'v5_design.json').read_text(encoding='utf8'))
    assert verify_external()==design['external_manifest_sha256']
    frozen=json.loads((ROOT/design['frozen_skill_file']).read_text(encoding='utf8'))
    assert sha((ROOT/design['frozen_skill_file']).read_bytes())==design['frozen_skill_sha256']
    cases=json.loads((ROOT/'v5_cases.json').read_text(encoding='utf8'))
    a.out.mkdir(parents=True,exist_ok=False)
    protocol={'design':design,'sources':hashes(),'cases_sha256':sha((ROOT/'v5_cases.json').read_bytes()),
      'stage':a.stage,'no_learning':True,'frozen_library':frozen['library']}
    seed=None
    if a.seed_cache:
        seed=a.out/'seed.jsonl';shutil.copyfile(a.seed_cache,seed)
        protocol['seed_cache']={'file':'seed.jsonl','sha256':sha(seed.read_bytes()),
          'note':'Exact-request resumption of the frozen evaluation, not new independent inference.'}
    save(a.out/'protocol.json',protocol);start=time.perf_counter()
    with server(a.out/'transport',a.home,design['context']) as transport:
        client=CoupledClient(transport,a.out/'responses.jsonl',seed)
        try:result=evaluate(a.out,client,protocol,cases,frozen['library'],a.stage)
        finally:client.close()
    save(a.out/'complete.json',{'result':result,'logical_requests':client.count,
      'new_physical_inferences':client.physical_count,'seconds':round(time.perf_counter()-start,2),
      'files':{p.relative_to(a.out).as_posix():sha(p.read_bytes()) for p in a.out.rglob('*.json*')}})
    print('V5 FINISHED',result,flush=True)
