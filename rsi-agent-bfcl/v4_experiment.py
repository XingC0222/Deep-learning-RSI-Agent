"""Autonomous exploration -> dependency abstraction -> validation -> inheritance."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random
import time
from benchmark import ROOT,save,sha,verify_upstream
from backend import server,DEFAULT_HOME
from v3_client import CoupledClient
from v4_env import FAMILIES
from v4_agent import run_case
from v4_skill import abstract_trace,patch_skill

FILES=('benchmark.py','backend.py','v2_actor.py','v2_memory.py','v2_design.py','actor.py','design.py',
       'v3_controls.py','v3_memory.py','v3_client.py','v4_env.py','v4_skill.py','v4_agent.py','v4_experiment.py')


def hashes():return {name:sha((ROOT/name).read_bytes()) for name in FILES}


def stats(rows):
    positive=[r for r in rows if r['recoverable']];negative=[r for r in rows if not r['recoverable']]
    return {'n':len(rows),'recoverable_n':len(positive),'recovered':sum(r['recovery_success'] for r in positive),
      'negative_n':len(negative),'negative_correct':sum(r['correct'] for r in negative),
      'correct':sum(r['correct'] for r in rows),'false_successes':sum(r['false_success'] for r in rows),
      'state_changes':sum(not r['state_unchanged'] for r in rows),
      'tool_calls':sum(r['tool_calls'] for r in rows),'model_calls':sum(r['model_calls'] for r in rows),
      'skill_cases':sum(bool(r['skill_used']) for r in rows)}


def evaluate(ids,mode,library,client,cases,out,tag):
    rows=[]
    for uid in ids:
        row=run_case(cases[uid],mode,library,client,tag+'/'+uid)
        rows.append(row);save(out/(uid+'.json'),row)
        print(tag,uid,int(row['correct']),'tools',row['tool_calls'],'models',row['model_calls'],flush=True)
    save(out/'summary.json',stats(rows));return rows


def gate(old,new):
    a={r['id']:r for r in old};b={r['id']:r for r in new};assert a.keys()==b.keys()
    gained=[u for u in a if not a[u]['correct'] and b[u]['correct']]
    lost=[u for u in a if a[u]['correct'] and not b[u]['correct']]
    common=[u for u in a if a[u]['correct'] and b[u]['correct']]
    saved_model=sum(a[u]['model_calls']-b[u]['model_calls'] for u in common)
    saved_tools=sum(a[u]['tool_calls']-b[u]['tool_calls'] for u in common)
    new_false=sum(b[u]['false_success'] for u in b)-sum(a[u]['false_success'] for u in a)
    bad_state=any(not b[u]['state_unchanged'] for u in b)
    activated=[u for u in a if b[u]['skill_used'] and (a[u]['calls']!=b[u]['calls'] or a[u]['model_calls']!=b[u]['model_calls'])]
    unexplained=[u for u in a if not (a[u]['skill_used'] or b[u]['skill_used']) and
       (a[u]['correct']!=b[u]['correct'] or a[u]['calls']!=b[u]['calls'] or a[u]['model_calls']!=b[u]['model_calls'])]
    efficiency=saved_model>=0 and saved_tools>=0 and (saved_model>0 or saved_tools>0)
    accept=not lost and not unexplained and new_false<=0 and not bad_state and bool(activated) and (bool(gained) or efficiency)
    return {'accept':accept,'gained':gained,'lost':lost,'saved_model_calls':saved_model,
      'saved_tool_calls':saved_tools,'new_false_successes':new_false,'state_violation':bad_state,
      'activated_changed_cases':activated,'reason':'accuracy' if gained else 'efficiency' if efficiency else 'no_gain'}


def learn(out,client,plan,cases):
    library={};events=[];attempts=Counter();order=list(FAMILIES)
    random.Random(plan['search_seed']).shuffle(order)
    train_ids=plan['data']['splits']['learn'];val_ids=plan['data']['splits']['validation']
    # Initial persistent behavior is exactly the ephemeral program generator.
    val=evaluate(val_ids,'persistent',library,client,cases,out/'initial-validation','v4/val-0')
    initial=deepcopy(val);history=[{'round':0,'validation':stats(val),'library':{}}]
    for num in range(1,plan['data']['learning_rounds']+1):
        choices=[f for f in order if attempts[f]<2 and not any(s['target']==FAMILIES[f]['target'] for s in library.values())]
        if not choices:break
        family=choices[0];attempts[family]+=1
        source_ids=[u for u in train_ids if cases[u]['family']==family]
        random.Random(plan['search_seed']+num).shuffle(source_ids)
        event={'round':num,'family':family,'source_attempts':[]};candidate=None
        for uid in source_ids:
            for policy in ('react','ephemeral'):
                row=run_case(cases[uid],policy,{},client,f'v4/explore/{num}/{uid}/{policy}')
                save(out/f'round-{num}/exploration'/(uid+'-'+policy+'.json'),row)
                event['source_attempts'].append({'id':uid,'policy':policy,'correct':row['correct'],'recovered':row['recovery_success']})
                if not row['recovery_success']:continue
                try:
                    program=abstract_trace(cases[uid],row['trace'])
                    candidate,change=patch_skill(library,cases[uid],program,uid,num)
                    event.update(program=program,change=change,source_case=uid,source_policy=policy)
                    break
                except (ValueError,KeyError,TypeError) as e:event.setdefault('abstraction_errors',[]).append(str(e))
            if candidate is not None:break
        if candidate is not None:
            trial=evaluate(val_ids,'persistent',candidate,client,cases,
                           out/f'round-{num}/validation',f'v4/candidate-{num}')
            event['gate']=gate(val,trial);event['candidate_validation']=stats(trial)
            if event['gate']['accept']:
                library=candidate;val=trial
                inherited=evaluate(train_ids,'persistent',library,client,cases,
                                   out/f'round-{num}/inherited-learning',f'v4/inherit-{num}')
                event['inherited_learning']=stats(inherited)
        else:event['failure']='No externally verified, variable-bindable exploration trace'
        events.append(event);history.append({'round':num,'validation':stats(val),'library':deepcopy(library)})
        save(out/f'round-{num}/event.json',event)
        save(out/'learning.json',{'events':events,'history':history,'library':library})
        print('V4 UPDATE',num,family,event.get('gate',event.get('failure')),flush=True)
    save(out/'learning.json',{'events':events,'history':history,'library':library})
    frozen={'library':library,'sources':hashes(),'protocol_sha256':sha((out/'protocol.json').read_bytes()),
            'cases_sha256':sha((ROOT/'v4_cases.json').read_bytes())}
    save(out/'frozen.json',frozen)
    return frozen


def test(out,client,plan,cases,frozen):
    assert frozen['sources']==hashes()
    assert frozen['protocol_sha256']==sha((out/'protocol.json').read_bytes())
    assert frozen['cases_sha256']==sha((ROOT/'v4_cases.json').read_bytes())
    rows={}
    for mode in plan['data']['arms']:
        rows[mode]=evaluate(plan['data']['splits']['test'],mode,
            frozen['library'] if mode=='persistent' else {},client,cases,
            out/f'test-{mode}',f'v4/test/{mode}')
    return {mode:stats(items) for mode,items in rows.items()}


def run(out,client,plan,cases):
    assert plan['sources']==hashes()
    frozen=learn(out,client,plan,cases);summary=test(out,client,plan,cases,frozen)
    result={'summary':summary,'accepted_updates':sum(e['gate']['accept'] for e in
       json.loads((out/'learning.json').read_text(encoding='utf8'))['events'] if 'gate' in e),
      'skills':len(frozen['library']),'logical_requests':client.count,'new_physical_inferences':client.physical_count}
    save(out/'results.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--home',type=Path,default=DEFAULT_HOME);p.add_argument('--search-seed',type=int,default=17)
    a=p.parse_args();data=json.loads((ROOT/'v4_design.json').read_text(encoding='utf8'))
    cases=json.loads((ROOT/'v4_cases.json').read_text(encoding='utf8'))
    plan={'data':data,'search_seed':a.search_seed,'sources':hashes(),
      'cases_sha256':sha((ROOT/'v4_cases.json').read_bytes()),
      'comparison':'Cold-start exact-input coupling within each run; no previous-run answers seeded.'}
    assert data['upstream_commit']==verify_upstream()
    a.out.mkdir(parents=True,exist_ok=False);save(a.out/'protocol.json',plan);start=time.perf_counter()
    with server(a.out/'transport',a.home,data['context']) as transport:
        client=CoupledClient(transport,a.out/'responses.jsonl')
        try:result=run(a.out,client,plan,cases)
        finally:client.close()
    save(a.out/'complete.json',{'results':result,'seconds':round(time.perf_counter()-start,2),
      'files':{p.relative_to(a.out).as_posix():sha(p.read_bytes()) for p in a.out.rglob('*.json*')}})
    print('V4 FINISHED',result,flush=True)
