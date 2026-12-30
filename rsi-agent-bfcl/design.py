"""Freeze task IDs and protocol before any model run."""
from collections import Counter
import json
import random
from benchmark import ROOT,tasks,save,sha,verify_upstream

SEED=61001
STEPS=10
ROUNDS=3
GENERIC=('Before acting, check required preconditions and use tool results from earlier steps. '
         'Do not repeat a failed call without changing the relevant condition. '
         'Preserve context across user turns and check that all requested operations are complete.')

def build():
    bank=tasks()
    entries=list(bank)
    random.Random(SEED).shuffle(entries)
    # Keep whole multi-turn tasks and avoid identical initial worlds across splits.
    signatures=set()
    selected=[]
    for uid in entries:
        t=bank[uid]
        signature=sha(json.dumps([sorted(t['involved_classes']),t['initial_config']],sort_keys=True))
        if signature not in signatures:
            signatures.add(signature); selected.append(uid)
    assert len(selected)>=96
    splits=dict(learn=selected[:24],validation=selected[24:36],test=selected[36:96])
    pilot=[]
    for domain in ('GorillaFileSystem','MessageAPI','TravelAPI','VehicleControlAPI'):
        uid=next((i for i in splits['learn'] if domain in bank[i]['involved_classes'] and i not in pilot),None)
        if uid:pilot.append(uid)
    result={'upstream_commit':verify_upstream(),'split_seed':SEED,'splits':splits,'pilot_ids':pilot,
         'partition':'Custom partition of public multi_turn_base, NOT an official BFCL train/test split.',
         'dedup':'Identical initial configuration and involved class set kept at most once.',
         'arms':['base','reminder','evolved'],'rounds':ROUNDS,'learn_batch_size':8,
         'steps_per_turn':STEPS,'context':8192,'temperature':0,'inference_seed':17,
         'model':'Qwen3-4B-Instruct-2507-Q4_K_M','parameter_updates':False,
         'primary':'Official complete multi-turn task success, paired test IDs.',
         'secondary':['official correctly completed prefix turns','tool calls','tokens','elapsed seconds'],
         'gate':'No previously successful validation task or correctly completed prefix lost. Accept added '
                 'full successes, else a strict prefix-turn gain, else fewer calls on common fully successful '
                 'tasks. Never reward fewer calls on failed tasks. Otherwise reject.',
         'learning':'One model-generated general procedural note per round from 8 learning rollouts. '
                    'No reference answers, initial hidden states or checker ground-truth details in learner input.',
         'evaluation':'Freeze final memory before opening test inference. No test-time updates or shared output cache.',
         'generic_reminder':GENERIC,
         'counts':{k:dict(Counter(bank[i]['involved_classes'][0] for i in ids)) for k,ids in splits.items()}}
    return result

if __name__=='__main__':
    path=ROOT/'design.json'
    result=build()
    if path.exists(): assert json.loads(path.read_text(encoding='utf8'))==result
    else:save(path,result)
    print('Fixed task counts',{k:len(v) for k,v in result['splits'].items()})
    print('Pilot',result['pilot_ids'])
