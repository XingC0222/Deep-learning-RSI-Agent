"""A fixed, state-disjoint second protocol. Run before model inference."""
from collections import Counter
import json
import random
from benchmark import ROOT,tasks,sha,save,verify_upstream

SEED=62001
UPDATES=6
STEPS=10
CONTEXT=12288
TOP_K=2

def signature(t):
    return sha(json.dumps([sorted(t['involved_classes']),t['initial_config']],sort_keys=True))

def build():
    bank=tasks()
    old=json.loads((ROOT/'design.json').read_text(encoding='utf8'))
    excluded={u for ids in old['splits'].values() for u in ids}
    prior_states={signature(bank[u]) for u in excluded}
    remaining=[u for u in bank if u not in excluded and signature(bank[u]) not in prior_states]
    random.Random(SEED).shuffle(remaining)
    seen=set();pool=[]
    for u in remaining:
        s=signature(bank[u])
        if s not in seen:pool.append(u);seen.add(s)
    assert len(pool)==102
    domains=sorted({c for u in pool for c in bank[u]['involved_classes']})
    def take(n,minimum):
        selected=[];counts=Counter()
        while len(selected)<n:
            missing={d for d in domains if counts[d]<minimum}
            if missing:
                uid=max(pool,key=lambda u:len(missing.intersection(bank[u]['involved_classes'])))
            else:uid=pool[0]
            pool.remove(uid);selected.append(uid);counts.update(bank[uid]['involved_classes'])
        assert all(counts[d]>=minimum for d in domains)
        return selected
    learn=take(24,3);validation=take(18,2);original_test=pool.copy()
    assert len(original_test)==60
    interruption=json.loads((ROOT/'v2_interruption.json').read_text(encoding='utf8'))
    touched=set(interruption['touched_test_ids'])
    assert touched<=set(original_test)
    test=[u for u in original_test if u not in touched]
    return {'name':'scoped procedural memory v2.1','upstream_commit':verify_upstream(),
      'split_seed':SEED,'previous_design_sha256':sha((ROOT/'design.json').read_bytes()),
      'splits':{'learn':learn,'validation':validation,'test':test},'excluded_previous_ids':sorted(excluded),
      'initial_state_disjoint':True,'custom_public_partition':True,'updates':UPDATES,
      'interrupted_run_exclusions':sorted(touched),'interruption_sha256':sha((ROOT/'v2_interruption.json').read_bytes()),
      'test_count':len(test),'keyword_matching':'Content-word overlap permits paraphrases; no exact-source quotation constraint.',
      'source_abstraction':'Replace instance-dependent argument values and numbers in learning examples with variables.',
      'max_attempts_per_domain':2,'max_cards_per_domain':2,'retrieval_top_k':TOP_K,
      'steps_per_turn':STEPS,'context':CONTEXT,'temperature':0,'inference_seed':17,
      'arms':['fixed','unscoped','unfiltered','full'],
      'interface':'Same typed JSON tool schema, fixed reminder, action budget and request-priority framing in all arms.',
      'learning':'Initial development rollouts, then domain-local proposals from public traces. '
                  'After accepted changes rerun affected development tasks. Existing domain memories '
                  'may be replaced or removed. No reference calls or hidden state in proposal input.',
      'candidate_selection':'At most six patches. Rank namespaces by observed harmed development tasks, '
                  'then failed tasks divided by one plus prior attempts. At most two proposals per namespace.',
      'gate':'No old whole-task success or correct prefix lost. Require a strict full-task or prefix gain, '
                  'or fewer calls on common successes. No aggregate call increase on validation tasks '
                  'whose outcome and correct prefix do not improve.',
      'validation_reuse':'Reexecute all validation tasks containing the changed tool namespace. '
                  'Other task inputs cannot retrieve that namespace and their previous rows are reused explicitly.',
      'unscoped':'Same selected memory bank, recent two cards with namespace and trigger filters disabled.',
      'unfiltered':'Same proposed patches applied without admission gate, then normal scoped retrieval. '
                  'This is an ablation conditional on the selected learner\'s candidate stream.',
      'primary':'Paired official complete-task success on the fixed new test tasks.',
      'secondary':['correct prefix turns','tool and model calls','invalid outputs','learning cost'],
      'test':'Freeze both banks and code before any test inference. No test-time updates or cross-arm output reuse.',
      'coverage':{k:dict(Counter(c for u in ids for c in bank[u]['involved_classes']))
                  for k,ids in {'learn':learn,'validation':validation,'test':test}.items()}}

if __name__=='__main__':
    p=ROOT/'v2_design.json';d=build()
    if p.exists():assert json.loads(p.read_text(encoding='utf8'))==d
    else:save(p,d)
    print({k:len(v) for k,v in d['splits'].items()});print(d['coverage'])
