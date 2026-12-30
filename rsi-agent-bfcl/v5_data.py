"""Predeclared broader TESTS ONLY. No retraining or skill edits are allowed."""
from copy import deepcopy
import itertools
import json
import random
from benchmark import ROOT,readl,save,sha,tasks,answers,verify_upstream,docs
from v2_design import signature
from v4_env import FAMILIES,city_pool,oracle_case,task_for,call_string
from v3_memory import observation
from v3_controls import tool_failed
from benchmark import execute,clear

EXTERNAL=ROOT/'external/bfcl-broader'


def verify_external():
    manifest=json.loads((EXTERNAL/'manifest.json').read_text(encoding='utf8'))
    assert manifest['commit']==verify_upstream()
    for rel,info in manifest['files'].items():assert sha((EXTERNAL/rel).read_bytes())==info['sha256'],rel
    return sha((EXTERNAL/'manifest.json').read_bytes())


def represent(case,condition):
    c=deepcopy(case);spec=FAMILIES[c['family']];a,b=spec['pair_args']
    if condition in ('left_code','both_codes'):c['input'][a]=c['oracle']['canonical_arguments'][a]
    if condition in ('right_code','both_codes'):c['input'][b]=c['oracle']['canonical_arguments'][b]
    c['id']=c['id'].replace('v4_','v5_')+'_'+condition;c['condition']=condition
    model='prepare_v5';clear(model)
    try:
        text=execute([call_string(c['target'],c['input'])],task_for(c),model)[0]
        c['failure']=text;c['initial_failed']=tool_failed(text)
        c['trigger']=observation(call_string(c['target'],c['input']),text)
    finally:clear(model)
    return c


def build_local():
    rng=random.Random(85031)
    old=json.loads((ROOT/'v4_cases.json').read_text(encoding='utf8'))
    exposed={c['pair_group'] for c in old.values()};pools={}
    for family in FAMILIES:
        pool=[oracle_case(family,a,b,i) for i,(a,b) in enumerate(itertools.combinations(city_pool(family),2))]
        pools[family]=[c for c in pool if c['pair_group'] not in exposed]
    positive=[c for c in pools['flight'] if c['oracle']['recoverable']];rng.shuffle(positive)
    assert len(positive)==66
    selected=[]
    error_positive=positive[:56]
    conditions=['both_names']*18+['left_code']*19+['right_code']*19;rng.shuffle(conditions)
    selected.extend(represent(c,k) for c,k in zip(error_positive,conditions))
    selected.extend(represent(c,'both_codes') for c in positive[56:])
    negative=[]
    for family in FAMILIES:
        rows=[c for c in pools[family] if not c['oracle']['recoverable']];rng.shuffle(rows)
        assert len(rows)>=30;negative.extend(rows[:30])
    rng.shuffle(negative)
    selected.extend(represent(c,['both_names','left_code','right_code','both_codes'][i%4]) for i,c in enumerate(negative))
    rng.shuffle(selected)
    assert len(selected)==126 and len({c['pair_group'] for c in selected})==126
    assert not {c['pair_group'] for c in selected}&exposed
    return {c['id']:c for c in selected}


def public_bank():
    return {r['id']:r for r in readl(EXTERNAL/'data/BFCL_v4_multi_turn_miss_param.json')}


def public_answers():
    return {r['id']:r['ground_truth'] for r in readl(EXTERNAL/'data/possible_answer/BFCL_v4_multi_turn_miss_param.json')}


def select_full():
    rng=random.Random(85032);base=tasks();bank=public_bank();refs=public_answers()
    prior_worlds={signature(t) for t in base.values()}
    prior_development=set()
    for name in ['design.json','v2_design.json']:
        p=json.loads((ROOT/name).read_text(encoding='utf8'))
        prior_development.update(int(u.rsplit('_',1)[1]) for split in ['learn','validation'] for u in p['splits'][split])
    candidates=[u for u in bank if int(u.rsplit('_',1)[1]) not in prior_development]
    rng.shuffle(candidates);selected=[];groups=set();labels={}
    def add(uid,kind):
        group=int(uid.rsplit('_',1)[1])
        if group in groups:return False
        selected.append(uid);groups.add(group);labels[uid]=kind;return True
    domains=sorted({d for u in candidates for d in bank[u]['involved_classes']})
    covered=set()
    while len(selected)<20:
        missing=set(domains)-covered
        available=[u for u in candidates if int(u.rsplit('_',1)[1]) not in groups]
        uid=max(available,key=lambda u:(len(set(bank[u]['involved_classes'])&missing),
                                      signature(bank[u]) not in prior_worlds))
        add(uid,'representative');covered.update(bank[uid]['involved_classes'])
    targeted=[u for u in candidates if any(call.split('(')[0] in
        {'estimate_distance','get_flight_cost'} for turn in refs[u] for call in turn)]
    for uid in targeted:
        if len(selected)>=40:break
        add(uid,'targeted_root_tools')
    assert len(selected)==40
    rng.shuffle(selected)
    stats={'source_category':'multi_turn_miss_param','source_entries':len(bank),
      'same_world_as_base_any_index':sum(signature(t) in prior_worlds for t in bank.values()),
      'same_world_as_corresponding_base':sum(signature(t)==signature(base['multi_turn_base_'+u.rsplit('_',1)[1]]) for u,t in bank.items()),
      'selected_worlds_not_in_base':sum(signature(bank[u]) not in prior_worlds for u in selected),
      'excluded_prior_development_base_indices':sorted(prior_development),
      'prior_template_exposure':'Most task templates were encountered as base variants. This is an augmented public stress test, NOT wholly unseen templates.',
      'coverage':{d:sum(d in bank[u]['involved_classes'] for u in selected) for d in domains}}
    return selected,labels,stats


def build():
    external_sha=verify_external();local=build_local();full,labels,audit=select_full()
    frozen=ROOT/'reference/v4-seed17/frozen.json'
    plan={'version':'v5-frozen-broader-evaluation','no_learning':True,'frozen_skill_file':'reference/v4-seed17/frozen.json',
      'frozen_skill_sha256':sha(frozen.read_bytes()),'external_manifest_sha256':external_sha,
      'local_ids':list(local),'full_ids':full,'full_selection_groups':labels,'public_audit':audit,
      'local_scope':'126 new parameter-pair groups excluding all V4 splits. 56 recoverable error opportunities, '
         '60 unavailable-route cases, 10 already-valid controls. Includes mixed city/code representations.',
      'local_arms':['react','ephemeral','persistent'],'full_arms':['baseline','skills'],
      'local_budget_tools':4,'local_budget_models':4,'full_decision_budget_per_turn':10,'context':12288,
      'scoring':'Original checker valid and termination-budget compliance; empty-reference-turn compliance '
         'reported separately. Local correctness also verifies actual target response and public state.',
      'reporting':'Stratify local results by representation and family. Report public representative and targeted '
         'subsets separately, coverage, harmed cases, cost and uncertainty. Do not retune on these results.'}
    return plan,local


if __name__=='__main__':
    p,c=build();save(ROOT/'v5_design.json',p);save(ROOT/'v5_cases.json',c)
    print('Local',len(c),'public whole',len(p['full_ids']),p['public_audit'])
