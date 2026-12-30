"""Atomic observed-error updates. Existing BFCL tasks are DEVELOPMENT ONLY."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil
import time
from backend import server,DEFAULT_HOME
from benchmark import ROOT,save,sha,tasks,docs,verify_upstream
from v2_memory import domain_docs
from v2_experiment import abstract_examples
from v3_client import CoupledClient
from v3_actor import rollout
from v3_memory import slot_id,patch_card

FILES=('benchmark.py','backend.py','actor.py','design.py','v2_actor.py','v2_memory.py',
       'v2_design.py','v2_experiment.py','v3_controls.py','v3_client.py','v3_memory.py',
       'v3_actor.py','v3_experiment.py')


def hashes():return {p:sha((ROOT/p).read_bytes()) for p in FILES}


def stats(rows):
    return {'n':len(rows),'passed':sum(r['ok'] for r in rows),
      **{k:sum(r[k] for r in rows) for k in ('prefix_turns','tool_calls','model_calls',
        'blocked_attempts','duplicate_blocks','mutation_calls')},
      'memory_tasks':sum(any(t['retrieved'] for t in r['trace']) for r in rows)}


def protocol(pilot=False,updates=4,smoke=False):
    old=json.loads((ROOT/'v2_design.json').read_text(encoding='utf8'))
    # All of these cases have already been exposed. None is a new test set.
    learning=old['splits']['learn']
    validation=old['splits']['validation']
    if pilot:
        learning=['multi_turn_base_'+str(i) for i in (58,69,93,20,178,174)]
        validation=['multi_turn_base_'+str(i) for i in (74,98,50,157,156,14)]
        assert set(learning)<=set(old['splits']['learn'])
        assert set(validation)<=set(old['splits']['validation'])
    if smoke:
        learning=['multi_turn_base_69','multi_turn_base_174']
        validation=['multi_turn_base_74','multi_turn_base_157']
        assert set(learning)<=set(old['splits']['learn'])
        assert set(validation)<=set(old['splits']['validation'])
    return {'name':'observed-error recovery v3','status':'development_only','pilot':pilot,'smoke':smoke,
      'splits':{'learn':learning,'validation':validation,'test':[]},'updates':updates,
      'regression_ids':['multi_turn_base_106','multi_turn_base_123','multi_turn_base_55'],
      'context':12288,'steps_per_turn':10,'max_attempts_per_error':2,
      'upstream_commit':verify_upstream(),'sources':hashes(),
      'comparison':'Input-coupled: all identical model requests share the first recorded output. '
          'These arms are not independently resampled; server prompt cache is off.',
      'shared_controls':'Same model-derived turn contract, action ledger, prerequisite replanning '
          'and per-turn decision budget in both arms. These are human engineering, not RSI.',
      'learned_state':'One exact observed tool/error signature per versioned recovery card. '
          'No intent-keyword activation. Cards cannot override the common ledger.',
      'acceptance':'Single-card paired evaluation; no whole-task or prefix loss, no increased '
          'logical calls on unchanged outcomes; require trace-attributed whole/prefix gain or '
          'reduced calls on jointly successful tasks. No credit for stopping failed cases early.',
      'limitations':'Reused development data. No independent generalization conclusion is possible. '
          'A new untouched public task source must be separately pinned before a final evaluation.'}


def evaluate(ids,memory,client,bank,path,tag,mode='full'):
    rows=[]
    for uid in ids:
        row=rollout(bank[uid],memory,client,tag+'/'+uid,mode)
        rows.append(row);save(path/(uid+'.json'),row)
        print(tag,uid,int(row['ok']),'prefix',row['prefix_turns'],'blocks',row['blocked_attempts'],flush=True)
    save(path/'summary.json',stats(rows));return rows


def choose(rows,attempts):
    groups={}
    for row in rows:
        if row['ok']:continue
        for t in row['trace']:
            if t['turn']!=row['prefix_turns'] or not t['observation']:continue
            key=slot_id(t['observation'])
            if attempts[key]>=2:continue
            group=groups.setdefault(key,{'trigger':t['observation'],'rows':[]})
            if row['id'] not in [r['id'] for r in group['rows']]:group['rows'].append(row)
    if not groups:return None
    key=max(groups,key=lambda k:(len(groups[k]['rows'])/(1+attempts[k]),k))
    return key,groups[key]


def proposal_schema(names,has_current):
    upsert={'type':'object','properties':{'operation':{'const':'upsert'},
       'advice':{'type':'string','minLength':12,'maxLength':360},
       'recovery_tools':{'type':'array','minItems':1,'maxItems':3,
                         'items':{'type':'string','enum':names}}},
       'required':['operation','advice','recovery_tools'],'additionalProperties':False}
    if not has_current:return upsert
    remove={'type':'object','properties':{'operation':{'const':'remove'},'advice':{'const':''},
      'recovery_tools':{'type':'array','maxItems':0,'items':{'type':'string'}}},
      'required':['operation','advice','recovery_tools'],'additionalProperties':False}
    return {'oneOf':[upsert,remove]}


def propose(group,memory,events,client,bank,num):
    trigger=group['trigger'];key=slot_id(trigger);sources=group['rows'][:2]
    first=bank[sources[0]['id']]
    scope=next(d for d in first['involved_classes'] if trigger['tool'] in {x['name'] for x in domain_docs(d)})
    examples=[]
    for row in sources:
        bad=row['prefix_turns']
        examples.append({'requests_so_far':[[m['content'] for m in req] for req in bank[row['id']]['question'][:bad+1]],
          'complete_task_correct':row['ok'],'current_turn_correct':False,
          'public_trace':[{'call':t['call'],'feedback':(t['feedback'] or '')[:700],
                          'retrieved_memories':t['memory_text']} for t in row['trace'] if t['turn']==bad]})
    tools=[{'name':d['name'],'description':d['description'].split('Tool description:')[-1]}
           for d in docs(first)]
    payload={'observed_trigger':trigger,'current_card':memory.get(key),'examples':abstract_examples(examples),
      'tools':tools,'previous_feedback':[{'operation':e.get('change',{}).get('action'),
         'proposal':e.get('proposal'),'gate':e.get('gate'),'format_error':e.get('format_error')}
          for e in events if e['slot']==key]}
    schema=proposal_schema([d['name'] for d in tools],key in memory)
    system=('Propose ONE concrete recovery card for the supplied observed error. The program fixes '
      'its trigger to this exact tool/error family; you cannot broaden it to a user intent. '
      'Use available real functions and variable placeholders, never instance names, IDs, numbers '
      'or answers from traces. Explain a short recovery sequence using one to three functions. '
      'Check actual returns; do not repeat completed writes or override the current contract. '
      'For an unrequested or duplicate mutation, finish only if the actual user goal is already '
      'satisfied; otherwise continue required work. Do not treat related work as requested. '
      'If a current card exists, you can revise it or remove it: remove uses empty advice and tools. '
      'If no card exists, propose one concrete upsert recovery; the validator can reject it. '
      'Previously rejected candidates and paired rejection reasons are supplied. Output JSON.')
    response=client.complete([{'role':'system','content':system},
      {'role':'user','content':json.dumps(payload,ensure_ascii=False)}],schema,
      f'v3/propose/{num}/{key}',max_tokens=400)
    event={'slot':key,'trigger':trigger,'scope':scope,'round':num,'sources':[r['id'] for r in sources],
           'response':response}
    try:
        obj=json.loads(response['raw']);event['proposal']=obj
        candidate,change=patch_card(memory,trigger,scope,obj,event['sources'],num,first)
        event['change']=change;return candidate,event
    except (ValueError,TypeError,KeyError) as e:
        event['format_error']=str(e);return memory,event


def gate(old,new):
    a={r['id']:r for r in old};b={r['id']:r for r in new};assert a.keys()==b.keys()
    gained=[u for u in a if b[u]['ok'] and not a[u]['ok']]
    lost=[u for u in a if a[u]['ok'] and not b[u]['ok']]
    prefix_lost=[u for u in a if b[u]['prefix_turns']<a[u]['prefix_turns']]
    prefix_gain=sum(b[u]['prefix_turns']-a[u]['prefix_turns'] for u in a)
    changed={u for u in a if a[u]['calls']!=b[u]['calls'] or a[u]['model_calls']!=b[u]['model_calls']}
    activated={u for u in a if any(t['retrieved'] for t in a[u]['trace']+b[u]['trace'])}
    unexplained=sorted(changed-activated)
    common=[u for u in a if a[u]['ok'] and b[u]['ok']]
    saved_tools=sum(a[u]['tool_calls']-b[u]['tool_calls'] for u in common)
    saved_model=sum(a[u]['model_calls']-b[u]['model_calls'] for u in common)
    unchanged=[u for u in a if a[u]['ok']==b[u]['ok'] and a[u]['prefix_turns']==b[u]['prefix_turns']]
    extra_tools=sum(b[u]['tool_calls']-a[u]['tool_calls'] for u in unchanged)
    extra_model=sum(b[u]['model_calls']-a[u]['model_calls'] for u in unchanged)
    benefit=bool(gained) or prefix_gain>0 or (saved_tools>=0 and saved_model>=0 and (saved_tools>0 or saved_model>0))
    accept=not (lost or prefix_lost or unexplained) and extra_tools<=0 and extra_model<=0 and benefit
    return {'accept':accept,'gained':gained,'lost':lost,'prefix_lost':prefix_lost,'prefix_gain':prefix_gain,
      'unattributed_changed_tasks':unexplained,'common_success_tools_saved':saved_tools,
      'common_success_logical_calls_saved':saved_model,'unchanged_extra_tools':extra_tools,
      'unchanged_extra_logical_calls':extra_model}


def no_memory_consistency(left,right):
    a={r['id']:r for r in left};b={r['id']:r for r in right};checked=[]
    for uid in a:
        if any(t['retrieved'] for t in a[uid]['trace']+b[uid]['trace']):continue
        for key in ('calls','ok','prefix_turns','model_calls','contracts'):
            assert a[uid][key]==b[uid][key],('unexplained no-memory difference',uid,key)
        assert [t['raw'] for t in a[uid]['trace']]==[t['raw'] for t in b[uid]['trace']],uid
        checked.append(uid)
    return checked


def run(out,client,plan,bank):
    memory={};events=[];attempts=Counter()
    dev=evaluate(plan['splits']['learn'],memory,client,bank,out/'initial-learning','v3/learn-0')
    val=evaluate(plan['splits']['validation'],memory,client,bank,out/'initial-validation','v3/val-0')
    base=deepcopy(val);history=[{'round':0,'validation':stats(val),'memory':{}}]
    for num in range(1,plan['updates']+1):
        selected=choose(dev,attempts)
        if selected is None:break
        key,group=selected;attempts[key]+=1
        candidate,event=propose(group,memory,events,client,bank,num)
        if event.get('change',{}).get('action') not in (None,'no_change'):
            trial=evaluate(plan['splits']['validation'],candidate,client,bank,
                           out/f'round-{num}/validation',f'v3/candidate-{num}')
            event['same_input_checks']=no_memory_consistency(val,trial)
            event['gate']=gate(val,trial);event['candidate_validation']=stats(trial)
            if event['gate']['accept']:
                memory=candidate;val=trial
                dev=evaluate(plan['splits']['learn'],memory,client,bank,
                             out/f'round-{num}/learning',f'v3/accepted-{num}')
        events.append(event);save(out/f'round-{num}/proposal.json',event)
        history.append({'round':num,'validation':stats(val),'memory':deepcopy(memory)})
        save(out/'learning.json',{'events':events,'history':history})
        print('V3 UPDATE',num,event.get('gate',event.get('format_error',event.get('change'))),flush=True)
    save(out/'learning.json',{'events':events,'history':history})
    frozen={'memory':memory,'sources':hashes(),'protocol_sha256':sha((out/'protocol.json').read_bytes())}
    save(out/'frozen.json',frozen)
    fixed=evaluate(plan['splits']['validation'],{},client,bank,out/'diagnostic-fixed','v3/diagnostic/fixed','fixed')
    final=evaluate(plan['splits']['validation'],memory,client,bank,out/'diagnostic-full','v3/diagnostic/full')
    checks=no_memory_consistency(fixed,final)
    regression={}
    for mode,mem in [('fixed',{}),('full',memory)]:
        regression[mode]=evaluate(plan['regression_ids'],mem,client,bank,
            out/f'regression-{mode}',f'v3/regression/{mode}',mode)
    regression_equal=no_memory_consistency(regression['fixed'],regression['full'])
    result={'status':'development_only','independent_test_performed':False,'fixed':stats(fixed),
       'full':stats(final),'unactivated_equal_task_ids':checks,'gate_vs_fixed':gate(fixed,final),
       'logical_requests':client.count,'physical_inferences':client.physical_count,
       'accepted_updates':sum(e.get('gate',{}).get('accept',False) for e in events),
       'regressions':{mode:stats(rows) for mode,rows in regression.items()},
       'regression_unactivated_equal_ids':regression_equal,
       'note':'Validation was used for selection; it is not an independent test. Input coupling is explicit.'}
    save(out/'diagnostic.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--home',type=Path,default=DEFAULT_HOME)
    group=p.add_mutually_exclusive_group();group.add_argument('--pilot',action='store_true')
    group.add_argument('--smoke',action='store_true')
    p.add_argument('--seed-cache',type=Path,help='Reuse only identical full requests from an exposed development record')
    p.add_argument('--updates',type=int,default=4);a=p.parse_args()
    if not 1<=a.updates<=6:p.error('updates must be between 1 and 6')
    plan=protocol(a.pilot,a.updates,a.smoke);a.out.mkdir(parents=True,exist_ok=False)
    seed=None
    if a.seed_cache:
        seed=a.out/'seed.jsonl';shutil.copyfile(a.seed_cache,seed)
        plan['seed_cache']={'file':'seed.jsonl','sha256':sha(seed.read_bytes()),
                           'use':'Previously exposed development requests only; no independent resampling.'}
    save(a.out/'protocol.json',plan)
    started=time.perf_counter()
    with server(a.out/'transport',a.home,plan['context']) as transport:
        client=CoupledClient(transport,a.out/'responses.jsonl',seed)
        try:result=run(a.out,client,plan,tasks())
        finally:client.close()
    save(a.out/'complete.json',{'summary':result,'seconds':round(time.perf_counter()-started,2),
      'files':{p.relative_to(a.out).as_posix():sha(p.read_bytes()) for p in a.out.rglob('*.json*')}})
    print('V3 DEVELOPMENT FINISHED',result,flush=True)
