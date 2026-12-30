"""Autonomous domain-local memory revision with feedback and gate ablations."""
import argparse
import ast
from collections import Counter
from copy import deepcopy
import json
import re
from pathlib import Path
import time
from benchmark import ROOT,tasks,save,sha,verify_upstream
from backend import server,DEFAULT_HOME
from v2_actor import rollout
from v2_design import UPDATES,CONTEXT
from v2_memory import domain_docs,clean_cards,apply_patch,proposal_schema

FILES=('benchmark.py','backend.py','actor.py','design.py','v2_design.py',
       'v2_memory.py','v2_actor.py','v2_experiment.py')

def hashes():return {p:sha((ROOT/p).read_bytes()) for p in FILES}

def stats(rows):
    return {'n':len(rows),'passed':sum(r['ok'] for r in rows),
       'prefix_turns':sum(r['prefix_turns'] for r in rows),'turns':sum(r['turns'] for r in rows),
       'tool_calls':sum(r['tool_calls'] for r in rows),'model_calls':sum(r['model_calls'] for r in rows),
       'invalid_outputs':sum(r['invalid_outputs'] for r in rows),
       'retrieval_steps':sum(bool(t['retrieved']) for r in rows for t in r['trace'])}

def evaluate(ids,bank,client,tasks_by_id,path,tag,previous=None,changed=None):
    previous=previous or {};rows=[];reused=[]
    for uid in ids:
        if uid in previous and changed not in tasks_by_id[uid]['involved_classes']:
            # Namespace eligibility is a hard retrieval condition. Inputs to
            # this task are identical after the other namespace changes.
            row=deepcopy(previous[uid]);reused.append(uid)
        else:
            row=rollout(tasks_by_id[uid],bank,client,tag+'/'+uid)
            print(tag,uid,int(row['ok']),row['prefix_turns'],'/',row['turns'],flush=True)
        rows.append(row);save(path/(uid+'.json'),row)
    save(path/'summary.json',{'result':stats(rows),'reused_unchanged_namespaces':reused,
                             'executed_ids':[u for u in ids if u not in reused]})
    return rows

def used_tools(row,turn=None):
    return {t['call'].split('(')[0] for t in row['trace'] if t['call'] and (turn is None or t['turn']==turn)}

def relevant_failure(row,domain,names):
    if row['ok']:return False
    return bool(used_tools(row,row['prefix_turns'])&names)

def select_domain(rows,initial,attempts,validation_ids,bank):
    domains=sorted({c for r in rows for c in r['domains']})
    choices=[]
    for d in domains:
        if attempts[d]>=2:continue
        if sum(d in bank[u]['involved_classes'] for u in validation_ids)<2:continue
        names={x['name'] for x in domain_docs(d)}
        failed=sum(relevant_failure(r,d,names) for r in rows)
        if not failed:continue
        harmed=sum(initial[r['id']]['ok'] and not r['ok'] and
                   any(t['retrieved'] and any(c['id'].startswith(d+':') for c in t['retrieved']) for t in r['trace'])
                   for r in rows)
        choices.append((harmed,failed/(1+attempts[d]),-attempts[d],d))
    return max(choices)[-1] if choices else None

def public_examples(domain,rows,initial,bank):
    names={d['name'] for d in domain_docs(domain)}
    failures=[r for r in rows if relevant_failure(r,domain,names)]
    failures.sort(key=lambda r:(not(initial[r['id']]['ok'] and not r['ok']),r['id']))
    successes=[r for r in rows if r['prefix_turns'] and
              any(t['turn']<r['prefix_turns'] and t['call'] and t['call'].split('(')[0] in names for t in r['trace'])]
    selected=failures[:2]+[r for r in successes if r not in failures[:2]][:2]
    examples=[]
    for r in selected:
        if r in failures[:2]:turn=r['prefix_turns']
        else:turn=max(t['turn'] for t in r['trace'] if t['turn']<r['prefix_turns'] and
                      t['call'] and t['call'].split('(')[0] in names)
        trace=[t for t in r['trace'] if t['turn']==turn]
        examples.append({'requests_so_far':[[m['content'] for m in req] for req in bank[r['id']]['question'][:turn+1]],
             'current_turn_correct':turn<r['prefix_turns'],'complete_task_correct':r['ok'],
             'initial_complete_task_correct':initial[r['id']]['ok'],
             'public_trace':[{'call':t['call'],'feedback':(t['feedback'] or '')[:800],
                              'retrieved_memories':t['memory_text']} for t in trace]})
    return examples,[r['id'] for r in selected]

def abstract_examples(examples):
    """Expose workflows while replacing task-specific tool argument values."""
    result=deepcopy(examples)
    for example in result:
        replacements={}
        def collect(value,name):
            if isinstance(value,str) and len(value)>=3:replacements.setdefault(value,'<'+name+'>')
            elif isinstance(value,(list,tuple)):
                for item in value:collect(item,name)
            elif isinstance(value,dict):
                for key,item in value.items():collect(item,str(key))
        for step in example['public_trace']:
            if not step['call']:continue
            try:
                node=ast.parse(step['call'],mode='eval').body
                for arg in node.keywords:collect(ast.literal_eval(arg.value),arg.arg)
            except (ValueError,SyntaxError):pass
        def transform(value):
            if isinstance(value,str):
                for old,new in sorted(replacements.items(),key=lambda p:-len(p[0])):
                    value=re.sub(r'(?<!\w)'+re.escape(old)+r'(?!\w)',lambda m:new,value)
                return re.sub(r'(?<!\w)\d+(?:\.\d+)?(?!\w)','<number>',value)
            if isinstance(value,list):return [transform(v) for v in value]
            if isinstance(value,dict):return {k:transform(v) for k,v in value.items()}
            return value
        example.update(transform(example))
    return result

def propose(domain,rows,initial,current,previous,client,bank,num):
    examples,source_ids=public_examples(domain,rows,initial,bank)
    feedback=[]
    for e in previous:
        if e['domain']!=domain:continue
        g=e.get('gate',{})
        feedback.append({'proposed_cards':e.get('cards',[]),'accepted':g.get('accept',False),
            'lost_count':len(g.get('lost',[])),'prefix_lost_count':len(g.get('prefix_lost',[])),
            'unchanged_task_extra_calls':g.get('unchanged_extra_calls'),
            'format_error':e.get('format_error')})
    ddocs=domain_docs(domain)
    reduced=[{'name':d['name'],'description':d['description'].split('Tool description:')[-1],
              'parameters':d['parameters']} for d in ddocs]
    payload={'namespace':domain,'existing_cards':current.get(domain,[]),'examples':abstract_examples(examples),
             'previous_revision_feedback':feedback,'available_namespace_tools':reduced}
    system=('Revise the procedural memory of a tool assistant using only the provided learning traces. '
      'Focus on the given namespace. Return {"cards":[...]} containing at most two concrete reusable cards '
      'which REPLACE all current cards for this namespace. You may correct, narrow, combine, or remove '
      'existing cards. Return [] to withdraw harmful cards if no supported replacement is available. '
      'A card has mode intent or error, when_tools listing real tool names, match_terms containing short '
      'general words or short phrases describing requests or errors, a specific condition, '
      'one to three steps naming actual functions, a stop condition and an avoid clause. '
      'For error mode, when_tools identifies which failed call can activate the card. For intent mode, '
      'match_terms should match the CURRENT user request. Each card is a conditional repair or plan, '
      'not a vague reminder to always check everything. Successful prefix turns are evidence even '
      'when later turns failed. A negative query result may satisfy the user; do not invent extra goals. '
      'Do not include specific filenames, names, passwords, IDs, dates, amounts or answers from examples. '
      'Angle-bracket variables in the examples stand for request-dependent values; retain that abstraction. '
      'Keep generic tool enum values only if essential. Use placeholders for request-dependent arguments. '
      'A proposed revision is validated on separate tasks before it can be inherited. Use English.')
    messages=[{'role':'system','content':system},
              {'role':'user','content':json.dumps(payload,ensure_ascii=False,separators=(',',':'))}]
    response=client.complete(messages,proposal_schema(domain),f'v2/propose/{num}/{domain}',max_tokens=900)
    event={'domain':domain,'source_ids':source_ids,'request':messages,'response':response}
    try:
        obj=json.loads(response['raw']);assert set(obj)=={'cards'}
        event['cards']=clean_cards(domain,obj['cards'],examples)
    except (ValueError,TypeError,KeyError,AssertionError) as e:event['format_error']=str(e)
    return event

def gate(old,new):
    a={r['id']:r for r in old};b={r['id']:r for r in new};assert a.keys()==b.keys()
    gained=[u for u in a if b[u]['ok'] and not a[u]['ok']]
    lost=[u for u in a if a[u]['ok'] and not b[u]['ok']]
    prefix_lost=[u for u in a if b[u]['prefix_turns']<a[u]['prefix_turns']]
    prefix_gain=sum(b[u]['prefix_turns']-a[u]['prefix_turns'] for u in a)
    common=[u for u in a if a[u]['ok'] and b[u]['ok']]
    saved=sum(a[u]['tool_calls']-b[u]['tool_calls'] for u in common)
    unchanged=[u for u in a if a[u]['ok']==b[u]['ok'] and a[u]['prefix_turns']==b[u]['prefix_turns']]
    extra=sum(b[u]['tool_calls']-a[u]['tool_calls'] for u in unchanged)
    accept=not lost and not prefix_lost and extra<=0 and (bool(gained) or prefix_gain>0 or saved>0)
    kind='whole_task_gain' if gained else 'prefix_gain' if prefix_gain>0 else 'call_saving'
    return {'accept':accept,'kind':kind if accept else 'reject','gained':gained,'lost':lost,
      'prefix_lost':prefix_lost,'prefix_gain':prefix_gain,'common_success_calls_saved':saved,
      'unchanged_extra_calls':extra}

def learn(out,client,plan,bank):
    memory={};unfiltered={};events=[];attempts=Counter()
    dev=evaluate(plan['splits']['learn'],memory,client,bank,out/'initial-learning','v2/learn-0')
    initial={r['id']:deepcopy(r) for r in dev}
    val=evaluate(plan['splits']['validation'],memory,client,bank,out/'initial-validation','v2/val-0')
    history=[{'event':'initial','memory':{},'learning':stats(dev),'validation':stats(val)}]
    for num in range(1,UPDATES+1):
        domain=select_domain(dev,initial,attempts,plan['splits']['validation'],bank)
        if domain is None:break
        attempts[domain]+=1
        event=propose(domain,dev,initial,memory,events,client,bank,num)
        event['round']=num
        if 'format_error' not in event:
            candidate,changes=apply_patch(memory,domain,event['cards'],num,event['source_ids'])
            unfiltered,_=apply_patch(unfiltered,domain,event['cards'],num,event['source_ids'])
            event['changes']=changes
            if changes:
                trial=evaluate(plan['splits']['validation'],candidate,client,bank,
                        out/f'round-{num}/validation',f'v2/candidate-{num}',
                        previous={r['id']:r for r in val},changed=domain)
                event['gate']=gate(val,trial);event['candidate_validation']=stats(trial)
                if event['gate']['accept']:
                    memory=candidate;val=trial
                    dev=evaluate(plan['splits']['learn'],memory,client,bank,
                           out/f'round-{num}/learning',f'v2/accepted-{num}',
                           previous={r['id']:r for r in dev},changed=domain)
            else:event['no_change']=True
        events.append(event)
        history.append({'event':'update','round':num,'domain':domain,
          'accepted':event.get('gate',{}).get('accept',False),'memory':deepcopy(memory),
          'learning':stats(dev),'validation':stats(val)})
        save(out/f'round-{num}/proposal.json',event)
        save(out/'learning.json',{'events':events,'history':history,'final_memory':memory,
                                 'unfiltered_memory':unfiltered})
        print('V2 UPDATE',num,domain,event.get('gate',event.get('format_error','no_change')),
              'current',stats(val),flush=True)
    # Even if there are no eligible proposals, preserve an explicit closed-loop record.
    if not (out/'learning.json').exists():
        save(out/'learning.json',{'events':events,'history':history,'final_memory':memory,
                                 'unfiltered_memory':unfiltered})
    frozen={'memory':memory,'unfiltered':unfiltered,'code_sha256':hashes(),
       'design_sha256':sha((ROOT/'v2_design.json').read_bytes()),
       'learning_sha256':sha((out/'learning.json').read_bytes()),'model_calls_before_test':client.count,
       'upstream_commit':verify_upstream()}
    save(out/'frozen.json',frozen)
    return frozen

def test(out,client,plan,bank,frozen):
    assert frozen['code_sha256']==hashes()
    assert frozen['design_sha256']==sha((ROOT/'v2_design.json').read_bytes())
    arms={'fixed':({},'fixed'),'unscoped':(frozen['memory'],'unscoped'),
          'unfiltered':(frozen['unfiltered'],'full'),'full':(frozen['memory'],'full')}
    totals={a:[] for a in arms}
    with (out/'test.jsonl').open('x',encoding='utf8') as f:
        for i,uid in enumerate(plan['splits']['test'],1):
            item={'id':uid,'rows':{}}
            for arm,(memory,mode) in arms.items():
                row=rollout(bank[uid],memory,client,f'v2/test/{arm}/{uid}',mode)
                item['rows'][arm]=row;totals[arm].append(row)
            print(json.dumps(item,ensure_ascii=False,default=str),file=f,flush=True)
            summary={a:stats(rows) for a,rows in totals.items()}
            save(out/'test-summary.json',summary)
            print('V2 TEST',i,'/',len(plan['splits']['test']),uid,{a:r['passed'] for a,r in summary.items()},flush=True)
    return {a:stats(rows) for a,rows in totals.items()}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--home',type=Path,default=DEFAULT_HOME)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    plan=json.loads((ROOT/'v2_design.json').read_text(encoding='utf8'))
    assert verify_upstream()==plan['upstream_commit']
    save(args.out/'protocol.json',{'plan':plan,'sources':hashes()})
    start=time.perf_counter()
    with server(args.out,args.home,CONTEXT) as client:
        frozen=learn(args.out,client,plan,tasks())
        summary=test(args.out,client,plan,tasks(),frozen)
    save(args.out/'complete.json',{'summary':summary,'seconds':round(time.perf_counter()-start,2),
      'files':{p.relative_to(args.out).as_posix():sha(p.read_bytes()) for p in args.out.rglob('*.json*')}})
    print('V2 FINISHED',summary,flush=True)
