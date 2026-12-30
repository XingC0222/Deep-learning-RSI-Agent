"""A feedback-driven, model-written procedural memory loop on public BFCL."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
from benchmark import ROOT,tasks,docs,save,sha,verify_upstream
from design import ROUNDS,GENERIC
from actor import rollout
from backend import server,DEFAULT_HOME

SOURCE_FILES=('actor.py','backend.py','benchmark.py','design.py','experiment.py')

def hashes():
    return {n:sha((ROOT/n).read_bytes()) for n in SOURCE_FILES}

def aggregate(rows):
    return {'n':len(rows),'passed':sum(r['ok'] for r in rows),
            'prefix_turns':sum(r['prefix_turns'] for r in rows),'turns':sum(r['turns'] for r in rows),
            'tool_calls':sum(r['tool_calls'] for r in rows),'model_calls':sum(r['model_calls'] for r in rows),
            'error_types':dict(Counter(r['error_type'] for r in rows if not r['ok']))}

def evaluate(ids,notes,client,bank,path,tag):
    rows=[]
    for uid in ids:
        row=rollout(bank[uid],notes,client,tag+'/'+uid)
        rows.append(row)
        save(path/(uid+'.json'),row)
        print(tag,uid,int(row['ok']),row['prefix_turns'],'/',row['turns'],flush=True)
    save(path/'summary.json',aggregate(rows))
    return rows

def proposal(rows,current,client,bank,round_num):
    # Only public requests, public tool returns and summary feedback reach the
    # improvement model. Oracle calls and expected state are never included.
    examples=[]
    chosen=([r for r in rows if not r['ok']][:3]+[r for r in rows if r['ok']][:1])
    used=set()
    for row in chosen:
        trace=row['trace']
        useful=[]
        for t in trace:
            fb=t['feedback'] or ''
            if t['invalid'] or 'error' in fb.lower() or 'false' in fb.lower():useful.append(t)
        useful=(useful[:5]+trace[-4:])
        used.update(t['call'].split('(')[0] for t in useful if t['call'])
        examples.append({'requests':[[m['content'] for m in turn] for turn in bank[row['id']]['question']],
             'completed_task':row['ok'],'correct_prefix_turns':row['prefix_turns'],
             'score_error_type':row['error_type'],
             'observations':[{'turn':t['turn'],'call':t['call'],'tool_result':(t['feedback'] or '')[:650]}
                             for t in useful]})
    descriptions={d['name']:d for r in chosen for d in docs(bank[r['id']]) if d['name'] in used}
    data={'current_notes':current,'examples':examples,'relevant_tool_definitions':list(descriptions.values())}
    user=json.dumps(data,ensure_ascii=False,separators=(',',':'))
    if len(user)>21000:
        data['relevant_tool_definitions']=[]
        user=json.dumps(data,ensure_ascii=False,separators=(',',':'))
    prompt=[{'role':'system','content':
        'Improve a tool assistant by proposing ONE concise general procedural lesson from the supplied '
        'learning rollouts. The final judge reports complete task success and correct prefix turns. '
        'Tool errors and returned facts are evidence. Do not infer the hidden reference solution. '
        'The new lesson will be tested on separate validation tasks before acceptance. '
        'Write actionable English guidance transferable to new tasks. Do not include specific file '
        'names, user names, passwords, destinations, dates, quantities or task answers from examples. '
        'Do not repeat existing notes. Return only {"note":"..."}, at most 650 characters.'},
        {'role':'user','content':user}]
    schema={'type':'object','properties':{'note':{'type':'string','maxLength':650}},
            'required':['note'],'additionalProperties':False}
    response=client.complete(prompt,schema,f'improve/{round_num}',max_tokens=230)
    obj=json.loads(response['raw'])
    note=obj['note'].strip()
    assert 0<len(note)<=650
    return {'note':note,'source_ids':[r['id'] for r in chosen],'request':prompt,'response':response}

def gate(old,new):
    a={r['id']:r for r in old};b={r['id']:r for r in new}
    assert a.keys()==b.keys()
    gained=[u for u in a if not a[u]['ok'] and b[u]['ok']]
    lost=[u for u in a if a[u]['ok'] and not b[u]['ok']]
    prefix_lost=[u for u in a if b[u]['prefix_turns']<a[u]['prefix_turns']]
    prefix_gain=sum(b[u]['prefix_turns']-a[u]['prefix_turns'] for u in a)
    common=[u for u in a if a[u]['ok'] and b[u]['ok']]
    saved=sum(a[u]['tool_calls']-b[u]['tool_calls'] for u in common)
    accept=not lost and not prefix_lost and (bool(gained) or prefix_gain>0 or saved>0)
    kind='full_task_gain' if gained else 'prefix_gain' if prefix_gain>0 else 'successful_task_call_saving'
    return {'accept':accept,'kind':kind if accept else 'reject','gained':gained,'lost':lost,
            'prefix_lost':prefix_lost,'prefix_gain':prefix_gain,'calls_saved_on_common_successes':saved}

def learn(out,client,plan,bank):
    notes=''; accepted=[]
    current=evaluate(plan['splits']['validation'],notes,client,bank,out/'validation-initial','validation-0')
    history=[{'round':0,'notes':notes,'validation':aggregate(current)}]
    for round_num in range(1,ROUNDS+1):
        ids=plan['splits']['learn'][(round_num-1)*8:round_num*8]
        dev=evaluate(ids,notes,client,bank,out/f'round-{round_num}/learning',f'learning-{round_num}')
        item=proposal(dev,notes,client,bank,round_num)
        candidate=(notes+'\n'+item['note']).strip()
        save(out/f'round-{round_num}/proposal.json',item)
        trial=evaluate(plan['splits']['validation'],candidate,client,bank,
                       out/f'round-{round_num}/validation',f'candidate-{round_num}')
        decision=gate(current,trial)
        if decision['accept']:
            notes=candidate; current=trial;accepted.append(round_num)
        event={'round':round_num,'proposal':item['note'],'decision':decision,
               'candidate_validation':aggregate(trial),'notes':notes,'validation':aggregate(current)}
        history.append(event)
        save(out/'learning.json',{'history':history,'accepted':accepted,'final_notes':notes})
        print('UPDATE',round_num,decision['kind'],'current',aggregate(current),flush=True)
    frozen={'notes':notes,'accepted_rounds':accepted,'code_sha256':hashes(),
            'design_sha256':sha((ROOT/'design.json').read_bytes()),'model_calls_before_test':client.count,
            'upstream_commit':verify_upstream(),'learning_sha256':sha((out/'learning.json').read_bytes())}
    save(out/'frozen.json',frozen)
    return frozen

def test(out,client,plan,bank,frozen):
    assert frozen['code_sha256']==hashes()
    assert frozen['design_sha256']==sha((ROOT/'design.json').read_bytes())
    notes={'base':'','reminder':GENERIC,'evolved':frozen['notes']}
    rows={a:[] for a in notes}
    with (out/'test.jsonl').open('x',encoding='utf8') as f:
        for i,uid in enumerate(plan['splits']['test'],1):
            item={'id':uid,'rows':{}}
            for arm in notes:
                row=rollout(bank[uid],notes[arm],client,'test/'+arm+'/'+uid)
                item['rows'][arm]=row;rows[arm].append(row)
            print(json.dumps(item,ensure_ascii=False,default=str),file=f,flush=True)
            print('TEST',i,'/',len(plan['splits']['test']),uid,
                  {a:sum(r['ok'] for r in v) for a,v in rows.items()},flush=True)
            save(out/'test-summary.json',{a:aggregate(v) for a,v in rows.items()})
    return {a:aggregate(v) for a,v in rows.items()}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--home',type=Path,default=DEFAULT_HOME)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    plan=json.loads((ROOT/'design.json').read_text(encoding='utf8'))
    assert verify_upstream()==plan['upstream_commit']
    bank=tasks();start=time.perf_counter()
    save(args.out/'protocol.json',{'plan':plan,'sources':hashes()})
    with server(args.out,args.home,plan['context']) as client:
        frozen=learn(args.out,client,plan,bank)
        summary=test(args.out,client,plan,bank,frozen)
        assert frozen==json.loads((args.out/'frozen.json').read_text(encoding='utf8'))
    save(args.out/'complete.json',{'seconds':round(time.perf_counter()-start,2),
            'summary':summary,'files':{p.relative_to(args.out).as_posix():sha(p.read_bytes())
                                      for p in args.out.rglob('*.json*')}})
    print('FINISHED',summary,flush=True)
