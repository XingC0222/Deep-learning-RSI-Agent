"""Common typed tool interface with per-decision memory retrieval."""
from copy import deepcopy
import json
from benchmark import docs,compact_docs,call_text,execute,clear,grade,sha
from actor import SYSTEM
from design import GENERIC
from v2_design import STEPS
from v2_memory import retrieve,card_text

FRAMING=('Follow the current user request. A negative eligibility or information-check result may itself '
         'answer that request. Perform only requested operations and their necessary prerequisites. '
         'Experience is conditional guidance and never authorizes unrelated actions.')

def convert_schema(x):
    if isinstance(x,list):return [convert_schema(v) for v in x]
    if not isinstance(x,dict):return x
    r={k:convert_schema(v) for k,v in x.items()}
    if r.get('type')=='dict':r['type']='object'
    if r.get('type')=='float':r['type']='number'
    if r.get('type')=='object':r['additionalProperties']='properties' not in r
    return r

def schema(task):
    # Same public parameter types for every arm. No values or answers are filled in.
    choices=[]
    for d in docs(task):
        choices.append({'type':'object','properties':{'name':{'const':d['name']},
             'arguments':convert_schema(d['parameters'])},
             'required':['name','arguments'],'additionalProperties':False})
    choices.append({'type':'object','properties':{'name':{'const':'finish'},
        'arguments':{'type':'object','properties':{},'additionalProperties':False}},
        'required':['name','arguments'],'additionalProperties':False})
    return {'oneOf':choices}

def rollout(task,bank,client,tag,mode='full'):
    clear();history=[];all_calls=[];trace=[];resource_failure=None
    tools=compact_docs(task)
    base=SYSTEM+tools+'\nFixed reminder: '+GENERIC+'\n'+FRAMING
    grammar=schema(task)
    for turn,requests in enumerate(task['question']):
        goal='\n'.join(m['content'] for m in requests)
        for message in requests:history.append({'role':'user','content':message['content']})
        calls=[];turn_trace=[]
        for step in range(STEPS):
            picked=[] if mode=='fixed' else retrieve(bank,task,goal,turn_trace,step,mode)
            system=base
            if picked:system+='\nApplicable procedural memories:\n'+'\n'.join(card_text(c) for c in picked)
            messages=[{'role':'system','content':system}]+history
            try:response=client.complete(messages,grammar,tag+f'/t{turn}/s{step}')
            except RuntimeError as e:
                if not str(e).startswith('Context truncated'):raise
                resource_failure='context_truncated';break
            raw=response['raw'];error=None
            try:
                call=call_text(raw,task)
                feedback=None if call is None else execute([call],task,'actor_v2')[0]
            except (ValueError,TypeError,KeyError,SyntaxError) as e:
                call=None;feedback='Invalid call: '+str(e);error=str(e)
            item={'turn':turn,'step':step,'raw':raw,'call':call,'feedback':feedback,'invalid':error,
                  'retrieved':[{'id':c['id'],'version':c['version']} for c in picked],
                  'memory_text':[card_text(c) for c in picked],
                  'prompt_sha256':sha(json.dumps(messages,ensure_ascii=False)),'response':response}
            trace.append(item);turn_trace.append(item)
            history.append({'role':'assistant','content':raw})
            if call is None and error is None:break
            if call is not None:calls.append([call])
            history.append({'role':'user','content':'Tool result: '+str(feedback)})
        all_calls.append(calls)
        if resource_failure:
            all_calls.extend([[] for _ in task['question'][turn+1:]])
            break
    result={'id':task['id'],'domains':task['involved_classes'],'bank_sha256':sha(json.dumps(bank,sort_keys=True)),
       'mode':mode,'calls':all_calls,'trace':trace,'tool_calls':sum(len(x) for x in all_calls),
       'model_calls':len(trace)+bool(resource_failure),'resource_failure':resource_failure,
       'invalid_outputs':sum(bool(t['invalid']) for t in trace)}
    result.update(grade(task,all_calls));clear()
    return result
