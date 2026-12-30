"""Adapter to unchanged, pinned BFCL tasks, tools and official checker."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'vendor'),str(ROOT/'.deps')]
from bfcl_eval.constants.executable_backend_config import MULTI_TURN_FUNC_DOC_FILE_MAPPING
from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils as engine
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker

DATA = ROOT/'vendor/bfcl_eval/data'

def readl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]

def save(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf8')

def sha(data):
    return hashlib.sha256(data if isinstance(data,bytes) else data.encode()).hexdigest()

def tasks():
    return {r['id']:r for r in readl(DATA/'BFCL_v4_multi_turn_base.json')}

def answers():
    return {r['id']:r['ground_truth'] for r in readl(DATA/'possible_answer/BFCL_v4_multi_turn_base.json')}

def docs(task):
    rows=[]
    for cls in task['involved_classes']:
        rows.extend(readl(DATA/'multi_turn_func_doc'/MULTI_TURN_FUNC_DOC_FILE_MAPPING[cls]))
    return [d for d in rows if d['name'] not in task.get('excluded_function',[])]

def compact_docs(task):
    # Only omit the repeated API preamble and response schema. Keep every
    # available function, parameter, constraint, and required/default marker.
    result=[]
    for d in docs(task):
        result.append({'name':d['name'],'description':d['description'].split('Tool description:')[-1].strip(),
                       'parameters':d['parameters']})
    return json.dumps(result,ensure_ascii=False,separators=(',',':'))

def clear(model=None):
    for key in list(vars(engine)):
        if key.endswith('_instance') and (model is None or key.startswith(model+'_')):
            delattr(engine,key)

def execute(calls,task,model):
    return engine.execute_multi_turn_func_call(calls,deepcopy(task['initial_config']),
             task['involved_classes'],model,task['id'],is_evaL_run=False)[0]

def call_text(reply,task):
    """Accept one allowlisted call with literal arguments, never arbitrary Python."""
    obj=json.loads(reply)
    if set(obj)!={'name','arguments'} or not isinstance(obj['arguments'],dict):
        raise ValueError('Expected name and arguments object')
    name=obj['name']
    allowed={d['name'] for d in docs(task)}
    if name=='finish':
        if obj['arguments']: raise ValueError('finish takes no arguments')
        return None
    if name not in allowed: raise ValueError('Unavailable tool '+str(name))
    if any(not isinstance(k,str) or not k.isidentifier() or k.startswith('_') for k in obj['arguments']):
        raise ValueError('Invalid argument name')
    s=name+'('+','.join(k+'='+repr(v) for k,v in obj['arguments'].items())+')'
    node=ast.parse(s,mode='eval').body
    assert isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in allowed
    assert not node.args
    for k in node.keywords: ast.literal_eval(k.value)
    return s

def score(task,calls,reference,model='grade'):
    clear(model)
    try:
        result=multi_turn_checker(deepcopy(calls),deepcopy(reference),deepcopy(task),'multi_turn_base',model)
        return result
    finally:
        clear(model)

def grade(task,calls):
    reference=answers()[task['id']]
    result=score(task,calls,reference)
    # Official full-episode success is the primary metric. A prefix score is
    # only a secondary diagnostic and is never called episode success.
    prefix=0
    for n in range(1,len(reference)+1):
        if score(task,calls[:n],reference[:n],model='prefix')['valid']:
            prefix=n
        else: break
    return {'ok':bool(result['valid']),'prefix_turns':prefix,'turns':len(reference),
            'error_type':result.get('error_type'),'official':result}

def verify_upstream():
    manifest=json.loads((ROOT/'upstream.json').read_text(encoding='utf8'))
    for name,digest in manifest['files'].items():
        assert sha((ROOT/'vendor'/name).read_bytes())==digest,name
    return manifest['commit']

if __name__=='__main__':
    verify_upstream()
    bank,refs=tasks(),answers()
    results={}
    for uid,t in bank.items():
        calls=[[ [call] for call in turn] for turn in refs[uid]]
        results[uid]=score(t,calls,refs[uid])
    save(ROOT/'oracle_check.json',results)
    print('Reference self-check',sum(r['valid'] for r in results.values()),'/',len(results))
    print({uid:r.get('error_type') for uid,r in results.items() if not r['valid']})
