"""A bounded variable-only tool DSL, and backward abstraction of real traces."""
from copy import deepcopy
import json
import re
from benchmark import docs,sha
from v4_env import task_for
from v3_memory import slot_id

MAX_STEPS=4


def response_fields(doc):return list(doc.get('response',{}).get('properties',{}))


def program_schema(case):
    available=docs(task_for(case));fields=sorted({f for d in available for f in response_fields(d)})
    refs=['input.'+k for k in case['input']]+[f'step{i}.{f}' for i in range(MAX_STEPS) for f in fields]
    nodes=[]
    for d in available:
        params=d['parameters'];props=params.get('properties',{})
        nodes.append({'type':'object','properties':{'tool':{'const':d['name']},
          'args':{'type':'object','properties':{k:{'type':'string','enum':refs} for k in props},
                  'required':params.get('required',[]),'additionalProperties':False}},
          'required':['tool','args'],'additionalProperties':False})
    return {'type':'object','properties':{'steps':{'type':'array','minItems':0,'maxItems':MAX_STEPS,
                  'items':{'oneOf':nodes}}},'required':['steps'],'additionalProperties':False}


def compile_program(program,case):
    if not isinstance(program,dict) or set(program)!={'steps'}:raise ValueError('Expected steps only')
    nodes=program['steps']
    if not isinstance(nodes,list) or not 1<=len(nodes)<=MAX_STEPS:raise ValueError('Bounded nonempty program required')
    available={d['name']:d for d in docs(task_for(case))};edges={}
    for i,node in enumerate(nodes):
        if set(node)!={'tool','args'} or node['tool'] not in available or not isinstance(node['args'],dict):
            raise ValueError('Unavailable or malformed step')
        d=available[node['tool']];params=d['parameters'];properties=params.get('properties',{})
        if not set(params.get('required',[]))<=set(node['args']) or not set(node['args'])<=set(properties):
            raise ValueError('Missing or unexpected parameters')
        edges[i]=set()
        for ref in node['args'].values():
            if not isinstance(ref,str):raise ValueError('Only variable references are allowed')
            match=re.fullmatch(r'(input|step\d+)\.([A-Za-z][A-Za-z0-9_]*)',ref)
            if not match:raise ValueError('Literals and expressions are forbidden')
            source,field=match.groups()
            if source=='input':
                if field not in case['input']:raise ValueError('Unknown input reference')
            else:
                index=int(source[4:])
                if not 0<=index<i:raise ValueError('Forward/cyclic references are forbidden')
                if field not in response_fields(available[nodes[index]['tool']]):
                    raise ValueError('Unknown response field')
                edges[i].add(index)
    if nodes[-1]['tool']!=case['target'] or sum(n['tool']==case['target'] for n in nodes)!=1:
        raise ValueError('Exactly one target retry must be the final step')
    reached=set()
    def visit(i):
        if i in reached:return
        reached.add(i)
        for j in edges[i]:visit(j)
    visit(len(nodes)-1)
    if len(reached)!=len(nodes):raise ValueError('Every helper must feed the target: unrelated work is forbidden')
    return deepcopy(program)


def run_program(program,case,env,budget=MAX_STEPS):
    try:program=compile_program(program,case)
    except ValueError as e:return {'returned':False,'value':None,'reason':'compile: '+str(e)}
    if len(program['steps'])>budget:return {'returned':False,'value':None,'reason':'tool_budget'}
    values=[]
    for node in program['steps']:
        args={}
        try:
            for name,ref in node['args'].items():
                source,field=ref.split('.',1)
                obj=case['input'] if source=='input' else values[int(source[4:])]
                args[name]=obj[field]
            value,error=env.call(node['tool'],args)
        except (ValueError,KeyError,TypeError,IndexError) as e:
            return {'returned':False,'value':None,'reason':'execution: '+str(e)}
        if error:return {'returned':False,'value':None,'reason':'tool_error'}
        values.append(value)
    # There is no LLM continuation inside a skill after the target returns.
    return {'returned':True,'value':values[-1],'reason':'target_return'}


def value_key(value):return (type(value).__name__,json.dumps(value,sort_keys=True))


def abstract_trace(case,trace):
    """Trace was verified successful by an external checker before abstraction.

    Bind values to current inputs or prior real returns; never copy a literal.
    Walk backward so irrelevant exploratory calls do not enter the skill.
    """
    good=[t for t in trace if not t['error']]
    if not good or good[-1]['tool']!=case['target']:raise ValueError('No successful target return')
    inputs={value_key(v):'input.'+k for k,v in case['input'].items()}
    needed={};visiting=set()
    def node_at(i):
        if i in needed:return
        if i in visiting:raise ValueError('Cyclic trace')
        visiting.add(i);node=good[i];args={}
        for name,value in node['args'].items():
            key=value_key(value)
            if key in inputs:args[name]=inputs[key];continue
            found=None
            for j in range(i-1,-1,-1):
                if not isinstance(good[j]['value'],dict):continue
                for field,previous in good[j]['value'].items():
                    if value_key(previous)==key:found=(j,field);break
                if found:break
            if found is None:raise ValueError('An argument cannot be bound without memorizing a literal')
            j,field=found;node_at(j);args[name]=f'source{j}.{field}'
        needed[i]={'tool':node['tool'],'args':args};visiting.remove(i)
    node_at(len(good)-1);indices=sorted(needed);remap={old:new for new,old in enumerate(indices)}
    nodes=[]
    for i in indices:
        node=deepcopy(needed[i])
        for name,ref in node['args'].items():
            if ref.startswith('source'):
                src,field=ref.split('.',1);node['args'][name]=f'step{remap[int(src[6:])]}.{field}'
        nodes.append(node)
    return compile_program({'steps':nodes},case)


def get_skill(library,case):
    card=library.get(slot_id(case['trigger']))
    if card is None:return None
    if card['target']!=case['target'] or card['trigger']!=case['trigger']:return None
    try:compile_program(card['program'],case)
    except ValueError:return None
    return card


def patch_skill(library,case,program,source,round_idx):
    program=compile_program(program,case);key=slot_id(case['trigger']);out=deepcopy(library)
    old=out.get(key)
    if old and old['program']==program:return out,{'action':'no_change','id':key}
    entry={'id':key,'target':case['target'],'trigger':deepcopy(case['trigger']),
      'program':program,'source_case':source,'round':round_idx,'version':old['version']+1 if old else 1}
    out[key]=entry
    return out,{'action':'revise' if old else 'add','id':key,'old':old,'new':entry,
                'program_sha256':sha(json.dumps(program,sort_keys=True))}
