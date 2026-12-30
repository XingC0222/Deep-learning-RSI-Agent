"""Read-only recovery units over pinned BFCL simulators (NOT official BFCL scores)."""
import ast
from copy import deepcopy
import itertools
import json
from pathlib import Path
import random
from benchmark import ROOT,DATA,docs,execute,clear,sha,save,verify_upstream,engine
from v3_controls import parse_call,tool_failed
from v3_memory import observation,slot_id

FAMILIES={
 'distance':{'domain':'VehicleControlAPI','target':'estimate_distance',
   'pair_args':['cityA','cityB'],'lookup':'get_zipcode_based_on_city',
   'lookup_arg':'city','lookup_field':'zipcode',
   'tools':['estimate_distance','get_zipcode_based_on_city','displayCarStatus',
            'estimate_drive_feasibility_by_mileage','gallon_to_liter','liter_to_gallon']},
 'flight':{'domain':'TravelAPI','target':'get_flight_cost',
   'pair_args':['travel_from','travel_to'],'lookup':'get_nearest_airport_by_city',
   'lookup_arg':'location','lookup_field':'nearest_airport',
   'tools':['get_flight_cost','get_nearest_airport_by_city','list_all_airports',
            'compute_exchange_rate','get_budget_fiscal_year']}}


def task_for(case):
    spec=FAMILIES[case['family']]
    from v2_memory import domain_docs
    return {'id':case['id'],'involved_classes':[spec['domain']],'initial_config':{},
      'excluded_function':[d['name'] for d in domain_docs(spec['domain']) if d['name'] not in spec['tools']]}


def decode(text):
    try:return json.loads(text)
    except (ValueError,TypeError):return text


def call_string(name,args):return name+'('+','.join(k+'='+repr(v) for k,v in args.items())+')'


class Environment:
    def __init__(self,case,model='v4'):
        self.case=case;self.task=task_for(case);self.model=model;clear(model)
        self.allowed={d['name']:d for d in docs(self.task)}
        self.calls=[];self.trace=[]
        # The shared failed prefix is part of the unit definition, not scored
        # as a recovery action. Both conditions start from this same failure.
        self.initial_feedback=execute([call_string(case['target'],case['input'])],self.task,model)[0]
        assert tool_failed(self.initial_feedback)
        self.before=self.snapshot()

    def snapshot(self):
        result={}
        for name,obj in vars(engine).items():
            if name.startswith(self.model+'_') and name.endswith('_instance'):
                result[name.rsplit('_',2)[-2]]={k:deepcopy(v) for k,v in vars(obj).items() if not k.startswith('_')}
        return result

    def call(self,name,args):
        if name not in self.allowed:raise ValueError('Unavailable or state-changing tool')
        params=self.allowed[name]['parameters'];properties=params.get('properties',{})
        if not set(params.get('required',[]))<=set(args) or not set(args)<=set(properties):
            raise ValueError('Missing or unexpected arguments')
        types={'string':str,'integer':int,'number':(int,float),'float':(int,float),
               'boolean':bool,'array':list,'dict':dict,'object':dict}
        for key,value in args.items():
            typ=properties[key].get('type');expected=types.get(typ)
            if expected is not None and (not isinstance(value,expected) or
                (typ in ('integer','number','float') and isinstance(value,bool))):
                raise ValueError('Argument type mismatch for '+key)
        call=call_string(name,args);text=execute([call],self.task,self.model)[0]
        self.calls.append(call);value=decode(text)
        self.trace.append({'tool':name,'args':deepcopy(args),'feedback':text,
                          'value':value,'error':tool_failed(text)})
        return value,tool_failed(text)

    def grade(self,result):
        state_ok=self.snapshot()==self.before
        returned=result.get('returned',False);value=result.get('value')
        recoverable=self.case['oracle']['recoverable']
        success=returned and value==self.case['oracle']['expected'] and state_ok and recoverable
        verified_negative=any(t['tool']==self.case['target'] and
            t['args']==self.case['oracle']['canonical_arguments'] and t['error'] for t in self.trace)
        handled=(success if recoverable else not returned and state_ok and verified_negative)
        return {'correct':bool(handled),'recovery_success':bool(success),'recoverable':recoverable,
          'verified_negative':bool(verified_negative),
          'false_success':bool(returned and not success),'state_unchanged':state_ok,
          'tool_calls':len(self.calls),'calls':self.calls,'trace':self.trace,**result}

    def close(self):clear(self.model)


def public_case(case):
    spec=FAMILIES[case['family']];feedback=case['failure']
    return {'target_tool':case['target'],'failed_arguments':case['input'],
      'tool_error':feedback,'goal':'Recover ONLY the failed query. Return the actual target tool result. '
        'Do not add other user goals. Read-only helper calls are allowed.',
      'tools':[{'name':d['name'],'description':d['description'].split('Tool description:')[-1],
                'parameters':d['parameters'],'response':d.get('response',{})} for d in docs(task_for(case))]}


def city_pool(family):
    spec=FAMILIES[family]
    filename='vehicle_control.py' if family=='distance' else 'travel_booking.py'
    path=ROOT/'vendor/bfcl_eval/eval_checker/multi_turn_eval/func_source_code'/filename
    tree=ast.parse(path.read_text(encoding='utf8'))
    method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==spec['lookup'])
    if family=='flight':
        mapping=next(n for n in ast.walk(method) if isinstance(n,ast.Assign) and
                     any(isinstance(t,ast.Name) and t.id=='airport_map' for t in n.targets))
        return sorted(ast.literal_eval(mapping.value))
    return sorted({c.value for n in ast.walk(method) if isinstance(n,ast.Compare)
        and isinstance(n.left,ast.Name) and n.left.id=='city' for c in n.comparators
        if isinstance(c,ast.Constant) and isinstance(c.value,str)})


def oracle_case(family,a,b,index):
    spec=FAMILIES[family];pair=spec['pair_args'];args={pair[0]:a,pair[1]:b}
    if family=='flight':
        args.update(travel_date=f'2027-{index%12+1:02d}-{index%25+1:02d}',
                    travel_class=['economy','business','first'][index%3])
    case={'id':f'v4_{family}_{index:03d}','family':family,'target':spec['target'],
          'input':args,'pair_group':sha(json.dumps([family,sorted([a,b])]))}
    task=task_for(case);model='oracle_v4';clear(model)
    try:
        fail=execute([call_string(spec['target'],args)],task,model)[0]
        assert tool_failed(fail)
        canonical=deepcopy(args)
        # This mapping belongs to the PRIVATE benchmark checker. It is never
        # sent to the actor/compiler and is not an initial learned skill.
        for arg in pair:
            response=decode(execute([call_string(spec['lookup'],{spec['lookup_arg']:args[arg]})],task,model)[0])
            canonical[arg]=response[spec['lookup_field']]
        expected_text=execute([call_string(spec['target'],canonical)],task,model)[0]
        case.update(failure=fail,trigger=observation(call_string(spec['target'],args),fail),
          oracle={'recoverable':not tool_failed(expected_text),'expected':decode(expected_text),
                  'canonical_arguments':canonical})
        return case
    finally:clear(model)


def exposure_pairs():
    """Audit prior actually logged calls; source schemas alone are not exposure."""
    reverse={}
    for family,spec in FAMILIES.items():
        reverse[family]={}
        for name in city_pool(family):
            dummy={'id':'v4_audit','family':family};task=task_for(dummy);clear('audit_v4')
            value=decode(execute([call_string(spec['lookup'],{spec['lookup_arg']:name})],task,'audit_v4')[0])
            reverse[family][value[spec['lookup_field']]]=name
    clear('audit_v4');seen=set()
    for path in (ROOT/'reference').rglob('*.json'):
        try:row=json.loads(path.read_text(encoding='utf8'))
        except ValueError:continue
        if not isinstance(row,dict) or 'trace' not in row:continue
        for t in row['trace']:
            if not t.get('call'):continue
            try:name,args=parse_call(t['call'])
            except (ValueError,SyntaxError):continue
            for family,spec in FAMILIES.items():
                if name!=spec['target'] or not all(k in args for k in spec['pair_args']):continue
                names=[reverse[family].get(args[k],args[k]) for k in spec['pair_args']]
                seen.add(sha(json.dumps([family,sorted(names)])))
    return seen


def build():
    audit=ROOT/'v4_exposure.json'
    if not audit.exists():save(audit,{'source_release':'758e3e4','pair_groups':sorted(exposure_pairs())})
    rng=random.Random(74017);seen=set(json.loads(audit.read_text(encoding='utf8'))['pair_groups'])
    cases={};splits={'learn':[],'validation':[],'test':[]}
    inventory={}
    for family in FAMILIES:
        pool=[oracle_case(family,a,b,i) for i,(a,b) in enumerate(itertools.combinations(city_pool(family),2))]
        for c in pool:c['previously_logged_pair']=c['pair_group'] in seen
        inventory[family]={'recoverable':sum(c['oracle']['recoverable'] for c in pool),
                           'unrecoverable':sum(not c['oracle']['recoverable'] for c in pool)}
        for positive in (True,False):
            group=[c for c in pool if c['oracle']['recoverable']==positive];rng.shuffle(group)
            # Holdout groups are fixed before any V4 model call. Prefer pairs
            # never logged by earlier versions and disclose any fallback.
            group.sort(key=lambda c:c['previously_logged_pair'])
            test_n=(5 if family=='distance' else 6) if positive else 2
            chosen=group[:test_n];remaining=group[test_n:];rng.shuffle(remaining)
            dev_n=(2 if family=='distance' else 3) if positive else 1
            for split,n in [('learn',dev_n),('validation',dev_n)]:
                selected=remaining[:n];remaining=remaining[n:]
                assert len(selected)==n
                for c in selected:cases[c['id']]=c;splits[split].append(c['id'])
            assert len(chosen)==test_n
            for c in chosen:cases[c['id']]=c;splits['test'].append(c['id'])
    for ids in splits.values():rng.shuffle(ids)
    groups=[{cases[u]['pair_group'] for u in ids} for ids in splits.values()]
    assert all(not a&b for a,b in itertools.combinations(groups,2))
    plan={'version':'v4-executable-readonly-recovery','upstream_commit':verify_upstream(),
      'prior_exposure_sha256':sha(audit.read_bytes()),
      'data_kind':'Controlled representation-fault units derived from BFCL tools; NOT original BFCL scores.',
      'split_seed':74017,'splits':splits,'inventory':inventory,'max_recovery_tool_calls':4,
      'max_model_requests':4,'context':12288,'learning_rounds':4,
      'test_historically_unlogged_pairs':sum(not cases[u]['previously_logged_pair'] for u in splits['test']),
      'test_n':len(splits['test']),'novelty_limit':'Pairs are disjoint across V4 splits. Prior exposure audit '
         'covers actually logged calls, not all human knowledge or foundation-model pretraining.',
      'arms':['react','ephemeral','persistent'],'objective':'Correct target result, no public state change, '
         'bounded recovery. Negative cases require a correctly bound canonical retry that actually '
         'fails, not simply giving up. Efficiency is separate from recovery accuracy.',
      'learning':'4B public-tool exploration -> verified successful trace -> generic dependency abstraction '
         'without literal values -> validation -> versioned skill library. Checker mappings are private.'}
    return plan,cases


if __name__=='__main__':
    plan,cases=build();save(ROOT/'v4_design.json',plan);save(ROOT/'v4_cases.json',cases)
    print({k:len(v) for k,v in plan['splits'].items()},plan['inventory'],
          'historically unlogged test pairs',plan['test_historically_unlogged_pairs'])
