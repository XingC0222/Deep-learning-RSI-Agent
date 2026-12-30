"""Regression of V5 public episodes with shared semantic guards and guarded skills."""
from copy import deepcopy
import json
from benchmark import compact_docs,call_text,execute,clear,sha,score
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_irrelevance_checker
from actor import SYSTEM
from design import GENERIC
from v2_actor import schema,FRAMING
from v3_controls import plan_contract,Ledger,parse_call,effect
from v6_harness import recover_in_place
from v6_guard import checked_feedback

STEPS=10


def grade(task,calls,reference,forced,resource):
    official=score(task,calls,reference,model='grade_broader')
    empty=multi_turn_irrelevance_checker(deepcopy(calls),deepcopy(reference))
    prefix=0
    for n in range(1,len(reference)+1):
        if any(t<n for t in forced):break
        if score(task,calls[:n],reference[:n],model='prefix_broader')['valid']:prefix=n
        else:break
    ok=bool(official['valid']) and not forced and not resource
    return {'ok':ok,'official_valid':bool(official['valid']),'official':official,
      'strict_empty_turn_compliance':bool(empty['valid']),'strict_ok':ok and bool(empty['valid']),
      'prefix_turns':prefix,'turns':len(reference),'error_type':official.get('error_type')}


def rollout(task,library,client,tag,reference,use_skills):
    model='whole_v6';clear(model);history=[];all_calls=[];trace=[];contracts=[];recoveries=[]
    start=client.count;physical=client.physical_count;resource=None;forced=[]
    base=SYSTEM+compact_docs(task)+'\nFixed reminder: '+GENERIC+'\n'+FRAMING
    grammar=schema(task)
    try:
        for turn,requests in enumerate(task['question']):
            goal='\n'.join(m['content'] for m in requests)
            try:contract,error=plan_contract(task,history,goal,client,tag+f'/t{turn}/contract')
            except RuntimeError as e:
                if not str(e).startswith('Context truncated'):raise
                resource='context_truncated';all_calls.extend([[] for _ in task['question'][turn:]]);break
            contracts.append({'turn':turn,'permissions':contract,'validation_error':error})
            ledger=Ledger(contract);history.extend(requests);calls=[];step=0;replans=0
            last_error=None;attempted=set();finished=False
            while step<STEPS:
                if last_error is not None:
                    name=parse_call(last_error['call'])[0]
                    if replans<2:
                        deps=[]
                        if name in ledger.contract:
                            deps=[{'tool':name,'error':last_error['feedback'],
                              'root_request_evidence':ledger.contract[name]['root_request_evidence']}]
                        try:revised,error=plan_contract(task,history,goal,client,tag+f'/t{turn}/replan{replans}',deps)
                        except RuntimeError as e:
                            if not str(e).startswith('Context truncated'):raise
                            resource='context_truncated';break
                        replans+=1
                        if error is None:ledger.contract=revised
                        contracts.append({'turn':turn,'replan':replans,'permissions':revised,'validation_error':error})
                    key=last_error['call']
                    if use_skills and key not in attempted:
                        attempted.add(key)
                        def callback(call):
                            raw=execute([call],task,model)[0];calls.append([call]);return raw
                        repair=recover_in_place(task,last_error['call'],last_error['feedback'],library,
                            callback,[goal],budget=min(4,STEPS-step))
                        if repair['applied']:
                            recoveries.append({'turn':turn,'at_step':step,**repair})
                            for item,call in zip(repair['trace'],repair['calls']):
                                trace.append({'turn':turn,'step':step,'source':'skill','raw':None,'call':call,
                                  'feedback':item['feedback'],'blocked':None,'invalid':None,
                                  'executed':True,'mutation':False,'response':None,'prompt_sha256':None})
                                step+=1
                            history.append({'role':'user','content':'Bounded read-only recovery actually executed: '+
                              json.dumps({'status':repair['recovery_status'],'target_result':repair['target_result'],
                                  'public_trace':repair['trace'],'resume_current_request':True},ensure_ascii=False)})
                            last_error=None
                            if repair['calls']:continue
                    last_error=None
                system=base+'\nCurrent turn action ledger: '+json.dumps(ledger.view(),ensure_ascii=False)
                system+=('\nOnly listed state-changing operations are permitted. A blocked operation was '
                  'NOT executed. Do not claim it succeeded. Use actual returns; finish only when this '
                  'request is complete or no justified action is possible. Missing information may '
                  'require stopping tool use until the next user turn.')
                messages=[{'role':'system','content':system}]+history
                try:r=client.complete(messages,grammar,tag+f'/t{turn}/s{step}')
                except RuntimeError as e:
                    if not str(e).startswith('Context truncated'):raise
                    resource='context_truncated';break
                call=None;feedback=None;raw_feedback=None;semantic_guard=None;blocked=None;invalid=None;executed=False;mutation=False
                try:
                    call=call_text(r['raw'],task)
                    if call is not None:
                        name,args=parse_call(call);blocked=ledger.check(name,args)
                        if blocked:feedback=json.dumps({'error':blocked,'executed':False})
                        else:
                            raw_feedback=execute([call],task,model)[0];feedback=raw_feedback
                            _,semantic_guard=checked_feedback(name,raw_feedback);executed=True;calls.append([call])
                            ledger.record(name,args,feedback);mutation=effect(name,args)=='mutation'
                except (ValueError,TypeError,KeyError,SyntaxError) as e:
                    invalid=str(e);feedback='Invalid call: '+invalid
                item={'turn':turn,'step':step,'source':'model','raw':r['raw'],'call':call,'feedback':feedback,
                  'blocked':blocked,'invalid':invalid,'executed':executed,'mutation':mutation,'raw_feedback':raw_feedback,'semantic_guard':semantic_guard,
                  'response':r,'prompt_sha256':sha(json.dumps(messages,ensure_ascii=False))}
                trace.append(item);step+=1;history.append({'role':'assistant','content':r['raw']})
                if call is None and invalid is None:finished=True;break
                history.append({'role':'user','content':'Tool result: '+str(feedback)})
                from v3_controls import tool_failed
                if call and executed and tool_failed(feedback):last_error=item
            all_calls.append(calls)
            if not finished and resource is None:forced.append(turn)
            if resource or forced:
                all_calls.extend([[] for _ in task['question'][turn+1:]]);break
        row={'id':task['id'],'mode':'skills' if use_skills else 'baseline','domains':task['involved_classes'],
          'calls':all_calls,'trace':trace,'contracts':contracts,'recoveries':recoveries,
          'tool_calls':sum(len(t) for t in all_calls),'model_calls':client.count-start,
          'new_physical_calls':client.physical_count-physical,'resource_failure':resource,'forced_turns':forced,
          'skill_invocations':sum(bool(x['calls']) for x in recoveries),
          'skill_target_returns':sum(x['recovery_status']=='returned' for x in recoveries)}
        row.update(grade(task,all_calls,reference,forced,resource));return row
    finally:clear(model)
