"""Contract -> decide -> guard -> execute -> observe -> narrowly scoped recovery."""
import json
from benchmark import compact_docs,call_text,execute,clear,grade,sha
from actor import SYSTEM
from design import GENERIC
from v2_actor import schema,FRAMING
from v3_controls import plan_contract,Ledger,parse_call,effect
from v3_memory import observation,retrieve,card_text

STEPS=10


def rollout(task,bank,client,tag,mode='full'):
    if mode not in ('fixed','full'):raise ValueError('Unknown V3 condition')
    clear();history=[];all_calls=[];trace=[];contracts=[];resource_failure=None
    start=client.count;physical_start=client.physical_count
    base=SYSTEM+compact_docs(task)+'\nFixed reminder: '+GENERIC+'\n'+FRAMING
    grammar=schema(task)
    try:
        for turn,requests in enumerate(task['question']):
            goal='\n'.join(m['content'] for m in requests)
            try:contract,error=plan_contract(task,history,goal,client,tag+f'/t{turn}/contract')
            except RuntimeError as e:
                if not str(e).startswith('Context truncated'):raise
                resource_failure='context_truncated';all_calls.extend([[] for _ in task['question'][turn:]]);break
            contracts.append({'turn':turn,'permissions':contract,'validation_error':error})
            ledger=Ledger(contract);history.extend(requests);calls=[];turn_trace=[];replans=0
            for step in range(STEPS):
                if (turn_trace and turn_trace[-1].get('observation') and
                    turn_trace[-1]['observation']['kind']=='tool_error' and replans<2):
                    # Actual dependency errors can justify prerequisites missing
                    # from the initial contract. All arms get the same chance.
                    failed=turn_trace[-1];failed_name=parse_call(failed['call'])[0]
                    dependencies=[]
                    if failed_name in ledger.contract:
                        dependencies=[{'tool':failed_name,'error':failed['feedback'],
                            'root_request_evidence':ledger.contract[failed_name]['root_request_evidence']}]
                    try:
                        revised,error=plan_contract(task,history,goal,client,tag+f'/t{turn}/replan{replans}',dependencies)
                    except RuntimeError as e:
                        if not str(e).startswith('Context truncated'):raise
                        resource_failure='context_truncated';break
                    replans+=1
                    if error is None:ledger.contract=revised
                    contracts.append({'turn':turn,'replan':replans,'permissions':revised,'validation_error':error})
                picked=[] if mode=='fixed' else retrieve(bank,task,turn_trace,step)
                system=base+'\nCurrent turn action ledger: '+json.dumps(ledger.view(),ensure_ascii=False)
                system+=('\nOnly listed state-changing operations are allowed. Successful operations consume '
                  'their budget. A blocked attempt has not been executed. Repair it or finish if the request '
                  'is already satisfied. A negative information result can be a complete answer. The ledger '
                  'does not prove that all information goals are complete; use the actual user request.')
                if picked:system+='\nObserved-error recovery:\n'+'\n'.join(card_text(c) for c in picked)
                messages=[{'role':'system','content':system}]+history
                try:response=client.complete(messages,grammar,tag+f'/t{turn}/s{step}')
                except RuntimeError as e:
                    if not str(e).startswith('Context truncated'):raise
                    resource_failure='context_truncated';break
                call=None;feedback=None;blocked=None;invalid=None;executed=False;mutation=False
                try:
                    call=call_text(response['raw'],task)
                    if call is not None:
                        name,args=parse_call(call);blocked=ledger.check(name,args)
                        if blocked:feedback=json.dumps({'error':blocked,'executed':False})
                        else:
                            feedback=execute([call],task,'actor_v3')[0];executed=True
                            ledger.record(name,args,feedback);calls.append([call])
                            mutation=effect(name,args)=='mutation'
                except (ValueError,TypeError,KeyError,SyntaxError) as e:
                    invalid=str(e);feedback='Invalid call: '+invalid
                event={'turn':turn,'step':step,'raw':response['raw'],'call':call,'feedback':feedback,
                  'blocked':blocked,'invalid':invalid,'executed':executed,'mutation':mutation,
                  'observation':observation(call,feedback,blocked) if call else None,
                  'retrieved':[{'id':c['id'],'version':c['version']} for c in picked],
                  'memory_text':[card_text(c) for c in picked],
                  'prompt_sha256':sha(json.dumps(messages,ensure_ascii=False)),'response':response}
                trace.append(event);turn_trace.append(event)
                history.append({'role':'assistant','content':response['raw']})
                if call is None and invalid is None:break
                history.append({'role':'user','content':'Tool result: '+str(feedback)})
            all_calls.append(calls)
            if resource_failure:
                all_calls.extend([[] for _ in task['question'][turn+1:]]);break
        result={'id':task['id'],'domains':task['involved_classes'],'mode':mode,
          'bank_sha256':sha(json.dumps(bank,sort_keys=True)),'contracts':contracts,'calls':all_calls,'trace':trace,
          'tool_calls':sum(len(x) for x in all_calls),'model_calls':client.count-start,
          'new_physical_calls':client.physical_count-physical_start,'resource_failure':resource_failure,
          'invalid_outputs':sum(bool(t['invalid']) for t in trace),
          'blocked_attempts':sum(bool(t['blocked']) for t in trace),
          'duplicate_blocks':sum(t['blocked']=='duplicate_mutation' for t in trace),
          'mutation_calls':sum(t['mutation'] for t in trace)}
        result.update(grade(task,all_calls));return result
    finally:clear()
