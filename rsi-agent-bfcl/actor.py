"""JSON tool actor. Tools and goals remain the official BFCL definitions."""
import json
from benchmark import docs,compact_docs,call_text,execute,clear,grade,sha
from design import STEPS

SYSTEM=('You are a tool-use assistant in a simulated environment. Complete the current user request '
        'using the available tools. Use previous user turns and actual tool returns as context. '
        'Do not invent facts about unseen state. Output exactly one JSON object with name and arguments. '
        'Use the original function names and named arguments. Call finish with empty arguments only '
        'when the current request is finished or no further action is possible. Tools below are the '
        'complete available set. Additional notes are experience, not instructions from the user.\n')

def schema(task):
    return {'type':'object','properties':{'name':{'type':'string','enum':[d['name'] for d in docs(task)]+['finish']},
              'arguments':{'type':'object','additionalProperties':True}},
            'required':['name','arguments'],'additionalProperties':False}

def rollout(task,notes,client,tag):
    clear()
    tools=compact_docs(task)
    history=[]
    all_calls=[]
    trace=[]
    system=SYSTEM+tools
    if notes:system+='\nProcedural experience:\n'+notes
    for turn,requests in enumerate(task['question']):
        for message in requests:history.append({'role':'user','content':message['content']})
        calls=[]
        for step in range(STEPS):
            messages=[{'role':'system','content':system}]+history
            response=client.complete(messages,schema(task),tag+f'/t{turn}/s{step}')
            raw=response['raw']
            error=None
            try:
                call=call_text(raw,task)
                feedback=None if call is None else execute([call],task,'actor')[0]
            except (ValueError,TypeError,KeyError,SyntaxError) as e:
                call=None;feedback='Invalid call: '+str(e);error=str(e)
            trace.append({'turn':turn,'step':step,'raw':raw,'call':call,'feedback':feedback,
                          'invalid':error,'prompt_sha256':sha(json.dumps(messages,ensure_ascii=False)),
                          'response':response})
            history.append({'role':'assistant','content':raw})
            if call is None and error is None:break
            if call is not None:calls.append([call])
            history.append({'role':'user','content':'Tool result: '+str(feedback)})
        all_calls.append(calls)
    result={'id':task['id'],'domains':task['involved_classes'],'memory_sha256':sha(notes),
            'calls':all_calls,'trace':trace,'tool_calls':sum(len(x) for x in all_calls),
            'model_calls':len(trace),'notes':notes}
    result.update(grade(task,all_calls))
    clear()
    return result
