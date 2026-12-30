"""In-place adapter: a learned read-only subprogram returns to its caller.

No checker data, no environment reset, and no finish command for the outer agent.
The caller supplies its own actual tool executor and retains remaining goals.
"""
from benchmark import docs,call_text
import json
from v3_controls import parse_call,tool_failed
from v3_memory import observation
from v4_env import FAMILIES,decode,call_string
from v4_skill import get_skill,run_program
from v4_agent import resume_outer_goal


class InPlace:
    def __init__(self,task,case,executor):
        permitted=set(FAMILIES[case['family']]['tools'])
        self.allowed={d['name'] for d in docs(task)}&permitted
        self.task=task;self.executor=executor;self.calls=[];self.trace=[]

    def call(self,name,args):
        if name not in self.allowed:raise ValueError('Recovery tool not available to the outer task')
        call=call_text(json.dumps({'name':name,'arguments':args}),self.task)
        text=self.executor(call);value=decode(text);error=tool_failed(text)
        self.calls.append(call);self.trace.append({'tool':name,'args':args,'feedback':text,'value':value,'error':error})
        return value,error


def recover_in_place(task,failed_call,feedback,library,executor,pending_goals,budget=4):
    name,args=parse_call(failed_call)
    family=next((f for f,s in FAMILIES.items() if s['target']==name),None)
    empty={'returned':False,'value':None,'reason':'no_applicable_skill'}
    if family is None or not tool_failed(feedback):
        return {**resume_outer_goal(empty,pending_goals),'applied':False,'calls':[],'trace':[]}
    case={'id':task['id'],'family':family,'target':name,'input':args,
          'failure':feedback,'trigger':observation(failed_call,feedback)}
    skill=get_skill(library,case);env=InPlace(task,case,executor)
    if skill is None or not {n['tool'] for n in skill['program']['steps']}<=env.allowed:
        return {**resume_outer_goal(empty,pending_goals),'applied':False,'calls':[],'trace':[]}
    result=run_program(skill['program'],case,env,budget)
    return {**resume_outer_goal(result,pending_goals),'applied':True,'skill':skill['id'],
            'calls':env.calls,'trace':env.trace}
