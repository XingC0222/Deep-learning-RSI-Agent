"""Conservative in-place use of the unchanged learned V4 programs."""
from v3_controls import parse_call,tool_failed
from v3_memory import observation
from v4_env import FAMILIES
from v4_skill import get_skill,run_program
from v4_harness import InPlace as PreviousInPlace
from v4_agent import resume_outer_goal
from v6_guard import applicability,checked_feedback


class InPlace(PreviousInPlace):
    def call(self,name,args):
        value,error=super().call(name,args)
        item=self.trace[-1]
        feedback,issue=checked_feedback(name,item['feedback'])
        if issue:
            error=True;item['error']=True
        item['semantic_guard']=issue
        item['raw_feedback']=item['feedback']
        return value,error


def recover_in_place(task,failed_call,feedback,library,executor,pending_goals,budget=4):
    name,args=parse_call(failed_call)
    family=next((f for f,s in FAMILIES.items() if s['target']==name),None)
    empty={'returned':False,'value':None,'reason':'no_applicable_skill'}
    def defer(reason):
        return {**resume_outer_goal({**empty,'reason':reason},pending_goals),
          'applied':False,'calls':[],'trace':[],'defer_reason':reason}
    if family is None or not tool_failed(feedback):return defer('not_target_error')
    case={'id':task['id'],'family':family,'target':name,'input':args,
          'failure':feedback,'trigger':observation(failed_call,feedback)}
    skill=get_skill(library,case);env=InPlace(task,case,executor)
    if skill is None:return defer('no_matching_skill')
    applicable,reason=applicability(skill['program'],case)
    if not applicable:return defer(reason)
    if not {n['tool'] for n in skill['program']['steps']}<=env.allowed:return defer('unavailable_tool')
    if len(skill['program']['steps'])>budget:return defer('insufficient_remaining_budget')
    result=run_program(skill['program'],case,env,budget)
    return {**resume_outer_goal(result,pending_goals),'applied':True,'skill':skill['id'],
            'calls':env.calls,'trace':env.trace}
