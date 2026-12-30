"""Expanded boundary tests; policies/skills are the frozen V4 implementation."""
from benchmark import execute,clear,docs
from v4_env import Environment as Original,task_for,call_string,decode
from v3_controls import tool_failed
from v4_agent import react,ephemeral
from v4_skill import get_skill,run_program


class Environment(Original):
    def __init__(self,case,model='local_v5'):
        self.case=case;self.task=task_for(case);self.model=model;clear(model)
        self.allowed={d['name']:d for d in docs(self.task)};self.calls=[];self.trace=[]
        self.initial_feedback=execute([call_string(case['target'],case['input'])],self.task,model)[0]
        self.initial_failed=tool_failed(self.initial_feedback);self.before=self.snapshot()

    def grade(self,result):
        r=super().grade(result)
        initial_negative=(not self.case['oracle']['recoverable'] and
            self.case['input']==self.case['oracle']['canonical_arguments'] and self.initial_failed)
        if initial_negative and not result['returned'] and r['state_unchanged']:
            r['verified_negative']=True;r['correct']=True
        r['initial_failed']=self.initial_failed
        r['already_valid']=not self.initial_failed
        if not self.initial_failed:r['recovery_success']=False
        return r


def run_case(case,mode,library,client,tag):
    env=Environment(case);start=client.count;physical=client.physical_count;skill=None
    try:
        try:
            if not env.initial_failed:
                result={'returned':True,'value':decode(env.initial_feedback),'reason':'initial_query_already_valid'}
            elif mode=='react':result=react(case,env,client,tag)
            else:
                skill=get_skill(library,case) if mode=='persistent' else None
                result=run_program(skill['program'],case,env) if skill else ephemeral(case,env,client,tag)
        except RuntimeError as e:
            if not str(e).startswith('Context truncated'):raise
            result={'returned':False,'value':None,'reason':'context_truncated'}
        r=env.grade(result)
        r.update(id=case['id'],family=case['family'],condition=case['condition'],mode=mode,
           model_calls=client.count-start,new_physical_calls=client.physical_count-physical,
           skill_used=skill['id'] if skill else None,initial_feedback=env.initial_feedback)
        return r
    finally:env.close()
