"""Bounded repair regression: identical agent with empty or learned library."""
import json
from benchmark import call_text
from v2_actor import schema
from v3_controls import parse_call
from v4_env import public_case,task_for,decode
from v4_skill import get_skill,run_program
from v5_local import Environment as PreviousEnvironment
from v6_guard import applicability,checked_feedback

TOOLS=4
MODELS=4
SYSTEM=('Recover only the failed read-only query. Use the current inputs and actual tool returns. '
  'Use available lookup tools when an identifier representation is wrong. Never invent identifiers, '
  'answers or additional goals. Output one JSON name/arguments call. Call finish if no recovery '
  'is possible. The recovery stops as soon as the target returns a non-error result. '
  'You have at most four tool calls and four model requests, the same as other conditions.')


class Environment(PreviousEnvironment):
    def __init__(self,case,model='local_v6'):
        super().__init__(case,model)

    def call(self,name,args):
        if len(self.calls)>=TOOLS:raise ValueError('Recovery tool budget exhausted; call was NOT executed')
        value,error=super().call(name,args)
        item=self.trace[-1];raw=item['feedback'];feedback,issue=checked_feedback(name,raw)
        item['raw_feedback']=raw;item['semantic_guard']=issue
        if issue:
            # Preserve the actual API reply seen by the ordinary actor.
            # The separate error flag stops a fixed program from consuming it.
            error=True;item['error']=True
        return value,error

    def grade(self,result):
        row=super().grade(result)
        if row['recovery_success']:
            # Equal prices on different routes must not accidentally earn credit.
            last=self.trace[-1]
            bound=last['tool']==self.case['target'] and last['args']==self.case['oracle']['canonical_arguments']
            if not bound:row.update(correct=False,recovery_success=False,false_success=True)
        return row


def react(case,env,client,tag):
    history=[{'role':'system','content':SYSTEM},
             {'role':'user','content':json.dumps(public_case(case),ensure_ascii=False)}]
    if env.calls:
        history.append({'role':'user','content':json.dumps({
            'prior_actual_recovery_calls':env.trace,'remaining_tool_calls':TOOLS-len(env.calls),
            'goal_unchanged':True,'instruction':'The earlier program did not complete the query. '
                'Use actual returns; do not treat failure of a program as proof that the task is impossible.'},ensure_ascii=False)})
    for step in range(MODELS):
        if len(env.calls)>=TOOLS:break
        response=client.complete(history,schema(task_for(case)),tag+f'/react/{step}')
        try:
            call=call_text(response['raw'],task_for(case))
            if call is None:return {'returned':False,'value':None,'reason':'finish'}
            name,args=parse_call(call);value,error=env.call(name,args)
        except (ValueError,TypeError,KeyError,SyntaxError) as e:
            value={'error':'invalid action: '+str(e)};error=True;name=None
        history.extend([{'role':'assistant','content':response['raw']},
          {'role':'user','content':'Actual tool return: '+json.dumps(value,ensure_ascii=False)}])
        if name==case['target'] and not error:return {'returned':True,'value':value,'reason':'target_return'}
    return {'returned':False,'value':None,'reason':'budget'}


def run_case(case,library,client,tag):
    env=Environment(case);start=client.count;physical=client.physical_count
    skill=None;decision=None;used=False;fallback=False;program_result=None
    # The actor receives only these fields, never the grader's oracle.
    public={k:case[k] for k in ('id','family','target','input','failure','trigger')}
    try:
        try:
            if not env.initial_failed:
                result={'returned':True,'value':decode(env.initial_feedback),'reason':'initial_query_already_valid'}
            else:
                skill=get_skill(library,public)
                applicable,decision=applicability(skill['program'],public) if skill else (False,'no_matching_skill')
                result=None
                if applicable:
                    program_result=run_program(skill['program'],public,env,budget=TOOLS-len(env.calls))
                    used=bool(env.calls)
                    if program_result['returned']:result=program_result
                if result is None:
                    fallback=bool(program_result is not None)
                    result=react(public,env,client,tag)
        except RuntimeError as e:
            if not str(e).startswith('Context truncated'):raise
            result={'returned':False,'value':None,'reason':'context_truncated'}
        row=env.grade(result)
        row.update(id=case['id'],family=case['family'],condition=case['condition'],
          mode='skills' if library else 'baseline',model_calls=client.count-start,
          new_physical_calls=client.physical_count-physical,
          skill_used=skill['id'] if skill and used else None,
          skill_matched=skill['id'] if skill else None,applicability=decision,
          program_result=program_result,fallback_used=fallback,initial_feedback=env.initial_feedback)
        assert row['tool_calls']<=TOOLS and row['model_calls']<=MODELS
        return row
    finally:env.close()
