"""Three matched-budget recovery policies. Only persistent retains programs."""
import json
from benchmark import call_text
from v2_actor import schema
from v4_env import Environment,public_case,task_for
from v4_skill import program_schema,compile_program,run_program,get_skill
from v3_controls import parse_call

MAX_REQUESTS=4


def react(case,env,client,tag):
    system=('Recover only the failed read-only query. Use the current inputs and actual tool returns. '
      'Use available lookup tools when an identifier representation is wrong. Never invent identifiers, '
      'answers or additional goals. Output one JSON name/arguments call. Call finish if no recovery '
      'is possible. The recovery stops as soon as the target returns a non-error result. '
      'You have at most four tool calls and four model requests, the same as other conditions.')
    history=[{'role':'system','content':system},
             {'role':'user','content':json.dumps(public_case(case),ensure_ascii=False)}]
    for step in range(MAX_REQUESTS):
        if len(env.calls)>=4:break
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


def ephemeral(case,env,client,tag):
    system=('Generate a short executable recovery program for ONLY the failed target query. '
      'Return {"steps":[{"tool":...,"args":{parameter:reference,...}},...]}. '
      'Arguments are VARIABLE REFERENCES, not actual city names, codes, dates, numbers or enum literals. '
      'input.FIELD references an original failed argument. stepN.FIELD references a field returned by '
      'an EARLIER step, using zero-based indices. Use actual lookup APIs to resolve representations. '
      'Every helper output must feed a later step leading to the target. The final step must retry '
      'the original target tool; it may appear only once. No unrelated operations or explanations. '
      'At most four steps. Stop the subprogram immediately after the target returns. This return '
      'does not finish any other goals in an outer user request.')
    system+=' Return steps=[] to abstain if there is no justified recovery or insufficient remaining budget.'
    history=[{'role':'system','content':system},
             {'role':'user','content':json.dumps(public_case(case),ensure_ascii=False)}]
    attempts=[]
    for step in range(MAX_REQUESTS):
        if len(env.calls)>=4:break
        response=client.complete(history,program_schema(case),tag+f'/program/{step}',max_tokens=550)
        try:
            obj=json.loads(response['raw'])
            if obj=={'steps':[]}:return {'returned':False,'value':None,'reason':'abstain','attempted_programs':attempts}
            program=compile_program(obj,case)
            result=run_program(program,case,env,budget=4-len(env.calls))
            attempts.append({'program':program,'result':result})
            if result['returned']:return {**result,'attempted_programs':attempts}
            error=result['reason']
        except (ValueError,TypeError,KeyError) as e:error=str(e)
        history.extend([{'role':'assistant','content':response['raw']},
          {'role':'user','content':json.dumps({'validation_error':error,'remaining_tool_calls':4-len(env.calls),
                         'public_trace':env.trace},ensure_ascii=False)}])
    return {'returned':False,'value':None,'reason':'budget_or_invalid_program','attempted_programs':attempts}


def run_case(case,mode,library,client,tag):
    if mode not in ('react','ephemeral','persistent'):raise ValueError('Unknown condition')
    env=Environment(case);start=client.count;physical=client.physical_count;skill=None
    try:
        try:
            if mode=='react':result=react(case,env,client,tag)
            else:
                skill=get_skill(library,case) if mode=='persistent' else None
                result=run_program(skill['program'],case,env) if skill else ephemeral(case,env,client,tag)
        except RuntimeError as e:
            if not str(e).startswith('Context truncated'):raise
            result={'returned':False,'value':None,'reason':'context_truncated'}
        row=env.grade(result)
        row.update(id=case['id'],family=case['family'],mode=mode,model_calls=client.count-start,
          new_physical_calls=client.physical_count-physical,skill_used=skill['id'] if skill else None,
          skill_version=skill['version'] if skill else None,initial_feedback=env.initial_feedback)
        return row
    finally:env.close()


def resume_outer_goal(recovery_result,pending_goals):
    """No free-form success claims and no forced finish of the outer request."""
    return {'resume_main':True,'pending_goals':list(pending_goals),
      'recovery_status':'returned' if recovery_result['returned'] else 'failed',
      'target_result':recovery_result['value'] if recovery_result['returned'] else None}
