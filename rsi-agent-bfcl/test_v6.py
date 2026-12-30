"""Real API guard checks. Scripted fixtures never seed an experiment."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch
from benchmark import ROOT,docs,execute,clear
from v4_env import task_for,call_string,decode
from v6_guard import applicability,checked_feedback
from v6_agent import Environment,run_case
from v6_harness import recover_in_place
from v6_full import rollout


class Script:
    def __init__(self,replies):self.replies=iter(replies);self.count=0;self.physical_count=0;self.inputs=[]
    def complete(self,messages,schema,tag,max_tokens=220):
        self.count+=1;self.physical_count+=1;self.inputs.append(deepcopy([messages,schema,max_tokens]))
        return {'raw':next(self.replies)}


class NoInference(Script):
    def __init__(self):super().__init__([])


FINISH='{"name":"finish","arguments":{}}'


class V6Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases=json.loads((ROOT/'v5_cases.json').read_text(encoding='utf8'))
        cls.library=json.loads((ROOT/'reference/v4-seed17/frozen.json').read_text(encoding='utf8'))['library']
        cls.names=next(c for c in cls.cases.values() if c['oracle']['recoverable'] and c['condition']=='both_names')
        cls.mixed=next(c for c in cls.cases.values() if c['oracle']['recoverable'] and c['condition']=='right_code')

    def test_names_can_use_unchanged_learned_program(self):
        before=deepcopy(self.library)
        row=run_case(self.names,self.library,NoInference(),'fixture')
        self.assertTrue(row['correct']);self.assertEqual(row['tool_calls'],3)
        self.assertEqual(row['model_calls'],0);self.assertIsNotNone(row['skill_used'])
        self.assertEqual(self.library,before)

    def test_mixed_input_deferred_before_any_program_call(self):
        reply=json.dumps({'name':self.mixed['target'],'arguments':self.mixed['oracle']['canonical_arguments']})
        a,b=Script([reply]),Script([reply])
        ra=run_case(self.mixed,{},a,'fixture');rb=run_case(self.mixed,self.library,b,'fixture')
        self.assertTrue(ra['correct']);self.assertTrue(rb['correct'])
        self.assertEqual(ra['calls'],rb['calls']);self.assertEqual(a.inputs,b.inputs)
        self.assertIsNone(rb['skill_used']);self.assertIn('identifier_shaped_input',rb['applicability'])

    def test_identifier_shape_does_not_prove_validity(self):
        case=deepcopy(self.names);case['input']['travel_from']='ZZZ'
        skill=next(s for s in self.library.values() if s['target']==case['target'])
        self.assertFalse(applicability(skill['program'],case)[0])
        row=run_case(case,self.library,Script([FINISH]),'fixture')
        self.assertFalse(row['correct']);self.assertFalse(row['returned'])

    def test_unknown_actual_lookup_is_error_in_both_policies(self):
        case=deepcopy(self.names);case['input']['travel_from']='Atlantis'
        env=Environment(case)
        try:
            value,error=env.call('get_nearest_airport_by_city',{'location':'Atlantis'})
            self.assertTrue(error);self.assertEqual(value,{'nearest_airport':'Unknown'})
            self.assertEqual(env.trace[-1]['semantic_guard'],'invalid_lookup_identifier')
            self.assertEqual(decode(env.trace[-1]['raw_feedback']),{'nearest_airport':'Unknown'})
        finally:env.close()

    def test_zero_zip_and_valid_returns_are_distinguished(self):
        _,issue=checked_feedback('get_zipcode_based_on_city','{"zipcode":"00000"}')
        self.assertEqual(issue,'invalid_lookup_identifier')
        text='{"zipcode":"83214"}'
        self.assertEqual(checked_feedback('get_zipcode_based_on_city',text),(text,None))

    def test_ordinary_actor_receives_unchanged_actual_feedback(self):
        from v4_agent import react as original_react
        from v5_local import Environment as OldEnvironment
        from v6_agent import react as repaired_react
        case=self.mixed
        code=case['input']['travel_to']
        replies=[json.dumps({'name':case['target'],'arguments':case['input']}),
                 json.dumps({'name':'get_nearest_airport_by_city','arguments':{'location':code}}),FINISH]
        a,b=Script(replies),Script(replies)
        old,new=OldEnvironment(case,'fixture_old'),Environment(case,'fixture_new')
        try:
            original_react(case,old,a,'fixture');repaired_react(case,new,b,'fixture')
            self.assertEqual(a.inputs,b.inputs)
            self.assertEqual(old.calls,new.calls)
            self.assertTrue(new.trace[1]['error']);self.assertFalse(old.trace[1]['error'])
        finally:old.close();new.close()

    def test_failed_program_falls_back_with_actual_trace_and_budget(self):
        case=deepcopy(self.names);case['input']['travel_from']='Atlantis'
        client=Script([FINISH]);row=run_case(case,self.library,client,'fixture')
        self.assertTrue(row['fallback_used']);self.assertIsNotNone(row['skill_used'])
        self.assertEqual(row['tool_calls'],1);self.assertEqual(row['model_calls'],1)
        self.assertFalse(row['returned']);self.assertNotIn(case['target'],row['calls'][0])
        prompt=json.dumps(client.inputs[0])
        self.assertIn('prior_actual_recovery_calls',prompt);self.assertIn('remaining_tool_calls',prompt)
        self.assertNotIn('canonical_arguments',prompt);self.assertNotIn('oracle',prompt)

    def test_fallback_can_continue_after_a_runtime_failure(self):
        # Force a bounded execution failure, not a benchmark answer, in the fixture.
        reply=json.dumps({'name':self.names['target'],'arguments':self.names['oracle']['canonical_arguments']})
        with patch('v6_agent.run_program',return_value={'returned':False,'value':None,'reason':'fixture_runtime_error'}):
            row=run_case(self.names,self.library,Script([reply]),'fixture')
        self.assertTrue(row['fallback_used']);self.assertTrue(row['correct'])

    def test_equal_value_on_wrong_arguments_cannot_pass(self):
        case=deepcopy(self.names);env=Environment(case)
        try:
            other=next(c for c in self.cases.values() if c['oracle']['recoverable'] and c['pair_group']!=case['pair_group'])
            args=deepcopy(other['oracle']['canonical_arguments'])
            value,error=env.call(case['target'],args)
            self.assertFalse(error)
            case['oracle']['expected']=value
            row=env.grade({'returned':True,'value':value})
            self.assertFalse(row['correct']);self.assertTrue(row['false_success'])
        finally:env.close()

    def test_environment_enforces_tool_budget_before_execution(self):
        env=Environment(self.names)
        try:
            for _ in range(4):env.call('get_nearest_airport_by_city',{'location':'London'})
            with self.assertRaises(ValueError):env.call('get_nearest_airport_by_city',{'location':'Paris'})
            self.assertEqual(len(env.calls),4)
        finally:env.close()

    def test_ready_controls_never_need_model_or_skill(self):
        for case in self.cases.values():
            if case['initial_failed']:continue
            for library in ({},self.library):
                row=run_case(case,library,NoInference(),'fixture')
                self.assertTrue(row['correct']);self.assertIsNone(row['skill_used'])

    def test_in_place_guard_preserves_pending_goal_and_executes_nothing(self):
        task=task_for(self.mixed);calls=[]
        r=recover_in_place(task,call_string(self.mixed['target'],self.mixed['input']),
            self.mixed['failure'],self.library,lambda call:calls.append(call),['continue requested work'])
        self.assertFalse(r['applied']);self.assertEqual(calls,[])
        self.assertEqual(r['pending_goals'],['continue requested work']);self.assertTrue(r['resume_main'])

    def test_full_hook_still_returns_to_outer_agent(self):
        c=self.names;task=task_for(c);task['question']=[[{'role':'user','content':'Find the requested flight cost.'}]]
        reply=json.dumps({'name':c['target'],'arguments':c['input']})
        client=Script([reply,FINISH])
        reference=[[call_string(c['target'],c['oracle']['canonical_arguments'])]]
        with patch('v6_full.plan_contract',return_value=({},None)):
            row=rollout(task,self.library,client,'fixture',reference,True)
        self.assertTrue(row['ok']);self.assertEqual(row['skill_target_returns'],1)
        self.assertEqual(row['tool_calls'],4);self.assertEqual(client.count,2)

    def test_full_insufficient_budget_does_not_execute_partial_program(self):
        c=self.names;task=task_for(c);calls=[]
        r=recover_in_place(task,call_string(c['target'],c['input']),c['failure'],
            self.library,lambda call:calls.append(call),['continue'],budget=2)
        self.assertFalse(r['applied']);self.assertEqual(calls,[])


if __name__=='__main__':unittest.main()
