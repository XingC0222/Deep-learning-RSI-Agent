"""Behavioral checks; fixture skills never seed the actual learning library."""
from copy import deepcopy
import json
import unittest
from benchmark import ROOT,tasks,execute,clear
from v4_env import Environment,FAMILIES,public_case
from v4_skill import compile_program,run_program,abstract_trace,patch_skill,get_skill
from v4_agent import resume_outer_goal
from v4_experiment import gate
from v4_harness import recover_in_place


def fixture(case):
    s=FAMILIES[case['family']];a,b=s['pair_args'];lookup=s['lookup']
    return {'steps':[{'tool':lookup,'args':{s['lookup_arg']:'input.'+a}},
      {'tool':lookup,'args':{s['lookup_arg']:'input.'+b}},
      {'tool':case['target'],'args':{k:('step0.'+s['lookup_field'] if k==a else
         'step1.'+s['lookup_field'] if k==b else 'input.'+k) for k in case['input']}}]}


def row(uid,correct,model,tools,skill=None):
    return {'id':uid,'correct':correct,'model_calls':model,'tool_calls':tools,'calls':list(range(tools)),
            'skill_used':skill,'false_success':False,'state_unchanged':True}


class V4Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases=json.loads((ROOT/'v4_cases.json').read_text(encoding='utf8'))
        cls.plan=json.loads((ROOT/'v4_design.json').read_text(encoding='utf8'))
        cls.pos=next(c for c in cls.cases.values() if c['family']=='distance' and c['oracle']['recoverable'])

    def test_inputs_are_group_disjoint(self):
        groups=[{self.cases[u]['pair_group'] for u in ids} for ids in self.plan['splits'].values()]
        self.assertFalse(groups[0]&groups[1]);self.assertFalse(groups[0]&groups[2]);self.assertFalse(groups[1]&groups[2])

    def test_prior_exposure_is_explicit_and_audited(self):
        self.assertEqual(self.plan['test_historically_unlogged_pairs'],15)
        self.assertTrue(all(not self.cases[u]['previously_logged_pair'] for u in self.plan['splits']['test']))
        self.assertIn('NOT original BFCL',self.plan['data_kind'])

    def test_checker_fields_never_enter_agent_view(self):
        p=public_case(self.pos)
        self.assertEqual(set(p),{'target_tool','failed_arguments','tool_error','goal','tools'})
        self.assertNotIn('oracle',p);self.assertNotIn('canonical_arguments',json.dumps(p))

    def test_fixture_executes_real_tools_and_stops_at_target(self):
        env=Environment(self.pos,'unit4')
        try:
            result=run_program(fixture(self.pos),self.pos,env);r=env.grade(result)
            self.assertTrue(r['recovery_success']);self.assertEqual(r['tool_calls'],3)
            self.assertTrue(r['state_unchanged']);self.assertEqual(env.trace[-1]['tool'],self.pos['target'])
        finally:env.close()

    def test_no_extra_fuel_work_is_executable(self):
        p=fixture(self.pos);p['steps'].append({'tool':'fillFuelTank','args':{'fuelAmount':'input.cityA'}})
        with self.assertRaises(ValueError):compile_program(p,self.pos)

    def test_unrelated_read_suffix_and_dead_nodes_are_rejected(self):
        p=fixture(self.pos)
        p['steps'].insert(2,{'tool':'gallon_to_liter','args':{'gallon':'step0.zipcode'}})
        with self.assertRaises(ValueError):compile_program(p,self.pos)

    def test_hardcoded_instance_values_are_rejected(self):
        p=fixture(self.pos);p['steps'][0]['args']['city']='San Francisco'
        with self.assertRaises(ValueError):compile_program(p,self.pos)

    def test_forward_and_unknown_field_references_are_rejected(self):
        p=fixture(self.pos);p['steps'][0]['args']['city']='step1.zipcode'
        with self.assertRaises(ValueError):compile_program(p,self.pos)
        p=fixture(self.pos);p['steps'][2]['args']['cityA']='step0.nonexistent'
        with self.assertRaises(ValueError):compile_program(p,self.pos)

    def test_program_budget_is_enforced_before_execution(self):
        env=Environment(self.pos,'unit4')
        try:
            r=run_program(fixture(self.pos),self.pos,env,budget=2)
            self.assertFalse(r['returned']);self.assertEqual(env.calls,[])
        finally:env.close()

    def test_verified_trace_abstracts_without_copying_answers(self):
        env=Environment(self.pos,'unit4')
        try:
            result=run_program(fixture(self.pos),self.pos,env)
            self.assertTrue(env.grade(result)['recovery_success'])
            inferred=abstract_trace(self.pos,env.trace)
        finally:env.close()
        self.assertEqual(inferred,fixture(self.pos))
        text=json.dumps(inferred)
        self.assertTrue(all(value not in text for value in self.pos['input'].values()))

    def test_inherited_skill_binds_new_inputs(self):
        p=fixture(self.pos);other=next(c for c in self.cases.values() if c['family']=='distance'
            and c['oracle']['recoverable'] and c['input']!=self.pos['input'])
        library,change=patch_skill({},self.pos,p,self.pos['id'],1)
        self.assertEqual(change['action'],'add');self.assertIsNotNone(get_skill(library,other))
        env=Environment(other,'unit4')
        try:self.assertTrue(env.grade(run_program(p,other,env))['recovery_success'])
        finally:env.close()

    def test_abstaining_everywhere_does_not_pass_negative_controls(self):
        case=next(c for c in self.cases.values() if not c['oracle']['recoverable'])
        env=Environment(case,'unit4')
        try:self.assertFalse(env.grade({'returned':False,'value':None})['correct'])
        finally:env.close()

    def test_negative_control_requires_actual_correctly_bound_failure(self):
        case=next(c for c in self.cases.values() if not c['oracle']['recoverable'])
        env=Environment(case,'unit4')
        try:
            r=env.grade(run_program(fixture(case),case,env))
            self.assertTrue(r['correct']);self.assertTrue(r['verified_negative']);self.assertFalse(r['recovery_success'])
        finally:env.close()

    def test_invented_success_is_not_a_correct_result(self):
        env=Environment(self.pos,'unit4')
        try:
            r=env.grade({'returned':True,'value':{'distance':-1}})
            self.assertFalse(r['correct']);self.assertTrue(r['false_success'])
        finally:env.close()

    def test_recovery_return_does_not_finish_outer_goals(self):
        goals=['calculate requested fuel after distance']
        r=resume_outer_goal({'returned':True,'value':{'distance':10}},goals)
        self.assertTrue(r['resume_main']);self.assertEqual(r['pending_goals'],goals)
        failed=resume_outer_goal({'returned':False,'value':{'claimed':'success'}},goals)
        self.assertIsNone(failed['target_result'])

    def test_in_place_recovery_preserves_outer_world_and_pending_work(self):
        task=deepcopy(tasks()['multi_turn_base_98']);model='outer_unit4';clear(model)
        root="estimate_distance(cityA='Silverpine',cityB='Oakendale')"
        library,_=patch_skill({},self.pos,fixture(self.pos),self.pos['id'],1)
        try:
            execute(["lockDoors(unlock=False,door=['driver'])"],task,model)
            before=execute(["displayCarStatus(option='doors')"],task,model)[0]
            error=execute([root],task,model)[0]
            goals=['calculate fuel only if separately requested']
            r=recover_in_place(task,root,error,library,lambda s:execute([s],task,model)[0],goals)
            self.assertTrue(r['applied']);self.assertEqual(r['target_result'],{'distance':1053.0})
            self.assertEqual(r['pending_goals'],goals);self.assertTrue(r['resume_main'])
            self.assertEqual(len(r['calls']),3)
            self.assertNotIn('fillFuelTank',' '.join(r['calls']))
            self.assertEqual(before,execute(["displayCarStatus(option='doors')"],task,model)[0])
        finally:clear(model)

    def test_missing_outer_tool_cannot_be_bypassed_by_a_saved_skill(self):
        task=deepcopy(tasks()['multi_turn_base_98'])
        task.setdefault('excluded_function',[]).append('get_zipcode_based_on_city')
        root="estimate_distance(cityA='Silverpine',cityB='Oakendale')"
        library,_=patch_skill({},self.pos,fixture(self.pos),self.pos['id'],1)
        calls=[]
        r=recover_in_place(task,root,'{"error":"distance not found in database."}',library,
                           lambda s:calls.append(s),['continue'])
        self.assertFalse(r['applied']);self.assertEqual(calls,[])

    def test_efficiency_gain_is_allowed_but_not_mislabeled_accuracy(self):
        r=gate([row('x',True,2,3)],[row('x',True,0,3,'learned')])
        self.assertTrue(r['accept']);self.assertEqual(r['reason'],'efficiency');self.assertEqual(r['gained'],[])

    def test_regression_rejects_candidate(self):
        r=gate([row('x',True,2,3)],[row('x',False,0,3,'learned')])
        self.assertFalse(r['accept'])

    def test_unattributed_noise_cannot_be_accepted(self):
        r=gate([row('x',False,2,3)],[row('x',True,1,3)])
        self.assertFalse(r['accept'])


if __name__=='__main__':unittest.main()
