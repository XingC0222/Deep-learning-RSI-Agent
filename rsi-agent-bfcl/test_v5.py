"""Boundary and grader checks before the frozen broader evaluation."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch
from benchmark import ROOT,sha
from v5_data import build_local,select_full,public_bank,public_answers,verify_external
from v5_local import run_case,Environment
from v4_env import public_case
from v4_env import task_for,call_string
from v5_full import grade,rollout


class NoInference:
    count=0
    physical_count=0
    def complete(self,*args,**kwargs):
        raise AssertionError('This case should not need inference')


class Script:
    def __init__(self):self.count=0;self.physical_count=0;self.requests=[]
    def complete(self,messages,schema,tag,max_tokens=220):
        self.requests.append(deepcopy([messages,schema,max_tokens]));self.count+=1;self.physical_count+=1
        raw='{"mutations":[]}' if '/contract' in tag else '{"name":"finish","arguments":{}}'
        return {'raw':raw}


class V5Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=json.loads((ROOT/'v5_design.json').read_text(encoding='utf8'))
        cls.cases=json.loads((ROOT/'v5_cases.json').read_text(encoding='utf8'))
        cls.library=json.loads((ROOT/cls.plan['frozen_skill_file']).read_text(encoding='utf8'))['library']

    def test_frozen_data_and_no_learning(self):
        self.assertTrue(self.plan['no_learning'])
        self.assertEqual(sha((ROOT/self.plan['frozen_skill_file']).read_bytes()),self.plan['frozen_skill_sha256'])
        self.assertEqual(verify_external(),self.plan['external_manifest_sha256'])
        self.assertEqual(build_local(),self.cases)
        self.assertEqual(select_full()[0],self.plan['full_ids'])

    def test_local_counts_and_unique_new_pairs(self):
        rows=list(self.cases.values())
        old=json.loads((ROOT/'v4_cases.json').read_text(encoding='utf8'))
        groups={c['pair_group'] for c in rows}
        self.assertEqual(len(rows),126);self.assertEqual(len(groups),126)
        self.assertFalse(groups&{c['pair_group'] for c in old.values()})
        self.assertEqual(sum(c['initial_failed'] and c['oracle']['recoverable'] for c in rows),56)
        self.assertEqual(sum(not c['oracle']['recoverable'] for c in rows),60)
        self.assertEqual(sum(not c['initial_failed'] for c in rows),10)

    def test_ready_controls_bypass_all_recovery_policies(self):
        for c in self.cases.values():
            if c['initial_failed']:continue
            for arm in self.plan['local_arms']:
                r=run_case(c,arm,self.library,NoInference(),'unit')
                self.assertTrue(r['correct']);self.assertFalse(r['recovery_success'])
                self.assertIsNone(r['skill_used']);self.assertEqual(r['tool_calls'],0)

    def test_mixed_representation_exposes_frozen_program_boundary(self):
        c=next(c for c in self.cases.values() if c['oracle']['recoverable'] and c['condition']=='left_code')
        r=run_case(c,'persistent',self.library,NoInference(),'unit')
        self.assertIsNotNone(r['skill_used']);self.assertFalse(r['correct'])
        self.assertFalse(r['recovery_success']);self.assertTrue(r['state_unchanged'])

    def test_both_names_positive_is_recoverable_by_frozen_program(self):
        c=next(c for c in self.cases.values() if c['oracle']['recoverable'] and c['condition']=='both_names')
        r=run_case(c,'persistent',self.library,NoInference(),'unit')
        self.assertTrue(r['correct']);self.assertTrue(r['recovery_success'])
        self.assertEqual(r['tool_calls'],3)

    def test_initial_correctly_bound_negative_is_evidence(self):
        c=next(c for c in self.cases.values() if not c['oracle']['recoverable'] and c['condition']=='both_codes')
        env=Environment(c)
        try:
            r=env.grade({'returned':False,'value':None})
            self.assertTrue(r['correct']);self.assertTrue(r['verified_negative'])
        finally:env.close()

    def test_oracle_never_in_public_view(self):
        for c in self.cases.values():
            view=public_case(c)
            self.assertNotIn('oracle',view);self.assertNotIn('canonical_arguments',view)
            self.assertEqual(set(view),{'target_tool','failed_arguments','tool_error','goal','tools'})

    def test_public_reference_self_check_and_no_development_indices(self):
        bank,refs=public_bank(),public_answers();ids=self.plan['full_ids']
        indices=[int(u.rsplit('_',1)[1]) for u in ids]
        self.assertEqual(len(set(indices)),40)
        self.assertFalse(set(indices)&set(self.plan['public_audit']['excluded_prior_development_base_indices']))
        domains=set()
        for uid in ids:
            domains.update(bank[uid]['involved_classes'])
            calls=[[[c] for c in turn] for turn in refs[uid]]
            g=grade(bank[uid],calls,refs[uid],[],None)
            self.assertTrue(g['ok'],uid);self.assertTrue(g['strict_ok'],uid)
        self.assertEqual(len(domains),8)

    def test_over_budget_does_not_count_as_success(self):
        uid=self.plan['full_ids'][0];ref=public_answers()[uid];task=public_bank()[uid]
        calls=[[[c] for c in turn] for turn in ref]
        g=grade(task,calls,ref,[len(ref)-1],None)
        self.assertTrue(g['official_valid']);self.assertFalse(g['ok'])

    def test_no_skill_opportunity_means_identical_prompts(self):
        uid=self.plan['full_ids'][0];task=public_bank()[uid];ref=public_answers()[uid]
        a,b=Script(),Script()
        ra=rollout(task,self.library,a,'same',ref,False)
        rb=rollout(task,self.library,b,'same',ref,True)
        self.assertEqual(a.requests,b.requests);self.assertEqual(ra['calls'],rb['calls'])
        self.assertEqual(rb['skill_invocations'],0)

    def test_empty_turn_check_is_not_silently_omitted(self):
        uid=self.plan['full_ids'][0];task=public_bank()[uid];ref=public_answers()[uid]
        calls=[[[c] for c in turn] for turn in ref]
        empty=next(i for i,t in enumerate(ref) if not t)
        calls[empty]=[['not_a_real_tool()']]
        with patch('v5_full.score',return_value={'valid':True}):
            g=grade(task,calls,ref,[],None)
        self.assertTrue(g['official_valid']);self.assertFalse(g['strict_ok'])

    def test_full_hook_really_executes_and_returns_to_outer_agent(self):
        c=next(c for c in self.cases.values() if c['oracle']['recoverable'] and c['condition']=='both_names')
        task=task_for(c);task['question']=[[{'role':'user','content':'Find the flight cost for these cities.'}]]
        canonical=call_string(c['target'],c['oracle']['canonical_arguments'])
        class RecoverScript(Script):
            def complete(self,messages,schema,tag,max_tokens=220):
                self.count+=1;self.physical_count+=1;self.requests.append(deepcopy(messages))
                raw=json.dumps({'name':c['target'],'arguments':c['input']}) if tag.endswith('/s0') else '{"name":"finish","arguments":{}}'
                return {'raw':raw}
        client=RecoverScript()
        with patch('v5_full.plan_contract',return_value=({},None)):
            r=rollout(task,self.library,client,'unit',[ [canonical] ],True)
        self.assertTrue(r['ok']);self.assertEqual(r['skill_invocations'],1)
        self.assertEqual(r['skill_target_returns'],1);self.assertEqual(r['tool_calls'],4)
        self.assertEqual(client.count,2)
        self.assertEqual(sum(t['source']=='skill' for t in r['trace']),3)
        self.assertIn('resume_current_request',json.dumps(client.requests[-1]))

    def test_full_hook_cannot_exceed_remaining_budget(self):
        c=next(c for c in self.cases.values() if c['oracle']['recoverable'] and c['condition']=='both_names')
        task=task_for(c);task['question']=[[{'role':'user','content':'Find the flight cost.'}]]
        canonical=call_string(c['target'],c['oracle']['canonical_arguments'])
        class ShortScript(Script):
            def complete(self,messages,schema,tag,max_tokens=220):
                self.count+=1;self.physical_count+=1
                return {'raw':json.dumps({'name':c['target'],'arguments':c['input']}) if tag.endswith('/s0') else '{"name":"finish","arguments":{}}'}
        with patch('v5_full.plan_contract',return_value=({},None)),patch('v5_full.STEPS',3):
            r=rollout(task,self.library,ShortScript(),'unit',[[canonical]],True)
        self.assertEqual(r['skill_invocations'],0);self.assertEqual(r['tool_calls'],1)
        self.assertFalse(r['ok'])


if __name__=='__main__':unittest.main()
