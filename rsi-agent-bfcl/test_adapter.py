import json
import unittest
from benchmark import ROOT,tasks,answers,docs,call_text,execute,clear,score,grade,verify_upstream
from experiment import gate

class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.bank,cls.refs=tasks(),answers()
    def tearDown(self):clear()
    def test_pinned_files(self):
        self.assertEqual(verify_upstream(),'6ea57973c7a6097fd7c5915698c54c17c5b1b6c8')
    def test_official_positive_and_negative(self):
        task=self.bank['multi_turn_base_1'];ref=self.refs[task['id']]
        calls=[[[c] for c in turn] for turn in ref]
        self.assertTrue(score(task,calls,ref)['valid'])
        calls[1]=[]
        self.assertFalse(score(task,calls,ref)['valid'])
    def test_state_persists_between_calls_but_resets_between_episodes(self):
        task=self.bank['multi_turn_base_1']
        a=execute(["cd(folder='workspace')"],task,'state_test')
        b=execute(["cd(folder='archive')"],task,'state_test')
        self.assertNotEqual(a,b)
        clear('state_test')
        c=execute(["cd(folder='archive')"],task,'state_test')
        self.assertIn('error',c[0])
    def test_tool_arguments_remain_literal(self):
        t=self.bank['multi_turn_base_1']
        s=call_text(json.dumps({'name':'grep','arguments':{'file_name':'a','pattern':"__import__('os').getcwd()"}}),t)
        self.assertIn('pattern=',s)
        with self.assertRaises(ValueError):
            call_text(json.dumps({'name':'__import__','arguments':{'name':'os'}}),t)
    def test_excluded_tool_unavailable(self):
        t=self.bank['multi_turn_base_1']
        self.assertNotIn('cp',{d['name'] for d in docs(t)})
        with self.assertRaises(ValueError):call_text('{"name":"cp","arguments":{}}',t)
    def test_prefix_is_not_whole_task_success(self):
        t=self.bank['multi_turn_base_1'];ref=self.refs[t['id']]
        calls=[[[c] for c in ref[0]],[],[],[]]
        result=grade(t,calls)
        self.assertFalse(result['ok']);self.assertEqual(result['prefix_turns'],1)
    def test_reject_regression_even_with_equal_total(self):
        old=[{'id':'a','ok':True,'prefix_turns':2,'tool_calls':3},
             {'id':'b','ok':False,'prefix_turns':0,'tool_calls':4}]
        new=[{'id':'a','ok':False,'prefix_turns':1,'tool_calls':2},
             {'id':'b','ok':True,'prefix_turns':2,'tool_calls':3}]
        self.assertFalse(gate(old,new)['accept'])
    def test_shorter_failed_runs_are_not_improvement(self):
        a=[{'id':'a','ok':False,'prefix_turns':0,'tool_calls':5}]
        b=[{'id':'a','ok':False,'prefix_turns':0,'tool_calls':1}]
        self.assertFalse(gate(a,b)['accept'])
    def test_fixed_split_and_pilot_separation(self):
        plan=json.loads((ROOT/'design.json').read_text(encoding='utf8'))
        ids=[u for part in plan['splits'].values() for u in part]
        self.assertEqual(len(ids),96)
        self.assertEqual(len(set(ids)),96)
        self.assertTrue(set(plan['pilot_ids'])<=set(plan['splits']['learn']))
        signatures=[json.dumps([sorted(self.bank[u]['involved_classes']),self.bank[u]['initial_config']],sort_keys=True) for u in ids]
        self.assertEqual(len(set(signatures)),96)

if __name__=='__main__':unittest.main()
