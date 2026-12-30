from copy import deepcopy
import json
import unittest
from unittest.mock import patch
from benchmark import ROOT,tasks,sha
from v2_memory import apply_patch,retrieve,clean_cards,is_error_result
from v2_actor import schema,convert_schema
from v2_experiment import gate,evaluate,hashes,abstract_examples
from v2_design import signature

def card():
    return {'mode':'error','when_tools':['cp'],'match_terms':['no such'],
      'condition':'cp reports a missing source.','steps':['Use find to locate the source.','Use cd one level at a time before cp.'],
      'stop':'Stop when cp completes the requested copy.','avoid':'Avoid making unrelated files.',
      'referenced_tools':['cd','cp','find']}

def row(uid,ok,prefix,calls):
    return {'id':uid,'ok':ok,'prefix_turns':prefix,'tool_calls':calls}

class ScopedMemoryTests(unittest.TestCase):
    def test_slot_revision_and_withdrawal(self):
        b,c=apply_patch({},'GorillaFileSystem',[card()],1,['learn-a'])
        self.assertEqual(c[0]['action'],'add')
        changed=card();changed['stop']='Stop immediately once cp completes the requested operation.'
        n,edits=apply_patch(b,'GorillaFileSystem',[changed],2,['learn-b'])
        self.assertEqual(edits[0]['action'],'revise')
        self.assertEqual(n['GorillaFileSystem'][0]['version'],2)
        self.assertEqual(b['GorillaFileSystem'][0]['version'],1)
        empty,edits=apply_patch(n,'GorillaFileSystem',[],3,['learn-c'])
        self.assertEqual(empty,{})
        self.assertEqual(edits[0]['action'],'remove')
    def test_error_match_and_expiry(self):
        b,_=apply_patch({},'GorillaFileSystem',[card()],1,['learn-a'])
        t=tasks()['multi_turn_base_3']
        error={'call':"cp(source='x',destination='y')",'feedback':'error: No such file'}
        self.assertEqual(len(retrieve(b,t,'copy a file',[error],1)),1)
        self.assertEqual(retrieve(b,t,'copy a file',[error]+[{'call':'ls()','feedback':'ok'}]*3,4),[])
        self.assertEqual(retrieve(b,t,'copy a file',[],0),[])
    def test_namespace_and_available_tool_gate(self):
        b,_=apply_patch({},'GorillaFileSystem',[card()],1,['learn-a'])
        trace=[{'call':'cp()','feedback':'error: No such file'}]
        self.assertEqual(retrieve(b,{'involved_classes':['VehicleControlAPI']},'copy a file',trace,1),[])
        self.assertEqual(retrieve(b,tasks()['multi_turn_base_1'],'copy a file',trace,1),[])
    def test_intent_match_does_not_activate_for_other_requests(self):
        c=card();c['mode']='intent';c['match_terms']=['copy']
        b,_=apply_patch({},'GorillaFileSystem',[c],1,['learn-a'])
        task=tasks()['multi_turn_base_3']
        self.assertEqual(len(retrieve(b,task,'copy the file',[],0)),1)
        self.assertEqual(retrieve(b,task,'list the directory',[],0),[])
    def test_global_ablation_bypasses_matching_only(self):
        b,_=apply_patch({},'GorillaFileSystem',[card()],1,['learn-a'])
        self.assertEqual(len(retrieve(b,{'involved_classes':['VehicleControlAPI']},'start engine',[],0,'unscoped')),1)
    def test_reject_regression_and_wasted_calls(self):
        old=[row('a',True,2,3),row('b',False,0,4)]
        new=[row('a',False,1,2),row('b',True,2,3)]
        self.assertFalse(gate(old,new)['accept'])
        new=[row('a',True,2,3),row('b',True,2,5)]
        self.assertTrue(gate(old,new)['accept'])
        old=old+[row('c',False,0,4)]
        new=new+[row('c',False,0,6)]
        self.assertFalse(gate(old,new)['accept'])
    def test_shorter_failed_attempt_is_not_gain(self):
        self.assertFalse(gate([row('a',False,0,5)],[row('a',False,0,1)])['accept'])
    def test_no_argument_tools_have_empty_argument_schema(self):
        s=convert_schema({'type':'dict','properties':{},'required':[]})
        self.assertFalse(s['additionalProperties'])
        self.assertEqual(convert_schema({'type':'float'})['type'],'number')
        s=schema(tasks()['multi_turn_base_1'])
        self.assertTrue(any(x['properties']['name']['const']=='finish' for x in s['oneOf']))
    def test_new_split_excludes_all_previous_worlds(self):
        bank=tasks()
        a=json.loads((ROOT/'design.json').read_text(encoding='utf8'))
        b=json.loads((ROOT/'v2_design.json').read_text(encoding='utf8'))
        old={u for ids in a['splits'].values() for u in ids}
        new=[u for ids in b['splits'].values() for u in ids]
        self.assertEqual(len(new),98);self.assertEqual(len(set(new)),98)
        self.assertFalse(old.intersection(new))
        self.assertFalse({signature(bank[u]) for u in old}&{signature(bank[u]) for u in new})
        self.assertEqual({k:len(v) for k,v in b['splits'].items()},{'learn':24,'validation':18,'test':56})
        self.assertFalse(set(b['interrupted_run_exclusions'])&set(new))
    def test_paraphrased_terms_and_stopwords_are_not_format_errors(self):
        c=card();c.pop('referenced_tools');c['match_terms']=['to',"can't locate file"]
        cleaned=clean_cards('GorillaFileSystem',[c],[])
        self.assertEqual(cleaned[0]['match_terms'],["can't locate file"])
    def test_negative_eligibility_query_is_not_a_tool_error(self):
        self.assertFalse(is_error_result('{"verification_status":false,"verification_failure":"Not eligible"}'))
        self.assertTrue(is_error_result('{"error":"No such file"}'))
    def test_source_values_are_abstracted_before_proposal(self):
        examples=[{'requests_so_far':[['Copy private_name.txt and use 29 items']],
                   'public_trace':[{'call':"cat(file_name='private_name.txt')",'feedback':'No such file private_name.txt'}]}]
        abstracted=abstract_examples(examples)
        text=json.dumps(abstracted)
        self.assertNotIn('private_name.txt',text);self.assertNotIn('29',text)
        self.assertIn('<file_name>',text);self.assertIn('<number>',text)
        self.assertIn('private_name.txt',json.dumps(examples))
    def test_unaffected_validation_row_is_reused_explicitly(self):
        u='multi_turn_base_3';task=tasks()[u]
        previous={**row(u,False,0,2),'turns':2,'model_calls':2,'invalid_outputs':0,'trace':[],
                  'domains':task['involved_classes']}
        with patch('v2_experiment.rollout') as play,patch('v2_experiment.save') as save:
            result=evaluate([u],{},None,{u:task},ROOT/'runs/test-cache','fixture',
                            previous={u:previous},changed='VehicleControlAPI')
            play.assert_not_called()
            self.assertEqual(result,[previous]);self.assertIsNot(result[0],previous)
            self.assertEqual(save.call_args.args[1]['reused_unchanged_namespaces'],[u])
    def test_affected_validation_row_is_executed_again(self):
        u='multi_turn_base_3';task=tasks()[u]
        previous={**row(u,False,0,2),'turns':2,'model_calls':2,'invalid_outputs':0,'trace':[],
                  'domains':task['involved_classes']}
        fresh={**previous,'ok':True,'prefix_turns':2}
        with patch('v2_experiment.rollout',return_value=fresh) as play,patch('v2_experiment.save'):
            result=evaluate([u],{},None,{u:task},ROOT/'runs/test-cache','fixture',
                            previous={u:previous},changed='GorillaFileSystem')
            play.assert_called_once();self.assertEqual(result,[fresh])

if __name__=='__main__':unittest.main()
