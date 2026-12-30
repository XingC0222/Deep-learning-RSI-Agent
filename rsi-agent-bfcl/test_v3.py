from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from benchmark import tasks,clear
from v3_controls import Ledger,clean_contract,tool_failed,evidence_table
from v3_client import CoupledClient,Replay
from v3_memory import observation,signature,retrieve,slot_id,patch_card
from v3_experiment import gate,no_memory_consistency,protocol,proposal_schema
from v3_actor import rollout


def permission(tool='place_order',limit=1,repeat=False):
    return {'tool':tool,'max_calls':limit,'allow_identical_repeat':repeat,'evidence_id':0}


def card_fixture():
    t=tasks()['multi_turn_base_3'];trigger=observation("cp(source='a',destination='b')",'{"error":"Source a not found"}')
    b,_=patch_card({},trigger,'GorillaFileSystem',{'operation':'upsert',
        'advice':'Use find to locate the source, then retry cp with its actual location.',
        'recovery_tools':['find','cp']},['learning'],1,t)
    return t,trigger,b


def row(uid,ok,prefix,calls,used=False,models=None):
    return {'id':uid,'ok':ok,'prefix_turns':prefix,'tool_calls':calls,'model_calls':models or calls+1,
            'calls':list(range(calls)),'trace':[{'retrieved':[{'id':'x'}] if used else []}]}


class V3Checks(unittest.TestCase):
    def test_unrequested_write_is_blocked_but_queries_are_allowed(self):
        ledger=Ledger({})
        self.assertEqual(ledger.check('add_to_watchlist',{'stock':'AAPL'}),'unrequested_mutation')
        self.assertIsNone(ledger.check('get_stock_info',{'symbol':'AAPL'}))
        self.assertIsNone(ledger.check('cd',{'folder':'workspace'}))

    def test_successful_duplicate_uses_canonical_arguments(self):
        ledger=Ledger({'place_order':permission()})
        a={'symbol':'TSLA','amount':150};ledger.record('place_order',a,'{"status":"Pending"}')
        self.assertEqual(ledger.check('place_order',dict(reversed(list(a.items())))),'duplicate_mutation')

    def test_failed_write_can_be_retried(self):
        ledger=Ledger({'place_order':permission()});args={'symbol':'TSLA'}
        ledger.record('place_order',args,'{"error":"Not logged in"}')
        self.assertIsNone(ledger.check('place_order',args))

    def test_explicit_identical_repetition_and_budget(self):
        ledger=Ledger({'send_message':permission('send_message',2,True)})
        a={'message':'hello','receiver_id':'user'}
        for _ in range(2):
            self.assertIsNone(ledger.check('send_message',a));ledger.record('send_message',a,'{"success":true}')
        self.assertEqual(ledger.check('send_message',a),'mutation_budget')

    def test_new_turn_does_not_inherit_consumed_budget(self):
        first=Ledger({'place_order':permission()});first.record('place_order',{},'{}')
        self.assertIsNone(Ledger({'place_order':permission()}).check('place_order',{}))

    def test_contract_rejects_unknown_evidence_id(self):
        task=tasks()['multi_turn_base_123']
        p=permission();p['evidence_id']=999
        with self.assertRaises(ValueError):clean_contract({'mutations':[p]},'Only query the price.',task)

    def test_contract_preserves_one_order_for_many_shares(self):
        task=tasks()['multi_turn_base_123'];p=permission()
        clean=clean_contract({'mutations':[p]},'Buy 100 shares of TSLA.',task)
        self.assertEqual(clean['place_order']['max_calls'],1)

    def test_negative_information_is_not_a_tool_error(self):
        self.assertFalse(tool_failed('{"eligible": false}'))
        self.assertIsNone(observation('get_watchlist()','{"watchlist": []}'))

    def test_error_signature_abstracts_values_without_erasing_cause(self):
        a=signature("cp(source='alpha',destination='x')",'{"error":"Source alpha not found"}','tool_error')
        b=signature("cp(source='beta',destination='y')",'{"error":"Source beta not found"}','tool_error')
        c=signature("cp(source='beta',destination='y')",'{"error":"Permission denied"}','tool_error')
        self.assertEqual(a,b);self.assertNotEqual(a,c);self.assertIn('not found',a['pattern'])

    def test_memory_requires_actual_exact_tool_error(self):
        task,trigger,bank=card_fixture()
        self.assertEqual(retrieve(bank,task,[],0),[])
        self.assertEqual(len(retrieve(bank,task,[{'step':0,'observation':trigger}],1)),1)
        other={**trigger,'tool':'mv'}
        self.assertEqual(retrieve(bank,task,[{'step':0,'observation':other}],1),[])

    def test_memory_expires_and_successful_retry_resolves_it(self):
        task,trigger,bank=card_fixture();trace=[{'step':0,'observation':trigger}]
        self.assertEqual(retrieve(bank,task,trace,4),[])
        trace.append({'step':1,'executed':True,'observation':None,'call':"cp(source='a',destination='b')"})
        self.assertEqual(retrieve(bank,task,trace,2),[])

    def test_later_error_supersedes_earlier_error(self):
        task,trigger,bank=card_fixture()
        trace=[{'step':0,'observation':trigger},{'step':1,'observation':{**trigger,'tool':'mv'}}]
        self.assertEqual(retrieve(bank,task,trace,2),[])

    def test_atomic_revision_and_removal_preserve_old_version(self):
        task,trigger,bank=card_fixture();old=deepcopy(bank)
        proposal={'operation':'upsert','advice':'Use find before retrying cp with the located file.','recovery_tools':['find','cp']}
        newer,change=patch_card(bank,trigger,'GorillaFileSystem',proposal,['learn'],2,task)
        self.assertEqual(change['action'],'revise');self.assertEqual(newer[slot_id(trigger)]['version'],2)
        self.assertEqual(bank,old)
        empty,change=patch_card(newer,trigger,'GorillaFileSystem',{'operation':'remove','advice':'','recovery_tools':[]},[],3,task)
        self.assertEqual(empty,{});self.assertEqual(change['action'],'remove')

    def test_coupling_returns_same_output_and_counts_real_cost(self):
        class Transport:
            count=0
            def request(self,path,request):
                self.requested=request
                return {'content':'{"name":"finish","arguments":{}}','tokens_predicted':10}
        with tempfile.TemporaryDirectory() as temp:
            transport=Transport();p=Path(temp)/'responses.jsonl';c=CoupledClient(transport,p)
            args=([{'role':'user','content':'x'}],{})
            x=c.complete(*args,'left');y=c.complete(*args,'right');c.close()
            self.assertEqual(x,y);self.assertEqual((c.count,c.physical_count,transport.count),(2,1,1))
            self.assertFalse(transport.requested['cache_prompt'])
            r=Replay(p);self.assertEqual(r.complete(*args,'left'),x);self.assertEqual(r.complete(*args,'right'),y)
            self.assertEqual(r.file.readline(),'');r.close()

    def test_seeded_development_cache_reuses_only_identical_requests(self):
        class Transport:
            count=0
            def request(self,path,request):return {'content':'finish','tokens_predicted':1}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);old=CoupledClient(Transport(),root/'old.jsonl')
            args=([{'role':'user','content':'known'}],{})
            expected=old.complete(*args,'old');old.close()
            transport=Transport();new=CoupledClient(transport,root/'new.jsonl',root/'old.jsonl')
            self.assertEqual(new.complete(*args,'same'),expected)
            self.assertEqual(new.physical_count,0)
            new.complete([{'role':'user','content':'different'}],{},'changed')
            new.close();self.assertEqual(new.physical_count,1)
            replay=Replay(root/'new.jsonl',root/'old.jsonl')
            self.assertEqual(replay.complete(*args,'same'),expected)
            replay.complete([{'role':'user','content':'different'}],{},'changed')
            self.assertEqual(replay.physical_count,1);replay.close()

    def test_empty_bank_cannot_propose_removing_a_nonexistent_card(self):
        s=proposal_schema(['find','cp'],False)
        self.assertEqual(s['properties']['operation'],{'const':'upsert'})
        self.assertEqual(s['properties']['recovery_tools']['minItems'],1)
        branches=proposal_schema(['find','cp'],True)['oneOf']
        self.assertEqual(branches[1]['properties']['advice'],{'const':''})
        self.assertEqual(branches[1]['properties']['recovery_tools']['maxItems'],0)

    def test_gain_without_memory_is_rejected(self):
        result=gate([row('a',False,0,2)],[row('a',True,2,3)])
        self.assertFalse(result['accept']);self.assertEqual(result['unattributed_changed_tasks'],['a'])

    def test_attributed_gain_is_accepted(self):
        self.assertTrue(gate([row('a',False,0,2)],[row('a',True,2,3,True)])['accept'])

    def test_failure_stopping_is_not_efficiency_gain(self):
        self.assertFalse(gate([row('a',False,0,6)],[row('a',False,0,1,True)])['accept'])

    def test_net_gain_cannot_hide_regression(self):
        a=[row('a',True,2,3),row('b',False,0,3),row('c',False,0,3)]
        b=[row('a',False,0,3,True),row('b',True,2,3,True),row('c',True,2,3,True)]
        self.assertFalse(gate(a,b)['accept'])

    def test_protocol_never_calls_exposed_tasks_a_fresh_test(self):
        p=protocol(True,2);self.assertEqual(p['splits']['test'],[])
        self.assertEqual(p['status'],'development_only')
        self.assertFalse(set(p['splits']['learn'])&set(p['splits']['validation']))

    def test_actor_actually_blocks_second_order_before_execution(self):
        task=deepcopy(tasks()['multi_turn_base_123'])
        task['question']=[[{'role':'user','content':'Buy 150 shares of TSLA once.'}]]
        order={'name':'place_order','arguments':{'order_type':'Buy','symbol':'TSLA','price':667.92,'amount':150}}
        class Script:
            count=physical_count=0
            def complete(self,messages,schema,tag,max_tokens=220):
                self.count+=1;self.physical_count+=1
                if tag.endswith('/contract'):
                    p=permission();raw={'mutations':[p]}
                elif tag.endswith(('/s0','/s1')):raw=order
                else:raw={'name':'finish','arguments':{}}
                return {'raw':json.dumps(raw),'seconds':0.,'truncated':False}
        with patch('v3_actor.grade',return_value={'ok':False,'prefix_turns':0,'turns':1}):
            result=rollout(task,{},Script(),'unit','fixed')
        self.assertEqual(result['tool_calls'],1);self.assertEqual(result['duplicate_blocks'],1)
        self.assertTrue(result['trace'][0]['executed']);self.assertFalse(result['trace'][1]['executed'])
        clear()

    def test_real_error_can_anchor_a_necessary_prerequisite(self):
        task=tasks()['multi_turn_base_69'];goal='Start the engine.'
        deps=[{'tool':'startEngine','error':'{"error":"All doors must be locked"}',
               'root_request_evidence':goal}]
        self.assertEqual(len(evidence_table(goal,deps)),2)
        p=permission('lockDoors');p['evidence_id']=1
        clean=clean_contract({'mutations':[p]},goal,task,deps)
        self.assertEqual(clean['lockDoors']['evidence_source'],'authorized_tool_error')

    def test_unanchored_or_nonerror_feedback_cannot_extend_permissions(self):
        deps=[{'tool':'startEngine','error':'{"error":"Lock doors"}',
               'root_request_evidence':'Unrelated prior request'}]
        self.assertEqual(len(evidence_table('Start the engine.',deps)),1)

    def test_duplicate_declarations_do_not_erase_other_permissions_or_inflate_quota(self):
        task=tasks()['multi_turn_base_123'];p=permission()
        value={'mutations':[p,deepcopy(p),permission('cancel_order')]}
        clean=clean_contract(value,'Buy once and then cancel the order.',task)
        self.assertEqual(set(clean),{'place_order','cancel_order'})
        self.assertEqual(clean['place_order']['max_calls'],1)

    def test_distinct_request_clauses_can_authorize_distinct_orders(self):
        task=tasks()['multi_turn_base_123'];a=permission();b=permission();b['evidence_id']=1
        clean=clean_contract({'mutations':[a,b]},'Buy AAPL once. Buy TSLA once.',task)
        self.assertEqual(clean['place_order']['max_calls'],2)
        self.assertFalse(clean['place_order']['allow_identical_repeat'])
        deps=[{'tool':'startEngine','error':'{"status":"ok"}',
               'root_request_evidence':'Start the engine.'}]
        self.assertEqual(len(evidence_table('Start the engine.',deps)),1)


if __name__=='__main__':unittest.main()
