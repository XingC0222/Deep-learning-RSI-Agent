"""Shared, human-engineered turn contracts and successful-action ledgers.

These controls apply equally to fixed and learned agents. They are not RSI updates.
The contract is a fallible model interpretation, not an oracle authorization proof.
"""
import ast
from collections import Counter
import json
import re
from benchmark import docs

MUTATIONS=set('''cp echo mkdir mv rm rmdir touch add_contact delete_message send_message
close_ticket create_ticket edit_ticket logout resolve_ticket add_to_watchlist cancel_order
fund_account place_order remove_stock_from_watchlist trading_logout withdraw_funds
book_flight cancel_booking purchase_insurance register_credit_card set_budget_limit
comment follow_user mention post_tweet retweet unfollow_user activateParkingBrake
adjustClimateControl fillFuelTank lockDoors pressBrakePedal releaseBrakePedal
setCruiseControl setHeadlights set_navigation startEngine'''.split())


def parse_call(call):
    node=ast.parse(call,mode='eval').body
    if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Name) or node.args:
        raise ValueError('A named, literal tool call is required')
    return node.func.id,{k.arg:ast.literal_eval(k.value) for k in node.keywords}


def effect(name,args):
    if name=='echo' and not args.get('file_name'):return 'read'
    return 'mutation' if name in MUTATIONS else 'read_or_context'


def tool_failed(feedback):
    try:
        value=json.loads(feedback)
        if isinstance(value,dict):
            return bool(value.get('error')) or str(value.get('status','')).lower() in {
                'error','failed','failure','denied','declined'} or any(
                value.get(k) is False for k in ('success','deleted_status','sent_status'))
    except (TypeError,ValueError):pass
    return str(feedback).lower().startswith(('error during execution:','invalid call:','error:'))


def evidence_table(goal,dependencies=()):
    parts=[s.strip() for s in re.split(r'(?<=[.!?;])\s+|\n+',goal) if s.strip()] or [goal]
    evidence=[{'id':i,'source':'current_request','text':s,'root_request_evidence':s}
              for i,s in enumerate(parts)]
    for dep in dependencies:
        root=dep.get('root_request_evidence','')
        if not root or root.casefold() not in goal.casefold():continue
        if not tool_failed(dep.get('error')):continue
        evidence.append({'id':len(evidence),'source':'authorized_tool_error',
            'tool':dep['tool'],'text':str(dep['error']), 'root_request_evidence':root})
    return evidence


def contract_schema(task,evidence_count=1):
    names=sorted({d['name'] for d in docs(task)}&MUTATIONS)
    entry={'type':'object','properties':{'tool':{'type':'string','enum':names or ['__none__']},
      'max_calls':{'type':'integer','minimum':1,'maximum':8},
      'allow_identical_repeat':{'type':'boolean'},
      'evidence_id':{'type':'integer','enum':list(range(evidence_count))}},
      'required':['tool','max_calls','allow_identical_repeat','evidence_id'],'additionalProperties':False}
    return {'type':'object','properties':{'mutations':{'type':'array','items':entry,'maxItems':10}},
            'required':['mutations'],'additionalProperties':False}


def clean_contract(value,goal,task,dependencies=()):
    if not isinstance(value,dict) or set(value)!={'mutations'}:raise ValueError('Invalid contract')
    allowed={d['name'] for d in docs(task)}&MUTATIONS
    result={};anchors=evidence_table(goal,dependencies)
    for item in value['mutations']:
        if set(item)!={'tool','max_calls','allow_identical_repeat','evidence_id'}:raise ValueError('Invalid permission')
        if item['tool'] not in allowed:raise ValueError('Unavailable permission')
        if type(item['max_calls']) is not int or not 1<=item['max_calls']<=8:raise ValueError('Invalid action budget')
        idx=item['evidence_id']
        if type(idx) is not int or not 0<=idx<len(anchors):raise ValueError('Unknown evidence identifier')
        anchor=anchors[idx];quote=anchor['text']
        if type(item['allow_identical_repeat']) is not bool:raise ValueError('Invalid repeat flag')
        if item['allow_identical_repeat'] and (anchor['source']!='current_request' or item['max_calls']<2 or not re.search(
                r'\b(again|repeat|twice|times|identical|same)\b',quote,re.I)):
            raise ValueError('Identical repetition needs explicit repetition evidence and budget')
        entry={**item,'evidence':quote,'evidence_source':anchor['source'],
               'root_request_evidence':anchor['root_request_evidence'],'evidence_ids':[idx]}
        old=result.get(item['tool'])
        if old:
            # Repeating the same declaration must not invalidate unrelated
            # permissions or create extra quota. Distinct request clauses can
            # describe distinct operations of the same function.
            same=idx in old['evidence_ids']
            entry={**old,'max_calls':min(8,max(old['max_calls'],entry['max_calls']) if same
                       else old['max_calls']+entry['max_calls']),
                   'allow_identical_repeat':old['allow_identical_repeat'] or entry['allow_identical_repeat'],
                   'evidence_ids':sorted(set(old['evidence_ids']+[idx]))}
        result[item['tool']]=entry
    return result


def plan_contract(task,history,goal,client,tag,dependencies=()):
    system=('Extract only the state-changing operations REQUIRED by the CURRENT user request. '
      'Return a mutations list. Give a tool permission only if its effect is requested, or it is '
      'a necessary prerequisite for the explicitly requested outcome. Select evidence_id from '
      'the provided evidence table; do not generate or paraphrase evidence. Evidence marked '
      'authorized_tool_error is an actual failure of a requested operation and may justify its '
      'necessary prerequisites, such as locking doors before starting an engine. '
      'Do not add watchlist edits, new orders, posts, file writes, vehicle settings or logout just '
      'because they are related. Information requests normally need no mutation. '
      'Use max_calls=1 for one operation; a quantity such as 100 shares is ONE order, not 100 calls. '
      'Raise max_calls only for multiple requested operations. allow_identical_repeat is true only '
      'for explicitly requested repetition of the same operation. Authentication and changing '
      'working directory are handled as context and need no permission. Output JSON only.')
    anchors=evidence_table(goal,dependencies)
    payload={'current_request':goal,'evidence_table':anchors,'previous_public_dialogue':history,
      'mutation_tools':[{'name':d['name'],'description':d['description'].split('Tool description:')[-1]}
                        for d in docs(task) if d['name'] in MUTATIONS]}
    messages=[{'role':'system','content':system},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}]
    response=client.complete(messages,contract_schema(task,len(anchors)),tag,max_tokens=500)
    try:return clean_contract(json.loads(response['raw']),goal,task,dependencies),None
    except (ValueError,TypeError,KeyError) as e:return {},str(e)


class Ledger:
    def __init__(self,contract):
        self.contract=contract;self.counts=Counter();self.identical=Counter()

    @staticmethod
    def key(name,args):return json.dumps([name,args],sort_keys=True,separators=(',',':'))

    def check(self,name,args):
        if effect(name,args)!='mutation':return None
        permit=self.contract.get(name)
        if not permit:return 'unrequested_mutation'
        if self.identical[self.key(name,args)] and not permit['allow_identical_repeat']:
            return 'duplicate_mutation'
        if self.counts[name]>=permit['max_calls']:return 'mutation_budget'
        return None

    def record(self,name,args,feedback):
        if effect(name,args)=='mutation' and not tool_failed(feedback):
            self.counts[name]+=1;self.identical[self.key(name,args)]+=1

    def view(self):
        return {'allowed_mutations':self.contract,'successful_counts':dict(self.counts)}
