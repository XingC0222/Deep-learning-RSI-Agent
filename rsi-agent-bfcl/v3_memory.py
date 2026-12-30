"""Single-error, tool-bound recovery memory. No intent/keyword activation."""
from copy import deepcopy
import json
import re
from benchmark import docs,sha
from v3_controls import parse_call,tool_failed


def signature(call,feedback,kind):
    name,args=parse_call(call)
    text=str(feedback)
    try:
        parsed=json.loads(text)
        if isinstance(parsed,dict) and parsed.get('error'):text=str(parsed['error'])
    except (TypeError,ValueError):pass
    def values(x):
        if isinstance(x,dict):
            for v in x.values():yield from values(v)
        elif isinstance(x,list):
            for v in x:yield from values(v)
        elif isinstance(x,(str,int,float)) and not isinstance(x,bool):yield str(x)
    for value in sorted(set(values(args)),key=lambda x:-len(x)):
        if value:text=re.sub(r'(?<!\w)'+re.escape(value)+r'(?!\w)','<value>',text,flags=re.I)
    text=re.sub(r'\b\d+(?:\.\d+)?\b','<number>',text)
    text=' '.join(text.lower().split())
    return {'tool':name,'kind':kind,'pattern':text[:350]}


def observation(call,feedback,blocked=None):
    if not call:return None
    if blocked:return signature(call,blocked,blocked)
    if tool_failed(feedback):return signature(call,feedback,'tool_error')
    return None


def slot_id(trigger):return sha(json.dumps(trigger,sort_keys=True))[:20]


def retrieve(bank,task,trace,step,horizon=3):
    available={d['name'] for d in docs(task)}
    # Only the latest unresolved real error may activate memory. A later error
    # supersedes it; a successful retry resolves it. No trigger crosses turns.
    latest=next((t for t in reversed(trace) if t.get('observation')),None)
    if latest is None or step-latest['step']>horizon:return []
    trigger=latest['observation'];card=bank.get(slot_id(trigger))
    if not card or card['trigger']!=trigger:return []
    if card['scope'] not in task['involved_classes']:return []
    if not {trigger['tool'],*card['recovery_tools']}<=available:return []
    if any(t['step']>latest['step'] and t.get('executed') and not t.get('observation')
           and parse_call(t['call'])[0]==trigger['tool'] for t in trace):return []
    return [card]


def card_text(card):
    return ('Recovery for the observed '+card['trigger']['tool']+' '+card['trigger']['kind']+
      '. '+card['advice']+' Available recovery tools: '+', '.join(card['recovery_tools'])+
      '. This is conditional recovery, not a new user goal. Stop applying it after the failed '
      'tool succeeds. Never override the current turn contract or repeat a completed mutation.')


def patch_card(bank,trigger,scope,proposal,sources,round_idx,task):
    if not isinstance(proposal,dict) or set(proposal)!={'operation','advice','recovery_tools'}:
        raise ValueError('Invalid single-card proposal')
    key=slot_id(trigger);out=deepcopy(bank);old=out.get(key)
    if proposal['operation']=='remove':
        if proposal['advice'] or proposal['recovery_tools']:raise ValueError('Removal has no new content')
        out.pop(key,None)
        return out,{'action':'remove' if old else 'no_change','id':key}
    if proposal['operation']!='upsert':raise ValueError('Invalid operation')
    advice=proposal['advice'];tools=proposal['recovery_tools']
    if not isinstance(advice,str) or not 12<=len(advice)<=360:raise ValueError('Bounded concrete advice required')
    available={d['name'] for d in docs(task)}
    if not isinstance(tools,list) or not 1<=len(tools)<=3 or len(tools)!=len(set(tools)) or not set(tools)<=available:
        raise ValueError('Recovery must use available real tools')
    if not any(re.search(r'\b'+re.escape(t)+r'\b',advice) for t in tools):
        raise ValueError('Advice must name a recovery tool')
    if re.search(r'multi_turn_base_|\b\d{3,}\b',advice):raise ValueError('Instance-specific identifiers are forbidden')
    if old and old['advice']==advice and old['recovery_tools']==tools:return out,{'action':'no_change','id':key}
    out[key]={'id':key,'scope':scope,'trigger':deepcopy(trigger),'advice':advice,
      'recovery_tools':tools,'version':old['version']+1 if old else 1,
      'sources':sources,'updated_round':round_idx}
    return out,{'action':'revise' if old else 'add','id':key,'old':old,'new':out[key]}
