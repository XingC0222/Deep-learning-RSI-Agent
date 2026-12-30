"""Versioned procedural cards, deterministic matching and atomic domain patches."""
from copy import deepcopy
import json
import re
from benchmark import docs,readl,DATA
from bfcl_eval.constants.executable_backend_config import MULTI_TURN_FUNC_DOC_FILE_MAPPING
from v2_design import TOP_K

FIELDS=('mode','when_tools','match_terms','condition','steps','stop','avoid')
STOPWORDS={'the','and','for','with','this','that','from','have','your','then','before',
           'after','tool','tools','call','user','error','check','verify','always','every'}

def domain_docs(domain):
    return readl(DATA/'multi_turn_func_doc'/MULTI_TURN_FUNC_DOC_FILE_MAPPING[domain])

def words(s):
    s=re.sub(r'([a-z])([A-Z])',r'\1 \2',s).lower()
    return {w for w in re.findall('[a-z]+',s) if len(w)>=3 and w not in STOPWORDS}

def clean_cards(domain,cards,examples):
    if not isinstance(cards,list) or len(cards)>2:raise ValueError('At most two cards')
    names={d['name'] for d in domain_docs(domain)}
    result=[]
    for item in cards:
        if set(item)!=set(FIELDS):raise ValueError('Unexpected card fields')
        if item['mode'] not in ('intent','error'):raise ValueError('Invalid trigger mode')
        if not 1<=len(item['when_tools'])<=3 or not set(item['when_tools'])<=names:
            raise ValueError('Trigger tools must come from namespace')
        if not 1<=len(item['match_terms'])<=4:raise ValueError('Need specific matching terms')
        normalized=[]
        for term in item['match_terms']:
            if not isinstance(term,str) or len(term)>35:raise ValueError('Bounded text matching terms required')
            term=' '.join(term.lower().split())
            if words(term) and term not in normalized:normalized.append(term)
        # Matching terms are hypotheses about future requests, not verbatim
        # quotes. Discard stop words without rejecting an otherwise valid card.
        if not normalized:
            normalized=sorted(words(' '.join(item['when_tools'])+' '+item['condition']))[:4]
        if not normalized:raise ValueError('No usable matching information')
        if not 1<=len(item['steps'])<=3 or any(not isinstance(s,str) or len(s)>140 for s in item['steps']):
            raise ValueError('One to three bounded steps')
        if any(not isinstance(item[k],str) or not item[k] or len(item[k])>140 for k in ('condition','stop','avoid')):
            raise ValueError('Bounded condition, stop and avoidance required')
        prose=' '.join(item['steps'])
        referenced=sorted(n for n in names if re.search(r'\b'+re.escape(n)+r'\b',prose))
        if not referenced:raise ValueError('Procedure must name an actual tool')
        if 'multi_turn_base_' in prose:raise ValueError('Task IDs cannot be procedure content')
        result.append({**deepcopy(item),'match_terms':normalized,'referenced_tools':referenced})
    return result

def apply_patch(bank,domain,cards,round_num,sources):
    new=deepcopy(bank);old=new.get(domain,[]);entries=[];changes=[]
    for i,card in enumerate(cards):
        previous=old[i] if i<len(old) else None
        same=previous and all(previous[k]==card[k] for k in (*FIELDS,'referenced_tools'))
        if same:entries.append(previous);continue
        entry={**deepcopy(card),'scope':domain,'id':f'{domain}:{i+1}',
               'version':previous['version']+1 if previous else 1,'updated_round':round_num,
               'sources':sources}
        entries.append(entry)
        changes.append({'action':'revise' if previous else 'add','id':entry['id'],
                        'old':previous,'new':entry})
    for previous in old[len(cards):]:changes.append({'action':'remove','id':previous['id'],'old':previous})
    if entries:new[domain]=entries
    else:new.pop(domain,None)
    return new,changes

def card_text(card):
    return (f"Namespace {card['scope']}. Apply only if {card['condition']} "
            +' Procedure: '+' '.join(card['steps'])+' Stop: '+card['stop']+' Avoid: '+card['avoid'])

def is_error_result(text):
    try:
        value=json.loads(text)
        if isinstance(value,dict):return bool(value.get('error')) or value.get('status')=='error'
    except (ValueError,TypeError):pass
    return text.lower().startswith(('error during execution:','invalid call:','error:'))

def retrieve(bank,task,goal,trace,step,mode='full'):
    all_cards=[c for group in bank.values() for c in group]
    if mode=='unscoped':
        return sorted(all_cards,key=lambda c:(-c['updated_round'],c['id']))[:TOP_K]
    available={d['name'] for d in docs(task)}
    query=words(goal);scored=[]
    for c in all_cards:
        if c['scope'] not in task['involved_classes']:continue
        if not set(c['referenced_tools']+c['when_tools'])<=available:continue
        score=0
        if c['mode']=='intent':
            hits=sum(bool(words(term)&query) for term in c['match_terms'])
            if not hits:continue
            score=hits
        else:
            recent=trace[-3:]
            for t in recent:
                fb=(t.get('feedback') or '').lower()
                call=t.get('call') or ''
                if not call or call.split('(')[0] not in c['when_tools']:continue
                if not is_error_result(fb):continue
                fbwords=words(fb)
                hits=sum(bool(words(term)&fbwords) for term in c['match_terms'])
                if hits:score=max(score,10+hits)
            if not score:continue
        scored.append((score,c))
    return [c for _,c in sorted(scored,key=lambda x:(-x[0],-x[1]['updated_round'],x[1]['id']))[:TOP_K]]

def proposal_schema(domain):
    names=[d['name'] for d in domain_docs(domain)]
    card={'type':'object','properties':{
        'mode':{'type':'string','enum':['intent','error']},
        'when_tools':{'type':'array','items':{'type':'string','enum':names},'minItems':1,'maxItems':3},
        'match_terms':{'type':'array','items':{'type':'string','maxLength':35},'minItems':1,'maxItems':4},
        'condition':{'type':'string','maxLength':140},
        'steps':{'type':'array','items':{'type':'string','maxLength':140},'minItems':1,'maxItems':3},
        'stop':{'type':'string','maxLength':140},'avoid':{'type':'string','maxLength':140}},
        'required':list(FIELDS),'additionalProperties':False}
    return {'type':'object','properties':{'cards':{'type':'array','items':card,'maxItems':2}},
            'required':['cards'],'additionalProperties':False}
