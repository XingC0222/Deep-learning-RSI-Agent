"""Explicit input-coupled comparison: identical requests share one sampled output.

This is NOT independent re-inference for each arm. Both logical requests and
actual inference costs are recorded. Server prompt caching is disabled.
"""
from copy import deepcopy
import json
import time
from benchmark import sha


def payload(messages,schema,max_tokens):
    prompt=''.join('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n' for m in messages)
    return {'prompt':prompt+'<|im_start|>assistant\n','n_predict':max_tokens,'temperature':0,
      'seed':17,'json_schema':schema,'cache_prompt':False,'stream':False,'stop':['<|im_end|>']}


def request_key(request):return sha(json.dumps(request,sort_keys=True,separators=(',',':')))


def load_seed(path):
    memo={}
    if path is None:return memo
    for line in path.open(encoding='utf8'):
        row=json.loads(line);key=request_key(row['request'])
        assert key==row['key']
        if key in memo:assert memo[key]==row['response']
        else:memo[key]=deepcopy(row['response'])
    return memo


class CoupledClient:
    def __init__(self,transport,path,seed=None):
        self.transport=transport;self.log=path.open('x',encoding='utf8')
        self.memo=load_seed(seed);self.count=0;self.physical_count=0

    def complete(self,messages,schema,tag,max_tokens=220):
        req=payload(messages,schema,max_tokens);key=request_key(req);hit=key in self.memo
        if hit:response=deepcopy(self.memo[key])
        else:
            start=time.perf_counter();result=self.transport.request('/completion',req)
            response={'raw':result['content'],'seconds':round(time.perf_counter()-start,5),
              'predicted':result.get('tokens_predicted'),'evaluated':result.get('tokens_evaluated'),
              'truncated':result.get('truncated',False),'stopped_limit':result.get('stopped_limit'),
              'timings':result.get('timings',{})}
            self.physical_count+=1;self.transport.count+=1;self.memo[key]=deepcopy(response)
        self.count+=1
        print(json.dumps({'index':self.count,'physical_count':self.physical_count,'tag':tag,'key':key,
          'cache_hit':hit,'request':req,'response':response},ensure_ascii=False),file=self.log,flush=True)
        if response['truncated']:raise RuntimeError('Context truncated; see V3 request log')
        return response

    def close(self):self.log.close()


class Replay:
    def __init__(self,path,seed=None):
        self.file=path.open(encoding='utf8');self.memo=load_seed(seed);self.count=0;self.physical_count=0

    def complete(self,messages,schema,tag,max_tokens=220):
        row=json.loads(next(self.file));req=payload(messages,schema,max_tokens);key=request_key(req)
        assert row['request']==req and row['key']==key and row['tag']==tag,tag
        hit=key in self.memo
        assert row['cache_hit']==hit
        if hit:assert row['response']==self.memo[key]
        else:self.memo[key]=deepcopy(row['response']);self.physical_count+=1
        self.count+=1
        assert (self.count,self.physical_count)==(row['index'],row['physical_count'])
        if row['response']['truncated']:raise RuntimeError('Context truncated in V3 replay')
        return row['response']

    def close(self):self.file.close()
