"""Verify every saved decision, then continue an interrupted run without retuning."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time
from backend import server,DEFAULT_HOME
from benchmark import ROOT,sha,save,tasks,verify_upstream
from verify import normalize
from v2_design import CONTEXT
from v2_experiment import hashes,learn,test


class ResumeClient:
    def __init__(self,source,out,home):
        self.source,self.out,self.home=source,out,home
        self.file=(source/'responses.jsonl').open(encoding='utf8')
        self.log=(out/'responses.jsonl').open('x',encoding='utf8',newline='\n')
        self.count=0;self.prefix_count=0;self.seconds=0.;self.live=None
        self.stack=ExitStack();self.live_log=None;self.started=None

    def complete(self,messages,schema,tag,max_tokens=220):
        line=next(self.file,None)
        if line is not None:
            r=json.loads(line)
            prompt=''.join('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n' for m in messages)
            prompt+='<|im_start|>assistant\n'
            request={'prompt':prompt,'n_predict':max_tokens,'temperature':0,'seed':17,
                     'json_schema':schema,'cache_prompt':True,'stream':False,'stop':['<|im_end|>']}
            assert r['tag']==tag,(r['tag'],tag)
            assert r['request']==request,tag
            self.count+=1;self.prefix_count+=1
            assert r['index']==self.count
            self.log.write(line);self.log.flush()
            response=r['response']
        else:
            if self.live is None:
                self.started=time.perf_counter()
                self.live=self.stack.enter_context(server(self.out/'continuation',self.home,CONTEXT))
                self.live.count=self.count
                self.live_log=(self.out/'continuation/responses.jsonl').open(encoding='utf8')
                print('RESUME: verified',self.prefix_count,'saved requests; starting new inference.',flush=True)
            response=self.live.complete(messages,schema,tag,max_tokens)
            self.count=self.live.count
            newline=self.live_log.readline()
            assert newline and json.loads(newline)['index']==self.count
            self.log.write(newline);self.log.flush()
        self.seconds+=response['seconds']
        if response['truncated']:raise RuntimeError('Context truncated in recorded or resumed request')
        return response

    def close(self):
        self.stack.close();self.file.close();self.log.close()
        if self.live_log:self.live_log.close()


def main(source,out,home):
    assert not (source/'complete.json').exists(),'Use only an incomplete source run.'
    protocol=json.loads((source/'protocol.json').read_text(encoding='utf8'))
    assert protocol['sources']==hashes()
    plan=protocol['plan']
    assert plan==json.loads((ROOT/'v2_design.json').read_text(encoding='utf8'))
    assert verify_upstream()==plan['upstream_commit']
    prefix_sha=sha((source/'responses.jsonl').read_bytes())
    old=[json.loads(s) for s in (source/'test.jsonl').read_text(encoding='utf8').splitlines()]
    assert [r['id'] for r in old]==plan['splits']['test'][:len(old)]
    out.mkdir(parents=True,exist_ok=False)
    save(out/'protocol.json',protocol)
    client=ResumeClient(source,out,home)
    started=time.perf_counter()
    try:
        frozen=learn(out,client,plan,tasks())
        assert frozen==json.loads((source/'frozen.json').read_text(encoding='utf8'))
        summary=test(out,client,plan,tasks(),frozen)
    finally:client.close()
    actual=[json.loads(s) for s in (out/'test.jsonl').read_text(encoding='utf8').splitlines()]
    for x,y in zip(old,actual):
        assert x['id']==y['id']
        for a in x['rows']:assert normalize(x['rows'][a])==normalize(y['rows'][a]),(x['id'],a)
    assert sha((source/'responses.jsonl').read_bytes())==prefix_sha
    resume={'source_run':source.name,'reason':'Host session ended before inference completed.',
      'prefix_responses_sha256':prefix_sha,'verified_prefix_calls':client.prefix_count,
      'verified_complete_tasks':len(old),'new_model_calls':client.count-client.prefix_count,
      'all_model_calls':client.count,'continuation_including_replay_seconds':round(time.perf_counter()-started,3),
      'protocol_changed':False,'core_changed':False,'test_set_changed':False,
      'timing_note':'Original process wall-clock duration is unavailable; complete.seconds is the sum of recorded model request times, excluding the session gap and replay.'}
    save(out/'resume.json',resume)
    runtime=json.loads((out/'continuation/runtime.json').read_text(encoding='utf8'))
    runtime['note']='Hardware snapshot from continuation; calls includes verified prefix and new calls.'
    save(out/'runtime.json',runtime)
    save(out/'complete.json',{'summary':summary,'seconds':round(client.seconds,2),
      'time_measure':'sum_recorded_model_request_seconds','files':{
       p.relative_to(out).as_posix():sha(p.read_bytes()) for p in out.rglob('*.json*')}})
    print('RESUMED V2 FINISHED',summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--home',type=Path,default=DEFAULT_HOME)
    a=p.parse_args();main(a.source,a.out,a.home)
