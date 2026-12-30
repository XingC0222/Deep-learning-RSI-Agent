"""Replay archived model decisions and official grading without a GPU."""
import argparse
import json
from pathlib import Path
import tempfile
from benchmark import ROOT,tasks,sha,verify_upstream
from experiment import learn,test,hashes

class Replay:
    def __init__(self,path):
        self.file=path.open(encoding='utf8');self.count=0
    def complete(self,messages,schema,tag,max_tokens=220):
        r=json.loads(next(self.file))
        prompt=''.join('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n' for m in messages)
        prompt+='<|im_start|>assistant\n'
        assert r['tag']==tag,(r['tag'],tag)
        assert r['request']=={'prompt':prompt,'n_predict':max_tokens,'temperature':0,'seed':17,
             'json_schema':schema,'cache_prompt':True,'stream':False,'stop':['<|im_end|>']},tag
        self.count+=1
        assert self.count==r['index']
        return r['response']

def normalize(row):
    # Some official error details contain in-memory Python objects. Their
    # addresses are irrelevant to scoring and vary between processes.
    return {k:v for k,v in row.items() if k!='official'}

def main(run):
    complete=json.loads((run/'complete.json').read_text(encoding='utf8'))
    for p,digest in complete['files'].items():assert sha((run/p).read_bytes())==digest,p
    plan=json.loads((run/'protocol.json').read_text(encoding='utf8'))
    assert plan['sources']==hashes()
    assert plan['plan']['upstream_commit']==verify_upstream()
    assert plan['plan']==json.loads((ROOT/'design.json').read_text(encoding='utf8'))
    replay=Replay(run/'responses.jsonl')
    with tempfile.TemporaryDirectory() as tmp:
        target=Path(tmp)
        frozen=learn(target,replay,plan['plan'],tasks())
        assert frozen==json.loads((run/'frozen.json').read_text(encoding='utf8'))
        summary=test(target,replay,plan['plan'],tasks(),frozen)
        assert summary==complete['summary']
        assert replay.file.readline()==''
        for old in run.rglob('*.json'):
            rel=old.relative_to(run)
            new=target/rel
            if not new.exists():continue
            a,b=[json.loads(p.read_text(encoding='utf8')) for p in (old,new)]
            if isinstance(a,dict) and 'trace' in a:assert normalize(a)==normalize(b),rel
            else:assert a==b,rel
        old=[json.loads(s) for s in (run/'test.jsonl').read_text(encoding='utf8').splitlines()]
        new=[json.loads(s) for s in (target/'test.jsonl').read_text(encoding='utf8').splitlines()]
        assert len(old)==len(new)==60
        for a,b in zip(old,new):
            assert a['id']==b['id']
            for arm in a['rows']:assert normalize(a['rows'][arm])==normalize(b['rows'][arm]),(a['id'],arm)
    print('VERIFIED',replay.count,'recorded model calls, learning decisions and 180 test episodes.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,default=ROOT/'reference/public1')
    main(p.parse_args().run)
