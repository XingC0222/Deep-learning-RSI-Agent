"""Rebuild scoped learning, cached unaffected rows and all four held-out arms."""
import argparse
import json
from pathlib import Path
import tempfile
from benchmark import ROOT,sha,tasks,verify_upstream
from verify import Replay as BaseReplay,normalize
from v2_experiment import learn,test,hashes

class Replay(BaseReplay):
    def complete(self,*args,**kwargs):
        response=super().complete(*args,**kwargs)
        if response['truncated']:raise RuntimeError('Context truncated in archived request')
        return response

def main(run):
    for directory,marker in [('v2-interrupted','ABORTED.json'),('v2-session-interruption','INTERRUPTED.json')]:
        folder=ROOT/'diagnostics'/directory
        manifest=json.loads((folder/marker).read_text(encoding='utf8'))
        for filename,digest in manifest['files'].items():
            assert sha((folder/filename).read_bytes())==digest,(directory,filename)
    complete=json.loads((run/'complete.json').read_text(encoding='utf8'))
    for name,digest in complete['files'].items():assert sha((run/name).read_bytes())==digest,name
    protocol=json.loads((run/'protocol.json').read_text(encoding='utf8'))
    if (run/'resume.json').exists():
        resumed=json.loads((run/'resume.json').read_text(encoding='utf8'))
        prefix=ROOT/'diagnostics/v2-session-interruption/responses.jsonl'
        assert sha(prefix.read_bytes())==resumed['prefix_responses_sha256']
        with prefix.open(encoding='utf8') as old,(run/'responses.jsonl').open(encoding='utf8') as current:
            prefix_count=0
            for line in old:
                assert json.loads(line)==json.loads(next(current))
                prefix_count+=1
        assert prefix_count==resumed['verified_prefix_calls']
        assert not any(resumed[k] for k in ('protocol_changed','core_changed','test_set_changed'))
    assert protocol['sources']==hashes()
    plan=protocol['plan']
    assert plan==json.loads((ROOT/'v2_design.json').read_text(encoding='utf8'))
    assert verify_upstream()==plan['upstream_commit']
    replay=Replay(run/'responses.jsonl')
    with tempfile.TemporaryDirectory() as temp:
        out=Path(temp)
        frozen=learn(out,replay,plan,tasks())
        assert frozen==json.loads((run/'frozen.json').read_text(encoding='utf8'))
        summary=test(out,replay,plan,tasks(),frozen)
        assert summary==complete['summary']
        assert replay.file.readline()==''
        if (run/'resume.json').exists():assert replay.count==resumed['all_model_calls']
        for old in run.rglob('*.json'):
            new=out/old.relative_to(run)
            if not new.exists():continue
            a,b=[json.loads(p.read_text(encoding='utf8')) for p in (old,new)]
            assert (normalize(a)==normalize(b) if 'trace' in a else a==b),old.relative_to(run)
        a,b=[[json.loads(s) for s in (p/'test.jsonl').read_text(encoding='utf8').splitlines()]
             for p in (run,out)]
        assert len(a)==len(b)==len(plan['splits']['test'])
        for x,y in zip(a,b):
            assert x['id']==y['id']
            assert set(x['rows'])==set(y['rows'])=={'fixed','unscoped','unfiltered','full'}
            for arm in x['rows']:assert normalize(x['rows'][arm])==normalize(y['rows'][arm]),(x['id'],arm)
    print('V2 VERIFIED',replay.count,'recorded model calls and',len(a)*4,'held-out episodes.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=ROOT/'reference/v2-public2')
    main(p.parse_args().run)
