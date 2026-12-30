"""Offline exact replay of V3 contracts, cache coupling, tools and admissions."""
import argparse
import json
from pathlib import Path
import tempfile
from benchmark import ROOT,tasks,sha,verify_upstream
from verify import normalize
from v3_client import Replay
from v3_experiment import run,hashes


def main(source):
    for name in ('v3-evidence-interrupted','v3-duplicates-interrupted'):
        folder=ROOT/'diagnostics'/name
        manifest=json.loads((folder/'INTERRUPTED.json').read_text(encoding='utf8'))
        for filename,digest in manifest['files'].items():assert sha((folder/filename).read_bytes())==digest,(name,filename)
    folder=ROOT/'diagnostics/v3-proposer-format'
    manifest=json.loads((folder/'ARCHIVE.json').read_text(encoding='utf8'))
    for filename,digest in manifest['files'].items():assert sha((folder/filename).read_bytes())==digest,filename
    complete=json.loads((source/'complete.json').read_text(encoding='utf8'))
    for filename,digest in complete['files'].items():assert sha((source/filename).read_bytes())==digest,filename
    plan=json.loads((source/'protocol.json').read_text(encoding='utf8'))
    assert plan['sources']==hashes();assert plan['upstream_commit']==verify_upstream()
    assert plan['status']=='development_only' and plan['splits']['test']==[]
    seed=None
    if 'seed_cache' in plan:
        seed=source/plan['seed_cache']['file'];assert sha(seed.read_bytes())==plan['seed_cache']['sha256']
    replay=Replay(source/'responses.jsonl',seed)
    try:
        with tempfile.TemporaryDirectory() as temp:
            target=Path(temp)
            (target/'protocol.json').write_bytes((source/'protocol.json').read_bytes())
            result=run(target,replay,plan,tasks());assert result==complete['summary']
            assert replay.file.readline()==''
            for old in source.rglob('*.json'):
                new=target/old.relative_to(source)
                if not new.exists():continue
                x,y=[json.loads(p.read_text(encoding='utf8')) for p in (old,new)]
                assert (normalize(x)==normalize(y) if isinstance(x,dict) and 'trace' in x else x==y),old
        print('V3 VERIFIED',replay.count,'logical requests;',replay.physical_count,'actual inferences. DEVELOPMENT ONLY.')
    finally:replay.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=ROOT/'reference/v3-dev1')
    main(p.parse_args().run)
