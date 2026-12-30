"""Offline replay checks every request, real API return, cost and full-task grade."""
import argparse
import json
from pathlib import Path
import tempfile
from benchmark import ROOT,sha,readl
from v3_client import Replay
from v5_data import verify_external
from v5_experiment import evaluate,hashes
from verify import normalize


def main(source):
    complete=json.loads((source/'complete.json').read_text(encoding='utf8'))
    for rel,digest in complete['files'].items():assert sha((source/rel).read_bytes())==digest,rel
    protocol=json.loads((source/'protocol.json').read_text(encoding='utf8'))
    design=json.loads((ROOT/'v5_design.json').read_text(encoding='utf8'))
    assert protocol['design']==design and protocol['no_learning'] is True
    assert protocol['sources']==hashes()
    assert design['external_manifest_sha256']==verify_external()
    frozen=json.loads((ROOT/design['frozen_skill_file']).read_text(encoding='utf8'))
    assert protocol['frozen_library']==frozen['library']
    assert sha((ROOT/design['frozen_skill_file']).read_bytes())==design['frozen_skill_sha256']
    cases=json.loads((ROOT/'v5_cases.json').read_text(encoding='utf8'))
    seed=None
    if 'seed_cache' in protocol:
        seed=source/protocol['seed_cache']['file']
        assert sha(seed.read_bytes())==protocol['seed_cache']['sha256']
    replay=Replay(source/'responses.jsonl',seed)
    try:
        with tempfile.TemporaryDirectory() as temp:
            target=Path(temp)
            result=evaluate(target,replay,protocol,cases,frozen['library'],protocol['stage'])
            assert result==complete['result']
            assert replay.count==complete['logical_requests']
            assert replay.physical_count==complete['new_physical_inferences']
            assert replay.file.readline()==''
            for filename in ('local.jsonl','full.jsonl'):
                if not (source/filename).exists():continue
                old,new=readl(source/filename),readl(target/filename)
                assert len(old)==len(new)
                for a,b in zip(old,new):
                    assert a['id']==b['id'] and set(a['rows'])==set(b['rows'])
                    for arm in a['rows']:
                        assert normalize(a['rows'][arm])==normalize(b['rows'][arm]),(a['id'],arm)
        print('V5 VERIFIED',result,replay.count,'logical requests;',replay.physical_count,
              'actual new inferences. Offline replay is an audit, not independent inference.')
    finally:replay.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=ROOT/'reference/v5-broader')
    main(p.parse_args().run)
