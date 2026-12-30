"""Re-execute all tools and compare every frozen repair-regression decision."""
import argparse
import json
from pathlib import Path
import tempfile
from benchmark import ROOT,readl,sha
from v3_client import Replay
from v5_data import verify_external
from v6_experiment import hashes,evaluate
from verify import normalize


def main(source):
    diagnostic=ROOT/'diagnostics/v6-feedback-wrapper'
    audit=json.loads((diagnostic/'INTERRUPTED.json').read_text(encoding='utf8'))
    for rel,digest in audit['files'].items():assert sha((diagnostic/rel).read_bytes())==digest,rel
    assert audit['status']=='INTERRUPTED_DEVELOPMENT_DIAGNOSTIC'
    complete=json.loads((source/'complete.json').read_text(encoding='utf8'))
    for rel,digest in complete['files'].items():assert sha((source/rel).read_bytes())==digest,rel
    protocol=json.loads((source/'protocol.json').read_text(encoding='utf8'));plan=protocol['design']
    assert protocol['no_learning'] and plan['no_learning'] and plan['no_seed_cache']
    assert protocol['sources']==hashes()
    previous=json.loads((ROOT/'v5_design.json').read_text(encoding='utf8'))
    for key in ('local_ids','full_ids','public_audit','full_selection_groups','frozen_skill_sha256'):
        assert plan[key]==previous[key]
    assert plan['external_manifest_sha256']==verify_external()
    source_skill=ROOT/plan['frozen_skill_file']
    assert sha(source_skill.read_bytes())==plan['frozen_skill_sha256']
    assert protocol['frozen_library']==json.loads(source_skill.read_text(encoding='utf8'))['library']
    cases=json.loads((ROOT/'v5_cases.json').read_text(encoding='utf8'))
    replay=Replay(source/'responses.jsonl')
    try:
        with tempfile.TemporaryDirectory() as temp:
            target=Path(temp)
            result=evaluate(target,replay,protocol,cases,protocol['stage'])
            assert result==complete['result']
            assert replay.count==complete['logical_requests']
            assert replay.physical_count==complete['new_physical_inferences']
            assert replay.file.readline()==''
            for filename in ('local.jsonl','full.jsonl'):
                if not (source/filename).exists():continue
                a,b=readl(source/filename),readl(target/filename)
                assert len(a)==len(b)
                for old,new in zip(a,b):
                    assert old['id']==new['id']
                    for arm in old['rows']:
                        assert normalize(old['rows'][arm])==normalize(new['rows'][arm]),(old['id'],arm)
        print('V6 VERIFIED',result,replay.count,'logical requests;',replay.physical_count,
            'new inferences. Known-case engineering regression, not new generalization.')
    finally:replay.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=ROOT/'reference/v6-repair')
    main(p.parse_args().run)
