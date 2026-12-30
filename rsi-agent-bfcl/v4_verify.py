"""Re-execute the official APIs and replay recorded model decisions exactly."""
import argparse
import json
from pathlib import Path
import tempfile
from benchmark import ROOT,sha,verify_upstream
from v3_client import Replay
from v4_experiment import run,hashes
from v4_env import exposure_pairs


def main(source):
    complete=json.loads((source/'complete.json').read_text(encoding='utf8'))
    for name,digest in complete['files'].items():assert sha((source/name).read_bytes())==digest,name
    protocol=json.loads((source/'protocol.json').read_text(encoding='utf8'))
    assert protocol['sources']==hashes()
    assert protocol['data']==json.loads((ROOT/'v4_design.json').read_text(encoding='utf8'))
    assert protocol['data']['upstream_commit']==verify_upstream()
    assert protocol['cases_sha256']==sha((ROOT/'v4_cases.json').read_bytes())
    assert protocol['data']['prior_exposure_sha256']==sha((ROOT/'v4_exposure.json').read_bytes())
    assert set(json.loads((ROOT/'v4_exposure.json').read_text(encoding='utf8'))['pair_groups'])==exposure_pairs()
    cases=json.loads((ROOT/'v4_cases.json').read_text(encoding='utf8'))
    replay=Replay(source/'responses.jsonl')
    try:
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            temp_root=Path(tempfile.gettempdir()).resolve()
            assert out.resolve().is_relative_to(temp_root) and out.resolve()!=temp_root
            (out/'protocol.json').write_bytes((source/'protocol.json').read_bytes())
            result=run(out,replay,protocol,cases);assert result==complete['results']
            assert replay.file.readline()==''
            for old in source.rglob('*.json'):
                fresh=out/old.relative_to(source)
                if fresh.exists():
                    assert json.loads(old.read_text(encoding='utf8'))==json.loads(fresh.read_text(encoding='utf8')),old
        print('V4 VERIFIED',replay.count,'logical requests;',replay.physical_count,'new inferences;',
              len(protocol['data']['splits']['test'])*3,'held-out DERIVED recovery episodes.')
    finally:replay.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=ROOT/'reference/v4-seed17')
    main(p.parse_args().run)
