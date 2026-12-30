import argparse
import json
from pathlib import Path
import time
from benchmark import ROOT,tasks,save,verify_upstream
from backend import server,DEFAULT_HOME
from actor import rollout

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--home',type=Path,default=DEFAULT_HOME)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    design=json.loads((ROOT/'design.json').read_text())
    assert verify_upstream()==design['upstream_commit']
    bank=tasks(); rows=[];start=time.perf_counter()
    with server(args.out,args.home) as client:
        for uid in design['pilot_ids']:
            row=rollout(bank[uid],'',client,'pilot/'+uid)
            save(args.out/(uid+'.json'),row)
            rows.append(row)
            print(uid,'pass',row['ok'],'prefix',row['prefix_turns'],'/',row['turns'],
                  'tools',row['tool_calls'],'model',row['model_calls'],flush=True)
    save(args.out/'summary.json',{'ids':[r['id'] for r in rows],'passed':sum(r['ok'] for r in rows),
             'n':len(rows),'seconds':round(time.perf_counter()-start,2)})
