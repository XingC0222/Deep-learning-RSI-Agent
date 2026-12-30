import argparse
from pathlib import Path
import json,time
from benchmark import ROOT,tasks,save
from backend import server,DEFAULT_HOME
from v2_actor import rollout
from v2_design import CONTEXT

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--home',type=Path,default=DEFAULT_HOME)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    plan=json.loads((ROOT/'v2_design.json').read_text(encoding='utf8'))
    bank=tasks();rows=[];start=time.perf_counter()
    with server(args.out,args.home,CONTEXT) as client:
        for uid in plan['splits']['learn'][:4]:
            r=rollout(bank[uid],{},client,'v2/pilot/'+uid,'fixed');rows.append(r)
            save(args.out/(uid+'.json'),r)
            print(uid,r['ok'],r['prefix_turns'],'/',r['turns'],'invalid',r['invalid_outputs'],flush=True)
    save(args.out/'summary.json',{'n':len(rows),'passed':sum(r['ok'] for r in rows),
                                 'seconds':round(time.perf_counter()-start,2)})
