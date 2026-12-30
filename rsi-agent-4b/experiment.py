"""Predefined paired experiment. Only development histories may suggest changes."""
import argparse
import collections
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import platform
import random
import time

from agent import execute, key_for, public_result, rollout, LIMIT
from local_llm import DEFAULT_HOME, ROOT, digest, server
from world import Case, FAULTS, KNOWN_PROTOCOLS, ALL_PROTOCOLS, RECOVERY_TOOLS, Order, make_case

MODES = ("descriptive","numeric")
ARMS = ("base","reminder","memory")
MAX_ROUNDS = 8
SOURCES = ("agent.py","experiment.py","world.py","local_llm.py")
SEED = 27183


def save(path, payload):
    path.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def split(name, seed, seen):
    """15 dev, 27 validation, 56 test; no identical complete scenarios."""
    rng = random.Random(seed*100+{"dev":1,"val":2,"test":3}[name])
    cases = []
    def add(proto, group, faults=(), change=False):
        while True:
            c = make_case(rng,"%s-%d-%03d"%(name,seed,len(cases)),group,proto,faults,change)
            signature = tuple(asdict(c).values())[2:]
            if signature not in seen:
                seen.add(signature)
                cases.append(c)
                return
    for proto in (ALL_PROTOCOLS if name=="test" else KNOWN_PROTOCOLS):
        for _ in range(2 if name=="test" else 1):
            add(proto,"normal")
        for fault in FAULTS:
            for _ in range(2 if name=="val" else 1):
                add(proto,"single",(fault,))
        if name=="test":
            for fault in ("order","stock"):
                add(proto,"changed",(fault,),True)
    if name=="test":
        for i,pair in enumerate(itertools.permutations(FAULTS,2)):
            add(ALL_PROTOCOLS[i%4],"pair",pair)
            add(ALL_PROTOCOLS[(i+1)%4],"pair",pair)
    rng.shuffle(cases)
    return [(c, int(name=="test" and i%2==1)) for i,c in enumerate(cases)]


def propose(rows, memory, attempted):
    """Rank unresolved stages by distinct failing episodes. No access to fault chains."""
    sources = collections.defaultdict(dict)
    for r in rows:
        if r["ok"]:
            continue
        for t,e in enumerate(r["trace"]):
            k = e["key"]
            if k and k not in memory and k not in attempted and (
                e["feedback"]=="异常 "+k or e["call"] in ("done","keep")):
                sources[k].setdefault(r["case"]["uid"],(r,t))
    if not sources:
        return None
    k = min(sources,key=lambda x:(-len(sources[x]),x))
    row, t = next(iter(sources[k].values()))
    probes = []
    for action in RECOVERY_TOOLS:
        # Rebuild the same simulator state for each harmless, single-step tool probe.
        env = Order(Case(**row["case"]))
        for e in row["trace"][:t]:
            execute(env,e["call"])
        assert key_for(env.observe(),row["mode"])==k
        outcome = public_result(env,execute(env,action),row["mode"])
        probes.append({"action":action,"result":outcome})
        if outcome=="故障解除" or outcome.startswith("进展 "):
            return {"key":k,"action":action,"source":row["case"]["uid"],"step":t+1,
                    "support":len(sources[k]),"probes":probes}
    raise ValueError("No progressing action for "+k)


def gate(old,new):
    old_ok = {r["case"]["uid"] for r in old if r["ok"]}
    new_ok = {r["case"]["uid"] for r in new if r["ok"]}
    common = old_ok & new_ok
    def cost(rows):
        return sum(r["steps"] for r in rows if r["case"]["uid"] in common)
    saved = cost(old)-cost(new)
    return {"gained":sorted(new_ok-old_ok),"lost":sorted(old_ok-new_ok),"common_steps_saved":saved,
            "accepted":not bool(old_ok-new_ok) and (bool(new_ok-old_ok) or saved>0)}


def stats(rows):
    return {"n":len(rows),"solved":sum(r["ok"] for r in rows),
            "steps":sum(r["steps"] for r in rows)}


def train(path,mode,dev,val,client):
    path.mkdir()
    cache = {}
    def decide(prompt):
        if prompt in cache:
            return {"raw":cache[prompt],"cache_hit":True}
        res = client.decide(prompt)
        cache[prompt] = res["raw"]
        return res
    def evaluate(cases,mem,filename):
        rows = [rollout(c,v,mode,mem,decide) for c,v in cases]
        save(path/filename,rows)
        return rows
    memory, attempted = {},set()
    current = evaluate(val,memory,"val-00.json")
    events = [{"round":0,"memory":{},"validation":stats(current)}]
    print(mode,"initial",stats(current),flush=True)
    for i in range(1,MAX_ROUNDS+1):
        rows = evaluate(dev,memory,"dev-%02d.json"%i)
        proposal = propose(rows,memory,attempted)
        if not proposal:
            save(path/"stop.json",{"round":i,"reason":"no untried stage from failed dev runs"})
            break
        attempted.add(proposal["key"])
        candidate = {**memory,proposal["key"]:proposal["action"]}
        new = evaluate(val,candidate,"val-%02d.json"%i)
        decision = gate(current,new)
        if decision["accepted"]:
            memory,current = candidate,new
        event = {"round":i,"dev":stats(rows),"proposal":proposal,"gate":decision,
                 "candidate":stats(new),"memory":memory,"validation":stats(current)}
        events.append(event)
        print(mode,i,proposal["key"],proposal["action"],decision["accepted"],stats(current),flush=True)
        save(path/"events.json",events)
    save(path/"events.json",events)
    save(path/"memory.json",memory)
    return memory


def run(out,home,device,seed):
    out.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    seen = set()
    dev,val = split("dev",seed,seen),split("val",seed,seen)
    spec = {"seed":seed,"modes":MODES,"arms":ARMS,"step_limit":LIMIT,"round_cap":MAX_ROUNDS,
            "python":platform.python_version(),"sources":{f:digest(ROOT/f) for f in SOURCES}}
    save(out/"design.json",spec)
    with server(home,out,device) as client:
        memories = {m:train(out/m,m,dev,val,client) for m in MODES}
        frozen = {p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob("*.json"))}
        save(out/"sealed.json",{"before_test":frozen,"train_calls":client.count,
                                "seconds_to_seal":time.perf_counter()-start})
        print("SEALED",client.count,flush=True)
        test = split("test",seed,seen)
        results = {}
        for m in MODES:
            for arm in ARMS:
                mem = {"base":{},"reminder":{"_reminder":True},"memory":memories[m]}[arm]
                rows = []
                # A fresh model request at EVERY test step. No local decision memoization.
                with (out/m/("test-"+arm+".jsonl")).open("x",encoding="utf-8") as f:
                    for j,(c,v) in enumerate(test,1):
                        row = rollout(c,v,m,mem,client.decide)
                        rows.append(row)
                        print(json.dumps(row,ensure_ascii=False),file=f,flush=True)
                        if j%14==0:
                            print(m,arm,j,stats(rows),flush=True)
                results[m+"_"+arm] = stats(rows)
        save(out/"results.json",results)
        assert all(digest(out/name)==h for name,h in frozen.items())
        assert all(digest(ROOT/name)==h for name,h in spec["sources"].items())
    save(out/"complete.json",{"seconds":time.perf_counter()-start,"files":{
        p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob("*.json*"))}})
    print("COMPLETE",round(time.perf_counter()-start,1),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--home",type=Path,default=DEFAULT_HOME)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",default="Vulkan0")
    parser.add_argument("--seed",type=int,default=SEED)
    args=parser.parse_args()
    run(args.out,args.home,args.device,args.seed)
