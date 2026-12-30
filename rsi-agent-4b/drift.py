"""Study 5. Learn recovery programs from visible tool returns, then detect and repair stale rules."""
import argparse
from collections import Counter,defaultdict
from dataclasses import asdict
from pathlib import Path
import json
import tempfile
import time

import agent
import experiment as ex
import guided
import multistep as m
from drift_world import SEEDS, LIMIT, exclusions, cases, Revised, Order
from local_llm import ROOT, DEFAULT_HOME, server, digest, MODEL_SHA, EXE_SHA
from world import RECOVERY_TOOLS

MODES=("numeric","descriptive")
ARMS=("before","frozen","discard","reset","repair","empty")
FILES=m.SOURCES+("drift_world.py","drift.py")
DEPTH=3
MIN_WITNESSES=2


def design():
    return {"seeds":list(SEEDS),"modes":list(MODES),"arms":list(ARMS),
        "primary":"repair vs frozen after change, by feedback and paired wording",
        "controls":["before vs frozen","repair vs discard","repair vs reset","repair vs empty"],
        "secondary":"matched wording pairs, stock vs unaffected, validation rounds and cost",
        "limit":LIMIT,"max_recovery_depth":DEPTH,"minimum_contradictions":MIN_WITNESSES,
        "development":"single faults; explicit increase or decrease only",
        "cache":"exact prompt only; cleared between fits, and every test case, wording and mode",
        "sources":{f:digest(ROOT/f) for f in FILES}}


def family(key):
    return key.split("/")[0]


class Memo:
    def __init__(self,client):
        self.client,self.cache,self.hits=client,{},0

    def __call__(self,prompt):
        if prompt in self.cache:
            self.hits+=1
            return {"raw":self.cache[prompt],"cache_hit":True}
        res=self.client.decide(prompt)
        self.cache[prompt]=res["raw"]
        return res


class Interface:
    """The learner gets rollouts and resettable probes, never the migration label."""
    def __init__(self,world,items,mode):
        self.world=world
        self.tasks={c.uid:c for c in items}
        self.mode=mode

    def episode(self,uid,variant,mem,decide):
        c=self.tasks[uid]
        env=self.world(c)
        request=agent.instruction(c,variant)
        trace,history=[],[]
        for _ in range(LIMIT):
            prompt,key,note=guided.guided_prompt(request,env,history,self.mode,mem)
            reply=decide(prompt)
            cmd=reply["raw"].strip()
            feedback=agent.public_result(env,agent.execute(env,cmd),self.mode)
            trace.append({"key":key,"advice":note,"call":cmd,"feedback":feedback,
                          "prompt_sha256":m.sha(prompt),"llm":reply})
            history.append(cmd+" → "+feedback+"\n")
            if env.reply:
                break
        return {"id":uid,"request":request,"ok":env.success(),"steps":len(trace),
                "writes":env.writes,"qty_end":env.qty,"verified":env.verified,"trace":trace}

    def trial(self,row,i,actions):
        """Replay the public prefix. Invalid corrections cannot change another episode."""
        env=self.world(self.tasks[row["id"]])
        for t in row["trace"][:i]:
            outcome=agent.public_result(env,agent.execute(env,t["call"]),self.mode)
            assert outcome==t["feedback"]
        assert agent.key_for(env.observe(),self.mode)==row["trace"][i]["key"]
        log=[]
        for action in actions:
            assert action in RECOVERY_TOOLS
            k=agent.key_for(env.observe(),self.mode)
            fb=agent.public_result(env,agent.execute(env,action),self.mode)
            log.append({"key":k,"action":action,"feedback":fb})
            if not fb.startswith("进展 "):
                break
        return {"id":row["id"],"prefix":i,"log":log}


def observations(rows):
    """All fault encounters, including those in eventually successful episodes."""
    groups=defaultdict(list)
    for row in rows:
        already=set()
        for i,t in enumerate(row["trace"]):
            if t["key"] and family(t["key"]) not in already:
                k=family(t["key"])
                groups[k].append((row,i))
                already.add(k)
    return groups


def check_route(trial,row,i,mem):
    steps=[]
    k=row["trace"][i]["key"]
    for _ in range(DEPTH):
        if k not in mem:
            return {"result":"missing","steps":steps}
        steps.append(trial(row,i,[s["log"][-1]["action"] for s in steps]+[mem[k]]))
        fb=steps[-1]["log"][-1]["feedback"]
        if fb=="故障解除":
            return {"result":"ok","steps":steps}
        if not fb.startswith("进展 "):
            return {"result":"contradiction","steps":steps}
        k=fb.split(" ",1)[1]
    return {"result":"incomplete","steps":steps}


def discover(trial,sources):
    """Use positive actions first, otherwise try recovery tools in a fixed order."""
    counts=defaultdict(Counter)
    for row,i in sources:
        for t in row["trace"][i:]:
            if t["key"] and t["call"] in RECOVERY_TOOLS and (
                    t["feedback"]=="故障解除" or t["feedback"].startswith("进展 ")):
                counts[t["key"]][t["call"]]+=1
    paths,attempts,mapping=[],[],{}
    for row,i in sources:
        k=row["trace"][i]["key"]
        commands=[]
        for _ in range(DEPTH):
            order=sorted(RECOVERY_TOOLS,key=lambda x:-counts[k][x])
            for action in order:
                replay=trial(row,i,commands+[action])
                attempts.append(replay)
                last=replay["log"][-1]
                assert last["key"]==k
                fb=last["feedback"]
                if fb=="故障解除" or fb.startswith("进展 "):
                    if k in mapping and mapping[k]!=action:
                        return {},[],attempts
                    mapping[k]=action
                    commands.append(action)
                    break
            else:
                return {},[],attempts
            if fb=="故障解除":
                paths.append({"id":row["id"],"solved":row["ok"],"steps":replay["log"]})
                break
            k=fb.split(" ",1)[1]
        else:
            return {},[],attempts
    return mapping,paths,attempts


def counts(rows):
    return {"n":len(rows),"solved":sum(r["ok"] for r in rows),
            "steps":sum(r["steps"] for r in rows)}


def gate(old,new,checks):
    a={r["id"] for r in old if r["ok"]}
    b={r["id"] for r in new if r["ok"]}
    def steps(rows):
        return sum(r["steps"] for r in rows if r["id"] in a&b)
    saved=steps(old)-steps(new)
    confirmed=len(checks)>=MIN_WITNESSES and all(t["result"]=="ok" for t in checks)
    return {"gained":sorted(b-a),"lost":sorted(a-b),"saved":saved,"confirmed":confirmed,
            "accept":confirmed and not bool(a-b) and (bool(b-a) or saved>=0)}


def fit(path,dev_ids,val_ids,play,trial,initial,client):
    """No flag or error-to-command lookup describes which experience (if any) has expired."""
    path.mkdir()
    before=client.count
    decide=Memo(client)
    def evaluate(ids,mem,name):
        rows=[play(uid,0,mem,decide) for uid in ids]
        ex.save(path/(name+".json"),rows)
        return rows
    mem=dict(initial)
    dev=evaluate(dev_ids,mem,"initial-dev")
    val=evaluate(val_ids,mem,"initial-val")
    groups=observations(dev)
    audit,retired,pending={},{},[]
    for k,observed in groups.items():
        old={key:a for key,a in mem.items() if family(key)==k}
        attempts=[check_route(trial,r,i,old) for r,i in observed]
        bad=sum(x["result"]=="contradiction" for x in attempts)
        missing=any(x["result"] in ("missing","incomplete") for x in attempts)
        audit[k]={"trials":attempts,"contradictions":bad,"old":old}
        if bad>=MIN_WITNESSES:
            retired.update(old)
            mem={key:a for key,a in mem.items() if family(key)!=k}
        if bad>=MIN_WITNESSES or missing:
            pending.append(k)
    pruned=mem.copy()
    history=[{"event":"initial","memory":initial,"dev":counts(dev),"validation":counts(val)}]
    if retired:
        dev=evaluate(dev_ids,mem,"retired-dev")
        val=evaluate(val_ids,mem,"retired-val")
        history.append({"event":"retire","memory":mem,"dev":counts(dev),"validation":counts(val)})
    rounds=[]
    while pending:
        observed=observations(dev)
        def rank(code):
            return (-sum(not row["ok"] for row,i in observed.get(code,[])),code)
        k=min(pending,key=rank)
        pending.remove(k)
        candidate,paths,probes=discover(trial,observed.get(k,[]))
        checks=[check_route(trial,r,i,candidate) for r,i in observations(val).get(k,[])]
        proposal={**mem,**candidate}
        n=len(rounds)+1
        new=evaluate(val_ids,proposal,"trial-%02d"%n)
        decision=gate(val,new,checks)
        if decision["accept"]:
            mem=proposal
            val=new
            dev=evaluate(dev_ids,mem,"accepted-dev-%02d"%n)
        rounds.append({"family":k,"candidate":candidate,"paths":paths,"probes":probes,
                       "checks":checks,"gate":decision,"trial":counts(new)})
        history.append({"event":"keep" if decision["accept"] else "reject","family":k,
                        "memory":mem,"dev":counts(dev),"validation":counts(val)})
    record={"audit":audit,"retired":retired,"pruned":pruned,"rounds":rounds,
            "history":history,"final":mem,"calls":client.count-before,"memo_hits":decide.hits}
    ex.save(path/"learning.json",record)
    print(path.parent.parent.name,path.parent.name,path.name,"removed",len(retired),
          "val",[x["validation"]["solved"] for x in history],"memory",mem,flush=True)
    return record


def study(root,client):
    ex.save(root/"design.json",design())
    seen=exclusions()
    policies={}
    for seed in SEEDS:
        bank={p:cases(seed,p,seen) for p in ("devA","valA","devB","valB")}
        base=root/str(seed)
        base.mkdir()
        ex.save(base/"learning_cases.json",{p:[asdict(c) for c in v] for p,v in bank.items()})
        for mode in MODES:
            folder=base/mode
            folder.mkdir()
            def learn(name,phase,world,mem):
                dev,val=bank["dev"+phase],bank["val"+phase]
                api=Interface(world,dev+val,mode)
                return fit(folder/name,[c.uid for c in dev],[c.uid for c in val],
                           api.episode,api.trial,mem,client)
            old=learn("acquire","A",Order,{})["final"]
            warm=learn("adapt","B",Revised,old)
            cold=learn("rebuild","B",Revised,{})
            policy={"before":old,"frozen":old,"discard":warm["pruned"],"empty":{},
                    "reset":cold["final"],"repair":warm["final"]}
            ex.save(folder/"policies.json",policy)
            policies[seed,mode]=policy
    assert len(seen)==490+32*len(SEEDS)
    ex.save(root/"sealed.json",{"files":m.hashes(root),"learn_calls":client.count})
    print("SEALED: all policies ready",client.count,flush=True)
    summary={}
    for seed in SEEDS:
        tasks=cases(seed,"test",seen)
        ex.save(root/str(seed)/"test_cases.json",[asdict(c) for c in tasks])
        for mode in MODES:
            folder=root/str(seed)/mode
            interfaces=[Interface(w,tasks,mode) for w in (Order,Revised)]
            start=client.count
            counter=Counter()
            with (folder/"test.jsonl").open("x",encoding="utf-8") as f:
                for j,c in enumerate(tasks,1):
                    for variant in (0,1):
                        decide=Memo(client)
                        paired={}
                        for arm in ARMS:
                            api=interfaces[0 if arm=="before" else 1]
                            row=api.episode(c.uid,variant,policies[seed,mode][arm],decide)
                            counter[arm]+=int(row["ok"])
                            paired[arm]=row
                        print(json.dumps({"id":c.uid,"variant":variant,"rows":paired},
                                         ensure_ascii=False),file=f,flush=True)
                    if j%8==0:
                        print(seed,mode,j,"pairs",dict(counter),flush=True)
            summary[f"{seed}_{mode}"]={"passed":dict(counter),"calls":client.count-start}
    assert len(seen)==490+64*len(SEEDS)
    ex.save(root/"scores.json",summary)
    assert ex.load(root/"design.json")==design()
    assert all(digest(root/n)==v for n,v in ex.load(root/"sealed.json")["files"].items())


def run(out,home,device):
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    with server(home,out,device) as llm,(out/"responses.jsonl").open("x",encoding="utf-8") as f:
        study(out,m.Recorder(llm,f))
    ex.save(out/"complete.json",{"seconds":time.perf_counter()-start,
        "files":{p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob("*.json*"))}})


def verify(root):
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    info=ex.load(root/"complete.json")
    rt=ex.load(root/"runtime.json")
    assert rt["model_sha256"]==MODEL_SHA and rt["server_sha256"]==EXE_SHA
    assert all(digest(root/n)==h for n,h in info["files"].items())
    with tempfile.TemporaryDirectory() as d,(root/"responses.jsonl").open(encoding="utf-8") as f:
        reader=m.Playback(f)
        study(Path(d),reader)
        assert f.readline()=="" and reader.count==rt["calls"]
        for file in Path(d).rglob("*.json*"):
            assert digest(file)==digest(root/file.relative_to(d)),file
    print("Verified",rt["calls"],"calls; elapsed",round(info["seconds"],2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--home",type=Path,default=DEFAULT_HOME)
    p.add_argument("--device",default="Vulkan0")
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out",type=Path)
    g.add_argument("--verify",type=Path)
    args=p.parse_args()
    if args.verify:
        verify(args.verify)
    else:
        run(args.out,args.home,args.device)
