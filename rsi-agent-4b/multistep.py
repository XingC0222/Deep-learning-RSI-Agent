"""Frozen Qwen: extend the original policy with feedback-conditional recovery sequences."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import tempfile
import time

import agent
import experiment as ex
import guided
from local_llm import DEFAULT_HOME, ROOT, digest, server, MODEL_SHA, EXE_SHA
from world import Case, Order, RECOVERY_TOOLS

SEEDS = (41001, 41002)
PRIOR = (27183, 81971, 20261228)
ARMS = ("original","sequence","hint","strict")
SOURCES = ex.SOURCES + ("guided.py","multistep.py")
MODES = ("numeric","descriptive")


def plan():
    return {"seeds":list(SEEDS),"prior":list(PRIOR),"modes":list(MODES),
            "arms":list(ARMS),"primary":"sequence vs original on all new tests, by feedback mode",
            "secondary":["hint at same transitions","strict validation gate","paired gains/losses",
                         "stage recovery","average steps","fault groups"],
            "max_tool_steps":agent.LIMIT,"max_probes_per_transition":len(RECOVERY_TOOLS),
            "cache":"training within seed and mode; test only exact prompts inside each case and mode",
            "python":platform.python_version(),"sources":{s:digest(ROOT/s) for s in SOURCES}}


def prior():
    # All prior scenarios are excluded using attributes only, never old model predictions.
    seen=set()
    for seed in PRIOR:
        history=set()
        for part in ("dev","val","test"):
            generate=ex.split if seed==ex.SEED else guided.distinct_split
            generate(part,seed,history)
        seen.update(history)
    assert len(seen)==294
    return seen


def match(history,key,rules):
    if not history or not key:
        return None
    for rule in rules:
        if rule["stage"]==key and history[-1]==rule["first"]+" → 进展 "+key+"\n":
            return rule
    return None


def conditional_prompt(request,env,history,mode,memory):
    if "_paths" not in memory:
        return guided.guided_prompt(request,env,history,mode,memory)
    key=agent.key_for(env.observe(),mode)
    chosen=match(history,key,memory["_paths"])
    transient=memory["_base"].copy()
    if chosen:
        if memory["_hint"]:
            transient["_reminder"]=True
        else:
            transient[key]=chosen["second"]
    return guided.guided_prompt(request,env,history,mode,transient)


def policy(base,paths,hint=False):
    return {"_base":base,"_paths":paths,"_hint":hint}


def transitions(rows,base):
    """Only a visible progress signal can open a possible two-step skill."""
    groups=defaultdict(list)
    for r in rows:
        for i,t in enumerate(r["trace"]):
            if t["feedback"].startswith("进展 ") and t["call"] in RECOVERY_TOOLS:
                stage=t["feedback"].split(" ",1)[1]
                if stage not in base:
                    groups[(t["key"],t["call"],stage)].append((r,i))
    return groups


def probe(row,i,second):
    """Use a disposable copy; replay the same prefix and inspect only public outcomes."""
    env=Order(Case(**row["case"]))
    for t in row["trace"][:i]:
        agent.execute(env,t["call"])
    t=row["trace"][i]
    assert agent.key_for(env.observe(),row["mode"])==t["key"]
    first_result=agent.public_result(env,agent.execute(env,t["call"]),row["mode"])
    assert first_result==t["feedback"] and first_result.startswith("进展 ")
    outcome=agent.public_result(env,agent.execute(env,second),row["mode"])
    return {"id":row["case"]["uid"],"step":i+1,"first_feedback":first_result,
            "second":second,"result":outcome}


def discover(dev,val,base):
    """Scan every observed transition, including successful histories. No error mapping."""
    candidates=[]
    dg,vg=transitions(dev,base),transitions(val,base)
    for key in sorted(dg,key=lambda k:(-len(dg[k]),k)):
        src,i=dg[key][0]
        tests=[]
        for action in RECOVERY_TOOLS:
            tests.append(probe(src,i,action))
            if tests[-1]["result"]=="故障解除":
                break
        if tests[-1]["result"]!="故障解除":
            continue
        witnesses=[probe(r,j,action) for r,j in vg.get(key,[])]
        rule={"start":key[0],"first":key[1],"stage":key[2],"second":action}
        candidates.append({"rule":rule,"support":len(dg[key]),"source_solved":src["ok"],
                           "probes":tests,"validation_replays":witnesses})
    return candidates


def choose(old,new,candidate,strict):
    local=candidate["validation_replays"]
    confirmed=bool(local) and all(t["result"]=="故障解除" for t in local)
    gate=ex.gate(old,new)
    # A tied end result can preserve a confirmed two-stage procedure in the main arm.
    tied=not gate["gained"] and not gate["lost"] and gate["common_steps_saved"]==0
    return {"task_gate":gate,"confirmed":confirmed,"tie":tied,
            "accept":confirmed and (gate["accepted"] or (tied and not strict))}


def extend(path,base,val,client):
    """Compare admission criteria using the same candidate order, tasks and tool budget."""
    events=ex.load(path/"events.json")
    dev=ex.load(sorted(path.glob("dev-*.json"))[-1])
    accepted=[e["round"] for e in events[1:] if e["gate"]["accepted"]]
    val0=ex.load(path/("val-%02d.json"%(accepted[-1] if accepted else 0)))
    assert ex.stats(val0)==events[-1]["validation"]
    proposals=discover(dev,val0,base)
    ex.save(path/"discovery.json",proposals)
    cache={t["prompt_sha256"]:t["llm"]["raw"] for r in val0 for t in r["trace"]}
    def decide(prompt):
        h=sha(prompt)
        if h in cache:
            return {"raw":cache[h],"cache_hit":True}
        response=client.decide(prompt)
        cache[h]=response["raw"]
        return response
    memories={"original":base}
    for arm in ("sequence","strict"):
        paths,current,decisions=[],val0,[]
        for n,cand in enumerate(proposals,1):
            attempt=paths+[cand["rule"]]
            rows=[agent.rollout(c,v,val0[0]["mode"],policy(base,attempt),decide) for c,v in val]
            verdict=choose(current,rows,cand,arm=="strict")
            ex.save(path/("%s-%02d.json"%(arm,n)),rows)
            if verdict["accept"]:
                paths,current=attempt,rows
            decisions.append({"rule":cand["rule"],"verdict":verdict,
                              "trial":ex.stats(rows),"retained":ex.stats(current),"paths":paths})
        memories[arm]=policy(base,paths)
        ex.save(path/(arm+"-gate.json"),decisions)
    memories["hint"]=policy(base,memories["sequence"]["_paths"],True)
    ex.save(path/"policies.json",memories)
    return memories


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


class Recorder:
    def __init__(self,client,out):
        self.client,self.out,self.count=client,out,0

    def decide(self,prompt):
        response=self.client.decide(prompt)
        self.count+=1
        print(json.dumps([sha(prompt),response],ensure_ascii=False),file=self.out,flush=True)
        return response


class Playback:
    def __init__(self,stream):
        self.stream,self.count=stream,0

    def decide(self,prompt):
        h,response=json.loads(next(self.stream))
        assert h==sha(prompt) and response["predicted"]>0 and "cache_hit" not in response
        self.count+=1
        return response


def paired(case,variant,mode,policies,client):
    cache={}
    def decide(prompt):
        if prompt in cache:
            return {"raw":cache[prompt],"cache_hit":True}
        r=client.decide(prompt)
        cache[prompt]=r["raw"]
        return r
    return {arm:agent.rollout(case,variant,mode,policies[arm],decide) for arm in ARMS}


def hashes(root):
    return {f.relative_to(root).as_posix():digest(f) for f in sorted(root.rglob("*.json"))}


def study(root,client):
    agent.prompt_for=conditional_prompt
    ex.save(root/"design.json",plan())
    seen=prior()
    learners={}
    for seed in SEEDS:
        dev=ex.split("dev",seed,seen)
        val=ex.split("val",seed,seen)
        for mode in MODES:
            path=root/str(seed)/mode
            path.parent.mkdir(exist_ok=True)
            before=client.count
            base=ex.train(path,mode,dev,val,client)
            midpoint=client.count
            memories=extend(path,base,val,client)
            learners[seed,mode]=memories
            ex.save(path/"cost.json",{"original":midpoint-before,"extension":client.count-midpoint})
            print("LEARNED",seed,mode,len(base),memories["sequence"]["_paths"],flush=True)
    assert len(seen)==294+42*len(SEEDS)
    ex.save(root/"sealed.json",{"before_test":hashes(root),"train_calls":client.count})
    print("SEALED all policies",client.count,flush=True)
    results={}
    for seed in SEEDS:
        test=ex.split("test",seed,seen)
        for mode in MODES:
            folder=root/str(seed)/mode
            totals={a:[] for a in ARMS}
            before=client.count
            with (folder/"test.jsonl").open("x",encoding="utf-8") as f:
                for j,(case,v) in enumerate(test,1):
                    rows=paired(case,v,mode,learners[seed,mode],client)
                    print(json.dumps(rows,ensure_ascii=False),file=f,flush=True)
                    for a in ARMS:
                        totals[a].append(rows[a])
                    if j%14==0:
                        print(seed,mode,j,[ex.stats(totals[a])["solved"] for a in ARMS],flush=True)
            results[str(seed)+"_"+mode]={"arms":{a:ex.stats(totals[a]) for a in ARMS},
                                         "inferences":client.count-before}
    assert len(seen)==294+98*len(SEEDS)
    ex.save(root/"results.json",results)
    assert all(digest(root/n)==v for n,v in ex.load(root/"sealed.json")["before_test"].items())
    assert ex.load(root/"design.json")==plan()


def run(out,home,device):
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    with server(home,out,device) as client, (out/"responses.jsonl").open("x",encoding="utf-8") as f:
        study(out,Recorder(client,f))
    ex.save(out/"complete.json",{"seconds":time.perf_counter()-start,
        "files":{p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob("*.json*"))}})


def verify(out):
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    record=ex.load(out/"complete.json")
    assert all(digest(out/f)==h for f,h in record["files"].items())
    rt=ex.load(out/"runtime.json")
    assert rt["model_sha256"]==MODEL_SHA and rt["server_sha256"]==EXE_SHA
    with tempfile.TemporaryDirectory() as d, (out/"responses.jsonl").open(encoding="utf-8") as f:
        reader=Playback(f)
        study(Path(d),reader)
        assert f.readline()=="" and reader.count==rt["calls"]
        for file in Path(d).rglob("*.json*"):
            assert digest(file)==digest(out/file.relative_to(d)),file.name
    print("VERIFIED",reader.count,"model calls, elapsed seconds",round(record["seconds"],2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--home",type=Path,default=DEFAULT_HOME)
    p.add_argument("--device",default="Vulkan0")
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out",type=Path)
    g.add_argument("--verify",type=Path)
    a=p.parse_args()
    if a.verify:
        verify(a.verify)
    else:
        run(a.out,a.home,a.device)
