"""Recreate every trajectory and memory decision from recorded model outputs, offline."""
import argparse
import json
from pathlib import Path
from collections import Counter
from experiment import (SOURCES,MODES,ARMS,MAX_ROUNDS,split,propose,gate,stats,load)
from agent import LIMIT,rollout
from local_llm import ROOT,MODEL_SHA,EXE_SHA,digest


def read_test(p):
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines()]


def replay(cases,mode,mem,rows,cache):
    assert len(rows)==len(cases)
    count = 0
    for (case,variant),row in zip(cases,rows):
        it = iter(row["trace"])
        def recorded(prompt):
            nonlocal count
            response = next(it)["llm"]
            if cache is not None and prompt in cache:
                assert response=={"raw":cache[prompt],"cache_hit":True}
            else:
                assert "cache_hit" not in response and response["predicted"]>0
                assert response["seconds"]>=0 and response["evaluated"]>0
                count += 1
                if cache is not None:
                    cache[prompt] = response["raw"]
            return response
        reconstructed = rollout(case,variant,mode,mem,recorded)
        assert json.loads(json.dumps(reconstructed))==row,case.uid
    return count


def verify(out):
    if not __debug__:
        raise RuntimeError("Do not use python -O")
    metadata,seal,done = [load(out/(stem+".json")) for stem in ("design","sealed","complete")]
    assert metadata["modes"]==list(MODES) and metadata["arms"]==list(ARMS)
    assert metadata["sources"]=={f:digest(ROOT/f) for f in SOURCES}
    assert metadata["step_limit"]==LIMIT and metadata["round_cap"]==MAX_ROUNDS
    for book in (seal["before_test"],done["files"]):
        for f,h in book.items():
            assert digest(out/f)==h,f
    assert set(seal["before_test"])=={"design.json"} | {
        p.relative_to(out).as_posix() for m in MODES for p in (out/m).glob("*.json")}
    runtime = load(out/"runtime.json")
    assert runtime["model_sha256"]==MODEL_SHA and runtime["server_sha256"]==EXE_SHA
    seen = set()
    dev,val,test = [split(s,metadata["seed"],seen) for s in ("dev","val","test")]
    train_calls,test_calls,episodes,probes = 0,0,0,0
    results = {}
    for m in MODES:
        root = out/m
        cache,mem,attempted = {},{},set()
        events = load(root/"events.json")
        current = load(root/"val-00.json")
        train_calls += replay(val,m,mem,current,cache)
        assert events[0]=={"round":0,"memory":{},"validation":stats(current)}
        for i in range(1,MAX_ROUNDS+1):
            rows = load(root/("dev-%02d.json"%i))
            train_calls += replay(dev,m,mem,rows,cache)
            proposal = propose(rows,mem,attempted)
            if proposal is None:
                assert len(events)==i and load(root/"stop.json")["round"]==i
                break
            probes += len(proposal["probes"])
            attempted.add(proposal["key"])
            candidate = {**mem,proposal["key"]:proposal["action"]}
            new = load(root/("val-%02d.json"%i))
            train_calls += replay(val,m,candidate,new,cache)
            decision = gate(current,new)
            if decision["accepted"]:
                mem,current = candidate,new
            assert events[i]=={"round":i,"dev":stats(rows),"proposal":proposal,
                "gate":decision,"candidate":stats(new),"memory":mem,"validation":stats(current)}
        assert load(root/"memory.json")==mem
        for arm in ARMS:
            rows = read_test(root/("test-"+arm+".jsonl"))
            test_mem = {"base":{},"reminder":{"_reminder":True},"memory":mem}[arm]
            test_calls += replay(test,m,test_mem,rows,None)
            episodes += len(rows)
            results[m+"_"+arm] = stats(rows)
    assert train_calls==seal["train_calls"] and train_calls+test_calls==runtime["calls"]
    assert load(out/"results.json")==results
    print(json.dumps({"verified":True,"unique_test_cases":len(test),"test_episodes":episodes,
        "probe_steps":probes,"dev_val_model_calls":train_calls,"test_model_calls":test_calls,
        "results":results},ensure_ascii=False,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("path",type=Path,nargs="?",default=ROOT/"reference"/"run1")
    verify(p.parse_args().path)
