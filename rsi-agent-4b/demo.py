"""Offline trace comparison, or a fresh GPU rerun for one example."""
import argparse
from pathlib import Path
import tempfile
from agent import rollout
from experiment import ARMS,MODES,load
from local_llm import DEFAULT_HOME,ROOT,server
from world import Case
from verify import read_test


def show(arm,r):
    print("\n%s   %s   %d 步"%(arm,"成功" if r["ok"] else "失败",r["steps"]))
    for j,t in enumerate(r["trace"],1):
        print("%2d  %-13s → %s%s"%(j,t["call"],t["feedback"],
              "   [经验建议 "+t["advice"]+"]" if t["advice"] else ""))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,default=ROOT/"reference"/"run1")
    p.add_argument("--mode",choices=MODES,default="numeric")
    p.add_argument("--case",type=int,help="case suffix, from 0 to 55")
    p.add_argument("--live",action="store_true")
    p.add_argument("--home",type=Path,default=DEFAULT_HOME)
    p.add_argument("--device",default="Vulkan0")
    a=p.parse_args()
    if "guided.py" in load(a.run/"design.json")["sources"]:
        from guided import configure
        configure()
    d=a.run/a.mode
    rows={arm:read_test(d/("test-"+arm+".jsonl")) for arm in ARMS}
    if a.case is None:
        idx=next((j for j,r in enumerate(rows["memory"]) if r["ok"] and
            not rows["base"][j]["ok"] and r["case"]["group"]=="pair"),
            next((j for j,r in enumerate(rows["memory"]) if r["ok"] and not rows["base"][j]["ok"]),0))
    else:
        if not 0<=a.case<=55:
            p.error("case must be between 0 and 55")
        idx=next(i for i,r in enumerate(rows["base"]) if r["case"]["uid"].endswith("-%03d"%a.case))
    sample=rows["base"][idx]
    print("现场重新推理" if a.live else "历史轨迹回放（未调用模型）",
          sample["case"]["uid"],a.mode,sample["request"])
    if a.live:
        with tempfile.TemporaryDirectory() as path, server(a.home,path,a.device) as client:
            for arm,mem in zip(ARMS,({},{"_reminder":True},load(d/"memory.json"))):
                show(arm,rollout(Case(**sample["case"]),sample["variant"],a.mode,mem,client.decide))
    else:
        for arm in ARMS:
            show(arm,rows[arm][idx])
