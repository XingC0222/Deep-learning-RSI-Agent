"""Display a paired case, optionally running each policy independently on the local GPU."""
import argparse
import tempfile
from pathlib import Path
import multistep as m
from multistep_analysis import NAMES,ORDER,read_test


def show(arm,row):
    print(NAMES[arm],"通过" if row["ok"] else "失败",str(row["steps"])+" 步")
    for i,t in enumerate(row["trace"],1):
        print(f'{i:2d}  {t["call"]:<13} → {t["feedback"]}',
              ("[经验建议 "+t["advice"]+"]") if t["advice"] else "")


def commands(row):
    return [(t["call"],t["feedback"],t["advice"]) for t in row["trace"]]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,default=m.ROOT/"reference"/"run4")
    p.add_argument("--seed",choices=m.SEEDS,type=int,default=m.SEEDS[0])
    p.add_argument("--mode",choices=m.MODES,default="numeric")
    p.add_argument("--case",type=int,default=53,choices=range(56))
    p.add_argument("--live",action="store_true")
    p.add_argument("--home",type=Path,default=m.DEFAULT_HOME)
    p.add_argument("--device",default="Vulkan0")
    args=p.parse_args()
    folder=args.run/str(args.seed)/args.mode
    uid=f"test-{args.seed}-{args.case:03d}"
    rows=next(r for r in read_test(folder/"test.jsonl") if r["original"]["case"]["uid"]==uid)
    source=rows["original"]
    policies=m.ex.load(folder/"policies.json")
    print(uid,args.mode,source["request"])
    if not args.live:
        print("历史回放，未调用模型")
        for a in ORDER:
            show(a,rows[a])
    else:
        print("四组分别重新推理，不共享模型输出")
        m.agent.prompt_for=m.conditional_prompt
        with tempfile.TemporaryDirectory() as d,m.server(args.home,d,args.device) as client:
            for a in ORDER:
                new=m.agent.rollout(m.Case(**source["case"]),source["variant"],args.mode,
                                    policies[a],client.decide)
                show(a,new)
                print("与历史动作及结果一致",commands(new)==commands(rows[a]) and new["ok"]==rows[a]["ok"])
            print("模型推理次数",client.count)
