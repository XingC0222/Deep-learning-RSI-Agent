"""Replay a teaching example, or independently rerun it without cross-policy caching."""
import argparse
from pathlib import Path
import tempfile
from world import Case
from drift_analysis import DEFAULT,LABEL,LANG,load,read_test,commands
import drift as d


def show(arm,row):
    print("\n",LABEL[arm],"通过" if row["ok"] else "失败","写入",row["writes"],"次",
          "结束数量",row["qty_end"])
    for j,t in enumerate(row["trace"],1):
        print(f'{j:2}  {t["call"]:<11} → {t["feedback"]}',
              "[建议 "+t["advice"]+"]" if t["advice"] else "")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,default=DEFAULT)
    p.add_argument("--seed",type=int,choices=d.SEEDS,default=51001)
    p.add_argument("--case",type=int,choices=range(32),default=25)
    p.add_argument("--mode",choices=d.MODES,default="numeric")
    p.add_argument("--variant",type=int,choices=(0,1),default=0)
    p.add_argument("--live",action="store_true")
    p.add_argument("--home",type=Path,default=d.DEFAULT_HOME)
    p.add_argument("--device",default="Vulkan0")
    args=p.parse_args()
    path=args.run/str(args.seed)/args.mode
    uid=f"test-{args.seed}-{args.case:03d}"
    task=next(Case(**c) for c in load(path.parent/"test_cases.json") if c["uid"]==uid)
    mem=load(path/"policies.json")
    stored=next(q["rows"] for q in read_test(path/"test.jsonl")
                if q["id"]==uid and q["variant"]==args.variant)
    print(uid,LANG[args.variant],stored["repair"]["request"])
    if not args.live:
        print("离线回放，未调用模型")
        for a in LABEL:
            show(a,stored[a])
        return
    print("独立推理，不复用其他策略的模型输出")
    with tempfile.TemporaryDirectory() as tmp,d.server(args.home,tmp,args.device) as client:
        for a in LABEL:
            api=d.Interface(d.Order if a=="before" else d.Revised,[task],args.mode)
            r=api.episode(uid,args.variant,mem[a],client.decide)
            show(a,r)
            print("与存档命令、反馈和判分一致",commands(r)==commands(stored[a]) and r["ok"]==stored[a]["ok"])
        print("独立调用模型",client.count,"次")


if __name__=="__main__":
    main()
