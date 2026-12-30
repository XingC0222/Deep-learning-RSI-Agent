"""Independent follow-up: common check-list reminders for all three arms.
Run in its own process. The reference experiment's four source files stay unchanged.
"""
import argparse
from pathlib import Path

import agent
import experiment as ex
from local_llm import DEFAULT_HOME,ROOT,server

SEED2 = 81971
original_prompt,original_split = agent.prompt_for,ex.split


def checklist(obs):
    """Uses only public state, never the pending error's correct action."""
    if obs.resource:
        return ""
    if obs.logged_out:
        return "当前未登录，先 login。"
    if not obs.read:
        return "还没读单，任何写入（包括取消）前先 read。"
    if obs.written:
        if not obs.verified:
            return "本次写入已经完成，还缺写后核验。现在必须 read，不可直接 done 或重复写入。"
        return "本次写入已核验，立即 done，不要重复写入。"
    if not obs.editable or (obs.checked and not obs.enough and obs.op=="increase"):
        return "已确认不可修改或增量库存不足，必须保持原样并 keep。"
    if obs.approval_needed:
        return "还未得到审批，写入前必须 approve。"
    return ""


def guided_prompt(request,env,history,mode,memory):
    text,key,note = original_prompt(request,env,history,mode,memory)
    reminder = checklist(env.observe())
    if reminder:
        text=text.replace("下一条命令：","操作检查："+reminder+"\n下一条命令：")
    return text,key,note


def distinct_split(name,seed,seen):
    if name=="dev":
        # Disallow any exact scenario from the initial study. No scores/trajectories used.
        for s in ("dev","val","test"):
            original_split(s,ex.SEED,seen)
    return original_split(name,seed,seen)


def configure():
    agent.prompt_for = guided_prompt
    ex.split = distinct_split
    if "guided.py" not in ex.SOURCES:
        ex.SOURCES += ("guided.py",)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--home",type=Path,default=DEFAULT_HOME)
    p.add_argument("--device",default="Vulkan0")
    p.add_argument("--seed",type=int,default=SEED2)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--out",type=Path)
    group.add_argument("--verify",type=Path)
    args=p.parse_args()
    configure()
    if args.verify:
        import verify
        verify.verify(args.verify)
    else:
        ex.run(args.out,args.home,args.device,args.seed)
