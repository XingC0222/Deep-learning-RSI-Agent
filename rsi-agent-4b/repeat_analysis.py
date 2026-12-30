"""Compare the two guided runs on disjoint scenarios without changing training code."""
from collections import Counter
from dataclasses import asdict
from html.parser import HTMLParser
import subprocess
import sys

import analyze as a
from experiment import ARMS, load, save
from guided import distinct_split
from local_llm import ROOT
from verify import read_test


RUNS = ("run3", "run2")
MODES = ("numeric", "descriptive")
REF = ROOT / "reference"


def scenarios(seed):
    seen = set()
    return {tuple(asdict(c).values())[2:] for part in ("dev", "val", "test")
            for c, _ in distinct_split(part, seed, seen)}


def check_design():
    specs = []
    samples = []
    for run in RUNS:
        subprocess.run([sys.executable, "-X", "utf8", "guided.py", "--verify",
                        str(REF / run)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        spec = load(REF / run / "design.json")
        seed = spec.pop("seed")
        samples.append(scenarios(seed))
        rt = load(REF / run / "runtime.json")
        specs.append((spec, rt["model_sha256"], rt["server_sha256"], rt["args"]))
    assert specs[0] == specs[1]
    assert len(samples[0]) == len(samples[1]) == 98 and samples[0].isdisjoint(samples[1])
    # Seed selection depends only on task attributes, never on scores.
    first = next(i for i in range(20261227, 20262227) if scenarios(i).isdisjoint(samples[1]))
    assert first == load(REF / "run3" / "design.json")["seed"]


def summary(data):
    body = []
    pooled = {}
    for m in MODES:
        counts = Counter()
        for run in RUNS:
            part = data[run+"_"+m]
            counts.update({arm:part["summary"][arm]["ok"] for arm in ARMS})
            for arm in ("base","reminder"):
                for kind in ("gained","lost"):
                    counts[arm+"_"+kind] += len(part["paired"][arm][kind])
            body.append([a.TITLES[m], a.TITLES[run][:3]]+
                        [str(part["summary"][arm]["ok"])+"/56" for arm in ARMS]+
                        ["+%d / −%d" % (len(part["paired"][arm]["gained"]),
                                       len(part["paired"][arm]["lost"])) for arm in ARMS[:2]])
        pooled[m] = dict(counts, n=112)
        body.append([a.TITLES[m],"合计"]+["%d/112"%counts[arm] for arm in ARMS]+
                    ["+%d / −%d"%(counts[arm+"_gained"],counts[arm+"_lost"]) for arm in ARMS[:2]])
    data["pooled"] = pooled
    return a.table(["反馈","批次","无经验","通用提醒","自动经验","对无经验增 / 退","对提醒增 / 退"],body)


def main():
    check_design()
    a.TITLES["run3"]="第三轮 · 新样本复验"
    data = {}
    links, panels = [], []
    for run in RUNS:
        for mode in MODES:
            links.append('<a href="#'+run+mode+'">'+a.TITLES[run][:3]+' · '+a.TITLES[mode]+'</a>')
            panels.append(a.panel(run, mode, data))
            rows = read_test(REF/run/mode/"test-memory.jsonl")
            data[run+"_"+mode]["failure_last_stage"] = dict(Counter(
                r["trace"][-1]["key"] or "无活动故障码" for r in rows if not r["ok"]))
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>4B 订单智能体 · 同配置复验</title><style>'''+a.STYLE+'''</style>
<main id="top"><header><h1>换一批订单，自动积累的经验还有用吗？</h1>
<p>Qwen3-4B-Instruct-2507　·　固定权重　·　每题最多 12 步　·　离线回放</p>
<p>第三轮与第二轮使用相同代码和操作检查提示，分别从空经验开始学习。每轮有 15 道开发题、27 道验证题和 56 道测试题。两轮共 112 道不同测试题。第一轮的提示设置不同，未计入合计。</p>
<p>新增指对照组失败而经验组成功，退步指对照组成功而经验组失败。每种报错均在同一批题上比较三组，不能把六次评测当成六道独立题。</p>'''
    html += summary(data)+'<nav>'+"".join(links)+'</nav></header>'+"".join(panels)+'</main></html>'
    assert html.count("<article>")==672 and html.count("<details>")==224
    assert html.count("<li>")==sum(v["steps"] for run in RUNS
        for v in load(REF/run/"results.json").values())
    HTMLParser().feed(html)
    save(ROOT/"replication.json",data)
    (ROOT/"replication.html").write_text(html,encoding="utf-8")
    print("Both runs verified.",data["pooled"])


if __name__=="__main__":
    main()
