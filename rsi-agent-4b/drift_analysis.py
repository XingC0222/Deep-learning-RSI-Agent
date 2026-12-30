"""Paired analysis of version change, selective revision and alternative wording."""
import argparse
from collections import Counter
from pathlib import Path
import json
from html import escape
import drift as d
from experiment import load,save
from verify import read_test
from analyze import table, STYLE

LABEL={"before":"旧协议","frozen":"沿用旧表","discard":"只淘汰","empty":"无经验",
       "reset":"清空重学","repair":"自主修订"}
LANG=("明确方向","只给目标")
MODES={"numeric":"编号报错","descriptive":"语义报错"}
ROOT=d.ROOT
DEFAULT=ROOT/"reference"/"run5"


def model_cost(folder,rec):
    probes=[step for val in rec["audit"].values() for check in val["trials"] for step in check["steps"]]
    for rnd in rec["rounds"]:
        probes.extend(rnd["probes"])
        probes.extend(step for check in rnd["checks"] for step in check["steps"])
    actions=sum(row["steps"] for p in folder.glob("*.json") if p.name!="learning.json" for row in load(p))
    assert actions==rec["memo_hits"]+rec["calls"]
    return {"calls":rec["calls"],"probes":len(probes),
            "probe_steps":sum(t["prefix"]+len(t["log"]) for t in probes),
            "policy_steps":actions,"total_steps":actions+sum(t["prefix"]+len(t["log"]) for t in probes),
            "candidates":len(rec["rounds"]),
            "solved_sources":sum(int(p["solved"]) for r in rec["rounds"] for p in r["paths"]),
            "failed_sources":sum(int(not p["solved"]) for r in rec["rounds"] for p in r["paths"])}


def summary(items):
    return {arm:{"n":len(items),"ok":sum(i["rows"][arm]["ok"] for i in items),
                "steps":sum(i["rows"][arm]["steps"] for i in items)} for arm in LABEL}


def flips(items,a,b):
    changed={"gained":[],"lost":[]}
    for i in items:
        x,y=i["rows"][a]["ok"],i["rows"][b]["ok"]
        if x!=y:
            changed["gained" if y else "lost"].append([i["id"],i["variant"]])
    return changed


def language(items):
    a={t["id"]:t["rows"] for t in items if t["variant"]==0}
    b={t["id"]:t["rows"] for t in items if t["variant"]==1}
    assert a.keys()==b.keys() and len(items)==2*len(a)
    result={}
    for arm in LABEL:
        first={uid for uid in a if a[uid][arm]["ok"]}
        second={uid for uid in b if b[uid][arm]["ok"]}
        result[arm]={"n":len(a),"explicit":len(first),"goal":len(second),
                     "explicit_only":sorted(first-second),"goal_only":sorted(second-first),
                     "both":len(first & second),"neither":len(a)-len(first | second)}
    return result


def report(items):
    a=[r for r in items if r["affected"]]
    b=[r for r in items if not r["affected"]]
    return {"total":summary(items),"stock":summary(a),"unchanged":summary(b),
       "wording":language(items),"wording_stock":language(a),
       "repair_vs":{arm:flips(items,arm,"repair") for arm in LABEL if arm!="repair"},
       "shock":flips(items,"before","frozen"),
       "repair_failures":dict(Counter(r["rows"]["repair"]["trace"][-1]["feedback"]
                         for r in items if not r["rows"]["repair"]["ok"]))}


def commands(row):
    return [(t["call"],t["feedback"]) for t in row["trace"]]


def analyze(root):
    costs={}
    details={}
    meta=Counter()
    results={}
    test_ids=set()
    for mode in MODES:
        items=[]
        by_seed={}
        cost={a:Counter() for a in ("acquire","adapt","rebuild")}
        for seed in d.SEEDS:
            folder=root/str(seed)/mode
            bank={c["uid"]:c for c in load(folder.parent/"test_cases.json")}
            test_ids.update(bank)
            policies=load(folder/"policies.json")
            for phase in cost:
                rec=load(folder/phase/"learning.json")
                stats=model_cost(folder/phase,rec)
                cost[phase].update(stats)
                costs[f"{seed}/{mode}/{phase}"]=stats
                if phase=="adapt":
                    details[f"{seed}/{mode}"]={"old":rec["history"][0]["memory"],
                        "retired":rec["retired"],"audit":{k:v["contradictions"] for k,v in rec["audit"].items()},
                        "revised":rec["final"],"reset_identical":rec["final"]==policies["reset"],
                        "validation":[e["validation"]["solved"] for e in rec["history"]]}
            batch=read_test(folder/"test.jsonl")
            assert len(batch)==64 and {(x["id"],x["variant"]) for x in batch}=={
                (uid,v) for uid in bank for v in range(2)}
            for i in batch:
                c=bank[i["id"]]
                i["seed"]=seed
                i["affected"]="stock" in c["faults"]
                rows=i["rows"]
                assert len(set(x["request"] for x in rows.values()))==1
                assert len(rows)==6
                fresh=set()
                for arm in d.ARMS:
                    row=rows[arm]
                    assert row["id"]==i["id"]
                    for t in row["trace"]:
                        h=t["prompt_sha256"]
                        assert bool(t["llm"].get("cache_hit"))==(h in fresh)
                        meta["reused" if h in fresh else "test_calls"]+=1
                        fresh.add(h)
                    meta["trajectories"]+=1
                if not i["affected"]:
                    assert commands(rows["before"])==commands(rows["frozen"])
                    if commands(rows["frozen"])!=commands(rows["repair"]):
                        meta["unchanged_protocol_action_differences"]+=1
                if policies["repair"]==policies["reset"]:
                    assert commands(rows["reset"])==commands(rows["repair"])
            by_seed[str(seed)]=report(batch)
            items+=batch
        results[mode]={"pooled":report(items),"seeds":by_seed,"costs":cost}
    rt=load(root/"runtime.json")
    meta["learning_calls"]=sum(v["calls"] for v in costs.values())
    meta["calls"]=rt["calls"]
    assert meta["calls"]==meta["learning_calls"]+meta["test_calls"]
    assert meta["learning_calls"]==load(root/"sealed.json")["learn_calls"]
    assert len(test_ids)==96 and meta["trajectories"]==2304
    meta.update({"seconds":round(load(root/"complete.json")["seconds"],2),"cases":len(test_ids)})
    return {"results":results,"memory":details,"cost_by_fit":costs,"accounting":dict(meta)}


def textcell(t):
    return f'{t["ok"]}/{t["n"]}'


def dashboard(data,root):
    body=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>协议变化与经验修订 · 实验记录</title>
<style>'''+STYLE+'''
main{max-width:1360px}summary b{float:none;margin-left:14px}code{overflow-wrap:anywhere}
details[open]{background:#fbfcfe}article{background:white}details details{margin:8px 12px}
@media print{.interactive{display:none}h2, h3{break-after:avoid}table,article{break-inside:avoid}}
</style><main id="top"><header>
<h1>订单接口变化后，智能体怎样修订经验？</h1>
<p>第五轮实验　/　Qwen3-4B-Instruct-2507　/　三个种子　/　96 个独立场景</p>
<p>旧协议遇到库存过期时直接查库存，新协议需先读单。系统只能观察执行反馈。每行结果使用同一批订单与两种请求说法，每个场景共用同一数量、协议选项和故障顺序。旧协议列采用旧环境，其余列均在新环境中测试。</p>
<nav><a href="#results">测试对照</a><a href="#cost">适应成本</a><a href="#mem">修订证据</a>
<a href="#trace">逐题回放</a></nav></header><section id="results"><h2>01　从旧规则到新规则</h2>''']
    for mode,title in MODES.items():
        p=data["results"][mode]["pooled"]
        body.append("<h3>"+title+"</h3>")
        body.append(table(["场景"]+list(LABEL.values()),[
            [label]+[textcell(p[k][a]) for a in LABEL] for k,label in
            [("total","全部"),("stock","涉及库存过期"),("unchanged","不受变更影响")]]))
        body.append("<h3>换一种说法，同一题还能完成吗？</h3>")
        body.append(table(["策略","明确方向","只给目标","两种都通过","仅方向通过","仅目标通过","均失败"],[
            [LABEL[a],v["explicit"],v["goal"],v["both"],len(v["explicit_only"]),
             len(v["goal_only"]),v["neither"]] for a,v in p["wording"].items()]))
    body.append('''<p>上表比较 192 条请求，语言配对表以 96 个场景为分母。换种说法会同时改变用词、句式和方向信息，无法单独识别某一个词的作用。</p>
    </section><section id="cost"><h2>02　选择性修订和清空重学的成本</h2>''')
    body.append(table(["报错","方式","候选轮数","实际推理","回放次数","回放步数","全流程工具步数"],[
        [MODES[mode],name,q["candidates"],q["calls"],q["probes"],q["probe_steps"],q["total_steps"]]
        for mode in MODES for phase,name in (("adapt","自主修订"),("rebuild","清空重学"))
        for q in [data["results"][mode]["costs"][phase]]]))
    body.append('''<p>两种方法分别从变更后收到新反馈开始计费，均使用相同的新开发题与验证题。回放包括恢复前缀和试探操作。全流程统计包含重复执行的开发、验证动作及回放动作。</p></section>
    <section id="mem"><h2>03　旧经验为什么被淘汰</h2><p>每次修订都从当前开发任务的实际轨迹出发。下表给出与旧建议矛盾的独立开发题数及验证结果。点击条目可检查每次工具试探。</p>''')
    for seed in d.SEEDS:
        for mode,title in MODES.items():
            r=data["memory"][f"{seed}/{mode}"]
            rec=load(root/str(seed)/mode/"adapt"/"learning.json")
            body.append(f'<details><summary>{seed} · {title}　验证通过数 '+
                        " → ".join(map(str,r["validation"]))+"（共 8 题）</summary>")
            body.append(table(["阶段","旧建议","本类矛盾数","是否淘汰","新建议"],
                [[k,r["old"].get(k,"无"),r["audit"].get(d.family(k),0),
                  "是" if k in r["retired"] else "否",r["revised"].get(k,"无")]
                 for k in sorted(set(r["old"])|set(r["revised"]))]))
            for trial in rec["rounds"]:
                body.append(table(["来源","重放的恢复动作","工具返回"],
                    [[x["id"]," → ".join(q["action"] for q in x["log"]),x["log"][-1]["feedback"]]
                     for x in trial["probes"]]))
            body.append("</details>")
    body.append('''</section><section class="interactive" id="trace"><h2>04　逐题比较</h2>
<p>先选报错条件与任务批次，再点击题目，查看两种说法及六种状态下的逐步操作。建议文字只影响模型输入，真正执行的是模型输出的命令。</p>''')
    for seed in d.SEEDS:
        for mode,title in MODES.items():
            p=root/str(seed)/mode
            batch=read_test(p/"test.jsonl")
            body.append(f'<details><summary>{seed} · {title}　32 个场景</summary>')
            for c in sorted(load(p.parent/"test_cases.json"),key=lambda x:x["uid"]):
                entries=[x for x in batch if x["id"]==c["uid"]]
                label="涉及变更" if "stock" in c["faults"] else "对照场景"
                body.append(f'<details><summary>{c["uid"]}　{label}　{c["qty"]} 件改为 {c["target"]} 件</summary>')
                for item in entries:
                    body.append("<h3>"+escape(item["rows"]["repair"]["request"])+"</h3><div class='cols'>")
                    for arm,name in LABEL.items():
                        row=item["rows"][arm]
                        body.append("<article><strong>"+name+" · "+("通过" if row["ok"] else "失败")+"</strong><ol>")
                        for t in row["trace"]:
                            body.append("<li><code>"+escape(t["call"])+"</code> → "+escape(t["feedback"])+
                                ("<br><em>经验建议 "+escape(t["advice"])+"</em>" if t["advice"] else "")+"</li>")
                        body.append("</ol></article>")
                    body.append("</div>")
                body.append("</details>")
            body.append("</details>")
    body.append('</section><a class="up" href="#top">返回开头 ↑</a></main></html>')
    html="".join(body)
    assert html.count("<article>")==2304
    assert html.count("<li>")==data["accounting"]["reused"]+data["accounting"]["test_calls"]
    return html


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,default=DEFAULT)
    p.add_argument("--output",type=Path,default=ROOT)
    a=p.parse_args()
    d.verify(a.run)
    data=analyze(a.run)
    a.output.mkdir(parents=True,exist_ok=True)
    save(a.output/"drift_results.json",data)
    (a.output/"drift_evidence.html").write_text(dashboard(data,a.run),encoding="utf-8")
    print(data["accounting"])
