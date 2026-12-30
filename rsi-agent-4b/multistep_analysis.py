"""Paired, task-level accounting for the prespecified multistep experiment."""
from collections import Counter
from html import escape
import json
from pathlib import Path
import argparse
import multistep as m
from experiment import load,save
from verify import read_test
from analyze import table,STYLE

NAMES={"original":"原方法","hint":"同阶段提醒","strict":"严格筛选","sequence":"多步经验"}
MODES={"numeric":"编号报错","descriptive":"语义报错"}
ORDER=tuple(NAMES)


def intended(row):
    # Post-test strata use scenario assignment, never whether the model reached the stage.
    c=row["case"]
    return ("stock" in c["faults"] and c["stock_approval"]) or (
        "session" in c["faults"] and c["session_read"])


def same_prefix_and_scope(pair,policies):
    base=pair["original"]
    for a,r in pair.items():
        assert (base["case"],base["request"])==(r["case"],r["request"])
        if a=="original":
            continue
        for j,(x,y) in enumerate(zip(base["trace"],r["trace"])):
            if x["call"]!=y["call"]:
                assert intended(base) and j>0
                p=r["trace"][j-1]
                assert p["feedback"]=="进展 "+y["key"]
                assert any(p["call"]==k["first"] and y["key"]==k["stage"]
                           for k in policies[a]["_paths"])
                break
        else:
            assert len(base["trace"])==len(r["trace"]) and base["ok"]==r["ok"]


def group(pairs):
    result={}
    for a in ORDER:
        rows=[p[a] for p in pairs]
        after=[q for r in rows for p,q in zip(r["trace"],r["trace"][1:])
               if p["feedback"].startswith("进展 ")]
        result[a]={"n":len(rows),"ok":sum(r["ok"] for r in rows),
            "steps":sum(r["steps"] for r in rows),
            "continued":len(after),"immediate_recovery":sum(t["feedback"]=="故障解除" for t in after),
            "last_failure":dict(Counter(r["trace"][-1]["feedback"] for r in rows if not r["ok"]))}
    for a in ("original","strict","hint"):
        def ids(won):
            return [p[a]["case"]["uid"] for p in pairs
                    if p["sequence"]["ok"]==won and p[a]["ok"]!=won]
        result[a].update(gained=ids(True),lost=ids(False))
    return result


def metrics(pairs):
    return {"total":group(pairs),
            "two_stage":group([p for p in pairs if intended(p["original"])]),
            "other":group([p for p in pairs if not intended(p["original"])]),
            "double_fault":group([p for p in pairs if p["original"]["case"]["group"]=="pair"])}


def overview(result):
    body=[]
    for k in ("total","two_stage","other","double_fault"):
        g=result[k]
        label={"total":"全部","two_stage":"需要两步恢复","other":"无两步恢复要求","double_fault":"含两个故障"}[k]
        body.append([label]+[f'{g[a]["ok"]}/{g[a]["n"]}' for a in ORDER]+
                    [f'+{len(g["original"]["gained"])} / −{len(g["original"]["lost"])}'])
    return table(["测试范围"]+[NAMES[a] for a in ORDER]+["多步相对原方法新增 / 退步"],body)


def examples(pairs,policies):
    def priority(p):
        r=p["sequence"]
        return (p["original"]["ok"]==r["ok"],r["ok"],r["case"]["uid"])
    out=[]
    for p in sorted(pairs,key=priority):
        r=p["original"]
        tag="两步恢复" if intended(r) else "常规恢复或无故障"
        scores="　".join("通过" if p[a]["ok"] else "失败" for a in ORDER)
        out.append("<details><summary>"+escape(r["case"]["uid"]+" · "+tag+" · "+r["request"])+
                   "<b>"+scores+"</b></summary><div class='cols'>")
        for a in ORDER:
            row=p[a]
            out.append("<article><strong>"+NAMES[a]+" · "+("通过" if row["ok"] else "失败")+"</strong><ol>")
            for j,e in enumerate(row["trace"]):
                note="建议 "+e["advice"] if e["advice"] else ""
                if a=="hint" and j:
                    prev=row["trace"][j-1]
                    if m.match([prev["call"]+" → "+prev["feedback"]+"\n"],e["key"],policies[a]["_paths"]):
                        note="通用提醒"
                out.append("<li><code>"+escape(e["call"])+"</code> → "+escape(e["feedback"])+
                    ("<br><em>"+escape(note)+"</em>" if note else "")+"</li>")
            out.append("</ol></article>")
        out.append("</div></details>")
    return "".join(out)


def audit(root,run_check=True):
    if run_check:
        m.verify(root)
    data={"modes":{},"training":{}}
    all_rows={}
    episodes,model_steps,reused=0,0,0
    totals=Counter()
    for mode in m.MODES:
        collected=[]
        data["modes"][mode]={}
        for seed in m.SEEDS:
            d=root/str(seed)/mode
            policies=load(d/"policies.json")
            pairs=read_test(d/"test.jsonl")
            all_rows[seed,mode]=(pairs,policies)
            assert len(pairs)==56
            for p in pairs:
                same_prefix_and_scope(p,policies)
                episodes+=len(p)
                fresh=set()
                for a in m.ARMS:
                    for t in p[a]["trace"]:
                        h=t["prompt_sha256"]
                        assert bool(t["llm"].get("cache_hit"))==(h in fresh)
                        if h in fresh:
                            reused+=1
                        else:
                            model_steps+=1
                            fresh.add(h)
            data["modes"][mode][str(seed)]=metrics(pairs)
            collected.extend(pairs)
            proposals=load(d/"discovery.json")
            events=load(d/"events.json")
            gates={a:load(d/(a+"-gate.json")) for a in ("sequence","strict")}
            cost=load(d/"cost.json")
            cost.update(base_probes=sum(len(e["proposal"]["probes"]) for e in events[1:]),
                        extra_probes=sum(len(p["probes"]) for p in proposals),
                        witnesses=sum(len(p["validation_replays"]) for p in proposals))
            totals.update(cost)
            data["training"][str(seed)+"_"+mode]={"proposal":proposals,"gates":gates,
                "unextended":events[-1]["validation"],"base_memory":policies["original"],"cost":cost}
        data["modes"][mode]["pooled"]=metrics(collected)
    assert len({p["original"]["case"]["uid"] for rows,_ in all_rows.values() for p in rows})==112
    for seed in m.SEEDS:
        assert [p["original"]["case"] for p in all_rows[seed,"numeric"][0]]==[
               p["original"]["case"] for p in all_rows[seed,"descriptive"][0]]
    rt=load(root/"runtime.json")
    assert model_steps+totals["original"]+totals["extension"]==rt["calls"]
    data["accounting"]={"test_episodes":episodes,"test_model_calls":model_steps,
                       "reused_test_steps":reused,"total_calls":rt["calls"],
                       "elapsed":load(root/"complete.json")["seconds"],**totals}
    return data,all_rows


EXTRA="""
.cols{grid-template-columns:repeat(4,minmax(0,1fr))}body{font-size:15px}main{max-width:1340px}
article{padding:10px}code{font-family:Consolas,monospace;font-size:14px}
small{color:#486073;font-size:14px}
summary b{color:#115e65}h1{line-height:1.45}
@media(max-width:1050px){.cols{grid-template-columns:1fr 1fr}summary b{display:block;float:none}}
@media(max-width:580px){.cols{grid-template-columns:1fr}header,section{padding:12px}}
@media print{section.detail{break-before:page}.cols{grid-template-columns:1fr 1fr}
body{background:white;font-size:11pt}th,td{padding:4px}p{line-height:1.5}.scroll{overflow:visible}
details:not([open]),.traceintro{display:none}article{break-inside:avoid}}
"""


def render(data,rows):
    parts=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>多步恢复实验 · 逐题证据</title>
<style>'''+STYLE+EXTRA+'''</style><main id="top">
<header><small>Qwen3-4B-Instruct-2507　/　运行框架自主更新　/　第四轮</small>
<h1>第一步有进展后，智能体能否自己学会下一步？</h1>
<p>两批各 56 道新题，四种策略都从同一批次的原始经验表出发。每题最多 12 步，模型权重固定。各组遇到完全相同的提示时，复用该题内模型已生成的决定。执行和判分分别进行，换题即清空缓存。</p>
<p><strong>原方法</strong> 从失败轨迹学习单个阶段的动作。<strong>同阶段提醒</strong> 在新版会给出建议时提醒模型尝试其他操作。<strong>严格筛选</strong> 只接纳验证通过数增加或共同成功题节省步数且没有退步的候选。<strong>多步经验</strong> 也保留在验证任务中能解除故障、且整题成绩与共同成功题总步数持平的操作序列。</p>
<nav>''']
    for seed,mode in rows:
        parts.append(f'<a href="#s{seed}{mode}">{seed} · {MODES[mode]}</a>')
    parts.append("</nav></header><section><h2>两批合计 · 112 道题</h2>")
    for mode in m.MODES:
        parts.append("<h3>"+MODES[mode]+"</h3>")
        parts.append(overview(data["modes"][mode]["pooled"]))
    ac=data["accounting"]
    parts.append("<p>两步恢复按场景是否要求第二步划分，两个故障指同一题含两次独立异常，两者可以重叠。新增为原方法失败而多步经验成功，退步为原方法成功而多步经验失败。</p>")
    parts.append(f'<p>共 {ac["test_episodes"]} 条评测轨迹，测试时实际推理 {ac["test_model_calls"]} 次，同题同提示复用 {ac["reused_test_steps"]} 步。学习与验证另调用模型 {ac["original"]+ac["extension"]} 次。</p></section>')
    for (seed,mode),(cases,policies) in rows.items():
        parts.append(f'<section class="detail" id="s{seed}{mode}"><h2>{seed} · {MODES[mode]}</h2>')
        t=data["training"][str(seed)+"_"+mode]
        base="、".join(k+" → "+v for k,v in t["base_memory"].items()) or "空表"
        parts.append("<p>原方法已学到的建议包括 "+escape(base)+"。</p>")
        proposals=[]
        for i,c in enumerate(t["proposal"]):
            rule=c["rule"]
            row=[c["probes"][0]["id"],rule["first"]+" → "+rule["second"],rule["stage"],
                 len(c["probes"]),len(c["validation_replays"])]
            for a in ("strict","sequence"):
                e=t["gates"][a][i]
                g=e["verdict"]
                row.append(("接纳" if g["accept"] else "拒绝")+("（持平）" if g["tie"] else ""))
            proposals.append(row)
        if proposals:
            parts.append(table(["开发题","操作序列","触发阶段","试探次数","验证回放","严格筛选","多步经验"],proposals))
            for c in t["proposal"]:
                trail="，".join(x["second"]+" 返回 "+x["result"] for x in c["probes"])
                parts.append("<p>"+escape(c["rule"]["stage"]+" 的试探过程为 "+trail)+"。</p>")
        else:
            parts.append("<p>没有发现原经验表尚未覆盖的进展阶段，四组沿用相同建议。</p>")
        parts.append(overview(data["modes"][mode][str(seed)]))
        parts.append('<h3 class="traceintro">逐题回放</h3><p class="traceintro">按原方法、同阶段提醒、严格筛选、多步经验的顺序展示。先列完成状态改变的题目，点击题号可查看命令、返回与建议。</p>')
        parts.append(examples(cases,policies))
        parts.append('<a class="up" href="#top">返回开头 ↑</a></section>')
    parts.append("</main></html>")
    html="".join(parts)
    assert html.count("<details>")==224 and html.count("<article>")==896
    assert html.count("<li>")==ac["test_model_calls"]+ac["reused_test_steps"]
    return html


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",default=m.ROOT/"reference"/"run4",type=Path)
    p.add_argument("--output",default=m.ROOT,type=Path)
    args=p.parse_args()
    data,rows=audit(args.run)
    args.output.mkdir(exist_ok=True,parents=True)
    save(args.output/"multistep_results.json",data)
    (args.output/"multistep_evidence.html").write_text(render(data,rows),encoding="utf-8")
    print(json.dumps(data["accounting"],indent=2))
