"""Generate a standalone, offline comparison of every recorded test case."""
from html import escape as esc
from pathlib import Path
from experiment import load,save,MODES,ARMS
from verify import read_test
from local_llm import ROOT

LABELS = {"normal":"常规","single":"单故障","pair":"双故障","changed":"恢复后状态变化"}
TITLES = {"run1":"第一轮 · 基础操作说明","run2":"第二轮 · 加操作检查提示",
          "descriptive":"语义报错","numeric":"编号报错"}
NAMES = {"base":"无经验","reminder":"通用提醒","memory":"自动经验"}


def summarize(rows):
    return dict(n=len(rows),ok=sum(x["ok"] for x in rows),
        avg_steps=round(sum(x["steps"] for x in rows)/len(rows),3),
        unverified_writes=sum(x["writes"] and not x["verified"] for x in rows),
        wrong_qty=sum(x["writes"] and x["qty_end"]!=x["case"]["target"] for x in rows),
        suggestions=sum(bool(e["advice"]) for r in rows for e in r["trace"]),
        followed=sum(e["advice"]==e["call"] for r in rows for e in r["trace"]),
        group={k:[sum(x["ok"] for x in rows if x["case"]["group"]==k),
                 sum(x["case"]["group"]==k for x in rows)] for k in LABELS},
        op={k:[sum(x["ok"] for x in rows if x["case"]["op"]==k),
                 sum(x["case"]["op"]==k for x in rows)] for k in ("increase","decrease","cancel")})


def compare(before,after):
    assert [x["case"] for x in before]==[x["case"] for x in after]
    return {"gained":[r["case"]["uid"] for p,r in zip(before,after) if r["ok"] and not p["ok"]],
            "lost":[r["case"]["uid"] for p,r in zip(before,after) if p["ok"] and not r["ok"]]}


def table(headers,body):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers) + \
        '</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(str(c))+'</td>' for c in row)+
        '</tr>' for row in body)+'</tbody></table></div>'


def panel(run,mode,book):
    root=ROOT/"reference"/run/mode
    events=load(root/"events.json")
    rows={a:read_test(root/("test-"+a+".jsonl")) for a in ARMS}
    summary={a:summarize(rows[a]) for a in ARMS}
    paired={a:compare(rows[a],rows["memory"]) for a in ARMS[:2]}
    book[run+"_"+mode]={"summary":summary,"paired":paired}
    title=TITLES[run]+"　"+TITLES[mode]
    h='<section id="'+run+mode+'"><h2>'+title+'</h2>'
    h+='<h3>01　从失败中筛选经验</h3>'
    changes=[["初始","—","—","—","—",str(events[0]["validation"]["solved"])+"/27"]]
    for event in events[1:]:
        g,p=event["gate"],event["proposal"]
        changes.append([event["round"],p["source"],p["key"]+" → "+p["action"],
                 "接纳" if g["accepted"] else "拒绝",
                 "+%d / −%d / %d"%(len(g["gained"]),len(g["lost"]),g["common_steps_saved"]),
                 "%s/27"%event["validation"]["solved"]])
    h+=table(["轮次","来源开发题","候选经验","决定","新增 / 退步 / 共成功题省步","保留版本通过"],changes)
    h+='<h3>02　固定经验后测试同一批 56 题</h3>'
    h+=table(["策略","完成","成功率","平均步数"]+list(LABELS.values()),
        [[NAMES[a],str(v["ok"])+"/56","%.2f%%"%(100*v["ok"]/v["n"]),"%.2f"%v["avg_steps"]]+
         ["%s/%s"%tuple(t) for t in v["group"].values()] for a,v in summary.items()])
    h+='<p>'+"　".join("经验组比%s组多解 %d 题、退步 %d 题。"%(NAMES[a],
                    len(v["gained"]),len(v["lost"])) for a,v in paired.items())+'</p>'
    h+='<h3>03　展开题目，逐步核对模型输出与工具反馈</h3>'
    h+='<p>每道题右侧依次列出无经验、通用提醒、自动经验三组的结果。工具返回成功仅表示该次调用完成，整题还要通过终态检查。</p>'
    episodes=list(zip(*rows.values()))
    episodes.sort(key=lambda trio:(int(trio[0]["ok"] or not trio[2]["ok"]),trio[0]["case"]["uid"]))
    for trio in episodes:
        c=trio[0]["case"]
        short="　".join("通过" if t["ok"] else "失败" for t in trio)
        h+='<details><summary><span>'+esc(c["uid"])+' · '+LABELS[c["group"]]+'　'+esc(trio[0]["request"])+'</span><b>'+short+'</b></summary>'
        h+='<div class="cols">'
        for arm,r in zip(ARMS,trio):
            h+='<article><strong>'+NAMES[arm]+' · '+("通过" if r["ok"] else "失败")+'</strong><ol>'
            for t in r["trace"]:
                h+='<li><code>'+esc(t["call"])+'</code> → '+esc(t["feedback"])
                if t["advice"]:
                    h+='<br><em>经验建议 '+esc(t["advice"])+'</em>'
                h+='</li>'
            h+='</ol><small>写入 %d 次　结束数量 %d　%s</small></article>'%(
                r["writes"],r["qty_end"],"已核验" if r["verified"] else "未核验")
        h+='</div></details>'
    return h+'<a class="up" href="#top">返回开头 ↑</a></section>'


STYLE = """
*{box-sizing:border-box}body{font:16px/1.65 'Microsoft YaHei',sans-serif;margin:0;background:#f4f6fa;color:#172d42}main{margin:auto;max-width:1180px;padding:28px}
header,section{margin:0 0 24px;background:white;padding:24px 32px;border-radius:14px}h1{font-size:27px;margin:4px 0}
h2{margin:0;font-size:22px}h3{font-size:17px;color:#006961;margin:24px 0 8px}p{color:#43576b;margin:8px 0}
code,b,th,td{font-variant-numeric:tabular-nums}code{font-size:15px;color:#174e90}nav{display:flex;flex-wrap:wrap;gap:12px;margin:20px 0 4px}
a{color:#005f55;text-underline-offset:4px}nav a{background:#eaf4f2;padding:7px 14px;border-radius:6px;text-decoration:none}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:15px}th,td{white-space:nowrap;padding:8px;text-align:left;border-bottom:1px solid #dae2e9}
th{background:#edf3f8}summary{cursor:pointer;padding:12px 8px}summary b{float:right;font-size:14px}details{border-bottom:1px solid #dde5ee}
details[open] summary,summary:hover{background:#eef6f5}.cols{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;padding:14px 0}
article{font-size:14px;padding:12px;border:1px solid #dbe3ed;border-radius:8px}ol{padding-left:25px}li{padding:3px 0;overflow-wrap:anywhere}
em{font-style:normal;color:#006961}small{font-size:13px}.up{display:block;margin-top:18px}
@media(max-width:930px){main{padding:8px}header,section{padding:14px}.cols{grid-template-columns:1fr}summary b{display:block;float:none}h1{font-size:23px}}
@media print{nav,details:not([open]),.up{display:none}main,section,header{padding:0}h2,h3{break-after:avoid}table,details{break-inside:avoid}}
"""


if __name__=="__main__":
    data={}
    order=[("run2","numeric"),("run2","descriptive"),("run1","numeric"),("run1","descriptive")]
    links="".join('<a href="#'+run+m+'">'+TITLES[run][:3]+' · '+TITLES[m]+'</a>' for run,m in order)
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>4B 订单智能体实验记录</title><style>'''+STYLE+'''</style><main id="top">
    <header><h1>4B 订单智能体如何利用失败经验</h1>
    <p>Qwen3-4B-Instruct-2507　·　冻结权重　·　每题最多 12 步　·　离线记录回放</p>
    <p>两轮各有 56 道不同的测试题。同一轮的三组策略和两类报错共用题目。第二轮给各组增加了相同的操作检查提示，换了一批题。比较经验效果时，请在同一轮、同一报错类型内横向对照。</p>
    <nav>'''+links+'</nav></header>'
    html+=''.join(panel(r,m,data) for r,m in order)+'</main></html>'
    (ROOT/"evidence.html").write_text(html,encoding="utf-8")
    save(ROOT/"analysis.json",data)
