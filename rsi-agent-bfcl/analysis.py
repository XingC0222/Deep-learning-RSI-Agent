"""Summarize paired held-out BFCL results, including losses and learning cost."""
import argparse
from collections import Counter
from html import escape
import json
import math
from pathlib import Path
from benchmark import ROOT,tasks,save,sha
from experiment import aggregate

LABEL={'base':'无学习经验','reminder':'固定通用提醒','evolved':'自主迭代经验'}

def interval(k,n):
    z=1.95996398454;p=k/n;den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    margin=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [round(100*(mid-margin),2),round(100*(mid+margin),2)]

def paired(items,a,b):
    gains=[x['id'] for x in items if not x['rows'][a]['ok'] and x['rows'][b]['ok']]
    losses=[x['id'] for x in items if x['rows'][a]['ok'] and not x['rows'][b]['ok']]
    n=len(gains)+len(losses)
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(len(gains),len(losses))+1))/2**n) if n else 1.
    return {'gained':gains,'lost':losses,'net':len(gains)-len(losses),'mcnemar_exact_p':p}

def main(run,out):
    out.mkdir(parents=True,exist_ok=True)
    design=json.loads((run/'protocol.json').read_text(encoding='utf8'))['plan']
    frozen=json.loads((run/'frozen.json').read_text(encoding='utf8'))
    assert frozen['design_sha256']==sha((ROOT/'design.json').read_bytes())
    complete=json.loads((run/'complete.json').read_text(encoding='utf8'))
    for name,digest in complete['files'].items():assert sha((run/name).read_bytes())==digest
    history=json.loads((run/'learning.json').read_text(encoding='utf8'))
    items=[json.loads(s) for s in (run/'test.jsonl').read_text(encoding='utf8').splitlines()]
    assert [x['id'] for x in items]==design['splits']['test'] and len(items)==60
    results={}
    bank=tasks()
    for arm in LABEL:
        rows=[x['rows'][arm] for x in items]
        assert len({r['memory_sha256'] for r in rows})==1
        stats=aggregate(rows)
        stats['percent']=round(100*stats['passed']/stats['n'],2)
        stats['wilson_95']=interval(stats['passed'],stats['n'])
        stats['invalid_decisions']=sum(bool(t['invalid']) for r in rows for t in r['trace'])
        stats['generation_limit_hits']=sum(t['response']['predicted']>=220 for r in rows for t in r['trace'])
        stats['by_domain']={}
        for domain in sorted({t for r in rows for t in r['domains']}):
            group=[r for r in rows if domain in r['domains']]
            stats['by_domain'][domain]={'n':len(group),'passed':sum(r['ok'] for r in group)}
        results[arm]=stats
    cost=Counter();by_phase={}
    for line in (run/'responses.jsonl').open(encoding='utf8'):
        r=json.loads(line);test=r['tag'].startswith('test/');phase=r['tag'].split('/')[0]
        c=by_phase.setdefault(phase,Counter())
        for k,v in {'calls':1,'tokens_generated':r['response']['predicted'],
                    'tokens_evaluated':r['response']['evaluated'],
                    'seconds':r['response']['seconds']}.items():
            c[k]+=v
            if not test:cost[k]+=v
    data={'source_commit':design['upstream_commit'],'scope':'Custom 60-task held-out subset of BFCL multi_turn_base',
          'results':results,'paired_vs_base':paired(items,'base','evolved'),
          'paired_vs_reminder':paired(items,'reminder','evolved'),
          'history':history,'learning_cost':dict(cost),'phase_cost':by_phase,
          'elapsed_seconds':complete['seconds'],'single_partition':True}
    save(out/'results.json',data)
    report=['# BFCL公开任务上的经验迭代实验结果','',
      '任务、模拟工具与评分器使用BFCL官方版本，24题学习、12题验证、60题测试。数据划分由本实验固定，不能视为官方训练测试划分，也不能将此分数直接与完整排行榜比较。',
      '', '本实验沿用固定4B模型和反馈、提案、验证、继承的闭环。订单实验中的经验是按故障编号检索的动作表，公开任务实验则更新通用文字操作经验。因此，结果检验的是这套闭环在另一类任务上的实现，不能直接解释为原订单动作表已完成跨领域迁移。',
      '', '| 条件 | 完整任务通过 | 完成率 | 正确前缀轮数 | 工具调用 |', '| --- | --- | --- | --- | --- |']
    for arm,label in LABEL.items():
        r=results[arm]
        report.append(f"| {label} | {r['passed']}/{r['n']} | {r['percent']:.2f}% | {r['prefix_turns']}/{r['turns']} | {r['tool_calls']} |")
    report+=['','正确前缀轮数仅表示从第一轮起连续完成的用户请求，完整任务通过必须满足官方全部轮次判分。',
         '', '| 更新轮次 | 接纳结果 | 候选整题通过 | 保留版本整题通过 | 保留版本正确前缀轮数 |', '| --- | --- | --- | --- | --- |']
    for h in history['history']:
        r=h['validation'];decision=h.get('decision',{}).get('kind','初始空经验')
        trial=h.get('candidate_validation')
        candidate=f"{trial['passed']}/{trial['n']}" if trial else '初始版本'
        report.append(f"| {h['round']} | {decision} | {candidate} | {r['passed']}/{r['n']} | {r['prefix_turns']}/{r['turns']} |")
    for name,key in [('无学习经验','paired_vs_base'),('固定通用提醒','paired_vs_reminder')]:
        r=data[key]
        report+=['',f"相对{name}，自主迭代经验有{len(r['gained'])}题由失败转为成功，有{len(r['lost'])}题由成功转为失败，净变化为{r['net']}题。配对精确McNemar检验p值为{r['mcnemar_exact_p']:.4f}。"]
    report+=['',f"学习和候选验证共调用模型{cost['calls']}次，生成{cost['tokens_generated']}个token，模型请求耗时合计{cost['seconds']:.2f}秒。完整实验墙钟时间为{complete['seconds']:.2f}秒。测试工具调用数不包含这些前期投入。",
        '', '当前证据来自一个预先固定的任务划分和一次确定性解码运行。置信区间及配对检验只用于描述这批任务的差异，不能涵盖任务相关性、数据预训练污染、其他任务划分及不同硬件推理差异。',
        '', '## 经验版本','']
    for h in history['history'][1:]:
        report.extend([f"第{h['round']}轮候选，接纳结果为{h['decision']['kind']}。",'',h['proposal'],''])
    report+=['## 结果应当如何解释','']
    if results['evolved']['passed']<=max(results['base']['passed'],results['reminder']['passed']):
        report+=['本次公开测试没有证实自动生成的经验优于两个对照。验证集上的提升说明候选满足了当时的选择条件，不能直接当作泛化收益。原订单实验中观察到的局部修复能力应限定在其任务和接口条件下。','']
    else:
        report+=['本次固定测试子集观察到自主经验组的净提升。该差异仍依赖当前划分、提示、操作预算与解码设置，不能据此推断全部BFCL任务或长期递归改进的效果。','']
    report+=['系统确实在无逐轮人工修改的条件下生成候选、接受或拒绝更新，并继承保留的经验。候选由同一基础模型生成，是否接纳由第三方模拟工具和评分器反馈决定。这支持对闭环执行过程的判断，改进算法本身仍然固定。','',
       '经验内容、检索方式与验证覆盖是三个不同问题。当前经验作为全局文字提示提供给所有任务，没有按工具类别检索。反复提醒验证前置条件可能在某些任务中减少遗漏，也可能诱发与目标无关的检查和额外状态修改。下面按固定测试顺序各选第一道改善题和退步题，便于对照原始记录。','']
    for improved in (True,False):
        selected=next((x for x in items if x['rows']['evolved']['ok']==improved and x['rows']['base']['ok']!=improved),None)
        if selected:
            uid=selected['id']; a,b=selected['rows']['base'],selected['rows']['evolved']
            report+=[f"案例{uid}，属于{'由错转对' if improved else '由对转错'}。无学习经验组调用工具{a['tool_calls']}次，自主经验组调用{b['tool_calls']}次。完整工具记录见evidence.html中同名条目。",'']
    report+=['官方通过表示满足评分器对状态和执行返回的检查，执行中仍可能包含无关查询。因而完整成功率、额外操作和是否发生未请求的修改，应结合轨迹分析。模型遇到一个否定的检查结果时，也应判断用户是否只要求查询，而非自动继续修改其他状态。','',
       '本轮只有一个任务划分，验证题被反复用于三个候选的选择。全局提示长度和内容都随经验更新变化，当前对照尚不能完全区分信息质量、提示长度与位置的影响。这些限制都需要在解释收益时保留。','']
    (out/'RESULTS.md').write_text('\n'.join(report)+'\n',encoding='utf8')
    chunks=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>BFCL逐题对照</title>',
      '<style>body{font:16px/1.6 system-ui;max-width:1150px;margin:35px auto;padding:0 18px;color:#172333}table{border-collapse:collapse;width:100%;margin:18px 0}td,th{border:1px solid #ccd3db;padding:7px;text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f6f8;padding:12px}details{border-bottom:1px solid #ddd;padding:12px 0}summary{cursor:pointer}.yes{color:#076d42}.no{color:#a43131}</style>',
      '<h1>BFCL公开任务逐题对照</h1><p>60个固定测试任务，3种条件独立推理。下方工具调用来自实际记录。官方参考答案未提供给模型。</p>',
      '<table><tr><th>条件</th><th>完整任务通过</th><th>完成率</th><th>工具调用数</th></tr>']
    for arm,label in LABEL.items():
        r=results[arm];chunks.append(f"<tr><td>{label}</td><td>{r['passed']}/60</td><td>{r['percent']:.2f}%</td><td>{r['tool_calls']}</td></tr>")
    chunks.append('</table>')
    for item in items:
        uid=item['id'];desc=' · '.join(f"{LABEL[a]} {'通过' if item['rows'][a]['ok'] else '失败'}" for a in LABEL)
        chunks.append(f'<details id="{escape(uid)}"><summary>{escape(uid+" · "+desc)}</summary>')
        chunks.append('<pre>'+escape(json.dumps(bank[uid]['question'],ensure_ascii=False,indent=2))+'</pre>')
        for arm,label in LABEL.items():
            row=item['rows'][arm]
            lines=[f"{label}，整题通过 {row['ok']}，正确前缀 {row['prefix_turns']}/{row['turns']}"]
            for t in row['trace']:
                lines.append(f"轮{t['turn']+1} 步{t['step']+1}  {t['call'] or t['raw']}\n{t['feedback'] or ''}")
            chunks.append('<pre>'+escape('\n'.join(lines))+'</pre>')
        chunks.append('</details>')
    chunks.append('</html>')
    (out/'evidence.html').write_text('\n'.join(chunks),encoding='utf8')
    print(json.dumps({k:v['passed'] for k,v in results.items()}))
    print(data['paired_vs_base']);print(data['paired_vs_reminder'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,default=ROOT/'reference/public1')
    p.add_argument('--out',type=Path,default=ROOT)
    a=p.parse_args();main(a.run,a.out)
