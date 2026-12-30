"""Paired held-out statistics, card history and source-linked V2 evidence."""
import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
from benchmark import ROOT,save,sha,tasks
from v2_experiment import stats
from analysis import paired,interval

LABEL={'fixed':'固定提醒','unscoped':'关闭任务匹配','unfiltered':'关闭接纳筛选','full':'完整系统'}

def main(run,out):
    out.mkdir(parents=True,exist_ok=True)
    complete=json.loads((run/'complete.json').read_text(encoding='utf8'))
    for name,h in complete['files'].items():assert sha((run/name).read_bytes())==h,name
    plan=json.loads((run/'protocol.json').read_text(encoding='utf8'))['plan']
    learning=json.loads((run/'learning.json').read_text(encoding='utf8'))
    frozen=json.loads((run/'frozen.json').read_text(encoding='utf8'))
    items=[json.loads(s) for s in (run/'test.jsonl').read_text(encoding='utf8').splitlines()]
    n=len(plan['splits']['test'])
    assert len(items)==n and [x['id'] for x in items]==plan['splits']['test']
    results={}
    for arm in LABEL:
        rows=[x['rows'][arm] for x in items];summary=stats(rows)
        summary['percent']=round(100*summary['passed']/len(rows),2)
        summary['wilson_95']=interval(summary['passed'],len(rows))
        summary['retrieval_tasks']=sum(any(t['retrieved'] for t in r['trace']) for r in rows)
        summary['resource_failures']=sum(bool(r['resource_failure']) for r in rows)
        summary['by_domain']={d:{'n':sum(d in r['domains'] for r in rows),
              'passed':sum(d in r['domains'] and r['ok'] for r in rows)}
              for d in sorted({d for r in rows for d in r['domains']})}
        results[arm]=summary
    cost=Counter();phases={}
    for line in (run/'responses.jsonl').open(encoding='utf8'):
        r=json.loads(line)
        phase=r['tag'].split('/')[1]
        p=phases.setdefault(phase,Counter())
        values={'calls':1,'generated_tokens':r['response']['predicted'],'seconds':r['response']['seconds']}
        for k,v in values.items():
            p[k]+=v
            if phase!='test':cost[k]+=v
    changes=Counter();accepted_changes=Counter();rejected=0;invalid=0
    for e in learning['events']:
        changes.update(c['action'] for c in e.get('changes',[]))
        if e.get('gate',{}).get('accept'):accepted_changes.update(c['action'] for c in e.get('changes',[]))
        else:rejected+=1
        invalid+=bool(e.get('format_error'))
    comparisons={a:paired(items,a,'full') for a in ('fixed','unscoped','unfiltered')}
    activated=[x for x in items if any(t['retrieved'] for t in x['rows']['full']['trace'])]
    silent=[x for x in items if x not in activated]
    same_prompt_differences=[]
    for item in items:
        for left,right in zip(item['rows']['fixed']['trace'],item['rows']['full']['trace']):
            if left['raw']!=right['raw']:
                if left['prompt_sha256']==right['prompt_sha256']:
                    same_prompt_differences.append({'id':item['id'],'turn':left['turn'],
                                                   'step':left['step'],'prompt_sha256':left['prompt_sha256']})
                break
    attribution={'activated':{'n':len(activated),'fixed':sum(x['rows']['fixed']['ok'] for x in activated),
                             'full':sum(x['rows']['full']['ok'] for x in activated)},
                 'not_activated':{'n':len(silent),'fixed':sum(x['rows']['fixed']['ok'] for x in silent),
                                  'full':sum(x['rows']['full']['ok'] for x in silent)},
                 'same_prompt_first_output_differences':same_prompt_differences,
                 'note':'Post-hoc trace diagnostic, not an independently selected subgroup treatment effect.'}
    data={'protocol':plan,'results':results,'paired':comparisons,'learning':learning,
       'candidate_actions':dict(changes),'accepted_actions':dict(accepted_changes),
       'nonaccepted_proposals':rejected,'format_rejections':invalid,
       'learning_actual_cost':dict(cost),'phase_actual_cost':phases,
       'elapsed_seconds':complete['seconds'],'test_count':n,
       'domain_groups_overlap':True,'attribution_diagnostic':attribution,
       'time_measure':complete.get('time_measure','wall_clock_seconds')}
    save(out/'v2_results.json',data)
    report=['# 第二版BFCL公开任务实验','',
      f'本版从空经验开始，在未参与第一版运行且初始配置不重叠的任务上学习和评测。24题学习、18题验证、{n}题测试的编号在正式推理前固定。初次技术运行因触发词校验过严中断，其中接触过的4个测试场景均已排除，不依据其成绩选题。官方原始请求、模拟工具和评分代码保持不变。所有组使用相同的固定提醒、类型约束输出、上下文与操作预算。',
      '', '| 条件 | 整题通过 | 成功率 | 工具调用 | 模型调用 | 触发经验的任务 |',
      '| --- | --- | --- | --- | --- | --- |']
    for arm,label in LABEL.items():
        r=results[arm]
        report.append(f"| {label} | {r['passed']}/{n} | {r['percent']:.2f}% | {r['tool_calls']} | {r['model_calls']} | {r['retrieval_tasks']}/{n} |")
    report+=['',f'四组使用同一批{n}道完整多轮任务，{n*4}条执行轨迹并非{n*4}个独立场景。正确前缀只作辅助统计。',
      '', '## 自动修改过程','',
      '| 次数 | 工具命名空间 | 候选结果 | 候选验证通过 | 保留版本通过 |',
      '| --- | --- | --- | --- | --- |']
    initial=learning['history'][0]['validation']
    report.append(f"| 0 | 空经验 | 初始版本 | — | {initial['passed']}/18 |")
    history={h.get('round'):h for h in learning['history'][1:]}
    for e in learning['events']:
        round_idx=e['round'];v=e.get('candidate_validation')
        trial=f"{v['passed']}/18" if v else '未进入验证'
        result=e.get('gate',{}).get('kind','格式拒绝' if 'format_error' in e else '内容未变')
        report.append(f"| {round_idx} | {e['domain']} | {result} | {trial} | {history[round_idx]['validation']['passed']}/18 |")
    report+=['',f"候选操作相对当时已接纳版本的差异为{dict(changes)}，实际接纳的操作为{dict(accepted_changes)}。提案、验证及来源见本轮learning.json。代码支持修订和撤回，与本轮实际发生了哪些操作应分别说明。",'']
    for arm in ('fixed','unscoped','unfiltered'):
        p=comparisons[arm]
        report.append(f"相对{LABEL[arm]}，完整系统有{len(p['gained'])}题由错转对、{len(p['lost'])}题由对转错，净变化{p['net']}题，配对精确McNemar检验p值为{p['mcnemar_exact_p']:.4f}。")
        report.append('')
    r=results
    if r['full']['passed']>r['fixed']['passed']:
        report.append('本轮完整系统在固定测试子集上观察到整题通过数净增加。这个差异仍需结合退步题、调用成本和单次划分的不确定性解释。')
    elif r['full']['passed']==r['fixed']['passed']:
        report.append('本轮完整系统与固定提醒的整题通过数相同，未观察到整题成功率净提升。若操作成本或局部过程不同，应单独报告，不能称为能力整体提高。')
    else:
        report.append('本轮完整系统的整题通过数低于固定提醒，当前结构化经验机制未取得正向总体任务收益，应保留这一负面结果。')
    active=attribution['activated'];silent_summary=attribution['not_activated']
    report+=['','## 收益归因与推理波动','',
        f"完整系统实际触发经验的{active['n']}题中，固定提醒通过{active['fixed']}题、完整系统通过{active['full']}题；未触发经验的{silent_summary['n']}题中，两组分别通过{silent_summary['fixed']}题和{silent_summary['full']}题。这是按实际轨迹作的事后诊断，不是预先独立选定的子集效应估计。",
        '',f"共有{len(same_prompt_differences)}题在两组输出首次分歧时，提示摘要仍完全相同。温度0与固定种子没有保证本轮推理逐字一致；缓存或数值计算可能影响结果，但本轮没有定位具体原因。尤其是multi_turn_base_33的改善发生时没有检索到经验，不能将该题计为经验模块产生收益的机制证据。",
        '', '当前结果支持闭环可以自动提出候选、拒绝退步修改、接纳验证有益的经验并在后续执行中继承；它未证明经验在新任务上的稳定净收益，更未证明改进器自身能力持续增强。后续若检验更小的效果，应预先固定重复运行协议，记录缓存条件和相同提示的输出一致性，而不是依据本轮测试成绩改规则。']
    if r['unscoped']['passed']>r['full']['passed']:
        report+=['','关闭硬匹配的组表现更好，当前任务匹配规则的优势未得到支持。经验提示可能影响目标保持和停止行为，按命名空间和关键词筛选也可能漏掉这种作用。仅凭这一对照尚不能区分语义迁移、上下文长度与措辞变化的影响。']
    report+=['','## 改善与退步案例','']
    for left,right,wanted,label in [('fixed','full',True,'完整系统相对固定提醒、实际触发经验的首个改善案例'),
                                    ('fixed','full',False,'完整系统相对固定提醒的首个退步案例'),
                                    ('full','unscoped',True,'关闭匹配相对完整系统的首个改善案例')]:
        item=next((x for x in items if x['rows'][right]['ok']==wanted and x['rows'][left]['ok']!=wanted
                   and (right!='full' or not wanted or any(t['retrieved'] for t in x['rows']['full']['trace']))),None)
        if item:
            uid=item['id']
            report.append(f"{label}为[{uid}](v2_evidence.html#{uid})。案例按固定测试顺序选择，完整调用和检索记录可在对照页面核对。")
            report.append('')
    report+=['在multi_turn_base_106中，用户要求查询AAPL行情并买入100股，随后检查订单和处理工单。固定提醒分支另外调用add_to_watchlist，把AAPL加入关注列表，官方评分器据此判定状态不符；完整系统触发卡片后没有修改该列表，并完成全部四轮。不过，它仍进行了额外的查询和价格提醒，整题通过不代表执行路径已经最简。',
       '', '在multi_turn_base_123中，固定提醒分支完成买入TSLA、查询、取消和退出，完整系统则在第一轮重复调用place_order，产生第二个订单，导致官方状态不符。经验提示没有可靠阻止重复操作，说明自然语言中的停止条件与避免事项仍需模型正确理解和执行，验证集上的接纳也没有消除新任务上的退步。',
       '',f"完整系统测试工具调用为{results['full']['tool_calls']}次，固定提醒为{results['fixed']['tool_calls']}次，没有体现总体调用节省。关闭匹配和关闭筛选分支调用更多，但本轮分数差均未提供显著的配对统计证据，不能由此断言任一模块在一般任务上必然有效。",'']
    timing=(f"全部记录的模型请求耗时合计{complete['seconds']:.2f}秒；运行曾因会话结束中断，未记录完整墙钟耗时。"
            if complete.get('time_measure')=='sum_recorded_model_request_seconds' else
            f"完整运行墙钟时间为{complete['seconds']:.2f}秒。")
    if (run/'resume.json').exists():
        resume=json.loads((run/'resume.json').read_text(encoding='utf8'))
        report+=['',f"运行在完成{resume['verified_complete_tasks']}题后因会话结束中断。续跑逐条核对已存的{resume['verified_prefix_calls']}次请求与输出，从下一次未完成调用开始继续，新增{resume['new_model_calls']}次模型调用。核心代码、经验库和测试划分没有改变；初次校验错误中断与本次会话中断分别记录。",'']
    report+=['',f"学习、提案与候选验证实际调用模型{cost['calls']}次，生成{cost['generated_tokens']}个token，模型请求耗时合计{cost['seconds']:.2f}秒。{timing}各版本验证表里的逻辑调用量包含复用任务，不能累加当作实际新增推理开销。",'',
      '## 解释范围','',
      '关闭匹配组使用相同的已接纳经验库，每步最多取最近两条。关闭筛选组基于完整学习分支的同一候选流，属于给定候选条件下的模块消融，并非该分支独立学习所得的反事实。',
      '', '第二版增加了共同的目标优先提示、类型约束解码和上下文预算，而且测试题与第一版不同。两版总分不能直接相减并称为模块净收益。本轮的主要比较是四组在同一新测试集上的配对差异。',
      '', '本轮只有一个任务划分和每种条件一次贪心解码，输出并非逐字确定。命名空间之间共享部分任务模板，公开数据可能进入基础模型预训练，官方评分也不要求每次查询都必要。统计检验与区间仅描述这一子集。',
      '', '## 最终被保留的经验','']
    for domain,cards in frozen['memory'].items():
        for c in cards:
            report.extend([f"### {c['id']}，版本{c['version']}",
               '',f"触发方式为{c['mode']}，匹配词为{c['match_terms']}，相关工具为{c['when_tools']}。",'',
               c['condition'],'',*['- '+s for s in c['steps']],'',c['stop'],'',c['avoid'],''])
    if not frozen['memory']:report.append('本轮没有候选通过全部接纳条件，最终经验库为空。')
    (out/'V2_RESULTS.md').write_text('\n'.join(report)+'\n',encoding='utf8')
    bank=tasks()
    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>V2逐题与检索证据</title>',
      '<style>body{font:16px/1.6 system-ui;max-width:1150px;margin:30px auto;padding:0 18px;color:#172333}table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccd3db;padding:8px;text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f5f7;padding:12px}details{padding:12px 0;border-bottom:1px solid #ddd}summary{cursor:pointer}.card{background:#e9f2f1}</style>',
      f'<h1>第二版公开任务与检索记录</h1><p>{n}道新测试题，四种条件。下方列出实际调用、返回及当时检索到的经验。</p>',
      '<table><tr><th>组别</th><th>完整通过</th><th>工具调用</th></tr>']
    for arm,label in LABEL.items():
        rr=results[arm];html.append(f"<tr><td>{label}</td><td>{rr['passed']}/{n}</td><td>{rr['tool_calls']}</td></tr>")
    html.append('</table><h2>冻结经验</h2><pre class="card">'+escape(json.dumps(frozen['memory'],ensure_ascii=False,indent=2))+'</pre>')
    for item in items:
        uid=item['id'];desc=' · '.join(f"{LABEL[a]} {'通过' if item['rows'][a]['ok'] else '失败'}" for a in LABEL)
        html.append(f'<details id="{escape(uid)}"><summary>{escape(uid+" · "+desc)}</summary>')
        html.append('<pre>'+escape(json.dumps(bank[uid]['question'],ensure_ascii=False,indent=2))+'</pre>')
        for arm,label in LABEL.items():
            rr=item['rows'][arm];lines=[f"{label} 完整通过 {rr['ok']}，正确前缀{rr['prefix_turns']}/{rr['turns']}"]
            for t in rr['trace']:
                lines.append(f"轮{t['turn']+1} 步{t['step']+1} {t['call'] or t['raw']}\n{t['feedback'] or ''}")
                if t['retrieved']:lines.extend(['检索 '+json.dumps(t['retrieved'],ensure_ascii=False),*t['memory_text']])
            html.append('<pre>'+escape('\n'.join(lines))+'</pre>')
        html.append('</details>')
    html.append('</html>')
    (out/'v2_evidence.html').write_text('\n'.join(html),encoding='utf8')
    print({a:r['passed'] for a,r in results.items()});print(comparisons);print(accepted_changes)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=ROOT/'reference/v2-public2')
    p.add_argument('--out',type=Path,default=ROOT)
    args=p.parse_args();main(args.run,args.out)
