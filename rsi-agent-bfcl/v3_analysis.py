"""Report V3 development diagnostics without presenting reused tasks as new tests."""
import argparse
import json
from pathlib import Path
from benchmark import ROOT,save,sha


def main(run,out):
    display_run=run.relative_to(ROOT).as_posix() if run.is_relative_to(ROOT) else run.as_posix()
    complete=json.loads((run/'complete.json').read_text(encoding='utf8'))
    for name,digest in complete['files'].items():assert sha((run/name).read_bytes())==digest,name
    plan=json.loads((run/'protocol.json').read_text(encoding='utf8'))
    learning=json.loads((run/'learning.json').read_text(encoding='utf8'))
    result=complete['summary'];frozen=json.loads((run/'frozen.json').read_text(encoding='utf8'))
    events=learning['events'];cost={'logical':0,'physical':0,'generated_tokens':0,'seconds':0.,'seed_hits':0,'within_run_hits':0}
    before={u:json.loads((run/'initial-validation'/(u+'.json')).read_text(encoding='utf8'))
            for u in plan['splits']['validation']}
    coverage=[]
    for e in events:
        previous=sum(any(t['observation']==e['trigger'] for t in r['trace']) for r in before.values())
        trial={u:json.loads((run/f"round-{e['round']}/validation"/(u+'.json')).read_text(encoding='utf8'))
               for u in plan['splits']['validation']} if 'candidate_validation' in e else {}
        activated=sum(any(any(c['id']==e['slot'] for c in t['retrieved']) for t in r['trace'])
                      for r in trial.values())
        coverage.append({'round':e['round'],'matching_error_tasks_before':previous,'candidate_card_tasks':activated})
        if e.get('gate',{}).get('accept'):before=trial
    seed_keys=set()
    if 'seed_cache' in plan:
        for line in (run/plan['seed_cache']['file']).open(encoding='utf8'):
            seed_keys.add(json.loads(line)['key'])
    for line in (run/'responses.jsonl').open(encoding='utf8'):
        record=json.loads(line);cost['logical']+=1
        if not record['cache_hit']:
            cost['physical']+=1;cost['generated_tokens']+=record['response']['predicted'] or 0
            cost['seconds']+=record['response']['seconds']
        elif record['key'] in seed_keys:cost['seed_hits']+=1
        else:cost['within_run_hits']+=1
    assert cost['logical']==result['logical_requests'] and cost['physical']==result['physical_inferences']
    rows={mode:{u:json.loads((run/f'regression-{mode}'/(u+'.json')).read_text(encoding='utf8'))
                 for u in plan['regression_ids']} for mode in ('fixed','full')}
    diagnostic_rows={mode:[json.loads((run/f'diagnostic-{mode}'/(u+'.json')).read_text(encoding='utf8'))
                    for u in plan['splits']['validation']] for mode in ('fixed','full')}
    resource_failures={mode:sum(bool(r['resource_failure']) for r in values)
                       for mode,values in diagnostic_rows.items()}
    content=['# 第三版：针对已暴露问题的方法修改与开发诊断','',
      '**本轮没有进行新的独立测试，不构成泛化能力提升证据。** 学习和验证均复用已分析过的开发题，另用已知的106、123、55号任务检查原有问题。',
      '', '## 方法修改','',
      '1. 将宽泛的意图关键词检索改为真实工具错误触发。触发器由程序从公开返回固定为工具名、错误类型和去除实例参数后的错误签名，模型只能修改该槽位的恢复建议。成功重试、后续新错误、三步时限和用户轮次切换均会终止旧建议。',
      '2. 所有组共用操作清单与成功动作账本。清单由固定模型依据当前用户要求生成，权限选择程序给出的原文片段编号，避免自行改写引文。成功写操作消耗预算，未授权动作与重复写操作在执行前被拦截；失败后可重试，用户明确要求的重复操作可保留额度。获准操作的真实错误可作为必要前置步骤的证据，最多进行两次重规划。',
      '3. 每次只修改一张错误恢复卡片，逐题比较保留版本与候选。拒绝整题或正确前缀退步；改善必须发生在实际使用经验的轨迹上。失败任务提前停止不计收益，原有成功题减少调用可计为效率改善。',
      '4. 相同的完整模型请求在同一次运行中复用首份输出，并关闭服务端提示缓存。两组因此不是独立重复推理，而是显式耦合的对照。它用于排除相同输入的输出漂移，不能替代后续的独立重复运行。',
      '', '操作清单、账本、重规划和输入耦合都是人工设计的共同控制。只有自动生成并通过验证的恢复卡片属于本轮RSI可更新状态。不能把这些共同控制带来的收益记为RSI收益。',
      '', '## 实际开发过程','',
      '| 提案轮次 | 工具 | 操作 | 接纳 | 候选通过 | 原版本出现该错误的题数 | 候选卡片触发题数 |',
      '| --- | --- | --- | --- | --- | --- | --- |']
    for e,c in zip(events,coverage):
        score=(f"{e['candidate_validation']['passed']}/{len(plan['splits']['validation'])}"
               if 'candidate_validation' in e else '—')
        content.append(f"| {e['round']} | {e['trigger']['tool']} | {e.get('change',{}).get('action',e.get('format_error','—'))} | {e.get('gate',{}).get('accept',False)} | {score} | {c['matching_error_tasks_before']} | {c['candidate_card_tasks']} |")
    if not events:content.append('| — | 没有满足提案条件的真实错误 | — | — | — | — | — |')
    content+=['','卡片未触发的提案没有获得效果验证，不能把无退步当作有效更新而接纳；卡片触发却无收益，才说明本轮观察到了使用后无效的结果。严格签名、可用工具限制与验证题覆盖均可能影响触发范围。']
    content+=['',f"实际接纳{result['accepted_updates']}次更新，最终保留{len(frozen['memory'])}张卡片。程序支持新增、修订和移除，实际发生的操作以逐轮记录为准。",'',
      '| 条件 | 开发验证通过 | 工具调用 | 逻辑模型请求 | 被拦截尝试 |',
      '| --- | --- | --- | --- | --- |']
    for mode,label in [('fixed','固定共同控制'),('full','共同控制＋已接纳经验')]:
        r=result[mode]
        content.append(f"| {label} | {r['passed']}/{r['n']} | {r['tool_calls']} | {r['model_calls']} | {r['blocked_attempts']} |")
    if result['accepted_updates']==0:
        content+=['','本轮没有更新被接纳，完整系统最终使用空经验，行为与固定共同控制相同。拒绝无证据候选是接纳规则的行为，但不代表自主改进已经发生。']
    elif result['full']['passed']>result['fixed']['passed']:
        content+=['','本轮在用于选择候选的开发验证题上增加了整题通过数。该变化说明存在局部可验证更新，不能据此推出对未见任务有效。']
    else:
        content+=['','本轮接纳依据涉及正确前缀或共同成功任务的调用节省，开发验证整题通过数未增加，应分别报告这些收益，不将其改写成整题能力提升。']
    content+=['',f"两组未触发经验的{len(result['unactivated_equal_task_ids'])}道开发验证任务，调用、原始输出、操作清单与官方评分均逐项相同。两组在此处共享相同请求的输出，不能将共享缓存命中数解读为独立模型性能。"]
    content+=['','## 实际候选与保留内容','',
       '以下建议是模型在本轮实际生成的内容，没有人工改写后替换实验卡片。内容是否正确、是否有用须结合触发范围与配对验证判断。']
    for e in events:
        content+=['',f"### 提案{e['round']}：{e['trigger']['tool']}",'',
          f"错误族：`{e['trigger']['pattern']}`。来源题号：{', '.join(e['sources'])}。",'',
          e.get('proposal',{}).get('advice','没有可用建议。'),'',
          f"实际操作：{e.get('change',{}).get('action','结构拒绝')}；接纳：{e.get('gate',{}).get('accept',False)}。完整记录见[{e['round']}轮提案]({display_run}/round-{e['round']}/proposal.json)。"]
    content+=['','### 最终经验库','']
    if frozen['memory']:content+=['```json',json.dumps(frozen['memory'],ensure_ascii=False,indent=2),'```']
    else:content+=['最终经验库为空。本次没有实际继承新卡片，不能把代码支持更新与本轮已发生有效更新混为一谈。']
    content+=['','## 已知退步任务的回归检查','',
       '| 已知任务 | 组别 | 完整通过 | 工具调用 | 拦截重复写 | 拦截总数 | 经验是否触发 |',
       '| --- | --- | --- | --- | --- | --- | --- |']
    for uid in plan['regression_ids']:
        for mode,label in [('fixed','固定共同控制'),('full','完整系统')]:
            r=rows[mode][uid]
            content.append(f"| {uid} | {label} | {r['ok']} | {r['tool_calls']} | {r['duplicate_blocks']} | {r['blocked_attempts']} | {any(t['retrieved'] for t in r['trace'])} |")
    errors=sum(bool(c['validation_error']) for mode in diagnostic_rows for r in diagnostic_rows[mode] for c in r['contracts'])
    content+=['', '上述任务已经参与过失败分析，因此是回归检查，不是新测试集。模型提示、规划、控制和推理复用策略均发生变化，跨版本分数差也不能作为某个单独模块的净效应。',
       '',f"开发验证两组共出现{errors}次操作清单检查失败；初始清单失败时保守使用空写权限，重规划失败则保留此前清单，均计入实际评分。操作清单可能漏掉必要动作，也可能错误理解请求，证据编号只保证来源可追溯，不证明语义授权。",'',
       f"固定共同控制与完整系统的上下文资源中断分别为{resource_failures['fixed']}次和{resource_failures['full']}次，相关任务保留在分母中，未因失败而排除。",'',
       '## 成本与证据范围','',
       f"本次执行共记录{cost['logical']}个逻辑请求，新增实际推理{cost['physical']}次，命中旧开发缓存{cost['seed_hits']}次、命中本次已计算请求{cost['within_run_hits']}次。新增生成{cost['generated_tokens']}个token，新增模型请求耗时合计{cost['seconds']:.2f}秒，本次墙钟耗时{complete['seconds']:.2f}秒。旧缓存的历史推理成本不包含在这些新增成本中，来源原始输出随seed.jsonl保存并校验。缓存由所有条件共享，各组新增实际调用量依执行顺序变化，不宜将其分别用作组间成本指标。",'',
       '本版主要解决触发依据、执行约束和结果归因上的实现缺口。开发验证被反复用于候选选择，其变化只能说明开发行为。最终是否提升新任务能力，仍需先固定新的第三方任务来源、分组划分与重复运行协议，再冻结经验进行独立评估。现有56道旧测试题不再具有未见测试的地位。',
       '', '严格错误签名可能漏掉改写过的等价错误；没有显式错误的规划失败不会自动触发恢复卡片；单张卡片的收益也可能因模型对自然语言建议的执行不稳定而失效。共同账本不提供完整任务语义证明，完成查询任务的停止决定仍由模型作出。',
       '', '## 归档与复核','',
       'protocol.json固定本轮开发用途、题号与代码摘要；learning.json保存提案、拒绝和继承；frozen.json保存最终经验；responses.jsonl记录每次请求及是否复用；regression-fixed与regression-full保存已知问题的完整执行。',
       '', '```powershell',f'python -X utf8 v3_verify.py --run {display_run}', '```','']
    out.mkdir(parents=True,exist_ok=True)
    (out/'V3_RESULTS.md').write_text('\n'.join(content),encoding='utf8')
    save(out/'v3_results.json',{'protocol':plan,'result':result,'cost':cost,'learning':learning,'coverage':coverage,
                             'resource_failures':resource_failures})
    print('V3 DEVELOPMENT:',result['fixed']['passed'],result['full']['passed'],'accepted',result['accepted_updates'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=ROOT/'reference/v3-dev1')
    p.add_argument('--out',type=Path,default=ROOT);a=p.parse_args();main(a.run,a.out)
