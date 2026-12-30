"""All predeclared cases, negative findings, stratified accuracy and paired audit."""
import argparse
from collections import Counter
import json
from pathlib import Path
from benchmark import ROOT,readl,save,sha
from analysis import interval,paired
from v3_controls import tool_failed

LOCAL={'react':'普通工具重试','ephemeral':'当次生成程序','persistent':'冻结技能库'}
FULL={'baseline':'相同控制框架，无技能','skills':'相同控制框架，冻结技能'}


def stats(rows,key='correct'):
    n=len(rows);k=sum(bool(r[key]) for r in rows)
    ci=interval(k,n) if n else None
    if ci:ci=[max(0.0,ci[0]),min(100.0,ci[1])]
    result={'n':n,'passed':k,'percent':round(100*k/n,2) if n else None,
       'wilson_95_descriptive':ci,
       'tool_calls':sum(r['tool_calls'] for r in rows),
       'logical_model_requests':sum(r['model_calls'] for r in rows)}
    if rows and 'resource_failure' in rows[0]:
        result.update(raw_official_passed=sum(r['official_valid'] for r in rows),
          strict_passed=sum(r['strict_ok'] for r in rows),
          empty_turn_compliant=sum(r['strict_empty_turn_compliance'] for r in rows),
          forced_episodes=sum(bool(r['forced_turns']) for r in rows),
          context_failures=sum(bool(r['resource_failure']) for r in rows),
          skill_invocations=sum(r['skill_invocations'] for r in rows),
          skill_target_returns=sum(r['skill_target_returns'] for r in rows),
          correct_prefix_turns=sum(r['prefix_turns'] for r in rows),turns=sum(r['turns'] for r in rows),
          invalid_decisions=sum(bool(t['invalid']) for r in rows for t in r['trace']),
          blocked_decisions=sum(bool(t['blocked']) for r in rows for t in r['trace']),
          failed_actual_tool_calls=sum(bool(t['executed']) and tool_failed(t['feedback']) for r in rows for t in r['trace']),
          failures=dict(Counter('context_failure' if r['resource_failure'] else 'budget_forced_stop'
            if r['forced_turns'] else r['error_type'] if not r['official_valid'] else 'empty_turn_noncompliance'
            if not r['strict_empty_turn_compliance'] else 'strict_pass' for r in rows)))
    else:
        result.update(false_successes=sum(r['false_success'] for r in rows),
          state_changes=sum(not r['state_unchanged'] for r in rows),
          skill_invocations=sum(bool(r['skill_used']) for r in rows))
    return result


def compare(items,a,b,key):
    return paired([{'id':x['id'],'rows':{arm:{'ok':r[key]} for arm,r in x['rows'].items()}}
                   for x in items],a,b)


def main(run,out):
    out.mkdir(parents=True,exist_ok=True)
    complete=json.loads((run/'complete.json').read_text(encoding='utf8'))
    for rel,digest in complete['files'].items():assert sha((run/rel).read_bytes())==digest,rel
    plan=json.loads((run/'protocol.json').read_text(encoding='utf8'))['design']
    local,full=readl(run/'local.jsonl'),readl(run/'full.jsonl')
    assert [x['id'] for x in local]==plan['local_ids']
    assert [x['id'] for x in full]==plan['full_ids']
    cases=json.loads((ROOT/'v5_cases.json').read_text(encoding='utf8'))
    binding_audit={'credited_recoveries':0,'binding_discrepancies':[]}
    for item in local:
        for arm,row in item['rows'].items():
            if not row['recovery_success']:continue
            binding_audit['credited_recoveries']+=1
            last=row['trace'][-1];case=cases[item['id']]
            if last['tool']!=case['target'] or last['args']!=case['oracle']['canonical_arguments']:
                binding_audit['binding_discrepancies'].append({'id':item['id'],'arm':arm})
    # Numerical result collisions must not be mistaken for a correctly bound query.
    # This extra audit does not change the frozen policy or hide a case.
    assert not binding_audit['binding_discrepancies'],binding_audit
    groups={
      'recoverable_error':[x for x in local if x['rows']['react']['initial_failed'] and x['rows']['react']['recoverable']],
      'unavailable':[x for x in local if not x['rows']['react']['recoverable']],
      'already_valid':[x for x in local if not x['rows']['react']['initial_failed']]}
    data={'local':{},'local_comparisons':{},'full':{},'full_subsets':{},'public_audit':plan['public_audit'],
      'no_learning':True,'frozen_skill_sha256':plan['frozen_skill_sha256'],'wall_seconds':complete['seconds'],
      'target_argument_audit':binding_audit}
    for name,items in groups.items():
        data['local'][name]={a:stats([x['rows'][a] for x in items]) for a in LOCAL}
    for condition in ('both_names','left_code','right_code'):
        items=[x for x in groups['recoverable_error'] if x['rows']['react']['condition']==condition]
        data['local']['positive_'+condition]={a:stats([x['rows'][a] for x in items]) for a in LOCAL}
    for family in ('distance','flight'):
        items=[x for x in local if x['rows']['react']['family']==family]
        data['local']['family_'+family]={a:stats([x['rows'][a] for x in items]) for a in LOCAL}
    for a in ('react','ephemeral'):
        data['local_comparisons'][a]=compare(groups['recoverable_error'],a,'persistent','recovery_success')
    harm=next((x for x in groups['recoverable_error'] if x['rows']['react']['correct']
               and not x['rows']['persistent']['correct']),None)
    if harm:
        cases=json.loads((ROOT/'v5_cases.json').read_text(encoding='utf8'))
        data['first_local_regression']={'id':harm['id'],'input':cases[harm['id']]['input'],
            'calls':{a:harm['rows'][a]['calls'] for a in ('react','persistent')}}
    data['full']={a:stats([x['rows'][a] for x in full],'ok') for a in FULL}
    data['full_comparison']=compare(full,'baseline','skills','ok')
    data['full_strict_comparison']=compare(full,'baseline','skills','strict_ok')
    for group in ('representative','targeted_root_tools'):
        items=[x for x in full if plan['full_selection_groups'][x['id']]==group]
        data['full_subsets'][group]={a:stats([x['rows'][a] for x in items],'ok') for a in FULL}
    data['full_domains']={d:{a:stats([x['rows'][a] for x in full if d in x['rows'][a]['domains']],'ok')
                           for a in FULL} for d in plan['public_audit']['coverage']}
    data['full_skill_cases']=[{'id':x['id'],'baseline_ok':x['rows']['baseline']['ok'],
        'skills_ok':x['rows']['skills']['ok'],'baseline_strict':x['rows']['baseline']['strict_ok'],
        'skills_strict':x['rows']['skills']['strict_ok'],'recoveries':x['rows']['skills']['recoveries']}
         for x in full if x['rows']['skills']['skill_invocations']]
    data['full_skill_coverage']={'tasks_with_actual_skill_execution':len(data['full_skill_cases']),
      'tasks_with_matched_recovery_hook':sum(bool(x['rows']['skills']['recoveries']) for x in full),
      'tasks_total':len(full)}
    cost={}
    for row in readl(run/'responses.jsonl'):
        phase=row['tag'].split('/')[1];c=cost.setdefault(phase,Counter());c['logical_requests']+=1
        if not row['cache_hit']:
            c['new_inferences']+=1;c['generated_tokens']+=row['response']['predicted'] or 0
            c['inference_seconds']+=row['response']['seconds']
    data['phase_cost']=cost
    save(out/'v5_results.json',data)
    text=['# 第五版：冻结技能的扩大验证','',
      '本轮只验证第四版实际学习并接纳的两个技能，没有新增学习、人工改写技能或按新成绩筛题。技能来源为reference/v4-seed17/frozen.json，SHA-256：`'+plan['frozen_skill_sha256']+'`。',
      '', '## 测试范围与判分','',
      '第一部分为126个新城市参数对，均与第四版全部学习、验证和测试参数对隔离，反向城市对视为同组。这些是BFCL模拟API上的表示错误派生单元，不是官方原始题目。56个是可恢复的错误输入，60个是API没有可用路线的负例，10个是原本就正确的编码输入。三部分分别计分，不用简单题或负例抬高恢复率。',
      '', '56个可恢复错误均来自航班API，因为距离API的可恢复城市对已在第四版全部用完。扩大参数对不能当作扩大技能类型；这里检验同一API内的输入变化。表示条件包括城市名/城市名、编码/城市名、城市名/编码。',
      '', '第二部分是40道完整BFCL multi_turn_miss_param原始多轮任务，任务和参考答案保持上游原文，覆盖8个API领域。20道按领域覆盖选择，20道按参考调用是否包含两个目标API选择，选择不依赖模型得分。排除了前两版学习或验证集的底层题号。',
      '', f"公开数据的200题中{plan['public_audit']['same_world_as_base_any_index']}题与base变体使用相同初始世界，本轮40题中仅{plan['public_audit']['selected_worlds_not_in_base']}题的初始世界未出现在base中。题号不同不代表模板独立或完全未见，因此本部分称为公开压力测试。不能把40题都宣称为全新独立场景。",
      '', '完整任务使用同一4B模型、同一人工控制框架、每轮最多10个动作/终止决策单位和12288上下文。技能的实际工具调用也消耗动作预算。基线和技能组都使用相同的模型授权合约、成功动作账本和真实错误重规划；两组只在是否启用冻结技能上不同。',
      '', '主表的“执行通过”要求原始multi_turn_checker通过且未触发预算强停或上下文失败；另外单列上游irrelevance checker要求的空参考轮合规，并用两项均通过的“严格通过”作为保守整题指标。缺参轮自然语言澄清的表达质量没有评分，JSON finish仅表示本轮停止调用。该自定义接口和预算下的分数不能作为BFCL排行榜成绩。',
      '', '## 扩大后的局部结果','',
      '| 测试类型 | 方法 | 正确/总数 | 工具调用 | 逻辑模型请求 | 假成功 |',
      '| --- | --- | --- | --- | --- | --- |']
    for group,label in [('recoverable_error','可恢复错误'),('unavailable','无路线'),('already_valid','原输入正确')]:
        for arm,alabel in LOCAL.items():
            r=data['local'][group][arm]
            text.append(f"| {label} | {alabel} | {r['passed']}/{r['n']} | {r['tool_calls']} | {r['logical_model_requests']} | {r['false_successes']} |")
    text+=['','| 可恢复错误的表示 | 普通重试 | 当次程序 | 冻结技能 |',
           '| --- | --- | --- | --- |']
    for k,label in [('both_names','两个城市名'),('left_code','出发地编码、目的地城市名'),('right_code','出发地城市名、目的地编码')]:
        r=data['local']['positive_'+k]
        text.append('| '+label+' | '+' | '.join(f"{r[a]['passed']}/{r[a]['n']}" for a in LOCAL)+' |')
    text+=['', '冻结程序对两个参数都执行城市查码，在城市名输入上能够复用；当一个参数已是正确编码时，仍把该编码当城市名查询，可能把有效编码转换成未知值。程序中的变量绑定避免了记住单题答案，但不自动保证适用条件正确。这是扩大验证要检验的真实边界，不在本轮根据新题修补。',
      '', '负例只有获得规范参数下的真实目标错误才算正确处理；原调用已使用规范参数且失败时，该原始反馈也可作为证据，单纯放弃仍不自动得分。原输入正确的10题不触发恢复。',
      '', '## 完整公开任务结果','',
      '| 方法 | 原始执行判定通过 | 执行通过（含预算） | 严格整题通过 | 空轮合规 | 预算强停题 | 上下文失败题 | 工具调用 | 逻辑模型请求 |',
      '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for arm,label in FULL.items():
        r=data['full'][arm]
        text.append(f"| {label} | {r['raw_official_passed']}/{r['n']} | {r['passed']}/{r['n']} | {r['strict_passed']}/{r['n']} | {r['empty_turn_compliant']}/{r['n']} | {r['forced_episodes']} | {r['context_failures']} | {r['tool_calls']} | {r['logical_model_requests']} |")
    text+=['','| 公开子集 | 基线执行通过 | 技能执行通过 | 基线严格通过 | 技能严格通过 |',
           '| --- | --- | --- | --- | --- |']
    for group,label in [('representative','领域覆盖20题'),('targeted_root_tools','目标API压力20题')]:
        a,b=[data['full_subsets'][group][arm] for arm in FULL]
        text.append(f"| {label} | {a['passed']}/{a['n']} | {b['passed']}/{b['n']} | {a['strict_passed']}/{a['n']} | {b['strict_passed']}/{b['n']} |")
    p=data['full_comparison'];s=data['full']['skills']
    text+=['', f"相对基线，技能组整题执行改善{len(p['gained'])}题、退步{len(p['lost'])}题；配对精确McNemar检验p={p['mcnemar_exact_p']:.6f}。严格判分的配对结果见v5_results.json。",
      '', f"完整任务中{len(data['full_skill_cases'])}/40题发生实际技能执行，共触发{s['skill_invocations']}次，其中{s['skill_target_returns']}次获得非错误目标返回。没有触发技能的题目不提供技能有效性的直接证据；局部工具返回也不等于外层完整任务成功。",
      '', '覆盖8个API领域表示评测问题涉及这些领域，不表示两个已学技能能够改进8个领域。技能只针对距离与航班表示恢复；其他题可以检验接入后是否引入副作用，但不能充当技能泛化成功的证据。','']
    for case in data['full_skill_cases']:
        text.append(f"- {case['id']}：基线执行通过={case['baseline_ok']}，技能执行通过={case['skills_ok']}；基线严格通过={case['baseline_strict']}，技能严格通过={case['skills_strict']}。真实恢复轨迹见归档full.jsonl。")
    text+=['','按优先顺序归类的整题状态（上下文失败、预算强停、执行检查错误、空轮违规、严格通过）如下。各题只计入一种，详细调用错误、拦截及领域统计另见JSON；同一道题可涉及多个领域，领域统计不可相加当作独立样本。','',
           '```json',json.dumps({a:data['full'][a]['failures'] for a in FULL},ensure_ascii=False,indent=2),'```']
    if 'first_local_regression' in data:
        ex=data['first_local_regression']
        text+=['','## 按固定顺序首个局部退步案例','',
          '案例`'+ex['id']+'`。以下调用直接取自本次执行日志，未手工改写。普通重试保留有效编码，只转换需要转换的城市；冻结技能对两边都查码，产生错误输入。',
          '', '```json',json.dumps(ex,ensure_ascii=False,indent=2),'```','']
    for arm,p in data['local_comparisons'].items():
        text.append(f"在56个可恢复错误上，冻结技能相对{LOCAL[arm]}改善{len(p['gained'])}题、退步{len(p['lost'])}题，配对精确McNemar检验p={p['mcnemar_exact_p']:.6g}。")
    text+=['','## 对方法的解释','',
      '第四版验证集只覆盖两个参数均为城市名的表示模式，候选在该验证集获准保存，只能说明它满足当时的验证条件。新增混合表示暴露了验证覆盖不足，接受一次更新并不能保证其在所有可匹配错误上都有益。',
      '', '当前检索主要按目标工具和错误特征选择技能，工具的同一种“无可用路线”反馈既可能来自标识表示不对，也可能来自确实没有路线。程序的结构检查保证调用有数据依赖、没有无关后缀，却没有证明它适用于当前输入。结构正确、检索命中与语义适用是三个不同条件。',
      '', '查码工具返回Unknown时，返回值本身未采用error字段，已有通用错误检测仍视为非错误。冻结程序继续传递这个占位值，直至目标查询失败。这种可追溯的错误传播提示：更新后的Harness还需要输入适用条件、工具返回的语义检查以及有预算约束的回退，而不能只依赖程序可执行。',
      '', '本轮保持方法冻结，所以没有用上述观察修改技能再在同一批题上报“新泛化成绩”。如后续修复，这批失败案例可成为开发与回归数据，但不再承担独立测试的角色。']
    a,b=[data['local']['recoverable_error'][arm] for arm in ('react','persistent')]
    if b['passed']<a['passed']:
        text+=['',f"本轮冻结技能恢复{b['passed']}/{b['n']}，普通重试恢复{a['passed']}/{a['n']}。虽然前者的恢复阶段模型请求更少，但正确处理率也更低，不能直接将其描述为在相同任务质量下更高效。"]
    a,b=[data['full'][arm] for arm in ('baseline','skills')]
    if b['strict_passed']<=a['strict_passed']:
        text+=['','本轮没有观察到冻结技能相对相同控制框架的严格整题净提升。这个结论与第四版小样本局部正结果可以同时成立：前者检验完整任务及更多边界，后者检验限定表示模式下的技能形成与复用。']
    text+=['','## 成本、审计与结论边界','',
      f"本次墙钟耗时{complete['seconds']:.2f}秒，逻辑模型请求{complete['logical_requests']}次，实际新增推理{complete['new_physical_inferences']}次。同一次运行中，完全相同的模型请求共享首份输出，属于显式耦合比较；不能把缓存命中的速度或物理推理数作为某个方法本身更快的证据。各阶段实际推理成本保存在v5_results.json。",
      '', '冻结技能执行阶段可不调用模型，但技能发现、筛选和验证成本来自第四版，不能计为零。工具调用数均保留；局部每题还有一个相同的初始调用，不计入恢复工具列。完整任务工具列包含所有实际执行调用。',
      '', '逐请求、逐工具、逐题评分记录均保留。v5_verify.py重新执行官方API与判定器并严格匹配原始模型请求及归档回答，验证实验记录内部一致；离线重放不是独立重新推理，也不能代替泛化证据。',
      '', f"另外逐项核对了全部{binding_audit['credited_recoveries']}条获得恢复成功判定的轨迹，最后的实际目标调用参数均与规范参数一致，没有发现误查其他路线但碰巧返回同一数值的记分情况。该附加审计未改变冻结策略或分组，也未剔除样本。",
      '', '本次测试是在此前小规模正结果后的确认性边界验证，但不是注册研究，也不是随机抽取自开放世界。参数对仍共享API和固定映射，公开任务也存在模板重叠。JSON中的Wilson区间与配对检验仅描述所选样本；不能消除任务相关性、预训练污染或单模型单次运行的局限。',
      '', '是否形成了自主反馈、更新选择和跨任务继承，应根据第四版学习轨迹判断；本轮只检验那个已形成的技能是否能够泛化。这两类证据需要一起呈现。若新输入暴露退步，就应缩小“持续提升”的结论，不能把闭环能执行写成能力必然普遍增强。','']
    (out/'V5_RESULTS.md').write_text('\n'.join(text),encoding='utf8')
    print(json.dumps({k:data[k] for k in ('local','full','full_comparison')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=ROOT/'reference/v5-broader')
    p.add_argument('--out',type=Path,default=ROOT);a=p.parse_args();main(a.run,a.out)
