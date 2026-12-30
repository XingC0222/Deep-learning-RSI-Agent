"""Separate engineering repair, learned-library contribution and generalization."""
import argparse
from collections import Counter
import json
from pathlib import Path
from benchmark import ROOT,readl,save,sha
from v5_analysis import stats,compare


def main(run,out):
    complete=json.loads((run/'complete.json').read_text(encoding='utf8'))
    for rel,digest in complete['files'].items():assert sha((run/rel).read_bytes())==digest,rel
    protocol=json.loads((run/'protocol.json').read_text(encoding='utf8'));plan=protocol['design']
    local,full=readl(run/'local.jsonl'),readl(run/'full.jsonl')
    assert [x['id'] for x in local]==plan['local_ids']
    assert [x['id'] for x in full]==plan['full_ids']
    groups={
      'recoverable_error':[x for x in local if x['rows']['baseline']['recoverable'] and x['rows']['baseline']['initial_failed']],
      'both_names':[x for x in local if x['rows']['baseline']['recoverable'] and x['rows']['baseline']['condition']=='both_names'],
      'mixed':[x for x in local if x['rows']['baseline']['recoverable'] and x['rows']['baseline']['condition'] in ('left_code','right_code')],
      'unavailable':[x for x in local if not x['rows']['baseline']['recoverable']],
      'ready':[x for x in local if not x['rows']['baseline']['initial_failed']]}
    data={'scope':plan['evidence_scope'],'no_learning':True,'frozen_skill_sha256':plan['frozen_skill_sha256'],
      'local':{g:{a:stats([x['rows'][a] for x in items]) for a in ('baseline','skills')} for g,items in groups.items()},
      'full':{a:stats([x['rows'][a] for x in full],'ok') for a in ('baseline','skills')},
      'local_pair':compare(groups['recoverable_error'],'baseline','skills','recovery_success'),
      'full_pair':compare(full,'baseline','skills','ok'),
      'full_strict_pair':compare(full,'baseline','skills','strict_ok'),
      'seconds':complete['seconds'],'logical_requests':complete['logical_requests'],
      'new_inferences':complete['new_physical_inferences']}
    audits={'local_unactivated_cases':0,'full_unactivated_cases':0,'unexplained_divergence':[],
      'local_recovered_bindings_checked':0,'wrong_recovered_bindings':[]}
    cases=json.loads((ROOT/'v5_cases.json').read_text(encoding='utf8'))
    for item in local:
        a,b=item['rows']['baseline'],item['rows']['skills']
        if not b['skill_used']:
            audits['local_unactivated_cases']+=1
            if any(a[k]!=b[k] for k in ('calls','trace','correct','model_calls','returned')):
                audits['unexplained_divergence'].append(item['id'])
        for arm,r in item['rows'].items():
            assert r['tool_calls']<=4 and r['model_calls']<=4
            if r['recovery_success']:
                audits['local_recovered_bindings_checked']+=1
                if r['trace'][-1]['args']!=cases[item['id']]['oracle']['canonical_arguments']:
                    audits['wrong_recovered_bindings'].append([item['id'],arm])
    for item in full:
        a,b=item['rows']['baseline'],item['rows']['skills']
        if not b['skill_invocations']:
            audits['full_unactivated_cases']+=1
            if any(a[k]!=b[k] for k in ('calls','ok','strict_ok','model_calls')):
                audits['unexplained_divergence'].append(item['id'])
    assert not audits['unexplained_divergence'],audits
    assert not audits['wrong_recovered_bindings'],audits
    data['audits']=audits
    data['dispatch']={'matched_cases':sum(bool(x['rows']['skills']['skill_matched']) for x in local),
       'executed_cases':sum(bool(x['rows']['skills']['skill_used']) for x in local),
       'preflight_deferred_cases':sum(str(x['rows']['skills']['applicability']).startswith('identifier_shaped_input') for x in local),
       'failed_program_fallbacks':sum(x['rows']['skills']['fallback_used'] for x in local),
       'full_actual_skill_cases':sum(bool(x['rows']['skills']['skill_invocations']) for x in full),
       'full_skill_target_returns':sum(x['rows']['skills']['skill_target_returns'] for x in full)}
    phase={}
    for r in readl(run/'responses.jsonl'):
        c=phase.setdefault(r['tag'].split('/')[1],Counter());c['logical_requests']+=1
        if not r['cache_hit']:
            c['actual_new_inferences']+=1;c['generated_tokens']+=r['response']['predicted'] or 0
            c['inference_seconds']+=r['response']['seconds']
    data['phase_cost']=phase
    old=json.loads((ROOT/'v5_results.json').read_text(encoding='utf8'))
    data['historical_v5']={k:old[k] for k in ('local','full','full_comparison')}
    save(out/'v6_results.json',data)
    lines=['# 第六版：保守技能调用与有界回退的工程修复','',
      '**这是对第五版已暴露数据的工程回归，不是新的独立泛化测试，也不是新的自主学习轮次。** 两个技能仍来自第四版实际自动接纳的库，未手工改写程序或实例答案。',
      '', '## 实际修改','',
      '调用固定程序之前检查它是否会把编码形态的原参数送进城市查码工具。若有这种风险，执行任何技能步骤之前交回普通智能体。三位大写字母与五位数字只是风险信号，不证明编码真实有效，也不证明路线存在。',
      '', '所有条件共用实际查码返回检查，Unknown、00000或缺失标识均作为无效结果记录，保留原始返回并停止程序，禁止把这些占位值继续传给目标查询。程序失败时，将此前真实轨迹和剩余调用预算交回同一4B模型。',
      '', '局部每题最多4次实际工具调用及4次模型请求，程序与回退合计受该预算约束。完整任务仍每轮10个动作/终止单位，技能调用也计入；恢复组件始终返回外层待办，不自动结束用户请求。',
      '', '编码形态检查、返回检查及回退规则由人工实现，应当归为Harness工程修复。自主形成技能的证据仍由第四版的空库、探索、抽象、验证、接纳和继承记录承担。两组使用相同新控制规则，唯一区别是技能库为空或加载第四版已学技能，因此新组间差异检验的是这些技能在修复框架下的附加作用。',
      '', '开发时曾试用重写无效查码返回的报错包装，该包装改变了普通模型的后续选择并引入退步，因而在完成局部诊断后停止。完整原始记录与当时源码保存在diagnostics/v6-feedback-wrapper，未作为最终成绩。最终版只增加内部语义标志，普通模型继续接收未经改写的真实API返回；相应输入一致性已增加功能检查。',
      '', '## 局部回归结果','',
      '| 情况 | 第五版旧技能 | 第六版空库 | 第六版已学技能 |',
      '| --- | --- | --- | --- |']
    for g,oldg,label in [('both_names','positive_both_names','两个城市名'),('mixed',None,'城市名与编码混用'),
         ('unavailable','unavailable','无路线'),('ready','already_valid','原输入正确'),('recoverable_error','recoverable_error','可恢复错误合计')]:
        a,b=[data['local'][g][m] for m in ('baseline','skills')]
        oldscore=(sum(old['local']['positive_'+k]['persistent']['passed'] for k in ('left_code','right_code'))
                  if g=='mixed' else old['local'][oldg]['persistent']['passed'])
        lines.append(f"| {label} | {oldscore}/{a['n']} | {a['passed']}/{a['n']} | {b['passed']}/{b['n']} |")
    lines+=['','第五版与第六版使用相同题目，但框架不同，且第六版重新推理，因此跨版分数包含人工修复和推理差异，不能直接算作自主学习增益。第六版同次运行的空库与技能库对照才用于评估库的附加作用。',
      '', '| 第六版局部阶段 | 工具调用 | 逻辑模型请求 | 假成功 | 公开状态变化 |',
      '| --- | --- | --- | --- | --- |']
    for arm,label in [('baseline','空库'),('skills','已学技能')]:
        r=stats([x['rows'][arm] for x in local])
        lines.append(f"| {label} | {r['tool_calls']} | {r['logical_model_requests']} | {r['false_successes']} | {r['state_changes']} |")
    p=data['local_pair']
    lines+=['',f"在56个可恢复错误上，加载技能相对同框架空库改善{len(p['gained'])}题、退步{len(p['lost'])}题，配对精确检验p={p['mcnemar_exact_p']:.6g}。这是已知数据上的回归描述，不能用该p值宣称新的泛化证据。",
      '', '## 40道完整公开任务回归','',
      '| 条件 | 执行通过（含预算） | 严格整题通过 | 工具调用 | 逻辑模型请求 |',
      '| --- | --- | --- | --- | --- |']
    for version,rs in [('第五版',old['full']),('第六版',data['full'])]:
        for arm,label in [('baseline','空库'),('skills','已学技能')]:
            r=rs[arm]
            lines.append(f"| {version}{label} | {r['passed']}/{r['n']} | {r['strict_passed']}/{r['n']} | {r['tool_calls']} | {r['logical_model_requests']} |")
    lines+=['','执行通过要求原始执行检查通过且未超预算；严格整题还要求上游空参考轮检查通过。缺参时是否停止调用与局部查码恢复是不同问题；本次修复没有重新设计对话澄清协议。',
      '', '## 调度与证据核对','', '```json',json.dumps(data['dispatch'],ensure_ascii=False,indent=2),'```',
      '', f"未执行技能的局部{audits['local_unactivated_cases']}题、完整任务{audits['full_unactivated_cases']}题，两组调用和判分一致，没有发现未激活却成绩改变的归因问题。全部{audits['local_recovered_bindings_checked']}条获得恢复成功判定的轨迹均核对了实际目标参数。",
      '', f"本次墙钟耗时{complete['seconds']:.2f}秒，逻辑模型请求{complete['logical_requests']}次，实际新推理{complete['new_physical_inferences']}次。没有读取第五版或其他旧运行的回答缓存。同次运行中完全相同请求共享首份输出，成本排名应以逻辑请求、实际工具调用和任务质量结合判断。发现与验证技能的前期成本仍属于第四版，不计为零。",
      '', '## 结论范围','']
    a,b=[data['local']['recoverable_error'][m] for m in ('baseline','skills')]
    lines.append(f"本次工程回归的可恢复错误通过数为空库{a['passed']}/{a['n']}、技能库{b['passed']}/{b['n']}。混合输入的处理依靠适用检查后交回普通智能体，不能写成技能已经自主学会了混合参数转换。原程序仍只在符合其条件时执行，回退也保留了基础模型的失败。")
    a,b=[data['full'][m] for m in ('baseline','skills')]
    lines.append(f"完整任务的严格通过数为空库{a['strict_passed']}/40、技能库{b['strict_passed']}/40。局部恢复改善与整题可靠性应分别报告；本轮没有新增独立任务划分，不能据此证明开放环境中的普遍能力提升。")
    lines+=['','提交时可以将原订单闭环、第四版技能自主形成、第五版扩大验证及第六版工程修复连起来分析，但应分别说明自动更新、人工干预、数据是否暴露以及每项成绩的分母。该实现属于固定模型参数下的运行框架更新，没有证明改进器自身持续增强。',
      '', '原始记录：reference/v6-repair；离线复核：`python -X utf8 v6_verify.py`；统计重建：`python -X utf8 v6_analysis.py`。离线复核检验记录一致性，不是独立重新推理。','']
    (out/'V6_RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps({k:data[k] for k in ('local','full','local_pair','dispatch','audits')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=ROOT/'reference/v6-repair')
    p.add_argument('--out',type=Path,default=ROOT);a=p.parse_args();main(a.run,a.out)
