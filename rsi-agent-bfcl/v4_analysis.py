"""Recovery accuracy and persistent-skill efficiency, with explicit scope limits."""
import argparse
from collections import Counter
import json
from pathlib import Path
from benchmark import ROOT,sha,save
from analysis import interval,paired

LABEL={'react':'普通工具重试','ephemeral':'当次生成程序，不保存','persistent':'自主积累并冻结技能'}


def analyze(run):
    complete=json.loads((run/'complete.json').read_text(encoding='utf8'))
    for name,digest in complete['files'].items():assert sha((run/name).read_bytes())==digest,name
    protocol=json.loads((run/'protocol.json').read_text(encoding='utf8'))
    learning=json.loads((run/'learning.json').read_text(encoding='utf8'))
    ids=protocol['data']['splits']['test']
    rows={m:{u:json.loads((run/f'test-{m}'/(u+'.json')).read_text(encoding='utf8')) for u in ids} for m in LABEL}
    comparisons={}
    positives=[u for u in ids if rows['persistent'][u]['recoverable']]
    for mode in ('react','ephemeral'):
        items=[{'id':u,'rows':{m:{'ok':rows[m][u]['recovery_success']} for m in LABEL}} for u in positives]
        comparisons[mode]=paired(items,mode,'persistent')
    cost=Counter();phases={}
    for line in (run/'responses.jsonl').open(encoding='utf8'):
        r=json.loads(line);phase='test' if r['tag'].startswith('v4/test/') else 'learning_and_validation'
        p=phases.setdefault(phase,Counter());p['logical_requests']+=1
        if not r['cache_hit']:
            p['new_inferences']+=1;p['generated_tokens']+=r['response']['predicted'] or 0;p['seconds']+=r['response']['seconds']
    tools=Counter()
    for file in run.rglob('*.json'):
        row=json.loads(file.read_text(encoding='utf8'))
        if isinstance(row,dict) and 'trace' in row and 'tool_calls' in row:
            phase='test' if file.relative_to(run).parts[0].startswith('test-') else 'learning_and_validation'
            tools[phase]+=row['tool_calls']
    return {'search_seed':protocol['search_seed'],'protocol':protocol,'results':complete['results'],
      'learning':learning,'paired_recovery':comparisons,'actual_cost_by_phase':phases,
      'executed_recovery_calls_by_phase':dict(tools),
      'wall_seconds':complete['seconds'],'rows':rows}


def main(runs,out):
    data=[analyze(r) for r in runs];out.mkdir(parents=True,exist_ok=True)
    text=['# 第四版：可执行恢复技能的自主积累','',
      '**这是BFCL官方模拟工具上的派生错误恢复实验，不是BFCL官方完整任务分数。** 原始失败由预先规定的城市名/工具标识表示不匹配构造，三组从同一失败条件开始。研究对象是有界只读恢复及技能复用，不是完整多轮智能体的全部能力。',
      '', '## 固定数据与实验条件','',
      '学习7题、验证7题、留出15题。城市参数对按组隔离，反向城市对也不能跨组。留出中11题有正确恢复结果，4题在原始API中没有可用路线；后者须正确解析标识并实际重试后获得错误，直接放弃不能算正确处理。',
      '', '15个留出参数对未出现在前序版本归档的实际调用中。城市名称、API实现和基础模型预训练仍可能被接触过，这不是全新独立公开基准任务。判定器保留规范参数和结果，模型只看到失败参数、公开错误与函数说明。',
      '', '三组使用同一固定参数4B模型、相同可用只读函数、最多4次恢复工具调用及4次模型请求。普通重试逐步选择动作；当次程序组生成同格式程序后丢弃；持续组从空技能库自主探索、验证、保存，留出评估时冻结库。三组共享只读权限和预算，两个程序组还共享数据依赖与终止检查。这些执行约束属于人工工程。',
      '', '与普通重试的差异包含执行表示变化，与当次程序组的比较检验整条跨任务技能积累路径的附加作用；本轮未分别隔离离线成功筛选、轨迹抽象和持久存储各自的贡献。',
      '', '技能来自实际成功轨迹的反向依赖抽象，只引用当前输入或先前真实返回，不复制城市、邮编或票价。每个辅助步骤须为最终调用提供数据；原目标调用是唯一的最后一步，返回后没有自由语言继续生成。恢复返回不自动结束外层用户请求。',
      '', '## 留出恢复结果','',
      '| 独立学习运行 | 条件 | 恢复成功/可恢复题 | 正确处理无路线/对照题 | 假成功 | 工具调用 | 逻辑模型请求 |',
      '| --- | --- | --- | --- | --- | --- | --- |']
    for d in data:
        for mode,label in LABEL.items():
            r=d['results']['summary'][mode]
            text.append(f"| {d['search_seed']} | {label} | {r['recovered']}/{r['recoverable_n']} | {r['negative_correct']}/{r['negative_n']} | {r['false_successes']} | {r['tool_calls']} | {r['model_calls']} |")
    text+=['','每次运行使用同一批15个留出单元，三组共45条执行轨迹不是45个独立场景。多次学习运行也不是增加了不同的测试场景。每次从空库和空回答缓存开始，改变探索顺序；同一次运行内相同请求共享首份输出，这是显式耦合对照。',
       '', '## 自主更新过程','']
    for d in data:
        text+=[f"### 探索种子{d['search_seed']}",'',
          '| 轮次 | 任务族 | 来源策略 | 验证是否接纳 | 接纳依据 |',
          '| --- | --- | --- | --- | --- |']
        for e in d['learning']['events']:
            g=e.get('gate',{})
            text.append(f"| {e['round']} | {e['family']} | {e.get('source_policy','—')} | {g.get('accept',False)} | {g.get('reason',e.get('failure','—'))} |")
        text+=['','| 保留版本 | 验证正确处理 | 可恢复题成功 | 逻辑模型请求 | 技能数 |',
          '| --- | --- | --- | --- | --- |']
        for h in d['learning']['history']:
            r=h['validation']
            text.append(f"| {h['round']} | {r['correct']}/{r['n']} | {r['recovered']}/{r['recoverable_n']} | {r['model_calls']} | {len(h['library'])} |")
        text+=['',f"实际保留{d['results']['skills']}个技能，接纳{d['results']['accepted_updates']}次更新。每次接纳后的学习题重执行结果保存在inherited-learning中，用于核对新技能是否进入后续执行。",'']
        for mode,p in d['paired_recovery'].items():
            text.append(f"相对{LABEL[mode]}，持续组在11道可恢复题上改善{len(p['gained'])}题、退步{len(p['lost'])}题，配对精确McNemar检验p={p['mcnemar_exact_p']:.4f}。")
        summary=d['results']['summary'];s=summary['persistent'];b=summary['ephemeral']
        if s['recovered']==b['recovered']:
            text+=['','持续组相对当次程序组的恢复通过数未增加。若逻辑模型请求减少，应报告为已验证程序复用的推理效率收益，不能改写成恢复准确率提高。']
        else:text+=['','恢复通过数有变化，但样本小且任务范围窄，须结合配对退步和多次运行一致性讨论，不能推出完整智能体普遍提升。']
        text+=['',f"本次墙钟耗时{d['wall_seconds']:.2f}秒。实际新增推理和生成量按阶段为：",'',
            '```json',json.dumps(d['actual_cost_by_phase'],ensure_ascii=False,indent=2),'```','']
        text.append('学习与验证、留出比较的恢复工具调用合计分别为'+
          str(d['executed_recovery_calls_by_phase'].get('learning_and_validation',0))+'次和'+
          str(d['executed_recovery_calls_by_phase'].get('test',0))+'次。每条执行还具有相同的一次初始故障调用，未计入恢复阶段调用。')
    text+=['','## 首次运行实际学到的程序','',
      '下列程序来自真实成功轨迹的自动抽象，不是实验初始技能。其输入引用和中间返回引用会随当前实例重新绑定。']
    for skill in data[0]['learning']['library'].values():
        text+=['',f"### {skill['target']}",'',f"来源学习单元：{skill['source_case']}；技能版本：{skill['version']}。",'',
          '```json',json.dumps(skill['program'],ensure_ascii=False,indent=2),'```']
    text+=['## 结论范围','',
      '参数化程序跨实例复用可减少重复推理，但一次性探索、编译和验证成本也必须计入。本实验的三组对照成本包含评估开销，不直接代表部署经济收益。',
      '', '公共工具、城市列表和规范参数判定器由实验设计固定，不属于自主学到的技能。具体工具序列和变量绑定只能来自模型的实际执行轨迹，单元测试中的人工技能夹具不进入真实初始库。',
      '', '本轮既缩小了任务范围，也改变了技能载体和评价单元。不能将本轮恢复分数与第三版6/18或第二版20/56相减宣称算法提升。旧结论保持不变；完整多轮任务上的独立净收益仍需另外评估。',
      '', '有限的两类表示错误、手工划定的只读工具集合、公开实现可能带来的预训练接触和小样本限制了结论。配对检验在本样本上未达到0.05水平；多次重复使用同一留出集不能当作增加独立样本以提高显著性。该闭环更新的是外部执行技能，不是基础模型参数，也没有证明改进器自身持续增强。','']
    (out/'V4_RESULTS.md').write_text('\n'.join(text),encoding='utf8')
    # Avoid making derived output depend on an absolute extraction path.
    compact=[{k:v for k,v in d.items() if k!='rows'} for d in data]
    save(out/'v4_results.json',{'runs':compact})
    print([(d['search_seed'],d['results']['summary'],d['results']['skills']) for d in data])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,nargs='+',
      default=[ROOT/'reference'/f'v4-seed{s}' for s in (17,29,43)])
    p.add_argument('--out',type=Path,default=ROOT);a=p.parse_args();main(a.runs,a.out)
