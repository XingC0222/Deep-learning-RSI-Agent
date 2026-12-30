"""First-run recovery intervals and logical inference use, no pooled sample inflation."""
from pathlib import Path
import os,sys,json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.plotdeps'))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.plotdeps/.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis import interval

d=json.loads((ROOT/'v4_results.json').read_text(encoding='utf8'))['runs'][0]
r=d['results']['summary'];arms=['react','ephemeral','persistent']
labels=['普通\n工具重试','当次程序\n不保存','自主积累\n执行技能']
colors=['#7b8794','#b5a080','#176b6b']
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'font.size':9,
 'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(7.1,3.1),layout='constrained')
rates=[100*r[a]['recovered']/r[a]['recoverable_n'] for a in arms]
ci=[interval(r[a]['recovered'],r[a]['recoverable_n']) for a in arms]
axes[0].bar(range(3),rates,color=colors,width=.62,
 yerr=[[max(0,p-c[0]) for p,c in zip(rates,ci)],[max(0,c[1]-p) for p,c in zip(rates,ci)]],
 capsize=4,error_kw={'linewidth':1,'ecolor':'#34414c'})
for i,a in enumerate(arms):
 axes[0].text(i, ci[i][1]+3,f"{r[a]['recovered']}/{r[a]['recoverable_n']}",ha='center')
axes[0].set(xticks=range(3),xticklabels=labels,ylim=(0,115),yticks=range(0,101,20),
 ylabel='可恢复单元成功率（%）',title='派生恢复任务：11个可恢复单元')
calls=[r[a]['model_calls'] for a in arms]
axes[1].bar(range(3),calls,color=colors,width=.62)
for i,n in enumerate(calls):axes[1].text(i,n+1.5,str(n),ha='center')
axes[1].set(xticks=range(3),xticklabels=labels,ylim=(0,68),yticks=range(0,61,20),
 ylabel='逻辑模型请求次数',title='留出恢复阶段：15个单元')
for ax in axes:ax.grid(axis='y',color='#e0e6e9');ax.set_axisbelow(True)
fig.supxlabel('首轮结果；误差线为95% Wilson区间。右图不含技能发现与验证成本。',fontsize=8)
for ext in ['png','pdf','svg']:fig.savefig(ROOT/f'v4-results.{ext}',dpi=220)
