"""Scientific figure: representation strata and strict whole-episode success."""
from pathlib import Path
import os,sys,json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.plotdeps'))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.plotdeps/.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d=json.loads((ROOT/'v5_results.json').read_text(encoding='utf8'))
arms=['react','ephemeral','persistent'];labels=['普通重试','当次程序','冻结技能']
colors=['#6b7b8c','#b7a17c','#177b7b']
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'font.size':9,
 'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(8.3,3.5),layout='constrained')
for j,arm in enumerate(arms):
    rows=[d['local']['positive_'+k][arm] for k in ('both_names','left_code','right_code')]
    x=[i+(j-1)*.24 for i in range(3)];rates=[r['percent'] for r in rows]
    axes[0].bar(x,rates,width=.23,color=colors[j],label=labels[j])
    for xi,yi,r in zip(x,rates,rows):axes[0].text(xi,yi+2,f"{r['passed']}/{r['n']}",ha='center',fontsize=7)
axes[0].set(xticks=range(3),xticklabels=['两边城市名','出发地为编码','目的地为编码'],
 ylabel='可恢复错误的恢复成功率（%）',title='新参数对：按输入表示分层',ylim=(0,120),yticks=range(0,101,20))
axes[0].legend(loc='upper center',ncol=3,fontsize=7,frameon=False)
rows=[d['full'][a] for a in ('baseline','skills')]
rates=[100*r['strict_passed']/r['n'] for r in rows]
axes[1].bar(range(2),rates,width=.5,color=[colors[0],colors[2]])
for i,(r,y) in enumerate(zip(rows,rates)):axes[1].text(i,y+2,f"{r['strict_passed']}/{r['n']}",ha='center')
axes[1].set(xticks=range(2),xticklabels=['相同框架基线','相同框架＋冻结技能'],
 ylabel='严格整题通过率（%）',title='40道原始公开缺参多轮任务',ylim=(0,110),yticks=range(0,101,20))
for ax in axes:ax.grid(axis='y',color='#e0e6e9');ax.set_axisbelow(True)
fig.supxlabel('固定4B及已学技能；局部派生单元与完整公开任务分开计分。单次冻结测试，未按成绩修补。',fontsize=8)
for ext in ('png','pdf','svg'):fig.savefig(ROOT/f'v5-results.{ext}',dpi=220)
