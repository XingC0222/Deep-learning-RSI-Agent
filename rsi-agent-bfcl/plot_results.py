"""Optional publication figures. Requires matplotlib, separate from inference."""
import json
from pathlib import Path
import sys
import os
sys.path.insert(0,str(Path(__file__).resolve().parent/'.plotdeps'))
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'.plotdeps/.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
data=json.loads((ROOT/'results.json').read_text(encoding='utf8'))
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
                     'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'svg.fonttype':'none'})
fig,ax=plt.subplots(1,2,figsize=(6.2,2.85),layout='constrained')
h=data['history']['history']
ax[0].plot([r['round'] for r in h],[r['validation']['passed'] for r in h],
            '-o',color='#176B6B',linewidth=2,markersize=6,label='保留版本')
ax[0].plot([r['round'] for r in h[1:]],[r['candidate_validation']['passed'] for r in h[1:]],
           '--x',color='#ad733c',linewidth=1.3,markersize=7,label='候选版本')
for r in h:
    y=r['validation']['passed']
    ax[0].annotate(f'{y}/12',(r['round'],y),xytext=(0,9),textcoords='offset points',ha='center')
ax[0].set(xticks=[0,1,2,3],ylim=(0,12),yticks=[0,3,6,9,12],xlabel='候选评估轮次',ylabel='完整任务通过数',title='验证集上的版本选择')
ax[0].grid(axis='y',color='#dde3e8',linewidth=.7)
ax[0].legend(frameon=False,loc='upper right',fontsize=8)
arms=['base','reminder','evolved']
values=[data['results'][a]['percent'] for a in arms]
bars=ax[1].bar(range(3),values,color=['#73818f','#b5a070','#176B6B'],width=.6)
for b,a in zip(bars,arms):
    r=data['results'][a]
    ax[1].text(b.get_x()+b.get_width()/2,b.get_height()+2,f"{r['passed']}/60\n{r['percent']:.1f}%",ha='center',va='bottom')
ax[1].set(xticks=range(3),xticklabels=['无学习经验','固定提醒','迭代经验'],ylim=(0,100),yticks=[0,25,50,75,100],
          ylabel='完整任务成功率（%）',title='冻结经验后的同题对照')
ax[1].grid(axis='y',color='#dde3e8',linewidth=.7);ax[1].set_axisbelow(True)
fig.savefig(ROOT/'public-results.png',dpi=220)
fig.savefig(ROOT/'public-results.pdf')
fig.savefig(ROOT/'public-results.svg')
print('Saved public-results.png, pdf and svg')
