"""Optional compact figures for the second public experiment."""
from pathlib import Path
import sys,os,json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.plotdeps'))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.plotdeps/.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d=json.loads((ROOT/'v2_results.json').read_text(encoding='utf8'))
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'font.size':9,
 'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,ax=plt.subplots(1,2,figsize=(6.5,2.85),layout='constrained')
h=d['learning']['history']
ax[0].plot(range(len(h)),[r['validation']['passed'] for r in h],'-o',color='#176b6b',label='保留版本')
e=d['learning']['events']
x=[r['round'] for r in e if 'candidate_validation' in r]
y=[r['candidate_validation']['passed'] for r in e if 'candidate_validation' in r]
ax[0].plot(x,y,'--x',color='#ad733c',label='候选')
ax[0].set(xlabel='候选更新次数',ylabel='完整任务通过数',ylim=(0,18),title='验证与版本选择')
ax[0].set_yticks(range(0,19,3))
ax[0].legend(frameon=False,fontsize=7.5);ax[0].grid(axis='y',color='#e1e6ea')
arms=['fixed','unscoped','unfiltered','full']
r=d['results'];bars=ax[1].bar(range(4),[r[a]['percent'] for a in arms],
 color=['#7b8794','#b6a17b','#9c98b3','#176b6b'],width=.65)
for b,a in zip(bars,arms):
 ax[1].text(b.get_x()+b.get_width()/2,b.get_height()+1.5,f"{r[a]['passed']}/{r[a]['n']}",ha='center',fontsize=8.5)
ax[1].set(xticks=range(4),xticklabels=['固定\n提醒','关闭\n匹配','关闭\n筛选','完整\n系统'],
 ylim=(0,100),ylabel='整题成功率（%）',title='新测试集四组对照')
ax[1].grid(axis='y',color='#e1e6ea');ax[1].set_axisbelow(True)
for ext in ['png','pdf','svg']:fig.savefig(ROOT/f'v2-results.{ext}',dpi=220)
