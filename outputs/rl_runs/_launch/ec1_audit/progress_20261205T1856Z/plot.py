"""Static plots from this completed CPU snapshot only."""
from pathlib import Path
import json,csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
P=Path(__file__).resolve().parent
R=json.loads((P/'comparison.json').read_text())
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','savefig.facecolor':'white'})
C={'ec0':'#3776AB','ec1':'#D35535','e4':'#718176'}
fig,axs=plt.subplots(2,2,figsize=(13.5,9.0),gridspec_kw={'hspace':.4,'wspace':.23})
for arm in ['e4','ec0','ec1']:
 d=list(csv.DictReader((P/f'{arm}_updates.csv').open()));x=np.array([int(r['step']) for r in d]);wins=np.array([float(r['wins']) for r in d]);valid=np.array([float(r['valid']) for r in d]);ent=np.array([float(r['entropy']) for r in d])
 y=np.array([wins[max(0,i-4):i+1].sum()/valid[max(0,i-4):i+1].sum() for i in range(len(x))]);e=np.array([ent[max(0,i-4):i+1].mean() for i in range(len(x))])
 label=arm+(' (schedule 1)' if arm=='ec1' else ' (schedule 0)')
 axs[0,0].plot(x,100*y,color=C[arm],lw=2,label=label);axs[0,1].plot(x,e,color=C[arm],lw=2,label=arm)
for ax in axs[0,:]:
 for n in [25,50]:ax.axvline(n+.5,ls='--',lw=1,color='#888888',alpha=.6)
 ax.set_xlabel('Completed RL update');ax.set_xlim(1,R['through_update']);ax.grid(alpha=.16);ax.legend(loc='lower right',fontsize=9)
axs[0,0].set_title('A  Online training success (5-update moving mean)',loc='left',pad=12);axs[0,0].set_ylabel('Success rate (%)');axs[0,0].set_ylim(35,85)
axs[0,1].set_title('B  Logged entropy (5-update moving mean)',loc='left',pad=12);axs[0,1].set_ylabel('Token-mean entropy');axs[0,1].set_ylim(.48,.62)
axs[0,1].text(.02,.06,'First-five guard: mean < 0.30\nAll three EC1 stages passed',transform=axs[0,1].transAxes,fontsize=9,bbox=dict(boxstyle='round,pad=.4',facecolor='white',edgecolor='#dddddd'))
points=['initial','before_sft1','after_sft1','before_sft2','after_sft2'];ax=axs[1,0]
for arm in ['ec0','ec1']:
 y=[next(v['wins'] for v in R['diagnostic_points'] if v['arm']==arm and v['point']==p) for p in points]
 ax.plot(range(5),y,'o-',lw=2,ms=6,color=C[arm],label=arm)
 for i,n in enumerate(y):ax.annotate(str(n),(i,n),xytext=(0,8 if n > next(v['wins'] for v in R['diagnostic_points'] if v['arm']==('ec0' if arm=='ec1' else 'ec1') and v['point']==points[i]) else -16),textcoords='offset points',ha='center',fontsize=10,color=C[arm])
e4=[v for v in R['diagnostic_points'] if v['arm']=='e4'];ax.plot([0,1,3],[v['wins'] for v in e4],'s--',lw=1.5,color=C['e4'],label='e4')
ax.set_xticks(range(5),['Initial','25: before','25: after','50: before','50: after']);ax.set_ylim(25,50);ax.set_ylabel('Successful episodes / 64');ax.set_title('C  Fixed health diagnostic: one adverse SFT update',loc='left',pad=12);ax.grid(axis='y',alpha=.16);ax.legend(loc='upper left',fontsize=9)
ax.annotate('-8 wins; warning 1 of 2',(3.55,41),xytext=(1.65,48),color=C['ec1'],fontsize=10,arrowprops=dict(arrowstyle='->',color=C['ec1']))
ax=axs[1,1];fam=['craft3x3','craft2x2','mine','kill'];rr=[next(v for v in R['category_diagnostics'] if v['arm']=='ec1' and v['consolidation']==2 and v['family']==f) for f in fam];x=np.arange(4)
for off,key,label,color in [(-.18,'before','Before SFT 2','#DFB5A8'),(.18,'after','After SFT 2',C['ec1'])]:
 vals=[100*r[key]/r['episodes'] for r in rr];bars=ax.bar(x+off,vals,.34,color=color,label=label)
 for b,r in zip(bars,rr):ax.text(b.get_x()+b.get_width()/2,b.get_height()+1.5,f"{r[key]}/{r['episodes']}",ha='center',fontsize=9)
ax.set_xticks(x,['Craft 3x3','Craft 2x2','Mining','Combat']);ax.set_ylim(0,106);ax.set_ylabel('Diagnostic success rate (%)');ax.set_title('D  EC1 second consolidation: GUI accounts for loss',loc='left',pad=12);ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True);ax.legend(loc='upper right',fontsize=9)
fig.suptitle('EC1 progress through update 58 / 150  |  Two consolidations completed',fontsize=16,weight='bold',y=.99)
fig.text(.5,.035,'Training curves use different task/reset sequences and are descriptive, not paired evaluation. Dashed vertical lines: EC SFT.\nHealth diagnostic: 32 training tasks x 2 episodes, including ZERO smelting tasks. Entropy is a logger diagnostic, not the optimized regularizer.',ha='center',va='center',fontsize=10,color='#444444')
fig.subplots_adjust(top=.91,bottom=.13)
for ext in ['png','pdf']:fig.savefig(P/f'ec1_progress.{ext}',dpi=190,bbox_inches='tight')
print(str(P/'ec1_progress.png'))
