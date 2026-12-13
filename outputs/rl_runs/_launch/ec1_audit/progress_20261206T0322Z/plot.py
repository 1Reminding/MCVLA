"""Reproducible static research plots; reads this snapshot only."""
from pathlib import Path
import json,csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
P=Path(__file__).resolve().parent;R=json.loads((P/'comparison.json').read_text())
C={'ec0':'#3776AB','ec1':'#D35535','e4':'#718176'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','savefig.facecolor':'white'})
fig,axs=plt.subplots(2,2,figsize=(14,9.5),gridspec_kw={'wspace':.23,'hspace':.45})
for arm in ['e4','ec0','ec1']:
 rows=list(csv.DictReader((P/f'{arm}_updates.csv').open()));x=np.array([int(r['update']) for r in rows]);w=np.array([float(r['wins']) for r in rows]);n=np.array([float(r['episodes']) for r in rows]);e=np.array([float(r['entropy']) for r in rows])
 sr=np.array([w[max(0,i-4):i+1].sum()/n[max(0,i-4):i+1].sum() for i in range(len(x))]);ent=np.array([e[max(0,i-4):i+1].mean() for i in range(len(x))])
 axs[0,0].plot(x,100*sr,color=C[arm],lw=1.8,label=arm+(' (sequence 1)' if arm=='ec1' else ' (sequence 0)'))
 axs[0,1].plot(x,ent,color=C[arm],lw=1.8,label=arm)
for ax in axs[0]:
 for step in [25,50,75]:ax.axvline(step+.5,color='#888888',ls='--',lw=.8,alpha=.6)
 ax.set_xlim(1,100);ax.set_xlabel('Completed RL update');ax.grid(alpha=.17);ax.legend(loc='lower right',fontsize=9)
axs[0,0].set(title='A  Training success: similar trajectories across EC seeds',ylabel='Success rate (%)',ylim=(35,90))
axs[0,1].set(title='B  Logged entropy: gradual decline, no collapse',ylabel='Token-mean entropy',ylim=(.45,.62))
labels=['initial']+[v for k in range(1,5) for v in [f'pre{k}',f'post{k}']];ax=axs[1,0]
vals={a:[next(r['wins'] for r in R['diagnostics'] if r['arm']==a and r['label']==l) for l in labels] for a in ['ec0','ec1']}
for arm in ['ec0','ec1']:
 ax.plot(range(9),vals[arm],'o-',lw=1.8,ms=5,color=C[arm],label=arm)
 other='ec0' if arm=='ec1' else 'ec1'
 for i,y in enumerate(vals[arm]):
  if y==vals[other][i]:
   if arm=='ec1':ax.annotate(str(y),(i,y),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9,color='#222222')
  else:ax.annotate(str(y),(i,y),xytext=(0,9 if y>vals[other][i] else -15),textcoords='offset points',ha='center',fontsize=9,color=C[arm])
e4=[r for r in R['diagnostics'] if r['arm']=='e4'];ax.plot([0,1,3,5,7],[r['wins'] for r in e4],'s--',color=C['e4'],lw=1.3,ms=4,label='e4')
ax.set_xticks(range(9),['Start','25 pre','25 post','50 pre','50 post','75 pre','75 post','100 pre','100 post'],rotation=25,ha='right',fontsize=9)
ax.set(title='C  Fixed 64-episode health checks: recovery after SFT 2',ylabel='Successful episodes / 64',ylim=(25,52));ax.grid(axis='y',alpha=.17);ax.legend(loc='lower right',fontsize=9)
ax.annotate('SFT 2: -8',xy=(3.55,40.6),xytext=(2.2,50),fontsize=9,color=C['ec1'],arrowprops=dict(arrowstyle='->',color=C['ec1']))
ax=axs[1,1];xx=[25,50,75,100]
for arm in ['ec0','ec1']:
 ss=[r for r in R['sft'] if r['arm']==arm];ax.plot(xx,[r['tasks'] for r in ss],'o-',color=C[arm],lw=2,label=f'{arm}: tasks with SFT data')
seen=[next(r['tasks'] for r in R['coverage'] if r['arm']=='ec1' and r['through_update']==x) for x in xx]
ax.plot(xx,seen,'s--',color='#777777',label='ec1: tasks attempted',lw=1.5)
ax.axhline(506,color='#777777',lw=.8,ls=':');ax.annotate('506 tasks attempted\n459 with successful data',xy=(100,459),xytext=(57,270),fontsize=10,arrowprops=dict(arrowstyle='->',color=C['ec1']))
ax.set(title='D  Success coverage: most tasks have entered consolidation',ylabel='Unique training tasks',xlabel='Completed RL update',xticks=xx,ylim=(130,530),xlim=(20,105));ax.grid(alpha=.17);ax.legend(loc='upper left',fontsize=9)
fig.suptitle('EC1 through update 100 / 150  |  Four consolidations completed',fontsize=16,weight='bold',y=.985)
fig.text(.5,.035,'Training / entropy: trailing 5-update means. Different training sequences: descriptive, not a paired method comparison.\nHealth checks: 32 training tasks x 2 episodes; no smelting or unseen tasks. Error groups excluded. Formal EC1 evaluation is pending.',ha='center',fontsize=10,color='#444444')
fig.subplots_adjust(top=.91,bottom=.14)
for ext in ['png','pdf']:fig.savefig(P/f'ec1_progress.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
# Category-specific training curves retain denominators in the exported CSV.
fig,axs=plt.subplots(1,5,figsize=(16,3.7),sharey=True)
for ax,fam,title in zip(axs,['craft3x3','craft2x2','mine','kill','smelt'],['Craft 3x3','Craft 2x2','Mining','Combat','Smelting']):
 for arm in ['e4','ec0','ec1']:
  rr=[r for r in R['training_families'] if r['arm']==arm and r['family']==fam];ax.plot([1,2,3,4],[100*r['sr'] for r in rr],'o-',color=C[arm],lw=1.6,label=arm)
 ax.set(title=title,xlabel='RL segment',xticks=[1,2,3,4],ylim=(25,90));ax.grid(alpha=.2)
axs[0].set_ylabel('Training episode success (%)');axs[-1].legend(fontsize=9)
fig.suptitle('Training family trajectories: task identities and counts change between segments',fontsize=13)
fig.text(.5,.01,'Different sequence for EC1; within-family task mix is uncontrolled. These curves do not establish generalization or a causal treatment effect.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.05,1,.95));fig.savefig(P/'training_families.png',dpi=180,bbox_inches='tight');plt.close(fig)
print(str(P/'ec1_progress.png'))
