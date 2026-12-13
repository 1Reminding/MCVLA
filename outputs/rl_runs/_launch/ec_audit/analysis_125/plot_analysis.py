"""Figures for the fixed 125-update descriptive analysis, using CPU only."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT=Path(__file__).resolve().parent
s=json.loads((OUT/'analysis.json').read_text())
fig,axs=plt.subplots(2,2,figsize=(14,11))
blue,gray,purple='#2563eb','#64748b','#9333ea'
ax=axs[0,0]
labels=['Episode success','Any success in group','All 8 succeed']
aa=[s['overall']['e4_rate'],s['global_groups']['e4']['coverage'],s['global_groups']['e4']['full_success']]
bb=[s['overall']['ec_rate'],s['global_groups']['ec0']['coverage'],s['global_groups']['ec0']['full_success']]
x=np.arange(3)
for offset,ys,col,label in [(-.19,aa,gray,'e4'),(.19,bb,blue,'EC')]:
    bars=ax.bar(x+offset,ys,.36,color=col,label=label)
    ax.bar_label(bars,labels=[f'{v:.1%}' for v in ys],padding=3,fontsize=10)
ax.set(xticks=x,xticklabels=labels,ylim=(0,1.07),title='More reliable successes; little coverage change')
ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(loc='upper right',fontsize=9)
ax.text(.01,-.22,'7992 paired training slots; 999 groups of 8.\nThese are evolving policies, not final-model pass@k.',transform=ax.transAxes,fontsize=9,color=gray)

ax=axs[0,1]
families=['mine','craft2x2','craft3x3','kill','smelt']
mat=np.array([[r['family'][f]['delta_pp'] for r in s['segments']] for f in families])
im=ax.imshow(mat,cmap='RdBu',vmin=-40,vmax=40,aspect='auto')
for (i,j),v in np.ndenumerate(mat):ax.text(j,i,f'{v:+.1f}',ha='center',va='center',color='white' if abs(v)>27 else '#172033')
ax.set(xticks=range(5),xticklabels=['1–25','26–50','51–75','76–100','101–125'],
       yticks=range(5),yticklabels=['Gather','Craft 2x2','Craft 3x3','Combat','Smelt'],xlabel='RL updates',
       title='EC − e4 training success (percentage points)')
fig.colorbar(im,ax=ax,fraction=.04,pad=.03,label='Percentage points')
ax.text(.01,-.28,'Smelt: only 18 tasks / 280 episodes across all five segments.\nFirst segment precedes any consolidation: stochastic baseline difference.',transform=ax.transAxes,fontsize=9,color=gray)

ax=axs[1,0]
xp=[0];yp=[s['validation_initial']['after_wins']]
ea=[s['validation_initial']['before_wins']]
for k,r in enumerate(s['validation'],1):
    xp.append(k*25);yp.append(r['ec_vs_e4_pre_sft']['after_wins']);ea.append(r['ec_vs_e4_pre_sft']['before_wins'])
    if 'sft_pre_post' in r:
        xp.append(k*25);yp.append(r['sft_pre_post']['after_wins'])
        ax.scatter([k*25],[r['sft_pre_post']['after_wins']],marker='^',c=purple,s=55,zorder=5)
ax.plot(xp,yp,'-o',c=blue,label='EC (triangles: post-SFT)')
ax.plot(np.arange(6)*25,ea,'--o',c=gray,label='e4')
for x,y in zip(xp,yp):ax.annotate(str(int(y)),(x,y),xytext=(4,6),textcoords='offset points',fontsize=9)
ax.set(xlim=(-4,133),ylim=(25,50),xlabel='Completed RL updates',ylabel='Wins / 64',
       title='Diagnostic gains are not retained monotonically')
ax.legend(fontsize=9,loc='lower right');ax.grid(alpha=.15)
ax.text(.01,-.28,'32 training-pool tasks; no smelting, only 2 combat tasks.\nAt update 125: EC − e4 = 0 pp; task-cluster CI [−9.4, +10.9].',transform=ax.transAxes,fontsize=9,color=gray)

ax=axs[1,1]
x=np.arange(1,6)
new=np.array([r['new_rows'] for r in s['sft']])/1000
old=np.array([r['rows_already_used_earlier'] for r in s['sft']])/1000
ax.bar(x,old,color='#c4b5fd',label='Rows used in an earlier SFT')
ax.bar(x,new,bottom=old,color=purple,label='New selected rows')
ax.set(xlabel='Consolidation dataset (5 currently in training)',ylabel='Selected action rows (thousands)',
       xticks=x,ylim=(0,235),title='Later SFT mostly reuses covered experience')
for xx,r in zip(x,s['sft']):ax.text(xx,r['rows']/1000+4,f"{r['tasks']} tasks",ha='center',fontsize=9)
ax.legend(loc='upper left',fontsize=8)
ax.text(.01,-.28,'Dataset 5: 73.6% reused rows; only 2 newly covered tasks.\nPrepared datasets are cumulative; row counts are not new interactions.',transform=ax.transAxes,fontsize=9,color=gray)

fig.suptitle('EC interim analysis at 125 / 150 updates — final unseen evaluation pending',fontsize=15,fontweight='bold')
fig.tight_layout(rect=(0,.04,1,.96),h_pad=6,w_pad=3)
for ext in ['png','pdf']:fig.savefig(OUT/f'mechanism_snapshot.{ext}',dpi=170,bbox_inches='tight')
print(str(OUT/'mechanism_snapshot.png'))
