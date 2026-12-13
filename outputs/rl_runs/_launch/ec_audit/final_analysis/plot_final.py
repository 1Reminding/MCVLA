"""Publication-exportable CPU plots for completed phase-1 results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT=Path(__file__).resolve().parent
s=json.loads((OUT/'analysis.json').read_text())
official=s['official'];blue='#2563eb';gray='#64748b';purple='#9333ea'
fig,axs=plt.subplots(2,2,figsize=(14,10))
ax=axs[0,0]
x=np.arange(2)
for dx,arm,label,col in [(-.18,'e4','e4',gray),(.18,'ec0','EC',blue)]:
    vals=[official['scores'][arm][split]['weighted_pass1'] for split in ['unseen','trained']]
    bars=ax.bar(x+dx,vals,.34,color=col,label=label)
    ax.bar_label(bars,labels=[f'{v:.2%}' for v in vals],padding=4,fontsize=11)
for i,split in enumerate(['unseen','trained']):
    r=s['evaluation'][split];lo,hi=r['ci95_pp']
    ax.text(i,.88,f"+{r['weighted_delta_pp']:.2f} pp\n95% CI [{lo:.2f}, {hi:.2f}]",ha='center',fontsize=11,color=blue)
ax.set(xticks=x,xticklabels=['Unseen: 137 tasks','Trained split: 138 tasks'],ylim=(0,1),ylabel='Weighted pass@1',title='Primary result: first-stage gate passed')
ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(loc='upper center',ncol=2,fontsize=9)

ax=axs[0,1]
fam=['craft3x3','craft2x2','smelt','kill','mine']
y=np.arange(5)
vals=[s['evaluation']['unseen']['family'][f]['contribution_to_weighted_pp'] for f in fam]
bars=ax.barh(y,vals,color=[blue,blue,purple,gray,gray])
ax.bar_label(bars,labels=[f'+{v:.2f} pp' for v in vals],padding=4,fontsize=11)
ax.set(yticks=y,yticklabels=['Craft 3x3','Craft 2x2','Smelt','Combat','Gather'],xlim=(0,3.5),
       xlabel='Contribution to overall unseen gain (pp)',title='Crafting contributes more total gain than smelting')
ax.invert_yaxis()
ax.text(.98,.04,'Exclude smelting and renormalize:\n+5.61 pp [2.58, 8.75]',transform=ax.transAxes,ha='right',fontsize=10,color=blue)

ax=axs[1,0]
ks=[1,2,4,8]
for split,style in [('unseen','-'),('trained','--')]:
    for arm,col,label in [('e4',gray,'e4'),('ec',blue,'EC')]:
        ys=[s['evaluation'][split]['weighted_passk'][arm][str(k)] for k in ks]
        ax.plot(ks,ys,style+'o',color=col,label=f'{label}, {split}',lw=2)
ax.set(xticks=ks,ylim=(.6,.96),xlabel='k',ylabel='Weighted pass@k',title='Reliability improves; some unseen coverage expands')
ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(fontsize=9,loc='lower right');ax.grid(alpha=.15)
ax.text(.01,-.24,'k=2,4 estimated by subsampling the same 8 trials.\nUnseen coverage: +9 tasks (5 smelting, 4 combat), no losses.',transform=ax.transAxes,fontsize=9,color=gray)

ax=axs[1,1]
xp=[0];yp=[29];ea=[31]
for r in s['diagnostic']:
    k=r['stage'];xp.extend([k*25,k*25]);yp.extend([r['pre_sft'],r['post_sft']]);ea.append(r['e4_same_step'])
    ax.scatter([k*25],[r['post_sft']],marker='^',c=purple,s=50,zorder=5)
ax.plot(xp,yp,'-o',color=blue,label='EC (triangles: after SFT)',lw=2)
ax.plot(np.arange(7)*25,ea,'--o',color=gray,label='e4',lw=2)
ax.annotate('47/64',(150,47),xytext=(-4,7),textcoords='offset points',ha='right',color=blue)
ax.annotate('39/64',(150,39),xytext=(-4,-14),textcoords='offset points',ha='right',color=gray)
ax.set(xlim=(-4,155),ylim=(25,51),xlabel='Completed RL updates',ylabel='Wins / 64',title='Final consolidation: 45 → 47; no health stop')
ax.grid(alpha=.15);ax.legend(fontsize=9,loc='lower right')
ax.text(.01,-.24,'Fixed diagnostic set: 32 training-pool tasks; no smelting.\nCheckpoint fixed in advance; no selection using intermediate peaks.',transform=ax.transAxes,fontsize=9,color=gray)

fig.suptitle('EC phase 1 complete | 9600 scheduled training episodes per arm | paired final evaluation',fontsize=15,fontweight='bold')
fig.tight_layout(rect=(0,.04,1,.95),h_pad=4,w_pad=3)
for ext in ['png','pdf']:fig.savefig(OUT/f'final_results.{ext}',dpi=170,bbox_inches='tight')
print(str(OUT/'final_results.png'))
