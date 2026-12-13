from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
P=Path(__file__).resolve().parent;M=json.loads((P/'paper_metrics.json').read_text());R=json.loads((P.parent/'analyze_ec1_vs_e4.json').read_text());O=json.loads((P.parent.parent/'ec_audit/final_analysis/analysis.json').read_text())['official'];C={'e4':'#718176','ec0':'#3776AB','ec1':'#D35535'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','savefig.facecolor':'white'})
fig,axs=plt.subplots(2,2,figsize=(13,8.8),gridspec_kw={'wspace':.28,'hspace':.43})
ax=axs[0,0];x=np.arange(2)
for a,off in [('e4',-.25),('ec0',0),('ec1',.25)]:
 y=[100*M['models'][a][s]['benchmark_weighted']['ASR'] for s in ['unseen','trained']];bb=ax.bar(x+off,y,.23,label=a,color=C[a])
 for b,v in zip(bb,y):ax.text(b.get_x()+b.get_width()/2,v+1.3,f'{v:.2f}',ha='center',fontsize=9)
ax.set(xticks=x,xticklabels=['Unseen (137 tasks)','Trained (138 tasks)'],ylabel='Benchmark-weighted success (%)',ylim=(0,100),title='A  Final development scores');ax.legend(loc='upper left',ncol=3,fontsize=9);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
ax=axs[0,1]
for i,a in enumerate(['ec0','ec1']):
 comp=M['comparisons'][a]['unseen'];diff=100*(M['models'][a]['unseen']['benchmark_weighted']['ASR']-M['models']['e4']['unseen']['benchmark_weighted']['ASR']);lo,hi=np.array(comp['weighted_ci95'])*100
 ax.errorbar(diff,i,xerr=[[diff-lo],[hi-diff]],fmt='o',color=C[a],capsize=5,ms=8,lw=2);ax.text(diff,i+.12,f'+{diff:.2f}',ha='center',color=C[a],fontsize=10)
ax.axvline(0,color='#999999',lw=1);ax.axvline(3,color='#555555',lw=1,ls='--');ax.text(3.15,.52,'Continuation threshold: +3pp',fontsize=9,color='#555555');ax.set(yticks=[0,1],yticklabels=['ec0 - e4','ec1 - e4'],xlabel='Unseen gain (percentage points), paired task 95% CI',title='B  EC1 passes the predeclared continuation gate',ylim=(-.35,1.45),xlim=(-.5,14));ax.grid(axis='x',alpha=.15)
ax=axs[1,0];fams=['mine','craft3x3','craft2x2','kill','smelt'];labels=['Mining','Craft 3x3','Craft 2x2','Combat','Smelting'];x=np.arange(5)
for a,off in [('e4',-.25),('ec0',0),('ec1',.25)]:
 if a=='ec1':y=[100*R['ec1']['unseen_vs_e4']['families'][f]['b'] for f in fams]
 else:y=[100*O['scores'][a]['unseen']['families'][f]['pass1'] for f in fams]
 ax.bar(x+off,y,.23,color=C[a],label=a)
ax.set(xticks=x,xticklabels=labels,ylim=(0,100),ylabel='Unseen task success (%)',title='C  Gains recur across GUI categories');ax.tick_params(axis='x',rotation=15);ax.legend(fontsize=9);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
ax=axs[1,1]
for a in ['e4','ec0','ec1']:
 p=M['models'][a]['unseen']['benchmark_weighted']['pass_at_k'];y=[100*p[str(k)]['value'] for k in range(1,9)];ax.plot(range(1,9),y,'o-',lw=1.8,ms=4,color=C[a],label=a)
ax.set(xlabel='Number of trials k',ylabel='Weighted pass@k (%)',xticks=range(1,9),ylim=(60,100),title='D  Largest gains are in single-trial reliability');ax.legend(fontsize=9);ax.grid(alpha=.15)
fig.suptitle('EC1 complete and gate passed  |  Official All evaluation now launched',fontsize=15,weight='bold',y=.985)
fig.text(.5,.025,'Development suite: 137 unseen + 138 trained tasks, 8 trials each. Zero invalid pairs. All figures use the predeclared final post-SFT weights.\nThe matched sequence-1 baseline e4b remains in the approved queue; this is the continuation decision, not the final two-seed comparison.',ha='center',fontsize=9,color='#444444');fig.subplots_adjust(top=.91,bottom=.13)
for ext in ['png','pdf']:fig.savefig(P/f'final_results.{ext}',dpi=180,bbox_inches='tight')
print(str(P/'final_results.png'))
