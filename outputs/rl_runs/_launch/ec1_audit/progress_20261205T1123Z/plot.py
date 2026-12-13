from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
P=Path(__file__).parent
fig,axs=plt.subplots(1,2,figsize=(12,4.1),layout='constrained')
colors={'ec0':'#e69138','ec1':'#2079b5','e4':'#999999'}
for model in ['e4','ec0','ec1']:
 rows=list(csv.DictReader(open(P/f'{model}_updates.csv')))
 steps=np.array([int(r['step']) for r in rows]); wins=np.array([int(r['wins']) for r in rows]);valid=np.array([int(r['valid']) for r in rows]); entropy=np.array([float(r['entropy']) for r in rows])
 moving=np.array([100*wins[max(0,i-4):i+1].sum()/valid[max(0,i-4):i+1].sum() for i in range(len(rows))])
 if model!='e4':axs[0].plot(steps,100*wins/valid,color=colors[model],alpha=.22,linewidth=1,marker='.',label=None)
 axs[0].plot(steps,moving,color=colors[model],linestyle='--' if model=='e4' else '-',linewidth=2,label=model+' (5-update mean)')
 axs[1].plot(steps,entropy,color=colors[model],linestyle='--' if model=='e4' else '-',linewidth=1.7,marker='.',label=model)
axs[0].set(title='Training success: different task/reset sequences',xlabel='Completed RL updates',ylabel='Success (%)',ylim=(20,90))
axs[1].set(title='Logged token entropy (before each update)',xlabel='Completed RL updates',ylabel='Entropy',ylim=(.49,.64))
for ax in axs:
 ax.grid(alpha=.2);ax.set_xticks([1,5,10,15]);ax.legend(frameon=False,fontsize=9)
fig.suptitle('First 15 updates, BEFORE any EC consolidation\nDescriptive online data; not a paired evaluation',fontsize=12)
fig.savefig(P/'seed_progress.png',dpi=180)
fig.savefig(P/'seed_progress.pdf')
print(P/'seed_progress.png')
