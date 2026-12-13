from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

P=Path(__file__).resolve().parent
R=json.loads((P/'analysis.json').read_text())
C={'GROW':'#87918e','e4':'#3572a5','ec0':'#d85d3b'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
fig,ax=plt.subplots(2,2,figsize=(13.2,9.2),gridspec_kw={'hspace':.44,'wspace':.29})
x=np.arange(3)
for model,offset in [('GROW',-.25),('e4',0),('ec0',.25)]:
    vals=[]
    for group,fam in [('collection','mine'),('gui',None),('combat','kill')]:
        if model=='ec0':
            vals.append(100*R['full_completed_categories']['all'][fam]['statistics']['models'][model]['ASR'] if fam else np.nan)
        else:vals.append(100*R['full_base']['all']['groups'][group]['models'][model]['ASR'])
    bars=ax[0,0].bar(x+offset,vals,.23,color=C[model],label=model)
    for b,v in zip(bars,vals):
        if np.isfinite(v):ax[0,0].text(b.get_x()+b.get_width()/2,v+1.2,f'{v:.1f}',ha='center',fontsize=8)
ax[0,0].scatter(x,[59.6,68.4,49.0],marker='_',s=350,color='#111111',lw=2,label='GROW paper')
ax[0,0].text(1.25,15,'EC GUI\npending',ha='center',color=C['ec0'],fontsize=9)
ax[0,0].set(xticks=x,xticklabels=['Mining','GUI','Combat'],ylim=(0,92),ylabel='Task-record mean success (%)',title='A  Completed category scores; EC GUI is unfinished')
ax[0,0].legend(ncol=2,fontsize=9,loc='upper left');ax[0,0].grid(axis='y',alpha=.15);ax[0,0].set_axisbelow(True)
for i,(fam,label) in enumerate([('mine','Mining (153)'),('kill','Combat (49)'),('smelt','Smelting (35)')]):
    comp=R['full_completed_categories']['all'][fam]['statistics']['comparisons']['ec0_minus_e4']
    val=100*comp['ASR_difference'];lo,hi=np.array(comp['ci95'])*100
    ax[0,1].errorbar(val,i,xerr=[[val-lo],[hi-val]],fmt='o',capsize=5,ms=7,color=C['ec0'])
    ax[0,1].text(val,i+.17,f'{val:+.2f} [{lo:+.2f}, {hi:+.2f}]',ha='center',fontsize=9)
ax[0,1].axvline(0,color='#777777',ls='--',lw=1)
ax[0,1].set(yticks=range(3),yticklabels=['Mining (153)','Combat (49)','Smelting (35)'],xlabel='EC0 - e4 (percentage points), paired task 95% CI',ylim=(-.45,2.65),xlim=(-13,69),title='B  Strongest confirmed category gain: smelting')
ax[0,1].grid(axis='x',alpha=.15)
for model in ['GROW','e4','ec0']:
    rows=[r for r in map(json.loads,(P/f'{model}_snapshot.jsonl').read_text().splitlines()) if r['report_category']=='smelt']
    times=np.array([r['environment_action_steps'] for r in rows]);wins=np.array([r['success'] for r in rows]);budgets=np.arange(601)
    rates=[100*np.mean(wins & (times<=b)) for b in budgets]
    ax[1,0].step(budgets,rates,where='post',color=C[model],label=model,lw=2)
ax[1,0].set(xlabel='Environment-action budget',ylabel='Success within budget (%)',xlim=(0,600),ylim=(0,100),title='C  All 35 smelting tasks, 3 trials each')
ax[1,0].legend(loc='upper left');ax[1,0].grid(alpha=.17)
xx=np.array([0,1,2,4,5,6])
for model,offset in [('e4',-.17),('ec0',.17)]:
    vals=[]
    for fam in ['smelt','kill']:
        s=R['full_completed_categories']['all'][fam]['statistics']['models'][model]
        vals.extend([100*s['ASR'],100*s['FT_record'],100*s['all3_success_fraction']])
    bars=ax[1,1].bar(xx+offset,vals,.31,color=C[model],label=model)
    for b,v in zip(bars,vals):ax[1,1].text(b.get_x()+b.get_width()/2,v+1,f'{v:.0f}',ha='center',fontsize=8)
ax[1,1].set(xticks=xx,xticklabels=['Pass@1','Any of 3','All 3','Pass@1','Any of 3','All 3'],ylim=(0,118),ylabel='Success / task fraction (%)',title='D  Coverage and reliability change differently')
ax[1,1].text(1,106,'Smelting',ha='center');ax[1,1].text(5,106,'Combat',ha='center')
ax[1,1].legend(fontsize=9,loc='lower right');ax[1,1].grid(axis='y',alpha=.15);ax[1,1].set_axisbelow(True)
fig.suptitle('OpenHA All (798 records, excluding interact): GROW and e4 complete; EC0 running',fontsize=14,weight='bold',y=.985)
fig.text(.5,.025,'Snapshot: '+R['client_time'][:16]+' PST. Full category comparisons use the same task/seed pairs and the current shared invalid mask.\nEC0 smelting is a GUI subset (35/596 records); its +50.48pp gain contributes +2.96pp to full GUI ASR, not +50pp overall.',ha='center',fontsize=9,color='#444444')
fig.subplots_adjust(top=.91,bottom=.13)
for ext in ['png','pdf']:fig.savefig(P/f'All_progress.{ext}',dpi=180,bbox_inches='tight')
print(P/'All_progress.png')
