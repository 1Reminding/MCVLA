from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/mnt/liyang/xingqinghua/MCVLA')
OUT=ROOT/'outputs/analysis/ec_review_20261204'
R=json.loads((OUT/'analysis.json').read_text())
X=json.loads((OUT/'extra_analysis.json').read_text())
M=json.loads((OUT/'metrics.json').read_text())
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
BLUE='#2563a0'; ORANGE='#e2812b'; COLORS=['#4263a7','#67a9cf','#4f9b78','#bd6780','#d4ad43']
F=['craft3x3','craft2x2','mine','kill','smelt']; LABELS=['Craft 3x3','Craft 2x2','Mine','Combat','Smelt']
fig,axs=plt.subplots(2,3,figsize=(17,10))
ax=axs[0,0]
for name,col,key in [('e4',BLUE,'e4'),('EC',ORANGE,'ec')]:
 vals=[100*R['stage'][str(s)][key] for s in range(1,6)]
 ax.plot(range(1,5),vals[:4],marker='o',color=col,label=name,lw=2)
 ax.plot([4,5],vals[3:],marker='o',ls='--',color=col,lw=1.5)
ax.axvspan(.7,1.3,color='gray',alpha=.09)
ax.set(title='A  Paired training success by segment',xlabel='RL segment (25 updates each)',ylabel='Success (%)',xticks=range(1,6),xticklabels=['1\nNo SFT yet','2','3','4','5\n9/25 updates'],ylim=(50,80))
ax.legend(frameon=False);ax.grid(axis='y',alpha=.2)
ax.text(.02,.96,'Stage 5 is partial; primary window: stages 2–4',transform=ax.transAxes,fontsize=9,va='top')

ax=axs[0,1]
fam=R['primary_weighted']['families']
for i,f in enumerate(F):
 d=fam[f];v=100*d['delta'];lo,hi=np.array(d['ci95_task'])*100
 ax.errorbar(v,4-i,xerr=[[v-lo],[hi-v]],fmt='o',color=COLORS[i],capsize=4,lw=2)
 ax.text(hi+.4,4-i,f'{v:+.1f}',va='center',fontsize=10)
ax.axvline(0,color='gray',ls='--',lw=1)
ax.set(yticks=range(5),yticklabels=LABELS[::-1],xlabel='EC − e4 (percentage points)',title='B  Effects across task families\nWeighted overall: +4.13 pp [2.37, 5.85]',xlim=(-6,32))
ax.grid(axis='x',alpha=.2)

ax=axs[0,2]
for arm,label,col in [('e4','e4',BLUE),('ec0','EC',ORANGE)]:
 d=X['training_group_passk'][arm]
 ax.plot([1,2,4,8],[100*d[str(k)] for k in [1,2,4,8]],'o-',color=col,label=label,lw=2)
ax.set(title='C  Reliability improves more than coverage',xlabel='Rollouts sampled from each training group',ylabel='At least one success (%)',xticks=[1,2,4,8],ylim=(60,100))
ax.grid(alpha=.2);ax.legend(frameon=False)
ax.text(.03,.97,'1 rollout: 65.2% → 69.1%\n8 rollouts: 92.7% → 93.2%',transform=ax.transAxes,va='top',fontsize=10)

ax=axs[1,0]
for arm,label,col in [('e4','e4',BLUE),('ec0','EC',ORANGE)]:
 ms=M['e4'] if arm=='e4' else [v for a,rows in M.items() if a!='e4' for v in rows]
 ms=[v for v in ms if v['global_step']<=100]
 steps=np.array([v['global_step'] for v in ms]);val=np.array([v['entropy_token_mean'] for v in ms])
 ax.plot(steps,val,color=col,alpha=.16,lw=.8)
 ax.plot(steps[4:],np.convolve(val,np.ones(5)/5,'valid'),color=col,label=label,lw=2)
for v in [25,50,75]:ax.axvline(v,color='gray',alpha=.3,ls='--')
ax.set(title='D  No evidence of faster entropy collapse',xlabel='Completed RL update',ylabel='Logged token entropy',ylim=(.35,.7))
ax.grid(axis='y',alpha=.2);ax.legend(frameon=False)

ax=axs[1,1]
pool=json.loads((ROOT/'configs/atlas_meta.json').read_text())['pool_sizes']
vals=np.array([[R['sft'][str(s)]['family_shares'][f] for s in range(1,5)]+[pool[f]/sum(pool.values())] for f in F])*100
bottom=np.zeros(5)
for i,f in enumerate(F):
 ax.bar(range(5),vals[i],bottom=bottom,color=COLORS[i],label=LABELS[i],width=.65);bottom+=vals[i]
ax.set(title='E  Replay distribution shifts toward GUI',ylabel='Selected SFT rows (%)',xticks=range(5),xticklabels=['SFT1','SFT2','SFT3','SFT4','Benchmark'],ylim=(0,100))
ax.legend(frameon=False,fontsize=8,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.13))

ax=axs[1,2]
for k in range(1,5):
 d=R['sft'][str(k)];tot=d['samples'];old=sum(v for j,v in d['rows_by_generation'].items() if int(j)<k)
 ax.bar(k,old/1000,color='#9cadd0',label='Older segments' if k==1 else None,width=.6)
 ax.bar(k,(tot-old)/1000,bottom=old/1000,color=ORANGE,label='Newest segment' if k==1 else None,width=.6)
 ax.text(k,tot/1000+4,f'{tot/1000:.1f}k\n{d["tasks"]} tasks',ha='center',fontsize=9)
ax.set(title='F  Consolidation is mostly replay by stage 4',xlabel='Consolidation',ylabel='Selected action-frame samples (thousands)',xticks=range(1,5),ylim=(0,205))
ax.legend(frameon=False,loc='upper left');ax.grid(axis='y',alpha=.15)
fig.suptitle('EC interim evidence: paired training gains, limited coverage expansion',fontsize=18,y=.99)
fig.text(.5,.04,'Snapshot: Dec 4, 2026 01:24 PST | e4: 150 updates; EC: 109 updates | Primary: rounds 25–99, 600 paired groups',ha='center',fontsize=10)
fig.text(.5,.015,'95% CIs resample tasks within this training pair. Panel C uses training groups, not final-checkpoint held-out evaluation. Panel D: 5-update means.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.08,1,.95),h_pad=3.5,w_pad=3)
fig.savefig(OUT/'ec_interim_overview.png',dpi=150)
fig.savefig(OUT/'ec_interim_overview.pdf')
plt.close(fig)

fig,axs=plt.subplots(1,5,figsize=(18,5.6),sharey=True)
for ax,f,label in zip(axs,F,LABELS):
 d=X['bottleneck_rates'][f];keys=list(d['e4']['rates']);bottom=np.zeros(2)
 names={'nothing_placed':'Nothing placed','partial_grid':'Partial grid','result_not_taken':'Result not taken','never_detected_target':'Target never detected','visible_but_failed':'Visible, still failed','no_detected_damage':'No detected damage','damage_but_not_killed':'Damage, no kill','not_fully_loaded':'Not fully loaded','loaded_or_burning':'Loaded / burning'}
 success=np.array([R['behavior'][f][a]['wins']/R['behavior'][f][a]['episodes'] for a in ['e4','ec0']])*100
 ax.bar([0,1],success,color='#4f9b78',width=.65,label='Success');bottom+=success
 for j,k in enumerate(keys):
  vals=np.array([d[a]['rates'][k] for a in ['e4','ec0']])*100
  ax.bar([0,1],vals,bottom=bottom,color=['#c6cbd3','#efb46c','#b8787e'][j],width=.65,label=names[k]);bottom+=vals
 ax.set(title=f'{label}\nN = {d["e4"]["n"]} paired trials',xticks=[0,1],xticklabels=['e4','EC'],ylim=(0,100))
 ax.legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.08))
 ax.grid(axis='y',alpha=.15)
axs[0].set_ylabel('Share of all trials (%)')
fig.suptitle('Where failures remain: execution and search show different patterns',fontsize=17)
fig.text(.5,.02,'Stages 2–4. Failure stages are heuristic detections, not ground-truth causal labels. All bars use every trial as the denominator.',ha='center',fontsize=10)
fig.tight_layout(rect=(0,.08,1,.92),w_pad=2)
fig.savefig(OUT/'ec_failure_bottlenecks.png',dpi=150)
fig.savefig(OUT/'ec_failure_bottlenecks.pdf')
print(OUT/'ec_interim_overview.png')
print(OUT/'ec_failure_bottlenecks.png')
