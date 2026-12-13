from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

P=Path(__file__).resolve().parent
D=json.loads((P/'analysis.json').read_text());M=json.loads((P/'development_metrics.json').read_text())
R=json.loads((P/'paired_two_sequence.json').read_text())
C={'e4':'#506c9c','ec0':'#d28b23','e4b':'#c34270','ec1':'#12877d'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':12,'axes.titleweight':'bold',
 'axes.labelsize':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b7c0ca',
 'text.color':'#223143','axes.labelcolor':'#223143','xtick.color':'#46566b','ytick.color':'#46566b',
 'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42})
def grid(ax,axis='y'):ax.grid(axis=axis,color='#e7ebef',lw=.7);ax.set_axisbelow(True)
def save(fig,name):
    fig.savefig(P/f'{name}.png',dpi=165);fig.savefig(P/f'{name}.pdf');plt.close(fig)
def rolling(values,n=10):return [np.mean(values[max(0,i-n+1):i+1]) for i in range(len(values))]
def panel_figure(title,subtitle):
    fig,axs=plt.subplots(2,2,figsize=(14.4,10.3))
    fig.subplots_adjust(left=.085,right=.975,top=.85,bottom=.13,hspace=.49,wspace=.29)
    fig.suptitle(title,x=.085,y=.975,ha='left',fontsize=20,weight='bold')
    fig.text(.085,.932,subtitle,fontsize=11)
    return fig,axs

fig,axs=panel_figure('Development evaluation: two-run replication passes',
 '137 unseen + 138 trained tasks, 8 trials each. Benchmark family weighting; this is not OpenHA All.')
fig.text(.085,.901,'e4b development complete. e4bF development has resumed; its partial results are not ranked.',fontsize=10,color='#59697c')
ax=axs[0,0];width=.18;xx=np.arange(2)
for i,m in enumerate(['e4','ec0','e4b','ec1']):
    vals=[100*M['models'][m][s]['benchmark_weighted']['ASR'] for s in ['unseen','trained']]
    bars=ax.bar(xx+(i-1.5)*width,vals,width,color=C[m],label=m)
    ax.bar_label(bars,fmt='%.2f',fontsize=9,padding=4)
ax.set_ylim(0,100);ax.set_xticks(xx,['RL-unseen: 137 tasks','RL-trained: 138 tasks'])
ax.set_ylabel('Weighted success rate (%)');ax.set_title('A   EC improves both training sequences',loc='left',pad=14);grid(ax)
ax.legend(ncol=4,frameon=False,fontsize=10,loc='upper left')

ax=axs[0,1]
for m in ['e4','e4b','ec0','ec1']:
    ax.plot(range(601),100*np.array(D['development_budget_curves'][m]['unseen']),label=m,color=C[m],lw=2)
ax.set_xlim(0,600);ax.set_ylim(0,85);ax.set_xticks(range(0,601,100));grid(ax)
ax.set_xlabel('Environment action budget');ax.set_ylabel('Weighted success within budget (%)')
ax.set_title('B   Unseen-task budget curves',loc='left',pad=14);ax.legend(ncol=2,frameon=False,loc='lower right',fontsize=10)

ax=axs[1,0];fams=['craft3x3','craft2x2','mine','kill','smelt'];labels=['Craft 3×3','Craft 2×2','Collection','Combat','Smelt']
for offset,key,label,color in [(-.13,'ec0_minus_e4','ec0 − e4',C['ec0']),(.13,'ec1_minus_e4b','ec1 − e4b',C['ec1'])]:
    rr=D['development_comparisons'][key]['unseen']['families']
    for i,f in enumerate(fams):
        v=rr[f];point=100*(v['b']-v['a']);lo,hi=100*np.array(v['ci95'])
        ax.errorbar(point,i+offset,xerr=[[point-lo],[hi-point]],fmt='o',color=color,capsize=3,ms=5,lw=1.5,label=label if i==0 else None)
ax.axvline(0,ls='--',lw=1,color='#8894a2');ax.set_yticks(range(5),labels);ax.set_ylim(4.6,-.7)
ax.set_xlim(-7,63);grid(ax,'x');ax.set_xlabel('Unseen-task gain (percentage points; 95% interval)')
ax.set_title('C   Family gains reproduce, especially in GUI',loc='left',pad=14)
ax.legend(frameon=False,loc='upper right',fontsize=9)

ax=axs[1,1]
for j,(split,color,label) in enumerate([('unseen',C['ec1'],'Unseen'),('trained',C['e4'],'Trained')]):
    for i,key in enumerate(['ec0_minus_e4','ec1_minus_e4b','mean']):
        v=R[split]['mean'] if key=='mean' else D['development_comparisons'][key][split]
        point=100*(v['weighted'][1]-v['weighted'][0]);lo,hi=100*np.array(v['weighted_ci95'])
        ax.errorbar(point,i+(j-.5)*.20,xerr=[[point-lo],[hi-point]],fmt='o',capsize=4,color=color,lw=2,ms=6,label=label if i==0 else None)
        ax.text(13.6,i+(j-.5)*.20,f'{point:+.2f}',ha='right',va='center',fontsize=9,color=color)
ax.axvline(0,color='#9aa4b0',lw=.8);ax.axvline(3,color='#9aa4b0',ls='--',lw=1)
ax.set_xlim(0,14);ax.set_ylim(2.7,-.6);ax.set_yticks([0,1,2],['Sequence 0','Sequence 1','Two-run mean'])
ax.set_xlabel('Paired gain (percentage points; 95% interval)');grid(ax,'x')
ax.set_title('D   Mean unseen gain: +7.55 [5.08, 10.09]',loc='left',pad=14)
ax.legend(frameon=False,ncol=2,loc='lower right',fontsize=9)
fig.text(.085,.058,'Preset gate: mean unseen improvement ≥ 3 pp and paired task-cluster interval above zero. All four scored cohorts are complete; no invalid pairs.',fontsize=9,color='#59697c')
fig.text(.085,.033,'Intervals use 10,000 task-cluster resamples; family comparisons are unadjusted. They quantify task uncertainty, not training-run variance.',fontsize=9,color='#59697c')
save(fig,'development_results')

fig,axs=panel_figure('RL150 completed: training curves and final diagnostics',
 'e4/e4b: continuous RL. ec0/ec1: periodic consolidation. e4bF: one final SFT on e4b success trajectories.')
fig.text(.085,.901,'All four RL curves are complete. Training-aggregate comparisons exclude updates 1–25, before the first consolidation.',fontsize=10,color='#59697c')
for ax,key,label,title,limits in [(axs[0,0],'train_success_exact','Training success (%)','A   Success, trailing 10 updates',(0,100)),
                                 (axs[0,1],'entropy_token_mean','Legacy token-mean entropy','B   Entropy, trailing 10 updates',(.37,.64))]:
    for m in ['e4','ec0','ec1','e4b']:
        rr=D['training_history'][m];yy=np.array(rolling([r[key] for r in rr]))
        if key=='train_success_exact':yy*=100
        ax.plot([r['global_step'] for r in rr],yy,color=C[m],label=m,lw=2.1 if m=='e4b' else 1.6)
    ax.set_xlim(0,152);ax.set_ylim(*limits);ax.set_xticks(range(0,151,25));grid(ax)
    ax.set_xlabel('RL update');ax.set_ylabel(label);ax.set_title(title,loc='left',pad=14)
    ax.legend(ncol=4,frameon=False,loc='lower right' if key=='train_success_exact' else 'upper right',fontsize=9,handlelength=1.5,columnspacing=1)
ax=axs[1,0];xx=np.arange(6);width=.34
for i,(m,color,label) in enumerate([('ec0',C['ec0'],'ec0 − e4'),('ec1',C['ec1'],'ec1 − e4b')]):
    rr=[r for r in D['training_paired_windows'] if r['method']==m];vals=[100*r['difference'] for r in rr]
    bars=ax.bar(xx+(i-.5)*width,vals,width,color=color,label=label)
    bars[0].set_alpha(.4);bars[0].set_hatch('//');ax.bar_label(bars,fmt='%+.1f',padding=3,fontsize=9)
ax.axhline(0,color='#8994a2',lw=.8);ax.set_xticks(xx,['1–25*','26–50','51–75','76–100','101–125','126–150'],fontsize=9)
ax.set_ylim(-4,11);grid(ax);ax.set_xlabel('Paired update windows; * excluded from aggregate')
ax.set_ylabel('Training gain (percentage points)');ax.set_title('C   Gains become larger in later windows',loc='left',pad=14)
ax.legend(frameon=False,ncol=2,loc='upper left',fontsize=10)
ax=axs[1,1]
for m in ['e4','ec0','ec1','e4b']:
    rr=D['diagnostic_validation'][m]
    ax.plot([r['update'] for r in rr],[100*r['ASR'] for r in rr],'-o',color=C[m],label=m,lw=1.7,ms=3)
before=D['diagnostic_validation']['e4b'][-1]['ASR'];after=D['diagnostic_validation']['e4bF'][0]['ASR']
ax.plot([150,150],[before*100,after*100],color=C['e4b'],lw=2.5)
ax.scatter([150],[after*100],marker='*',s=130,color=C['e4b'],zorder=10,label='e4bF')
ax.annotate('e4bF: 41/64',(150,after*100),xytext=(-90,-12),textcoords='offset points',color=C['e4b'],fontsize=9)
ax.set_xlim(-3,154);ax.set_ylim(40,85);ax.set_xticks(range(0,151,25));grid(ax)
ax.set_xlabel('RL update; vertical EC pairs bracket SFT');ax.set_ylabel('Diagnostic success (%)')
ax.set_title('D   Final SFT diagnostic: 40/64 → 41/64',loc='left',pad=14)
ax.legend(ncol=5,frameon=False,loc='lower right',fontsize=8,handlelength=1.2,columnspacing=.8)
fig.text(.085,.058,'Training is on-policy and uses common valid groups for paired comparisons. Token entropy is a diagnostic, not the optimized trajectory-weighted entropy.',fontsize=9,color='#59697c')
fig.text(.085,.033,'The 64-slot check contains no smelting tasks and is not a development or All evaluation. e4bF’s +1/64 is inconclusive; formal evaluation is running.',fontsize=9,color='#59697c')
save(fig,'training_complete')

fig,axs=plt.subplots(1,2,figsize=(13.4,4.7));fig.subplots_adjust(left=.075,right=.97,top=.74,bottom=.2,wspace=.25)
fig.suptitle('e4bF terminal SFT completed',x=.075,y=.965,ha='left',fontsize=20,weight='bold')
fig.text(.075,.875,'213,194 samples / 463 tasks / 3,331 optimizer steps / 1 epoch / zero truncated samples',fontsize=11)
rr=D['e4bF_sft_curve'];xs=[r['step'] for r in rr];ys=[r['loss'] for r in rr]
axs[0].plot(xs,ys,color=C['e4b'],alpha=.25,lw=.7);axs[0].plot(xs,rolling(ys,10),color=C['e4b'],lw=2)
axs[0].set(xlabel='Optimizer step',ylabel='Training cross-entropy loss',ylim=(.46,.55),title='Loss stays near 0.50; no divergence')
axs[1].plot(xs,[r['grad_norm'] for r in rr],color=C['e4'],lw=1.1)
axs[1].set(xlabel='Optimizer step',ylabel='Gradient norm',title='Logged gradients remain finite')
for ax in axs:grid(ax);ax.set_xlim(0,3331)
fig.text(.075,.055,'Mean training loss: 0.5042. A stable SFT loss does not establish task performance; the final model is fixed and awaits its full evaluation.',fontsize=9,color='#59697c')
save(fig,'e4bF_sft')
print('Saved development_results, training_complete, e4bF_sft (PNG/PDF).')
