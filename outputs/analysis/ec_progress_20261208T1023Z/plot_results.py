"""Render reproducible, static figures from the frozen CPU analysis snapshot."""
from pathlib import Path
from datetime import datetime
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parent
D = json.loads((OUT / 'analysis.json').read_text())
C = {'GROW':'#89929f', 'e4':'#506c9c', 'ec0':'#d28b23', 'ec1':'#12877d',
     'EC mean':'#625684', 'e4b':'#c34270'}
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,
    'axes.titlesize':12, 'axes.titleweight':'bold', 'axes.labelsize':11,
    'axes.spines.top':False, 'axes.spines.right':False,
    'axes.edgecolor':'#b7c0ca', 'text.color':'#223143', 'axes.labelcolor':'#223143',
    'xtick.color':'#46566b','ytick.color':'#46566b', 'figure.facecolor':'white',
    'axes.facecolor':'white', 'savefig.facecolor':'white', 'pdf.fonttype':42})

def grid(ax, axis='y'):
    ax.grid(axis=axis, color='#e7ebef', linewidth=.7)
    ax.set_axisbelow(True)

def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=170)
    fig.savefig(OUT / f'{name}.pdf')
    plt.close(fig)

fig, axs = plt.subplots(2, 2, figsize=(14.4, 10.3))
fig.subplots_adjust(left=.075, right=.975, top=.86, bottom=.12, hspace=.47, wspace=.26)
fig.suptitle('OpenHA All: ec1 completes the second EC run', x=.075, y=.975,
             ha='left', fontsize=21, weight='bold')
fig.text(.075,.936,'798 official records / 788 task names / 3 trials each / 600-action budget',fontsize=12)
fig.text(.075,.909,'Identical common mask: 2,393 retained trials per model. Evaluation complete; e4b is still training.',
         fontsize=11,color='#59697c')

ax=axs[0,0]
cats=['collection','gui','combat','macro']; x=np.arange(4)
models=['GROW','e4','ec0','ec1']; width=.175
for i,m in enumerate(models):
    s=D['All_metrics']['models'][m]['all']
    y=[100*s['groups'][g]['ASR'] for g in cats[:3]]+[100*s['macro_ASR']]
    bars=ax.bar(x+(i-1.5)*width,y,width,color=C[m],label=m)
    ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=7.8)
ax.set_xticks(x,['Collection\n153 records','GUI\n596 records','Combat\n49 records','3-group\nmacro'])
ax.set_ylim(0,100);ax.set_ylabel('Success rate (%)');grid(ax)
ax.set_title('A   Main scores: ec1 gains mostly outside GUI',loc='left',pad=14)
ax.legend(ncol=4,frameon=False,fontsize=10,loc='upper left',handlelength=1.2,columnspacing=1.2)

ax=axs[0,1]
for m in models:
    ax.plot(np.arange(601),100*np.array(D['budget_curves'][m]),color=C[m],label=m,lw=2.1)
ax.set_xlim(0,600);ax.set_ylim(0,85);ax.set_xticks(np.arange(0,601,100))
ax.set_xlabel('Environment action budget');ax.set_ylabel('Success within budget (%)');grid(ax)
ax.set_title('B   Budget curves: ec0 and ec1 remain close',loc='left',pad=14)
ax.text(.035,.94,'Configuration-weighted; GUI contributes 74.7%',transform=ax.transAxes,
        va='top',fontsize=10,color='#59697c')
ax.legend(loc='lower right',ncol=2,frameon=False,fontsize=10)

ax=axs[1,0]
families=['mine','craft3x3','craft2x2','smelt','kill']
labels=['Collection','Craft 3×3','Craft 2×2','Smelt','Combat']
for i,k in enumerate(families):
    r=D['families'][k]['ec1_minus_ec0'];point=100*r['ASR_difference'];lo,hi=100*np.array(r['ci95'])
    ax.errorbar(point,i,xerr=[[point-lo],[hi-point]],fmt='o',color=C['ec1'],capsize=4,lw=2,ms=6)
    ax.text(16.8,i,f'{point:+.2f}',va='center',ha='right',fontsize=10)
ax.axvline(0,color='#89929f',ls='--',lw=1)
ax.set_yticks(range(5),labels);ax.set_ylim(4.6,-.7);ax.set_xlim(-18,18)
ax.set_xticks([-15,-10,-5,0,5,10,15]);ax.set_xlabel('ec1 − ec0 (percentage points; 95% interval)');grid(ax,'x')
ax.set_title('C   Family differences: mixed within GUI',loc='left',pad=14)

ax=axs[1,1]
fail_colors=['#e1e6ec','#b5c6d3','#67abac','#137e76'];bottom=np.zeros(4)
for successes,color in enumerate(fail_colors):
    vals=[100*D['reliability'][m]['histogram'].get(str(successes),0)/797 for m in models]
    bars=ax.bar(np.arange(4),vals,.58,bottom=bottom,color=color,label=f'{successes}/3')
    for b,v,base in zip(bars,vals,bottom):
        if v>5:ax.text(b.get_x()+b.get_width()/2,base+v/2,f'{v:.1f}',ha='center',va='center',
                      color='white' if successes==3 else '#223143',fontsize=10)
    bottom+=vals
ax.set_xticks(np.arange(4),models);ax.set_ylim(0,112);ax.set_yticks([0,25,50,75,100])
ax.set_ylabel('Share of complete records (%)');grid(ax)
ax.set_title('D   Repeatability: 797 records with all 3 trials',loc='left',pad=14)
ax.legend(ncol=4,frameon=False,fontsize=9,loc='upper center',handlelength=1.1,columnspacing=1)
fig.text(.075,.051,'95% intervals: 10,000 paired task-name cluster resamples; official duplicate-record weights retained; unadjusted family comparisons.',
         fontsize=9,color='#59697c')
fig.text(.075,.030,'Intervals quantify evaluation-task uncertainty, not training-run variance. GROW’s single invalid trial is removed from every model.',
         fontsize=9,color='#59697c')
save(fig,'All_results')

def roll(values,n=10):
    values=np.array(values,dtype=float)
    return np.array([np.mean(values[max(0,i-n+1):i+1]) for i in range(len(values))])

fig,axs=plt.subplots(2,2,figsize=(14.4,10.3))
fig.subplots_adjust(left=.075,right=.975,top=.85,bottom=.12,hspace=.50,wspace=.26)
cutoff=D['e4b_progress']['cutoff_update']
fig.suptitle(f'e4b training: {cutoff}/150 RL updates in this snapshot',x=.075,y=.975,
             ha='left',fontsize=21,weight='bold')
stamp=datetime.fromisoformat(D['snapshot']['checked_at']).strftime('%Y-%m-%d %H:%M')
fig.text(.075,.935,f'Snapshot: {stamp} PST  |  e4bF waits for RL150, then runs one final consolidation',fontsize=12)
fig.text(.075,.907,'Continuous e4b: no intermediate optimizer resets. Curves for e4, ec0 and ec1 are completed historical runs.',
         fontsize=11,color='#59697c')
training_models=['e4','ec0','ec1','e4b']
for ax,key,label,title,limits in [
    (axs[0,0],'train_success_exact','Training success (%)','A   Training success, trailing 10 updates',(0,100)),
    (axs[0,1],'entropy_token_mean','Token entropy','B   Policy entropy, trailing 10 updates',(.37,.64))]:
    for m in training_models:
        rr=D['training_history'][m];xs=[r['global_step'] for r in rr];ys=roll([r[key] for r in rr])
        if key=='train_success_exact':ys*=100
        ax.plot(xs,ys,lw=2.5 if m=='e4b' else 1.8,color=C[m],label=m,alpha=1 if m=='e4b' else .9)
    ax.axvline(cutoff,color=C['e4b'],ls=':',lw=1.3)
    ax.axvspan(50,cutoff,color=C['e4b'],alpha=.045,zorder=0)
    ax.set_xlim(0,152);ax.set_ylim(*limits);ax.set_xticks(np.arange(0,151,25))
    ax.set_xlabel('RL update');ax.set_ylabel(label);ax.set_title(title,loc='left',pad=14);grid(ax)
    ax.legend(ncol=4,frameon=False,fontsize=9,loc='lower right' if key=='train_success_exact' else 'upper right',
              handlelength=1.5,columnspacing=1)

ax=axs[1,0];windows=D['e4b_progress']['paired_training_windows'];xx=np.arange(len(windows));width=.34
for i,m in enumerate(['e4b','ec1']):
    yy=[100*w[f'{m}_success'] for w in windows]
    bars=ax.bar(xx+(i-.5)*width,yy,width,color=C[m],label=m)
    ax.bar_label(bars,fmt='%.1f',padding=4,fontsize=9)
    for b,w in zip(bars,windows):
        if w['end_update']-w['start_update']+1<25:b.set_alpha(.45);b.set_hatch('//')
ax.set_xticks(xx,[f"{w['start_update']}–{w['end_update']}"+('*' if w['end_update']-w['start_update']+1<25 else '')+f"\nn={w['paired_valid_episodes']:,}" for w in windows],fontsize=10)
ax.set_ylim(0,90);ax.set_ylabel('Training success (%)');ax.set_xlabel('RL update windows; * incomplete window');grid(ax)
ax.set_title('C   Matched sequence 1: gaps vary by window',loc='left',pad=14)
ax.legend(ncol=2,frameon=False,fontsize=10,loc='upper left')
ax.text(.98,.93,'Common valid training episodes',transform=ax.transAxes,ha='right',va='top',fontsize=9,color='#59697c')

ax=axs[1,1]
for m in training_models:
    rr=D['diagnostic_validation'][m]
    ax.plot([r['update'] for r in rr],[100*r['ASR'] for r in rr],'-o',color=C[m],lw=2 if m=='e4b' else 1.3,
            ms=6 if m=='e4b' else 3,label=m,alpha=1 if m=='e4b' else .82)
    if m=='e4b':
        for r in rr:
            ax.annotate(f"{int(r['wins'])}/64",(r['update'],100*r['ASR']),xytext=(0,-14),
                        textcoords='offset points',ha='center',fontsize=8,color=C[m])
ax.set_xlim(-3,153);ax.set_ylim(40,85);ax.set_xticks(np.arange(0,151,25));grid(ax)
ax.set_xlabel('RL update; vertical EC pairs bracket SFT');ax.set_ylabel('Diagnostic success (%)')
ax.set_title('D   Fixed 64-slot checks: small-sample diagnostics',loc='left',pad=14)
ax.legend(ncol=4,frameon=False,fontsize=9,loc='lower right',handlelength=1.5,columnspacing=1)
pg=D['e4b_progress']
fig.text(.075,.052,f"e4b: {pg['excluded_groups']} infrastructure-failure groups excluded; {pg['retained_updated_slots']:,} valid episodes through update {cutoff}. Shading marks progress since update 50.",
         fontsize=9,color='#59697c')
fig.text(.075,.030,'64-slot diagnostics cover training-pool tasks and are not the development set or All. Different trajectories can occur despite matched configs and seeds.',
         fontsize=9,color='#59697c')
save(fig,'training_progress')
print('Saved All_results.png/.pdf and training_progress.png/.pdf')
