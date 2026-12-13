from pathlib import Path
import csv, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
out=Path(__file__).parent
curves=list(csv.DictReader((out/'development_curves.csv').open()))
comp=list(csv.DictReader((out/'paired_differences.csv').open()))
cols={'e4':'#436F99','eor':'#C65B23','ec0':'#007F70'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#BECAD6','axes.labelcolor':'#35495F','xtick.color':'#485B70','ytick.color':'#485B70','axes.titlecolor':'#172D44','text.color':'#172D44','axes.titleweight':'bold'})
fig,axes=plt.subplots(2,2,figsize=(12,7.65),gridspec_kw={'height_ratios':[1.35,1]})
fig.subplots_adjust(left=.077,right=.975,bottom=.12,top=.845,hspace=.42,wspace=.17)
fig.text(.077,.951,'Does periodic Adam reset explain the EC gain?',weight='bold',fontsize=17)
fig.text(.077,.91,'150 RL updates per run     /     9,600 scheduled training episodes     /     Same task sequence',color='#51677C',fontsize=10.5)
for col,(s,title) in enumerate([('unseen','Unseen tasks    /    1,096 paired episodes'),('trained','Trained tasks    /    1,103 paired episodes')]):
    ax=axes[0,col]
    ax.set_title(title,loc='left',pad=10,fontsize=12)
    for n in ['e4','eor','ec0']:
        rows=[r for r in curves if r['split']==s and r['model']==n]
        x=np.array([int(r['steps']) for r in rows])
        y=np.array([float(r['success_pct']) for r in rows])
        ax.plot(x,y,color=cols[n],lw=2.1,label=n)
        ax.scatter([600],[y[-1]],s=19,color=cols[n],zorder=5)
        ty={'unseen':{'e4':62,'eor':69.1,'ec0':76.7},'trained':{'e4':60,'eor':67.5,'ec0':75.2}}[s][n]
        ax.annotate(f'{n}  {y[-1]:.2f}%',(600,y[-1]),(628,ty),fontsize=9.1,va='center',ha='left',color=cols[n],weight='bold',arrowprops={'arrowstyle':'-','color':cols[n],'lw':.8,'shrinkA':0,'shrinkB':2})
    ax.set(xlim=(0,790),ylim=(0,84),xticks=range(0,601,100),yticks=[0,20,40,60,80])
    ax.yaxis.set_major_formatter(PercentFormatter(100,0))
    ax.grid(axis='y',color='#E5EBF0',lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y',length=0)
    ax.set_xlabel('Environment steps')
    if not col:ax.set_ylabel('Weighted success')
    ax=axes[1,col]
    ax.set_title('Paired differences and 95% intervals',fontsize=11,loc='left',pad=8)
    for n,base,off in [('eor','e4',-.105),('ec0','eor',.105)]:
        rows=[r for r in comp if r['method']==n and r['split']==s and r['metric'] in ['ASR_100','ASR_200','ASR_300','ASR_400','ASR_600']]
        y,lo,hi=[np.array([float(r[k]) for r in rows]) for k in ['delta_x100','ci_lower_x100','ci_upper_x100']]
        ax.errorbar(np.arange(5)+off,y,yerr=[y-lo,hi-y],fmt='o',color=cols[n],capsize=3,lw=1.65,ms=5,label=n+' minus '+base)
    ax.axhline(0,color='#6A7D8D',ls='--',lw=1)
    ax.set(xticks=range(5),xticklabels=['100','200','300','400','600'],xlim=(-.4,4.4),ylim=(-5,15),yticks=[-4,0,4,8,12])
    ax.set_xlabel('Environment-step budget')
    if not col: ax.set_ylabel('Percentage points')
    ax.grid(axis='y',color='#E5EBF0',lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y',length=0)
    ax.legend(loc='upper left',frameon=False,ncol=2,fontsize=9,columnspacing=1)
fig.text(.077,.032,'e4 = standard RL      /      eor = RL with five Adam resets      /      ec0 = periodic EC      /      Intervals use paired task resampling within families.',color='#51677C',fontsize=9)
for ext in ['png','pdf']:fig.savefig(out/f'eor_comparison.{ext}',dpi=160)
plt.close(fig)
