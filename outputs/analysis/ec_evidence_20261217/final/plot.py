"""Reproduce the final panels from signed evaluation results and the replay audit."""
import csv, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
d=Path(__file__).resolve().parent
def rows(f):
    with f.open() as h:return list(csv.DictReader(h))
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':10.5,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,'axes.titlelocation':'left','axes.titleweight':'bold'})
blue='#265c9e';teal='#007360';dark='#152e44';sub='#466077';light='#dce6ee';mint='#8dcebc';amber='#af500c'
plt.rcParams.update({'text.color':dark,'axes.titlecolor':dark,'xtick.color':sub,'ytick.color':sub,'axes.labelcolor':sub,'grid.color':light,'grid.linewidth':.8})
fig=plt.figure(figsize=(13.2,8.35))
fig.text(.045,.949,'EC maintains a lead after 100 more RL updates',fontsize=19,weight='bold')
fig.text(.045,.907,'MCU All zero   /   Sequence 0   /   798 configurations, 3 trials each   /   Common valid trials across all four checkpoints',color=sub,fontsize=11)
def title(ax,letter,text,desc,x=0):
    ax.text(x,1.19,letter+'    '+text,fontsize=12.4,weight='bold',transform=ax.transAxes)
    ax.text(x,1.075,desc,fontsize=9.6,transform=ax.transAxes,color=sub)
a=fig.add_axes([.085,.566,.356,.231])
scores={r['model']:float(r['macro']) for r in rows(d/'all_scores.csv') if r['cohort']=='all4'}
a.set(xlim=(120,287),ylim=(61.5,72),xticks=[150,250],yticks=[62,64,66,68,70,72],ylabel='Macro success rate (%)')
a.grid(axis='y')
title(a,'A','Same-sequence endpoints','RL updates on the horizontal axis. Only endpoints were evaluated.',-.115)
for i,(m,n,col,lbl) in enumerate([('e4','e4L',blue,'RL'),('ec0','ecL',teal,'EC')]):
    y=[scores[m],scores[n]]
    a.plot([150,250],y,marker='o',ms=8,lw=2.6,c=col,mec='white')
    for x,v in zip([150,250],y):
        a.text(x-5 if x==150 else x+5,v,f'{v:.2f}',color=col,weight='bold',ha='right' if x==150 else 'left',va='center')
    a.text(261,y[1]+.68,lbl,c=col,size=9.5,weight='bold')
for i,(m,n) in enumerate([('e4','ec0'),('e4L','ecL')]):
    x=150+i*100
    a.plot([x,x],[scores[m]+.4,scores[n]-.4],color='#9babb8',ls=':',lw=1.3)
    a.text(x,(scores[m]+scores[n])/2,f'+{scores[n]-scores[m]:.2f} pp',ha='center',va='center',weight='bold',size=10,bbox=dict(fc='white',ec='none',pad=1.5))
b=fig.add_axes([.557,.566,.407,.231])
title(b,'B','Earlier completion at 250 updates','Cumulative success at each environment step. Both runs stop at 600.',-.05)
q=rows(d.parent/'extension_curves.csv')
b.set(xlim=(0,600),ylim=(0,80),xticks=range(0,601,100),yticks=[0,20,40,60,80],ylabel='Success rate (%)')
b.grid(axis='y')
for m,name,c in [('e4L','RL 250',blue),('ecL','EC 250',teal)]:
    y=np.array([float(r[m]) for r in q])
    b.step(np.arange(len(y)),y,label=name,c=c,lw=2.15,where='post')
    b.plot([200],[y[200]],'o',c=c,ms=7,mec='white')
    b.annotate(f'{y[200]:.1f}%', (200,y[200]),xytext=(-8 if m=='ecL' else 6,10 if m=='ecL' else -16),textcoords='offset points',ha='right' if m=='ecL' else 'left',color=c,weight='bold')
b.legend(loc='lower right',frameon=False,ncol=2)
c=fig.add_axes([.085,.145,.356,.237])
title(c,'C','Which tasks reappear during consolidation?','Distinct tasks per SFT dataset, averaged across both sequences.',-.115)
st=rows(d/'replay_stages.csv')
total,older=[np.mean(np.array([int(r[k]) for r in st]).reshape(2,6),0) for k in ['sft_tasks','sft_not_scheduled_this_segment']]
active=total-older
x=np.arange(25,151,25)
c.set(xlim=(10,165),ylim=(0,525),xticks=x,yticks=[0,100,200,300,400,500],ylabel='Distinct tasks',xlabel='RL updates completed')
c.bar(x,active,width=17,color=mint,label='In latest 25 updates')
c.bar(x,older,width=17,bottom=active,color=teal,label='Absent from latest 25')
c.grid(axis='y')
for i,t in enumerate(total):
    c.text(x[i],t+10,f'{t:g}',ha='center',size=9.6)
    if i>=1:c.text(x[i],active[i]+older[i]*.47,f'{100*older[i]/t:.0f}%',ha='center',va='center',color='white',weight='bold',size=9.5)
c.legend(loc='lower center',bbox_to_anchor=(.5,-.44),ncol=2,handlelength=1.2,fontsize=9,frameon=False)
e=fig.add_axes([.653,.145,.292,.237])
title(e,'D','The gap is largest on intermittent tasks','Group by RL 150 on two trials, then score the third at 250 updates.',-.40)
r=[t for t in rows(d/'all_heldout.csv') if t['contrast']=='ecL-e4L']
assert len(r)==3
e.set(xlim=(-5,20),ylim=(-.6,2.6),xticks=[-5,0,5,10,15,20],yticks=[2,1,0],yticklabels=['0 of 2 successes','1 of 2 successes','2 of 2 successes'],xlabel='EC 250 − RL 250 (percentage points)')
e.grid(axis='x');e.axvline(0,c='#9aaab9',lw=1.2)
for i,t in enumerate(r):
    y=2-i
    lo,pt,hi=[float(t[k]) for k in ['lo','delta','hi']]
    color=teal if i==1 else sub
    e.plot([lo,hi],[y,y],lw=2.5,c=color,solid_capstyle='round')
    e.plot(pt,y,'o',ms=8,color=color,mec='white')
    e.text(pt,y+.21,f'{pt:+.2f}',weight='bold',color=color,ha='center')
fig.text(.536,.059,'Intervals use paired task resampling. Subgroups are exploratory.',color=sub,size=9.2)
fig.text(.536,.032,'Panel C counts input tasks. The other panels use training sequence 0 only.',color=sub,size=9.2)
fig.savefig(d/'all_final.pdf')
fig.savefig(d/'all_final.png',dpi=210)
fig.savefig(d/'all_final_preview.png',dpi=99)

