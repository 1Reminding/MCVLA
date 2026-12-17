"""Static scientific figures using finalized checkpoints only."""
from pathlib import Path
import numpy as np
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
here=Path(__file__).resolve().parent
def read(f):
    with (here/(f+'.csv')).open() as h:return list(csv.DictReader(h))
blue='#265c9e';green='#007462';ink='#112d45';sub='#425c71';pale='#dbe4ea';orange='#b45415';darkorange='#8d3511';lightorange='#efb65c'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'axes.labelcolor':sub,'axes.titlecolor':ink,'xtick.color':sub,'ytick.color':ink,'axes.grid':False,'axes.axisbelow':True,
 'text.color':ink,'grid.color':pale,'grid.linewidth':.8,'xtick.major.size':0,'ytick.major.size':0,'figure.facecolor':'white','axes.facecolor':'white'})
def archive(fig,tag):
    fig.savefig(here/(tag+'.pdf'))
    fig.savefig(here/(tag+'.png'),dpi=205)
    fig.savefig(here/(tag+'_preview.png'),dpi=104)
    plt.close(fig)
def header(f,h,d):
    f.text(.039,.938,h,size=18,weight='bold')
    f.text(.039,.89,d,size=11,color=sub)
def subtitle(ax,t,desc):
    ax.text(0,1.112,t,transform=ax.transAxes,size=12,weight='bold')
    ax.text(0,1.036,desc,transform=ax.transAxes,size=9.6,color=sub)
def legends(f,items,y=.06):
    f.legend(handles=[Line2D([],[],color=c,label=l,ls=s,lw=2.3) for c,l,s in items],
             ncol=len(items),loc='center',bbox_to_anchor=(.5,y),frameon=False,handlelength=2.8)
def controls():
    q=read('controls_heldout')
    first={r['contrast']:r for r in q if r['subset']=='all' and r['group']=='1_to_3_of_4'}
    f=plt.figure(figsize=(13.2,6.2))
    header(f,'Where does consolidation change behavior?', 'Development split    /    137 task names, 8 trials each    /    Comparisons use the same training sequence within each pair.')
    a=f.add_axes([.198,.207,.254,.528])
    a.text(-.62,1.18,'A    Tasks with intermittent RL success',transform=a.transAxes,size=12.2,weight='bold')
    a.text(-.62,1.098,'Gain on held-out trials, percentage points',transform=a.transAxes,size=9.8,color=sub)
    keys=['eor-e4','e4c-e4','e4L-e4','ec0-e4','e4bF-e4b','ec1-e4b','ec1-e4bF']
    labs=['Reset only vs RL','RL 172 vs RL 150','RL 250 vs RL 150','EC 150 vs RL 150','Final SFT vs RL','EC 150 vs RL 150','EC vs final SFT']
    y=[6.6,5.6,4.6,3.6,2,1,0]
    a.axvline(0,c='#8599a7',lw=1.1)
    a.axhline(2.8,c=pale)
    for j,(i,k) in enumerate(zip(y,keys)):
        item=first[k]
        lo,z,hi=(float(item[c]) for c in ['low','diff','high'])
        c=green if k.startswith('ec') else (blue if k.startswith('e4') and 'F' not in k else orange)
        a.plot([lo,hi],[i,i],c=c,lw=2.5,solid_capstyle='round')
        a.plot(z,i,'o',c=c,ms=7.2,mec='white',mew=.8)
        a.text(25.2,i,f'{z:+.1f}',va='center',ha='right',color=c,weight='bold')
    a.set(ylim=(-.6,7.2),yticks=y,yticklabels=labs,xlim=(-6,25.5),xticks=[-5,0,5,10,15,20])
    a.set_xlabel('Difference in success rate (pp)',labelpad=8)
    a.grid(axis='x')
    a.text(-.59,.73,'Seq 0',rotation=90,transform=a.transAxes,ha='center',va='center',weight='bold',size=9,color=sub)
    a.text(-.59,.20,'Seq 1',rotation=90,transform=a.transAxes,ha='center',va='center',weight='bold',size=9,color=sub)
    b=f.add_axes([.59,.285,.382,.453])
    b.text(-.20,1.20,'B    Smelting goals outside the RL pool',transform=b.transAxes,size=12.2,weight='bold')
    b.text(-.20,1.106,'Outcomes in 17 tasks, averaged across two training sequences',transform=b.transAxes,size=9.8,color=sub)
    data={r['model']:r for r in read('smelt_stage') if r['subset']=='dev17'}
    keys=['success','fail_no_load_seen','fail_load_no_output_seen','fail_output_seen']
    colors=[green,'#974725','#e39c39','#48638b']
    for i,m in enumerate(['RL150','EC150']):
        t=0
        for k,c in zip(keys,colors):
            v=float(data[m][k])
            b.barh(1-i,v,left=t,height=.53,color=c,edgecolor='white',lw=1)
            if v>6:b.text(t+v/2,1-i,f'{v:.1f}',c='white' if c!=colors[2] else ink,ha='center',va='center',fontsize=10 if v>10 else 9,weight='bold')
            else:
                b.annotate(f'{v:.1f}',(t+v/2,1-i+.22),xytext=(t+v/2-.8,1-i+.45),color=c,weight='bold',ha='center',arrowprops=dict(arrowstyle='-',lw=.9,color=c))
            t+=v
    b.set(xlim=(0,100),ylim=(-.54,1.55),yticks=[1,0],yticklabels=['RL 150','EC 150'],xticks=[0,25,50,75,100])
    b.grid(axis='x')
    labs=['Success','Failure, no load seen','Failure, load only','Failure, output seen']
    b.legend(handles=[Patch(facecolor=c,label=t) for c,t in zip(colors,labs)],loc='upper center',bbox_to_anchor=(.46,-.127),frameon=False,ncol=2,fontsize=9.3,columnspacing=1.5,handlelength=1.1)
    f.text(.039,.071,'A    Select tasks with 1–3 RL successes in 4 trials. Score on the other 4 trials, averaging all 70 splits. Bars show 95% task-bootstrap intervals.',size=9.25,color=sub)
    f.text(.039,.032,'B    Failures are grouped by the furthest stage detected in logged screens. Rare state changes can be missed. Success uses the task verifier.',size=9.25,color=sub)
    archive(f,'controls')
controls()

def curves():
    rows=read('curves')
    metrics=read('primary')
    assert any(r['suite']=='mini' for r in rows)
    labs={'dev137':'Development','zero':'All zero','hard':'All hard','mini':'Mini','MineDojo':'MineDojo-300'}
    f=plt.figure(figsize=(14,7.1))
    header(f,'How many tasks are solved within a fixed action budget?', 'Success by environment step    /    Two training sequences per method    /    All checkpoints fixed at 150 RL updates')
    for j,(k,title) in enumerate(labs.items()):
        subrows=[r for r in rows if r['suite']==k]
        x=np.array([int(r['step']) for r in subrows])
        rl,ec=[np.array([float(r[q]) for r in subrows]) for q in ['RL150','EC150']]
        t=x[-1]
        a=f.add_axes([.052+j*.19,.505,.158,.28])
        ticks=[0,200,400,600] if t==600 else [0,300,600,1000]
        a.set(xlim=(0,t),ylim=(0,100),xticks=ticks,yticks=[0,25,50,75,100])
        a.grid(axis='y')
        a.set_title(title,loc='left',weight='bold',pad=13,size=12)
        if j==0:a.set_ylabel('Success rate (%)',labelpad=6)
        else:a.set_yticklabels([])
        a.plot(x,rl,c=blue,lw=1.9,drawstyle='steps-post')
        a.plot(x,ec,c=green,lw=2,drawstyle='steps-post')
        a.text(.305,.032,f'{rl[-1]:.2f}%',color=blue,transform=a.transAxes,weight='bold',fontsize=9.8)
        a.text(.685,.032,f'{ec[-1]:.2f}%',color=green,transform=a.transAxes,weight='bold',fontsize=9.8)
        b=f.add_axes([.052+j*.19,.184,.158,.196])
        b.set(xlim=(0,t),ylim=(-4,16),yticks=[0,5,10,15],xticks=ticks)
        b.grid(axis='y')
        b.axhline(0,c='#95a3ae',lw=1.1)
        if j==0:b.set_ylabel('EC − RL (pp)',labelpad=12)
        else:b.set_yticklabels([])
        b.plot(x,ec-rl,c=green,lw=1.8,drawstyle='steps-post')
        b.fill_between(x,ec-rl,0,step='post',alpha=.09,color=green)
        z=next(r for r in metrics if r['suite']==k)
        b.set_title(f"{float(z['delta']):+.2f}    [{float(z['low']):.2f}, {float(z['high']):.2f}]",loc='left',size=10.3,pad=6,weight='bold',color=green)
        b.scatter(t,ec[-1]-rl[-1],s=19,zorder=20,clip_on=False,color=green)
    f.text(.5,.095,'Environment steps',size=10.5,ha='center',color=sub)
    f.text(.039,.037,'Lower panels show the gap at each step. Labels give the final gap and its paired 95% task interval. The vertical scale is shared within each row.',fontsize=9.4,color=sub)
    f.legend(handles=[Line2D([],[],color=c,label=t,lw=2.5) for c,t in [(blue,'RL'),(green,'EC')]],ncol=2,bbox_to_anchor=(.97,.965),loc='upper right',frameon=False)
    archive(f,'budget')
def repeated():
    main=read('mini_six/summary')
    comp=read('mini_six/contrasts')
    tasks=read('mini_six/tasks')
    f=plt.figure(figsize=(12.6,5.75))
    header(f,'Mini separates first success from repeated success','30 tasks × 10 trials    /    Curves average two training sequences    /    All 30 tasks also belong to All zero')
    a=f.add_axes([.08,.205,.36,.52])
    subtitle(a,'A    Tasks meeting a success threshold','Share of tasks at or above k successes out of 10')
    a.grid(axis='y')
    for m,c in [('RL150',blue),('EC150',green)]:
        item=next(r for r in main if r['subset']=='all' and r['method']==m)
        x=np.arange(1,11)
        y=[float(item['atleast'+str(i)]) for i in x]
        a.plot(x,y,'o-',lw=2.1,color=c,ms=6,mec='white',mew=.8)
        for i in [7,9]:
            a.annotate(f'{y[i]:.1f}%',(x[i],y[i]),xytext=(18 if i==9 else 0,10 if c==green else -16),textcoords='offset points',ha='center',color=c,weight='bold')
    a.set(xticks=x,xlim=(.7,10.7),yticks=np.arange(0,101,20),ylim=(0,107),xlabel='Minimum number of successes, k',ylabel='Tasks (%)')
    b=f.add_axes([.54,.205,.42,.52])
    subtitle(b,'B    Net change in successful trials per task','EC minus RL over 20 attempts per method')
    b.grid(axis='y')
    b.axhline(0,c=sub,lw=1,zorder=0)
    ordered=[]
    for j,g in enumerate(('collection','gui','combat')):
        group=[q for q in tasks if q['group']==g]
        vals=sorted([(int(q['ec0'])+int(q['ec1'])-int(q['e4'])-int(q['e4b']),q['category']) for q in group])
        for i,(n,cat) in enumerate(vals):
            x=j*11+i
            b.bar(x,n,width=.82,color=orange if cat=='smelt' else green if n>=0 else blue)
            if n==0:b.plot(x,n,'o',color='#96a3ad',ms=3)
        if j<2:b.axvline(10+j*11,c=pale,lw=.9)
        b.text(j*11+4.5,16,f'{sum(n for n,_ in vals):+d} wins',ha='center',va='center',weight='bold',color=ink)
    b.set(xticks=[4.5,15.5,26.5],xticklabels=['Collection','GUI','Combat'],xlim=(-1,32),ylim=(-6,18),yticks=[-5,0,5,10,15],ylabel='Change in wins')
    f.legend(handles=[Line2D([],[],color=c,label=t,lw=2.5) for c,t in [(blue,'RL'),(green,'EC')]],ncol=2,bbox_to_anchor=(.40,.245),loc='lower right',frameon=False)
    f.text(.039,.041,'Each bar is one task. Orange marks smelting. Zero changes are shown as dots. Task selection and aggregation differ from the full benchmark.',size=9.4,color=sub)
    archive(f,'mini')
if (here/'mini_six/curves.csv').exists():
    curves()
    repeated()

