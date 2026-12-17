"""Paper diagnostic. Run after review.py."""
from pathlib import Path
import numpy as np
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
here=Path(__file__).parent
def read(f):
    with (here/(f+'.csv')).open() as h:return list(csv.DictReader(h))
D=read('dev_crossfit')

R=read('reliability')[4:]
blue='#27578e';green='#087260';dark='#152e44';sub='#435c70';pale='#dfe6eb';teal='#53a998'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
'axes.labelcolor':sub,'axes.edgecolor':pale,'text.color':dark,'axes.titlecolor':dark,'xtick.color':sub,'ytick.color':dark})
fig=plt.figure(figsize=(12,6.6))
fig.text(.04,.929,'From occasional success to repeatable execution',size=19,weight='bold')
fig.text(.04,.874,'EC vs. standard RL   /   150 updates per run   /   mean of two matched training runs per method',size=11,color=sub)
a=fig.add_axes([.125,.265,.347,.425])
b=fig.add_axes([.65,.265,.308,.425])
for ax in [a,b]:
    ax.tick_params(length=0,pad=6)
    ax.grid(axis='x',color=pale)
    ax.set_axisbelow(True)
    ax.set_ylim(-.63,2.65)
fig.text(.04,.79,'A    Success on the other four trials',size=13,weight='bold')
fig.text(.04,.74,'Development set    /    grouped by RL hits on four trials',size=10,color=sub)
for y,q in zip([2,1,0],D):
    x1,x2=[float(q[z]) for z in ['RL','EC']]
    a.plot([x1,x2],[y,y],lw=3,color='#9eabb8')
    for x,c,dy,model,marker in [(x1,blue,-.245,'RL','s'),(x2,green,.205,'EC','o')]:
        a.scatter(x,y,color=c,marker=marker,s=54,zorder=4)
        a.text(min(max(x,9),92),y+dy,f'{model} {x:.1f}%',color=c,ha='center',va='center',size=9.8,weight='bold')
a.set(yticks=[0,1,2],yticklabels=['4 of 4','1–3 of 4','0 of 4'],xlim=(0,100),xticks=[0,25,50,75,100],xlabel='Held-out trial success rate')
a.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:.0f}%'))
fig.text(.548,.79,'B    Tasks with at least two wins in three',size=13,weight='bold')
fig.text(.548,.74,'EC minus RL    /    95% paired task intervals',size=10,color=sub)
for y,q in zip([2,1,0],R[1::3]):
    x,l,h=[float(q[z]) for z in ['delta_pp','lo','hi']]
    b.errorbar(x,y,xerr=[[x-l],[h-x]],fmt='o',color=green,capsize=4,lw=2,ms=7)
    b.text(x,y+.22,f'+{x:.2f}   [{l:.2f}, {h:.2f}]',va='center',ha='center',size=10,weight='bold')
b.set(yticks=[0,1,2],yticklabels=['MineDojo-300','MCU hard','MCU All'],xlim=(0,11),xticks=[0,2,4,6,8,10],xlabel='Change in share of tasks (percentage points)')
b.axvline(0,color=sub)
fig.text(.04,.112,'A   All 70 ways to split eight trials into two sets of four. The 137 tasks are outside this project’s RL pool.',color=sub,size=10)
fig.text(.04,.067,'B   Complete triples only (797, 795 and 300 task records). Intervals reflect task sampling for fixed checkpoints.',color=sub,size=10)
fig.savefig(here/'reliability.pdf')
fig.savefig(here/'reliability.png',dpi=180)
fig.savefig(here/'preview.png',dpi=95)

