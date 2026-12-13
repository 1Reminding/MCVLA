from pathlib import Path
import csv, json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
p=Path(__file__).resolve().parent
a=json.loads((p/'snapshot.json').read_text())
curves=list(csv.DictReader((p/'curves.csv').open()))
colors={'GROW':'#687889','e4':'#3367AD','e4b':'#B96316','ec0':'#008069'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#C5CFD7','axes.labelcolor':'#394D61','xtick.color':'#425773','ytick.color':'#425773','axes.titlecolor':'#172D44','text.color':'#172D44','axes.titleweight':'bold','pdf.fonttype':42})
fig,(ax,b)=plt.subplots(1,2,figsize=(12.6,5.45),gridspec_kw={'width_ratios':[1.26,1]})
fig.subplots_adjust(left=.064,right=.943,top=.745,bottom=.215,wspace=.32)
fig.text(.045,.916,'OpenHA All  /  Hard difficulty',fontsize=17.5,weight='bold')
fig.text(.045,.852,'Four completed checkpoints     •     798 records     •     2,391 paired episodes per checkpoint     •     13 Dec 2026',color='#415871',fontsize=10.7)
ax.set_title('A    Macro success by step budget',loc='left',fontsize=12,pad=13)
for m,col in colors.items():
    rows=[r for r in curves if r['model']==m]
    x=np.array([int(r['step']) for r in rows]);y=np.array([float(r['macro_pct']) for r in rows])
    ax.step(x,y,where='post',lw=1.9,color=col)
    ax.scatter([600],[y[-1]],color=col,s=16,zorder=4)
    ty={'ec0':38,'e4b':34,'e4':30,'GROW':26}[m]
    ax.annotate(f"{m}  {y[-1]:.2f}%",(600,y[-1]),(645,ty),va='center',ha='left',fontsize=9.5,weight='bold',color=col,arrowprops={'arrowstyle':'-','color':col,'lw':.85})
ax.set(xlim=(0,853),ylim=(0,40),xticks=np.arange(0,601,100),yticks=np.arange(0,41,10),xlabel='Environment steps')
ax.yaxis.set_major_formatter(PercentFormatter(100,0))
ax.grid(axis='y',color='#E0E7EE')
ax.set_axisbelow(True)
ax.tick_params(axis='y',length=0)
b.set_title('B    ec0 minus e4, matched training sequence',loc='left',fontsize=11.6,pad=13)
diff=a['paired_difference_pp_and_95pct_task_CI']['ec0_minus_e4']
b.axvline(0,color='#93A5B5',lw=1.1)
b.set(xlim=(-10,21),ylim=(-0.6,3.6),yticks=[3,2,1,0],yticklabels=['Collection','GUI','Combat','Macro'],xticks=[-10,-5,0,5,10,15,20],xlabel='Success rate difference (percentage points)')
b.grid(axis='x',color='#E2E8EF',lw=.7);b.set_axisbelow(True);b.tick_params(axis='y',length=0)
for y,g in zip([3,2,1,0],['collection','gui','combat','macro']):
    v,l,h=diff[g]
    col=colors['ec0'] if g!='macro' else '#183855'
    b.errorbar([v],[y],xerr=[[v-l],[h-v]],fmt='o' if g!='macro' else 'D',lw=2.3,ms=7,capsize=4,color=col)
    b.text(h+1.1,y,f'{v:+.2f}',va='center',weight='bold',fontsize=10)
fig.text(.045,.055,'Macro gives equal weight to the three families. Intervals use 10,000 paired resamples of task names within families and exclude training-run variation.',color='#4B6379',fontsize=9.2)
for ext,dpi in [('png',165),('pdf',180)]:fig.savefig(p/f'hard_progress.{ext}',dpi=dpi)
fig.savefig('/tmp/mcvla/hard_progress_preview_1830.png',dpi=85)

