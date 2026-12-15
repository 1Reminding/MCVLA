"""Static paper figures for the completed suites only."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
out=Path(__file__).resolve().parent
data=list(csv.DictReader((out/'curves.csv').open()))
paired=json.loads((out/'paired_intervals.json').read_text())['tests']
get=lambda suite,name:np.array([float(r['macro']) for r in data if r['cohort']==suite and r['model']==name])
blue='#275DA4';teal='#007766';ink='#142D43';sub='#456078';muted='#728195';orange='#B45521';rule='#DEE6EA'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':rule,'axes.labelcolor':sub,'xtick.color':sub,'ytick.color':sub,'axes.titlecolor':ink,'text.color':ink,'axes.titleweight':'bold','pdf.fonttype':42})
fig=plt.figure(figsize=(13.3,7.6))
fig.subplots_adjust(left=.067,right=.96,bottom=.145,top=.82,wspace=.23,hspace=.55)
grid=fig.add_gridspec(2,2,height_ratios=[1.59,1])
fig.text(.05,.93,'MCU   /   Success by action budget',fontsize=19,weight='bold')
fig.text(.05,.883,'Matched episodes within each suite    •    All hard uses the three-domain mean    •    Mini uses 30 tasks, 10 trials each',color=sub,fontsize=11)
def curve(ax,suite,title,lines,yt,lim):
    ax.set_title(title,loc='left',fontsize=12,pad=12)
    for m,l,c,end in lines:
        y=get(suite,m)
        ax.step(np.arange(601),y,where='post',lw=2 if m!='GROW' else 1.7,color=c)
        ax.scatter(600,y[-1],s=17,color=c,zorder=5)
        ax.annotate(f'{l}  {y[-1]:.1f}%',(600,y[-1]),(634,end),ha='left',va='center',fontsize=10,weight='bold',color=c,arrowprops=dict(arrowstyle='-',lw=.85,color=c))
    ax.set(xticks=range(0,601,100),xlim=(0,819),ylim=(0,lim),yticks=yt,xlabel='Environment steps')
    ax.yaxis.set_major_formatter(PercentFormatter(100,0))
    ax.grid(axis='y',color=rule)
    ax.tick_params(length=0,pad=5)
    ax.set_axisbelow(True)
curve(fig.add_subplot(grid[0,0]),'hard','A    All hard   ·   2,391 trials per checkpoint',
      [('GROW','GROW',muted,26),('RL150','RL 150',blue,31.8),('EC150','EC 150',teal,37.0)],np.arange(0,41,10),40)
curve(fig.add_subplot(grid[0,1]),'mini','B    Mini   ·   300 trials per checkpoint',
      [('GROW','GROW',muted,65),('ecL','ecL',orange,80.0),('ec1','ec1',teal,94.5)],np.arange(0,101,20),100)
def forest(ax,title,tests,interval,xt,txt,span):
    ax.set_title(title,loc='left',fontsize=12,pad=12)
    ax.axvline(0,c=muted,ls='--',lw=.9)
    for n,(label,(point,low,high),col) in enumerate(tests):
        y=len(tests)-n
        ax.errorbar(point,y,xerr=[[point-low],[high-point]],fmt='o',ms=6,color=col,capsize=4,elinewidth=1.5)
        ax.text(interval[0],y,label,ha='left',va='center',fontsize=9.8,color=ink)
        ax.text(txt,y,f'{point:+.1f}   [{low:+.1f}, {high:+.1f}]',ha='left',va='center',fontsize=9.35,color=col,weight='bold')
    ax.spines['bottom'].set_bounds(span[0],span[1])
    ax.set(yticks=[],xticks=xt,xlim=interval,ylim=(.4,len(tests)+.6))
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
    ax.set_xlabel('Difference in percentage points',labelpad=6)
d=paired['hard']['EC150-RL150']
forest(fig.add_subplot(grid[1,0]),'C    All hard   ·   EC 150 minus RL 150',
       [(label,d[k],teal if k in ('macro','gui') else sub) for label,k in [('Collect','collection'),('GUI','gui'),('Combat','combat'),('Macro','macro')]],
       (-12,23),[-5,0,5,10],11,(-6,10))
d=paired['mini']
forest(fig.add_subplot(grid[1,1]),'D    Mini   ·   Checkpoint differences',
       [(m+' − '+c,d[m+'-'+c]['macro'],color) for m,c,color in [('ec1','GROW',teal),('ecL','GROW',orange),('ec1','ecL',ink)]],
       (-15,52),[0,10,20,30],29.5,(-1,30))
fig.text(.05,.049,'95% intervals resample task names within domains. They exclude training-run uncertainty. ec1 and ecL come from different training sequences.',color=sub,fontsize=9.2)
for e in ('png','pdf'):fig.savefig(out/('mcu_curves.'+e),dpi=180)
from PIL import Image
im=Image.open(out/'mcu_curves.png')
im.thumbnail((1140,700))
im.save(out/'mcu_curves_preview.png')
