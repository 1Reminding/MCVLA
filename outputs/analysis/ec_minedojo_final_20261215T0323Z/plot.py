"""MineDojo-300. Success by time budget and task-paired intervals."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
from PIL import Image
out=Path(__file__).resolve().parent
def read(s):return list(csv.DictReader((out/s).open()))
values=read('curves.csv')
contrasts={(row['group'],row['contrast']):row for row in read('comparisons.csv')}
series={m:np.array([float(x[m]) for x in values if x['group']=='all']) for m in ['GROW','ec1','ecL']}
ink='#142D43';sub='#425b70';rule='#dce5ea'
colors={'GROW':'#657793','ec1':'#067b70','ecL':'#b64b19'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':rule,'axes.labelcolor':sub,'xtick.color':sub,'ytick.color':sub,'axes.titlecolor':ink,'text.color':ink,'axes.titleweight':'bold','pdf.fonttype':42})
fig,(a,b)=plt.subplots(1,2,figsize=(13.9,5.9),gridspec_kw={'width_ratios':[1.1,1]})
fig.subplots_adjust(left=.059,right=.98,top=.748,bottom=.216,wspace=.134)
fig.text(.042,.91,'MineDojo-300   /   Final results',fontsize=18.5,weight='bold')
fig.text(.042,.842,'300 tasks   •   3 trials per task   •   900 valid episodes per checkpoint   •   1,000-step limit',fontsize=11,color=sub)
for j,(m,col) in enumerate(colors.items()):
 fig.add_artist(Line2D([.679+.103*j,.699+.103*j],[.854,.854],color=col,lw=2.7,transform=fig.transFigure))
 fig.text(.707+.103*j,.844,m,color=col,fontsize=11,weight='bold')
a.set_title('A    Success by step budget',loc='left',fontsize=12.3,pad=16)
for m,col in colors.items():
 y=series[m]
 a.step(range(len(y)),y,where='post',color=col,lw=1.9,zorder=2)
 a.scatter(1000,y[-1],s=19,facecolor=col,edgecolor='white',lw=.6,zorder=4)
 dx={'ecL':42.5,'ec1':37.1,'GROW':31.4}[m]
 a.annotate(f'{m}  {y[-1]:.2f}%',(1000,y[-1]),(1060,dx),ha='left',va='center',fontsize=9.65,
            color=col,weight='bold',arrowprops=dict(arrowstyle='-',color=col,lw=1))
a.set(ylim=(0,46),xlim=(0,1330),xticks=range(0,1001,200),yticks=range(0,41,10),xlabel='Environment steps')
a.yaxis.set_major_formatter(PercentFormatter(100,0))
a.grid(axis='y',color=rule)
a.tick_params(length=0,pad=7)
a.spines['bottom'].set_bounds(0,1000)
a.set_axisbelow(True)
b.set_title('B    Difference from GROW',loc='left',fontsize=12.3,pad=16)
b.axvline(0,color=ink,lw=.95,ls='--')
b.set(xlim=(-15.8,32.35),ylim=(0,8),xticks=[-5,0,5,10,15],yticks=[],xlabel='Percentage points')
b.spines['bottom'].set_bounds(-5,15)
b.tick_params(length=0,pad=7)
for y in (2.66,5.33):b.axhline(y,color=rule,lw=.8)
for key,label,y in [('all','Overall',6.64),('combat','Combat',4.0),('harvest','Harvest',1.34)]:
 b.text(-15.8,y,label,weight='bold',va='center',ha='left',fontsize=10.4)
 for m,d in [('ec1',.45),('ecL',-.45)]:
  r=contrasts[(key,m+'-GROW')]
  v,l,h=[float(r[k]) for k in ('delta_pp','ci_lo','ci_hi')]
  c=colors[m]
  if abs(v)<1e-8:v=0.
  b.errorbar(v,y+d,xerr=[[v-l],[h-v]],fmt='o',color=c,ms=6,capsize=4,lw=1.6)
  score=f'{v:+.1f}' if v else '0.0'
  b.text(15.4,y+d,f'{score}  [{l:+.1f}, {h:+.1f}]',color=c,weight='bold',ha='left',va='center',fontsize=9.65)
fig.text(.042,.060,'Overall success weights each task equally (200 combat, 100 harvest). Intervals use 10,000 paired task resamples and exclude training-run variation.',color=sub,fontsize=9.5)
for fmt in ['pdf','png']:fig.savefig(out/('minedojo300.'+fmt),dpi=185)
im=Image.open(out/'minedojo300.png');im.thumbnail((1200,560));im.save(out/'figure_preview.png')

