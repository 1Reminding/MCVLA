"""Paper figures for six MineDojo checkpoints and the preselected 150-update contrast."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from PIL import Image
out=Path(__file__).resolve().parent
def read(name):
    return list(csv.DictReader((out/(name+'.csv')).open()))
rows=read('curves')
metrics={(r['group'],r['model']):r for r in read('models')}
comp={(r['group'],r['contrast']):r for r in read('contrasts')}
cols=dict(GROW='#6C7787',e4='#235ca4',e4b='#7963b7',ec0='#007661',ec1='#148eaa',ecL='#ce5a1a')
green='#007661';blue='#235ca4';ink='#142b41';sub='#435a70';muted='#6C7787';orange='#bb501a';pale='#dfe7eb'
cats=['overall','combat','harvest']
curves={g:{m:np.array([float(r[m]) for r in rows if r['group']==g]) for m in [*cols,'EC150','RL150']} for g in cats}
t=np.arange(1001)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.3,'axes.spines.top':False,
 'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':pale,
 'axes.labelcolor':sub,'xtick.color':sub,'ytick.color':sub,'axes.titlecolor':ink,
 'axes.titleweight':'bold','text.color':ink,'pdf.fonttype':42,'axes.titlepad':13})
def style(a):
    a.grid(axis='y',color=pale,lw=.9)
    a.tick_params(length=0,pad=6)
    a.set_axisbelow(True)
def axes(a,group,title):
    v=curves[group]
    for m in ['GROW','e4','e4b','ec0','ec1','ecL']:
        a.step(t,v[m],where='post',lw=1.62,color=cols[m],ls='-' if m not in ('e4b','ec1') else (0,(4,1.45)))
        a.plot(1000,v[m][-1],'o',ms=4,color=cols[m])
    ylim={'overall':47,'combat':64,'harvest':15.7}[group]
    skip={'overall':10,'combat':10,'harvest':3}[group]
    label_heights=np.array([.96,.86,.76,.66,.56,.46])*ylim
    for m,y in zip(sorted(cols,key=lambda k:-v[k][-1]),label_heights):
        a.plot([1000,1068],[v[m][-1],y],lw=.88,color=cols[m])
        a.text(1080,y,f'{m}  {v[m][-1]:.1f}%',ha='left',va='center',weight='bold',color=cols[m],fontsize=9.4)
    a.set(xlim=(0,1360),ylim=(0,ylim),xticks=np.arange(0,1001,200),yticks=np.arange(0,ylim,skip),xlabel='Environment steps')
    a.yaxis.set_major_formatter(PercentFormatter(100,0))
    a.spines['bottom'].set_bounds(0,1000)
    a.set_title(title,loc='left',fontsize=12.3)
    style(a)
def export(fig,name):
    for typ in ['png','pdf']:
        fig.savefig(out/(name+'.'+typ),dpi=195,facecolor='white')
    im=Image.open(out/(name+'.png'));im.thumbnail((1230,800));im.save(out/(name+'_preview.png'))
    plt.close(fig)
fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(14,8.85),gridspec_kw={'height_ratios':[1.15,1]})
fig.subplots_adjust(left=.062,right=.966,bottom=.145,top=.836,wspace=.18,hspace=.535)
fig.text(.044,.936,'MineDojo-300   /   EC and standard RL',weight='bold',fontsize=19.5)
fig.text(.044,.887,'300 tasks   •   3 matched trials per task   •   5,400 valid episodes   •   150-update means use two training runs per method',color=sub,fontsize=11)
axes(a,'overall','A    Success by step budget   ·   Six checkpoints')
b.set_title('B    EC 150 minus RL 150   ·   Success rate gap',loc='left',fontsize=12.3)
b.axhline(0,color=muted,lw=1)
for g,l,col,y,lw in [('combat','Combat',blue,7.1,1.55),('overall','Overall',green,3.56,2.35),('harvest','Harvest',orange,-1.42,1.55)]:
    v=curves[g]['EC150']-curves[g]['RL150']
    b.step(t,v,where='post',lw=lw,color=col)
    b.plot(1000,v[-1],'o',ms=4,color=col)
    b.annotate(f'{l}  {v[-1]:+.2f}',(1000,v[-1]),(1050,y),ha='left',va='center',fontsize=9.5,weight='bold',
                color=col,arrowprops=dict(arrowstyle='-',color=col,lw=.9))
b.set(xlim=(0,1400),ylim=(-4,10.1),xticks=range(0,1001,200),yticks=range(-4,11,2),xlabel='Environment steps')
b.set_ylabel('Percentage points')
b.spines['bottom'].set_bounds(0,1000)
style(b)
c.set_title('C    Final success differences   ·   95% intervals',loc='left',fontsize=12.3)
c.set(xlim=(-17.1,26.5),ylim=(0,7),yticks=[],xticks=[-4,0,4,8],xlabel='Percentage points')
c.tick_params(length=0,pad=6)
c.spines['bottom'].set_bounds(-5,10)
c.axvline(0,lw=.95,ls='--',c=muted)
sets=[('Overall','overall','EC150-RL150',green),('Combat','combat','EC150-RL150',blue),
      ('Harvest','harvest','EC150-RL150',orange),('ec0 − e4','overall','ec0-e4',ink),
      ('ec1 − e4b','overall','ec1-e4b',ink),('ecL − ec0','overall','ecL-ec0',muted)]
c.axhline(3.5,c=pale,lw=.9)
for i,(lab,g,k,col) in enumerate(sets):
    z=comp[g,k]
    v,lo,hi=[float(z[h]) for h in ['delta','ci_lower','ci_upper']]
    y=6.35-i*1.14
    c.text(-17.1,y,lab,va='center',ha='left',weight='bold' if i==0 else 'normal',fontsize=10.3)
    c.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o',color=col,capsize=3.8,lw=1.55,ms=5.8)
    c.text(10.65,y,f'{v:+.2f}  [{lo:+.2f}, {hi:+.2f}]',weight='bold',va='center',fontsize=9.6,color=col)
d.set_title('D    Share of tasks by repeat success',loc='left',fontsize=12.3)
xx=np.arange(3)
for j,(m,l,col) in enumerate([('RL150','RL 150',blue),('EC150','EC 150',green)]):
    yy=[float(metrics['overall',m]['FT'+str(i)]) for i in (1,2,3)]
    bars=d.bar(xx+(-.176 if j==0 else .176),yy,width=.31,color=col,label=l)
    d.bar_label(bars,labels=[f'{u:.1f}%' for u in yy],padding=3,color=col,weight='bold',fontsize=9.3)
d.set(xlim=(-.57,2.64),ylim=(0,70),xticks=xx,xticklabels=['At least 1 of 3','At least 2 of 3','All 3 of 3'],yticks=[0,20,40,60],xlabel='Successful trials per task')
d.yaxis.set_major_formatter(PercentFormatter(100,0))
d.legend(frameon=False,ncol=2,loc='upper right',fontsize=9.6,handlelength=1.2,columnspacing=1.4)
style(d)
fig.text(.044,.060,'Overall weights each task equally (200 combat, 100 harvest). EC 150 averages ec0 and ec1. RL 150 averages e4 and e4b. ecL uses 250 updates.',color=sub,fontsize=9.65)
fig.text(.044,.033,'Intervals use 10,000 paired resamples of task IDs, preserving all trials and both training sequences. They do not include training-run uncertainty.',color=sub,fontsize=9.65)
export(fig,'minedojo_six')
fig,(a,b)=plt.subplots(1,2,figsize=(13.9,5.5))
fig.subplots_adjust(left=.064,right=.968,bottom=.205,top=.735,wspace=.155)
fig.text(.042,.914,'MineDojo-300   /   Task families',weight='bold',fontsize=19)
fig.text(.042,.844,'Success by environment step   •   3 paired trials per task   •   Note the different vertical scales',color=sub,fontsize=11)
axes(a,'combat','Combat   ·   200 tasks / 600 trials per checkpoint')
axes(b,'harvest','Harvest   ·   100 tasks / 300 trials per checkpoint')
fig.text(.042,.05,'The 150-update EC advantage is concentrated in combat. In harvest, 73 of 100 tasks had no successes across the six checkpoints.',color=sub,fontsize=10)
export(fig,'task_families')

