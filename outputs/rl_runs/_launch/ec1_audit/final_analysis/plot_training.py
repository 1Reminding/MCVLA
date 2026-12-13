from pathlib import Path
import json,csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
P=Path(__file__).resolve().parent;R=json.loads((P/'training_comparison.json').read_text());C={'ec0':'#3776AB','ec1':'#D35535','e4':'#718176'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','savefig.facecolor':'white'})
fig,axs=plt.subplots(2,2,figsize=(14,9.5),gridspec_kw={'wspace':.24,'hspace':.48})
for arm in ['e4','ec0','ec1']:
 rr=list(csv.DictReader((P/f'{arm}_updates.csv').open()));x=np.array([int(r['update']) for r in rr]);w=np.array([float(r['wins']) for r in rr]);n=np.array([float(r['episodes']) for r in rr]);ent=np.array([float(r['entropy']) for r in rr])
 sr=np.array([w[max(0,i-9):i+1].sum()/n[max(0,i-9):i+1].sum() for i in range(150)]);ee=np.array([ent[max(0,i-9):i+1].mean() for i in range(150)])
 axs[0,0].plot(x,100*sr,color=C[arm],lw=1.8,label=arm+(' (sequence 1)' if arm=='ec1' else ' (sequence 0)'))
 axs[0,1].plot(x,ee,color=C[arm],lw=1.8,label=arm)
for ax in axs[0]:
 for s in [25,50,75,100,125]:ax.axvline(s+.5,color='#999999',ls='--',lw=.7,alpha=.5)
 ax.axvspan(100.5,150,color='#efc3b7',alpha=.13);ax.set_xlim(1,150);ax.set_xlabel('Completed RL update');ax.grid(alpha=.17);ax.legend(loc='lower right',fontsize=9)
axs[0,0].set(title='A  All 150 RL updates: late EC1 gains are smaller',ylabel='Training success (%)',ylim=(35,90))
axs[0,1].set(title='B  Logged entropy: similar endpoints',ylabel='Token-mean entropy',ylim=(.42,.62))
labels=['initial']+[q for k in range(1,7) for q in [f'pre{k}',f'post{k}']];ax=axs[1,0]
for arm in ['e4','ec0','ec1']:
 dd={r['point']:r for r in R['diagnostics'] if r['arm']==arm};xx=[i for i,k in enumerate(labels) if k in dd];yy=[dd[labels[i]]['wins'] for i in xx]
 ax.plot(xx,yy,'s--' if arm=='e4' else 'o-',color=C[arm],lw=1.5,ms=4,label=arm)
 if arm=='ec1':
  for i,y in zip(xx,yy):
   if i in [4,8,9,10,11]:ax.annotate(str(y),(i,y),xytext=(0,7 if i%2 else -14),textcoords='offset points',ha='center',color=C[arm],fontsize=9)
ax.set_xticks([0,2,4,6,8,10,11,12],['Start','25 post','50 post','75 post','100 post','125 post','150 pre','150 post'],rotation=30,ha='right',fontsize=9)
ax.axvspan(11.75,12.25,color='#dddddd',alpha=.45)
ax.annotate('EC1 final SFT: 51 to 44\nNo consecutive-drop stop',xy=(12,44),xytext=(7.7,54.5),fontsize=9,color='#555555',arrowprops=dict(arrowstyle='->',color='#777777'))
ax.set(title='C  Health checks complete: local SFT effects fluctuate',ylabel='Successful episodes / 64',ylim=(25,58));ax.grid(axis='y',alpha=.17);ax.legend(loc='lower right',fontsize=9)
ax=axs[1,1];fam=['craft3x3','craft2x2','mine','kill','smelt'];names=['Craft 3x3','Craft 2x2','Mining','Combat','Smelting'];x=np.arange(5)
for arm,offset in [('ec0',-.18),('ec1',.18)]:
 rr=[next(r for r in R['training_families'] if r['arm']==arm and r['stage']==6 and r['family']==f) for f in fam];ys=[100*r['rate'] for r in rr];bars=ax.bar(x+offset,ys,.34,color=C[arm],label=arm)
 for bar,y in zip(bars,ys):ax.text(bar.get_x()+bar.get_width()/2,y+1,f'{y:.1f}',ha='center',fontsize=8)
ax.set_xticks(x,names,rotation=15,ha='right',fontsize=9);ax.set(title='D  Last segment: differences remain within categories',ylabel='Training success (%)',ylim=(0,101));ax.legend(loc='upper right',fontsize=9);ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True)
fig.suptitle('EC1 complete: late training fluctuations coexist with stronger final evaluation',fontsize=15,weight='bold',y=.985)
fig.text(.5,.035,'Top: trailing 10-update means; shaded area = last two RL segments. Training sequences differ, including tasks within categories.\nHealth checks cover 32 training tasks x 2 episodes, no smelting or unseen tasks. Formal unseen gain vs e4: +9.37pp [6.46, 12.36]; continuation gate passed.',ha='center',fontsize=10,color='#444444')
fig.subplots_adjust(top=.91,bottom=.15)
for ext in ['png','pdf']:fig.savefig(P/f'final_training_curves.{ext}',dpi=180,bbox_inches='tight')
print(str(P/'final_training_curves.png'))
