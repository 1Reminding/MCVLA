"""Render milestone sequences at decision boundaries, not reconstructed game frames."""
from pathlib import Path
import csv,itertools
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parent
with (D/'first_eligible_heldout.csv').open() as f: data=list(csv.DictReader(f))
assert len(data)==32 and {q['task'] for q in data}=={'craft_item:baked_potato'}
seeds=sorted({int(q['seed']) for q in data})
assert seeds==list(range(40000003,40000011))
base='#142b41'; shade='#435a70'; green='#06775f'; orange='#bf4f25'
colors=['#cdd4d9','#f3deb7','#eca34a','#5186bb','#61bfab','#b94249']
labels=['Unresolved / closed','Furnace / not loaded','Input or fuel','Loaded / smelting','Output visible','Other station']
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.edgecolor':'#ccd7e0','ytick.color':shade,'xtick.color':shade,'text.color':base,'axes.labelcolor':shade})
fig=plt.figure(figsize=(13.4,8.4))
fig.text(.036,.944,'Baked potato   /   all eight matched development trials',size=18,weight='bold')
fig.text(.036,.899,'Task outside the additional RL pool     •     Four final checkpoints at 150 updates     •     Trial labels match across panels',size=11.3,color=shade)
for row, ms in enumerate([['e4','ec0'],['e4b','ec1']]):
    for col,m in enumerate(ms):
        ax=fig.add_axes([.069+col*.49,.568-row*.34,.397,.249])
        rows=[x for x in data if x['model']==m]
        assert len(rows)==8 and [int(q['seed']) for q in rows]==seeds
        n=sum(int(x['won']) for x in rows)
        ax.text(0,1.076,('RL' if not col else 'EC')+'   ·   '+m+'   /   sequence '+str(row),fontsize=12.4,weight='bold',transform=ax.transAxes)
        ax.text(1,1.076,str(n)+' / 8 successful',fontsize=11.5,color=green if col else shade,ha='right',weight='bold',transform=ax.transAxes)
        for i,q in enumerate(rows):
            y=7-i
            turns=int(q['turns'])
            assert len(q['ms'])==len(q['gui'])==len(q['wrong_station'])==turns+1
            state=[]
            for milestone,gui,wrong in zip(q['ms'][:-1],q['gui'][:-1],q['wrong_station'][:-1]):
                j=0 if not int(gui) or milestone=='0' else {'1':1,'2':2,'3':2,'4':3,'5':3,'6':4,'7':5,'9':4}[milestone]
                if int(wrong) or milestone=='7': j=5
                state.append(j)
            start=0
            for code,ticks in itertools.groupby(state):
                span=len(list(ticks))
                ax.broken_barh([(start,span)],(y-.334,.668),facecolors=colors[code],edgecolors='none',linewidth=0)
                start+=span
            if int(q['won']):
                ax.plot(turns,y,'o',ms=5.8,mec='white',mew=.65,mfc=green,clip_on=False)
            else:
                ax.plot(turns,y,'x',ms=5.5,mew=1.4,color=base,clip_on=False)
        ax.set(ylim=(-.56,7.57),xlim=(0,150),xticks=range(0,151,25),yticks=range(8),yticklabels=['T'+str(i) for i in range(8,0,-1)])
        ax.grid(axis='x',color='#e2eaf0',lw=.65);ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=4,labelsize=9.4)
        if row:ax.set_xlabel('Policy calls since reset',size=10.3)
legend=[Patch(facecolor=c,label=l) for c,l in zip(colors,labels)]
legend+=[Line2D([0],[0],lw=0,marker='o',color=green,ms=6,label='Success'),Line2D([0],[0],lw=0,marker='x',color=base,ms=6,label='Timeout')]
fig.legend(handles=legend,ncol=4,loc='center',bbox_to_anchor=(.5,.117),frameon=False,fontsize=10.4,columnspacing=2.7,handlelength=1.65,handletextpad=.65)
fig.text(.036,.045,'Each band shows an inferred GUI state before a policy call (up to four actions). Terminal outcomes use the task verifier.',size=10.2,color=shade)
fig.text(.036,.018,'First eligible target in alphabetical order. Each trial has a common seed, task configuration and initial state digest across all four models.',size=10.2,color=shade)
for f,dp in [('smelt_timeline.pdf',180),('smelt_timeline.png',175),('preview.png',88)]:fig.savefig(D/f,dpi=dp)

