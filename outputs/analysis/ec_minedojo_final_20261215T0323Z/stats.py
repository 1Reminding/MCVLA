import os,json,csv,sys,hashlib,time
from collections import Counter,defaultdict
from pathlib import Path
out=Path(__file__).resolve().parent
project=out.parents[2]
base=project/'outputs/eval'
sys.path.insert(0,str(project/'scripts/eval'))
root=base/'ec_minedojo300_20261214r1'
old=base/'ec_minedojo300_20261213'
folder=root/'minedojo300'
models=['GROW','ec1','ecL']
def read(p):return json.loads(p.read_text())
plan=read(old/'preparation/plan.json')
rep=read(folder/'analysis.json')

def save_table(filepath,rows):
 with (out/filepath).open('w',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
  w.writeheader()
  w.writerows(rows)
def dump(name,data):
 (out/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

import numpy as np
import itertools
rows=list(csv.DictReader((out/'paired_episodes.csv').open()))
parts=['all','combat','harvest']
budget=[100,200,300,400,500,600,800,1000]
pairs=[('ec1','GROW'),('ecL','GROW'),('ecL','ec1')]
curves=[];scores=[];compare=[];by_task=[];groups={}
def ci(arr,den=None,scale=100.0):
 rng=np.random.default_rng(0)
 w=[]
 arr=np.asarray(arr,dtype=float)
 if den is None:den=np.ones_like(arr)
 for start in range(0,10000,250):
  idx=rng.integers(len(arr),size=(250,len(arr)))
  w.extend(scale*arr[idx].sum(axis=1)/den[idx].sum(axis=1))
 return tuple(map(float,np.quantile(w,[.025,.975])))
def build(rs):
 tasks=sorted(set(r['task'] for r in rs))
 def block(s,func=int):
  return np.array([func(r[s]) for r in rs]).reshape(len(tasks),-1)
 assert [r['task'] for r in rs]==[s for s in tasks for _ in range(3)]
 idx=block('trial')
 assert (idx==[0,1,2]).all()
 x={m:block(m+'_hit') for m in models}
 s={m:block(m+'_ticks') for m in models}
 return tasks,x,s

for g in parts:
 selection=sorted([r for r in rows if g=='all' or r['category']==g],key=lambda r:(r['task'],int(r['trial'])))
 tasks,x,s=build(selection)
 groups[g]={}
 if g!='all':
  for j,t in enumerate(tasks):
   by_task.append(dict(task=t,group=g,**{m:int(x[m][j].sum()) for m in models}))
 for m in models:
  i=x[m]; t=s[m]; hits=i.sum(1)
  y=100*np.cumsum(np.bincount(t[i==1],minlength=1001))/i.size
  groups[g][m]=y
  spec=rep['models'][m]['overall'] if g=='all' else rep['models'][m]['groups'][g]
  assert np.allclose([y[-1],np.mean(y[:-1])],[100*spec['ASR'],100*spec['normalized_AUC_0_1000']])
  scores.append(dict(group=g,model=m,n=i.size,hits=i.sum(),asr_pct=y[-1],n_tasks=len(tasks),
     FT_pct=100*np.mean(hits>0),tasks_1plus=sum(hits>0),tasks_2plus=sum(hits>=2),tasks_3of3=sum(hits==3),
     success_mean_ticks=t[i==1].mean(),success_median_ticks=np.median(t[i==1]),nauc_pct=np.mean(y[:-1]),
     **{'by_'+str(b):y[b] for b in budget}))
 for m,b in pairs:
  diff=(x[m]-x[b]).mean(1)
  ft=(x[m].sum(1)>0).astype(int)-(x[b].sum(1)>0).astype(int)
  pair=x[m]*x[b]
  steps=((s[m]-s[b])*pair).sum(1)
  time_diff=steps.sum()/pair.sum()
  lo,hi=ci(diff)
  tlo,thi=ci(steps,pair.sum(1),1.)
  flo,fhi=ci(ft)
  auc_diff=((1000-s[m])*x[m]-(1000-s[b])*x[b]).mean(1)/1000
  alo,ahi=ci(auc_diff)
  d=dict(group=g,contrast=m+'-'+b,net_successes=int(x[m].sum()-x[b].sum()),delta_pp=100*diff.mean(),ci_lo=lo,ci_hi=hi,
         task_wins=sum(diff>0),task_ties=sum(diff==0),task_losses=sum(diff<0),
         gained_tasks=sum(ft>0),lost_tasks=sum(ft<0),ft_delta_pp=100*ft.mean(),ft_ci_lo=flo,ft_ci_hi=fhi,
         only_method=int(np.sum((x[m]==1)&(x[b]==0))),only_base=int(np.sum((x[m]==0)&(x[b]==1))),both=int(pair.sum()),
         method_paired_ticks=s[m][pair==1].mean(),base_paired_ticks=s[b][pair==1].mean(),
         paired_step_difference=time_diff,step_ci_lo=tlo,step_ci_hi=thi,nauc_delta=auc_diff.mean()*100,nauc_ci_lo=alo,nauc_ci_hi=ahi)
  compare.append(d)
  if g=='all' and b=='GROW':
   assert np.allclose(rep['vs_GROW'][m]['ci95'],[lo/100,hi/100])
  print('%s %s + %d ASR %.2f [%.2f, %.2f] WTL %d/%d/%d both %d steps %.1f [%.1f, %.1f] AUC %.1f [%.1f,%.1f]'%(g,d['contrast'],d['net_successes'],d['delta_pp'],lo,hi,d['task_wins'],d['task_ties'],d['task_losses'],d['both'],time_diff,tlo,thi,d['nauc_delta'],alo,ahi))
 for k in range(1001):
  curves.append(dict(group=g,tick=k,**{m:groups[g][m][k] for m in models}))
 print(g,'tasks never solved by anyone',sum((x['ec1']+x['ecL']+x['GROW']).sum(1)==0))
print('Distribution',[(s['group'],s['model'],s['tasks_1plus'],s['tasks_2plus'],s['tasks_3of3']) for s in scores])
save_table('metrics.csv',scores)
save_table('comparisons.csv',compare)
save_table('curves.csv',curves)
save_table('tasks.csv',by_task)
# Check sensitivity to small observed differences in world position while retaining equal task weight.
stable=defaultdict(list)
for r in rows:
 if r['full_match']=='True':stable[r['task']].append(r)
assert len(stable)==300
subset={m:100*np.mean([np.mean([int(r[m+'_hit']) for r in tt]) for tt in stable.values()]) for m in models}
print('stable',subset)
dump('sensitivity.json',dict(fully_matched=sum(map(len,stable.values())),tasks=len(stable),scores=subset))
cross=[]
zero=read(base/'ec_phase2_all/extensions/ecL/analysis.json')
hard=read(base/'ec_robust_20261213/hard/analysis.json')
mini=read(base/'ec_mcu_mini_20261213/mini/analysis.json')
for m in models:
 cross.append(dict(model=m,All_zero=100*zero['models'][m]['all']['macro_ASR'],All_hard=100*hard['models'][m]['macro_ASR'],
   MCU_Mini=100*mini['models'][m]['overall']['ASR'],MineDojo_300=100*rep['models'][m]['overall']['ASR']))
save_table('cross_benchmark.csv',cross)
print(cross)

