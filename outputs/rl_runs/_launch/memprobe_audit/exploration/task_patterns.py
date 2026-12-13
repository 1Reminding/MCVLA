import json,sys,collections
from pathlib import Path
import numpy as np
ROOT=Path.cwd();sys.path.insert(0,str(ROOT/'scripts/rl'))
from analyze_clean import model,weighted_cluster_ci
meta=json.load(open('configs/atlas_meta.json'));cat=meta['category'];pool=meta['pool_sizes']
test=set(json.load(open('configs/clean_test_tasks.json')));trained=set(json.load(open('configs/clean_eval_trained_tasks.json')))
models={n:model(n,cat,test,trained) for n in ['', 'c0g','ma','mb']}
for m in models.values():m['all']={**m['unseen'],**m['trained']}
def tasks(d):
 out=collections.defaultdict(list)
 for k,(t,f,y) in d.items():out[t].append(y)
 assert all(len(v)==8 for v in out.values())
 return {k:int(sum(v)) for k,v in out.items()}
def stats(d):
 ts=tasks(d); vals=np.array(list(ts.values())); nf=np.sum(8-vals)
 return {'tasks':len(vals),'episodes':len(vals)*8,'successes':int(vals.sum()),'pass1':float(vals.mean()/8),'pass8':float(np.mean(vals>0)),'all8':int(np.sum(vals==8)),'zero8':int(np.sum(vals==0)),'mixed':int(np.sum((vals>0)&(vals<8))),'failed_eps':int(nf),'failed_eps_on_success_capable_tasks':int(np.sum((8-vals)[vals>0])),'frac_failures_on_success_capable_tasks':float(np.sum((8-vals)[vals>0])/nf)}
result={}
for split in ['unseen','trained','all']:
 ds={n:m[split] for n,m in models.items()};ts={n:tasks(d) for n,d in ds.items()};keys=set(ds['ma']);assert all(set(d)==keys for d in ds.values())
 report={'models':{n or 'GROW':stats(d) for n,d in ds.items()},'families':{},'independent_grow_difficulty':{},'task_delta':{},'transitions':{},'episode_disagreement':{}}
 for fam in pool:
  dd={n:{k:v for k,v in d.items() if v[1]==fam} for n,d in ds.items()}
  report['families'][fam]={n or 'GROW':stats(d) for n,d in dd.items()}
  delta=np.array([ts['mb'][t]-ts['ma'][t] for t in ts['ma'] if cat[t]==fam]);report['families'][fam]['B_minus_A_task_distribution']={'positive':int(sum(delta>0)),'negative':int(sum(delta<0)),'equal':int(sum(delta==0)),'mean_pp':float(delta.mean()/8*100)}
 for n0,n1 in [('', 'c0g'),('c0g','ma'),('ma','mb')]:
  nnew=[t for t in ts[n0] if ts[n0][t]==0 and ts[n1][t]>0];lost=[t for t in ts[n0] if ts[n0][t]>0 and ts[n1][t]==0]
  report['transitions'][f'{n0 or "GROW"}_to_{n1}']={'newly_solved_tasks':len(nnew),'lost_solved_tasks':len(lost),'new_family':dict(collections.Counter(cat[t] for t in nnew)),'lost_family':dict(collections.Counter(cat[t] for t in lost))}
 for n0,n1 in [('ma','mb'),('c0g','ma'),('c0g','mb')]:
  c=collections.Counter((ds[n0][k][2],ds[n1][k][2]) for k in keys)
  report['episode_disagreement'][f'{n0}_vs_{n1}']={'both_success':c[(1.,1.)],'both_fail':c[(0.,0.)],'first_only':c[(1.,0.)],'second_only':c[(0.,1.)],'disagree_frac':(c[(1.,0.)]+c[(0.,1.)])/len(keys),'oracle_union_rate':1-c[(0.,0.)]/len(keys)}
 delta=np.array([ts['mb'][t]-ts['ma'][t] for t in ts['ma']]);report['task_delta']={'positive':int(sum(delta>0)),'negative':int(sum(delta<0)),'equal':int(sum(delta==0)),'hist_counts':dict(collections.Counter(map(int,delta)))}
 for lo,hi in [(0,0),(1,3),(4,7),(8,8)]:
  names={t for t,y in ts[''].items() if lo<=y<=hi}; dd={n:{k:v for k,v in d.items() if v[0] in names} for n,d in ds.items()}
  if not names:continue
  a,b=dd['ma'],dd['mb'];diff=np.mean([b[k][2]-a[k][2] for k in a]);ci=weighted_cluster_ci(a,b,pool)
  fvals={f:np.mean([b[k][2]-a[k][2] for k in a if a[k][1]==f]) for f in pool if any(v[1]==f for v in a.values())};w=sum(pool[f] for f in fvals);wd=sum(pool[f]*v for f,v in fvals.items())/w
  report['independent_grow_difficulty'][f'{lo}..{hi}']={'tasks':len(names),'family_tasks':dict(collections.Counter(cat[t] for t in names)),'A_pass1':float(np.mean([v[2] for v in a.values()])),'B_pass1':float(np.mean([v[2] for v in b.values()])),'raw_B_minus_A_pp':float(diff*100),'reweighted_B_minus_A_pp':float(wd*100),'reweighted_ci95_pp':[float(x*100) for x in ci]}
 # Same tasks where every policy has no observed success.
 allzero=[t for t in ts['ma'] if all(v[t]==0 for v in ts.values())]
 report['all_four_models_zero']={'tasks':len(allzero),'family':dict(collections.Counter(cat[t] for t in allzero)),'task_names':allzero}
 result[split]=report
out=ROOT/'outputs/rl_runs/_launch/memprobe_audit/exploration/task_patterns.json';out.write_text(json.dumps(result,indent=2)+'\n')
for split,report in result.items():
 print('SPLIT',split)
 print('MODELS',json.dumps(report['models']))
 print('TASK_DELTA',json.dumps(report['task_delta']))
 print('TRANSITIONS',json.dumps(report['transitions']))
 print('DISAGREEMENT',json.dumps(report['episode_disagreement']))
 print('GROW_DIFFICULTY',json.dumps(report['independent_grow_difficulty']))
 print('ALL_FOUR_ZERO',json.dumps(report['all_four_models_zero']))
 for f,v in report['families'].items():print('FAM',f,json.dumps(v))
