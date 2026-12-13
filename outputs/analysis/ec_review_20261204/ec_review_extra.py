from pathlib import Path
import collections as C
import json,sys,math
import numpy as np
from scipy import stats as ss
ROOT=Path('/mnt/liyang/xingqinghua/MCVLA')
OUT=ROOT/'outputs/analysis/ec_review_20261204'
R=json.loads((OUT/'analysis.json').read_text())
G=json.loads((OUT/'paired_groups.json').read_text())
P=[g for g in G if 25<=g['round']<100]
E=[json.loads(l) for l in (OUT/'episodes_snapshot.jsonl').open()]
cat=json.loads((ROOT/'configs/atlas_meta.json').read_text())['category']
pool=json.loads((ROOT/'configs/atlas_meta.json').read_text())['pool_sizes']
fams=['craft3x3','craft2x2','mine','kill','smelt']
def av(x):
 x=list(x);return float(np.mean(x)) if x else None
def boot_rows(rows,field,key='task',n=6000):
 by=C.defaultdict(list)
 for r in rows: by[r[key]].append(r[field])
 v=list(by.values());a=np.array([sum(x) for x in v]);b=np.array([len(x) for x in v]);idx=np.random.default_rng(93).integers(len(v),size=(n,len(v)))
 return [float(x) for x in np.percentile(a[idx].sum(1)/b[idx].sum(1),[2.5,97.5])]

X={}
curves={}
for name,key in [('e4','a'),('ec0','b')]:
 curves[name]={str(k):av(1-(math.comb(8-int(round(g[key]*8)),k)/math.comb(8,k) if 8-int(round(g[key]*8))>=k else 0) for g in P) for k in [1,2,4,8]}
curves['coverage_delta_ci95_task']=boot_rows([dict(g,dcover=float(g['b']>0)-float(g['a']>0)) for g in P],'dcover')
curves['note']='Training groups:8rollouts per task and initialization under a changing policy; not final-checkpoint task pass@k.'
X['training_group_passk']=curves
X['group_transition_8wins']=[[sum(int(round(g['a']*8))==a and int(round(g['b']*8))==b for g in P) for b in range(9)] for a in range(9)]

# Stage-late effects are associations; the schedule changes task and seed.
def regression(rows,features):
 x=np.array([[1.]+features(g) for g in rows]); y=np.array([g['diff'] for g in rows]); inv=np.linalg.pinv(x.T@x)
 beta=inv@x.T@y; residual=y-x@beta; by=C.defaultdict(list)
 for i,g in enumerate(rows): by[g['task']].append(i)
 meat=np.zeros((x.shape[1],x.shape[1]))
 for ids in by.values():
  z=x[ids].T@residual[ids];meat+=np.outer(z,z)
 cov=inv@meat@inv*(len(by)/(len(by)-1))*((len(y)-1)/(len(y)-x.shape[1]));se=np.sqrt(np.maximum(np.diag(cov),0))
 critical=ss.t.ppf(.975,len(by)-1)
 return dict(n=len(rows),task_clusters=len(by),coef=beta.tolist(),se=se.tolist(),ci95=[[float(b-critical*s),float(b+critical*s)] for b,s in zip(beta,se)])
X['timing_regression']=dict(
 labels=['intercept','middle10','last10','stage3','stage4','craft2x2','mine','kill','smelt','prior_success','prior_success_squared'],
 fit=regression(P,lambda g:[float(5<=g['round']%25<15),float(g['round']%25>=15),float(g['stage']==3),float(g['stage']==4)]+[float(g['cat']==f) for f in fams[1:]]+[g['prior'],g['prior']**2]),
 note='Task-cluster robust exploratory regression; cannot isolate time-since-SFT causally.')

valid=[e for e in E if e['round']<100 and not e.get('infra_error') and not e.get('excluded_from_update')]
X['sft4_selection_decomposition']={}
for f in fams:
 es=[e for e in valid if e['arm']!='e4' and cat[e['task']]==f]; win=[e for e in es if e['won']>.5]
 X['sft4_selection_decomposition'][f]=dict(training_episodes=len(es),successes=len(win),success_rate=len(win)/len(es),mean_success_turns=av(e['turns'] for e in win),candidate_rows=sum(e['turns'] for e in win),selected_rows=R['sft']['4']['family_rows'][f],benchmark_fraction=pool[f]/sum(pool.values()))

X['discovered_tasks_at100']={}
for arm in ['e4','ec0']:
 es=[e for e in valid if (e['arm']=='e4')==(arm=='e4')]
 X['discovered_tasks_at100'][arm]={f:dict(seen=len({e['task'] for e in es if cat[e['task']]==f}),any_success=len({e['task'] for e in es if cat[e['task']]==f and e['won']>.5})) for f in fams}

# Match exact recorded initial state as a sensitivity analysis; keep real pair counts.
bb={(e['round'],e['env_id']):e for e in valid if e['arm']=='e4'}
ee={(e['round'],e['env_id']):e for e in valid if e['arm']!='e4'}
pkeys=[(g['round'],8*g['group']+j) for g in P for j in range(8)]
same=[k for k in pkeys if bb[k]['initial_state_sha256']==ee[k]['initial_state_sha256']]
rows=[dict(task=bb[k]['task'],delta=ee[k]['won']-bb[k]['won']) for k in same]
X['exact_recorded_state_pair_sensitivity']=dict(pairs=len(same),total=len(pkeys),e4=av(bb[k]['won'] for k in same),ec=av(ee[k]['won'] for k in same),delta=av(v['delta'] for v in rows),ci95_task=boot_rows(rows,'delta'))
X['primary_actual_environment_steps']={arm:sum(d[k]['steps'] for k in pkeys) for arm,d in [('e4',bb),('ec0',ee)]}
X['both_success_paired_speed']={}
for f in fams:
 keys=[k for k in pkeys if cat[bb[k]['task']]==f and bb[k]['won']>.5 and ee[k]['won']>.5]
 rows=[dict(task=bb[k]['task'],delta_steps=ee[k]['steps']-bb[k]['steps']) for k in keys]
 X['both_success_paired_speed'][f]=dict(pairs=len(keys),e4_steps=av(bb[k]['steps'] for k in keys),ec_steps=av(ee[k]['steps'] for k in keys),delta=av(v['delta_steps'] for v in rows),ci95_task=boot_rows(rows,'delta_steps'),note='Conditional on both sampled trajectories succeeding; descriptive post-treatment subset, not an unconditional causal speed effect.')

# Aggregate failure stages into broad interpretable bottlenecks, always using all trials.
X['bottleneck_rates']={}
for f in fams:
 rec={}
 for arm in ['e4','ec0']:
  d=R['behavior'][f][arm];fc=d['failure_stages'];n=d['episodes']
  if f=='mine': v={'never_detected_target':sum(c for k,c in fc.items() if k.startswith('0 ')),'visible_but_failed':sum(c for k,c in fc.items() if not k.startswith('0 '))}
  elif f=='kill':v={'no_detected_damage':sum(c for k,c in fc.items() if k.startswith('0 ')),'damage_but_not_killed':sum(c for k,c in fc.items() if not k.startswith('0 '))}
  elif f=='smelt':v={'not_fully_loaded':sum(c for k,c in fc.items() if k[0] in '0123w'),'loaded_or_burning':sum(c for k,c in fc.items() if k[0] in '45'),'result_not_taken':sum(c for k,c in fc.items() if k[0]=='6')}
  else:v={'nothing_placed':sum(c for k,c in fc.items() if k[0] in '01w'),'partial_grid':sum(c for k,c in fc.items() if k[0] in '23'),'result_not_taken':sum(c for k,c in fc.items() if k[0]=='4')}
  rec[arm]=dict(counts=v,rates={k:c/n for k,c in v.items()},n=n)
 X['bottleneck_rates'][f]=rec

# Official loader, same old development cohort, no new evaluations.
sys.path.insert(0,str(ROOT/'scripts/rl'))
from analyze_clean import model,evaluation_exclusions
names=['','c0g','c2g','c2b','ma','mb']
test=set(json.loads((ROOT/'configs/clean_test_tasks.json').read_text()));trained=set(json.loads((ROOT/'configs/clean_eval_trained_tasks.json').read_text()))
excluded,_=evaluation_exclusions(names)
models={name:model(name,cat,test,trained,excluded) for name in names}
hist={}
for name,m in models.items():
 out={}
 for split in ['unseen','trained','combined']:
  d=m[split] if split!='combined' else {**m['unseen'],**m['trained']}
  by=C.defaultdict(list)
  for task,family,won in d.values(): by[task].append(won)
  assert all(len(es)==8 for es in by.values())
  stats={}
  for f in fams:
   ts=[t for t in by if cat[t]==f]
   stats[f]=dict(tasks=len(ts),p1=av(av(by[t]) for t in ts),p8=av(any(by[t]) for t in ts),
                 failures=sum(8-sum(by[t]) for t in ts),failures_in_reachable_tasks=sum(8-sum(by[t]) for t in ts if any(by[t])))
  out[split]=dict(families=stats,weighted_p1=sum(pool[f]*stats[f]['p1'] for f in fams)/sum(pool.values()),weighted_p8=sum(pool[f]*stats[f]['p8'] for f in fams)/sum(pool.values()),
                 observed_reachable_failure_fraction=sum(s['failures_in_reachable_tasks'] for s in stats.values())/sum(s['failures'] for s in stats.values()))
 hist[name or 'GROW']=out
X['historical_passk']=hist
(OUT/'extra_analysis.json').write_text(json.dumps(X,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:v for k,v in X.items() if k!='historical_passk'},ensure_ascii=False,indent=1))
print('HISTORICAL_SUMMARY',json.dumps({m:{split:{k:v for k,v in d.items() if k!='families'} for split,d in row.items()} for m,row in hist.items()},ensure_ascii=False))
