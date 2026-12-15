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
sys.argv=['verify','minedojo300']
import ec_benchmark_queue as q
from ec_robust_plan import sha,ec
meta=read(root/'complete.json')
assert meta==read(root/'status.json') and meta['phase']=='minedojo300_complete' and not (root/'failure.json').exists()
assert meta['formal']==2700 and meta['analysis_sha256']==sha(folder/'analysis.json')
assert meta['models']==models and q.load()==plan
assert q.suite.schedule()==plan
rec=read(root/'recovery.json')
assert meta['retained']==rec['retained']==496 and meta['restarted_partial']==len(rec['interrupted'])==40
assert sha(root/'recovery.json')==read(root/'process.json')['receipt']
assert rec['controller_sha256']==sha(project/'scripts/eval/ec_dojo_resume.py')
assert rec['plan_sha256']==sha(q.PLAN) and rec['cpu_sha256']==sha(q.CPU)
assert {t['trial_id'] for t in rec['interrupted']} <= set(rec['remainder_ids'])
tasks=plan['trials']
names={t['trial_id']:t for t in tasks}
assert len(names)==900
assert Counter(t['report_group'] for t in tasks)==dict(combat=600,harvest=300)
assert all(set(t['repeat_index'] for t in tasks if t['task_name']==name)=={0,1,2} for name in {t['task_name'] for t in tasks})
assert len({(t['reset_seed'],t['world_seed']) for t in tasks})==900
verified={}
stats={}
overview=[]
rows_by_model={}
for m in models:
 wdir=folder/m
 done=read(wdir/'complete.json')
 assert done['phase']=='model_complete' and done['completed']==done['scheduled']==900 and done['accepted_first_batch']
 assert done['engines']==len(done['children'])==8 and all(v==0 for v in done['children'].values())
 assert q.checkpoint(m)==q.receipt()['models'][m]
 verified[m]=q.validate_rows(wdir,plan,m)
 assert set(verified[m])==set(names)
 lookup={}
 for rank in range(8):
  w=wdir/f'worker{rank}'
  engine=read(w/'engine.json')
  assert engine['plan_sha256']==rec['plan_sha256'] and engine['options']['model']==str(q.MODELS[m])
  assert engine['gpu']==rank and engine['model']==m
  oldlines=(w/'results.jsonl').read_text().splitlines()
  starts=(w/'initializations.jsonl').read_text().splitlines()
  assert len(starts)==len(oldlines)
  if m=='GROW':
   prev=old/q.NAME/m/w.name
   after=root/'remainder'/q.NAME/m/w.name
   assert sha(prev/'results.jsonl')==rec['hashes'][str((prev/'results.jsonl').relative_to(old))]
   assert len((prev/'results.jsonl').read_text().splitlines())==rec['skips'][rank]
   assert (prev/'results.jsonl').read_text()+(after/'results.jsonl').read_text()==(w/'results.jsonl').read_text()
   assert [json.loads(x)['trial_id'] for x in (after/'results.jsonl').open()]==[k for k in rec['remainder_ids'] if names[k]['trial_index']%8==rank]
  for s,ln in zip(starts,oldlines):
   r=json.loads(ln)
   k=r['trial_id'];t=names[k]
   f=r['final_info']
   i=json.loads(s)
   assert i['trial_id']==k and f['initial']==i['info'] and r['attempt_count']==1 and r['status']=='complete'
   assert (r['world_seed'],r['reset_seed'],r['inference_seed'])==(t['world_seed'],t['reset_seed'],t['inference_seed'])
   assert 0<r['environment_action_steps']<=1000
   assert f['won']==r['success']==all(item['passed'] for item in f['evaluation']['criteria'])
   assert f['initial']['plan_sha256']==t['plan_sha256']
   lookup[k]=r
 assert len(lookup)==900
 rows_by_model[m]=lookup
 rr=list(lookup.values())
 stats[m]=dict(finished=done['utc'],requested_episodes=900,successful=sum(r['success'] for r in rr),
  calls=sum(r['inference_calls'] for r in rr),invalid_actions=sum(r['invalid_action_calls'] for r in rr),
  retries=sum(r['attempt_count']-1 for r in rr),outcomes=dict(Counter(r['final_info']['terminal_reason'] for r in rr)),
  ticks=sum(r['environment_action_steps'] for r in rr))
 print(m,stats[m],flush=True)
calculated=q.suite.summarize(verified)
for key,v in calculated.items():
 assert rep[key]==v,key
fields=['inventory','player_pos','equipped_items','kill_entity','health']
for t in tasks:
 key=t['trial_id']
 rr=[rows_by_model[m][key] for m in models]
 states=[r['final_info']['initial']['initial_state'] for r in rr]
 match={k+'_match':len({ec.signature(s[k]) for s in states})==1 for k in fields}
 match['full_match']=len({ec.signature(s) for s in states})==1
 overview.append(dict(id=key,task=t['task_name'],category=t['report_group'],trial=t['repeat_index'],index=t['trial_index'],
    world_seed=t['world_seed'],task_seed=t['reset_seed'],inference_seed=t['inference_seed'],
    goal=t['goal']['objects'][0],threshold=t['goal']['gte'],
    **match,**{m+'_hit':int(r['success']) for m,r in zip(models,rr)},
    **{m+'_ticks':r['environment_action_steps'] for m,r in zip(models,rr)},
    **{m+'_calls':r['inference_calls'] for m,r in zip(models,rr)}))
save_table('paired_episodes.csv',overview)
equal={k:sum(r[k] for r in overview) for k in match}
print('equal across 3',equal,flush=True)
dump('audit.json',dict(checkpoints=stats,matched_initial_fields=equal,formal=2700,verified=2700,common_valid=900,predecessor_retained=496,recovered=404,interrupted=40,analysis_sha256=meta['analysis_sha256'],plan_sha256=rec['plan_sha256']))

