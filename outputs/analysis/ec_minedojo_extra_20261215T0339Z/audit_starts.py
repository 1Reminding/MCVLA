"""Verify a live first allocation against the previously scored checkpoints; no GPU use."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import itertools,json,math,os,sys
out=Path(__file__).resolve().parent
root=out.parents[2]
sys.path.insert(0,str(root/'scripts/eval'))
model=sys.argv[1] if len(sys.argv)>1 else 'e4'
sys.argv=['startup','minedojo300']
import ec_dojo_extra_retry as retry
from ec_dojo_extra import q,read,write,sha,PREVIOUS,BASELINE,EXTRA,OLD_PLAN
retry.configure()
retry.extra.install()
assert model in EXTRA
p=q.OUT/q.NAME/model
plan=q.load()
assert dict(read(OLD_PLAN),models=EXTRA)==plan
assert q.checkpoint(model)==q.receipt()['models'][model]
checks=[]
deltas={m:Counter() for m in BASELINE}
results=[]
for rank in range(8):
 loc=p/f'worker{rank}'
 ref={m:PREVIOUS/q.NAME/m/f'worker{rank}' for m in BASELINE}
 engine=read(loc/'engine.json')
 assert engine['options']['model']==str(q.MODELS[model])
 for m,w in ref.items():
  expected=read(w/'engine.json')
  assert dict(expected['options'],model=str(q.MODELS[model]))==engine['options']
 tt=plan['trials'][rank::8][:8]
 starts=q.prefix(loc/'initializations.jsonl',8)
 calls=q.prefix(loc/'requests.jsonl',8)
 completed=q.prefix(loc/'results.jsonl',8)
 assert len(tt)==len(starts)==len(calls)==8
 gold={m:list(zip(q.prefix(w/'initializations.jsonl',8),q.prefix(w/'requests.jsonl',8))) for m,w in ref.items()}
 for index,(t,s,r) in enumerate(zip(tt,starts,calls)):
  k=t['trial_id']
  assert s['trial_id']==r['trial_id']==k and r['turn']==0 and not s['info'].get('infra_error')
  assert r['sampling_seed']==t['inference_seed'] and 0<len(r['output_token_ids'])<=1024 and r['image_size']==[640,360]
  a=s['info']
  q.suite.verify_initial(t,a)
  fields=['inventory','equipped_items','health','kill_entity']
  distances=[]
  for m in BASELINE:
   oldstart,oldcall=gold[m][index]
   b=oldstart['info']
   assert oldstart['trial_id']==oldcall['trial_id']==k
   assert all(a[field]==b[field] for field in ['world_seed','task_rng_seed','plan_sha256','initial_tick','image_size'])
   assert all(r[field]==oldcall[field] for field in ['sampling_seed','prompt_token_ids','prompt_sha256','image_size','turn'])
   for key in fields+['player_pos']:
    deltas[m][key]+=int(a['initial_state'][key]!=b['initial_state'][key])
   pos=lambda item:[item['initial_state']['player_pos'][axis] for axis in ('x','y','z')]
   distances.append(math.dist(pos(a),pos(b)))
  checks.append(dict(id=k,rank=rank,world=t['world_seed'],reset=t['reset_seed'],inference=t['inference_seed'],
                 input_sha256=r['prompt_sha256'],rgb_std=a['rgb_std'],initial_max_distance=max(distances)))
 if len(completed)==8:
  turns=Counter()
  ids={t['trial_id']:t for t in tt}
  with (loc/'requests.jsonl').open() as stream:
   for line in stream:
    if not line.endswith('\n'):break
    row=json.loads(line)
    if row['trial_id'] not in ids:break
    key=row['trial_id']
    assert row['turn']==turns[key]
    assert row['sampling_seed']==q.suite.sampling_kwargs(ids[key],turns[key])['seed']
    turns[key]+=1
  for row,t in zip(completed,tt):
   assert row['trial_id']==t['trial_id'] and row['model_id']==model
   assert all(row[k]==t[k] for k in ['trial_index','world_seed','reset_seed','repeat_index','inference_seed'])
   q.suite.terminal(t,row['final_info'])
   assert row['inference_calls']==turns[t['trial_id']]
   assert row['environment_action_steps']==row['final_info']['step_count']<=1000
   assert row['success']==row['final_info']['won']
   results.append(row)
assert len(checks)==64 and len({a['id'] for a in checks})==64
summary=dict(model=model,utc=q.ec.stamp(),references=BASELINE,engine_options_matched=8,
    first_inputs=len(checks),reference_comparisons=len(checks)*len(BASELINE),matched_trials_sha256=plan['trials_sha256'],
    min_rgb_std=min(a['rgb_std'] for a in checks),max_position_difference=max(a['initial_max_distance'] for a in checks),
    differences=deltas,terminal_rows=len(results),valid=sum(a['status']=='complete' for a in results),
    counted_calls=sum(a['inference_calls'] for a in results),invalid_actions=sum(a['invalid_action_calls'] for a in results),
    retries=sum(a['attempt_count']-1 for a in results),successes=sum(a['success'] for a in results),
    by_group=dict(Counter(a['report_group'] for a in results)),first_batch_accepted=(p/'first_batch.json').exists())
print(json.dumps(summary,ensure_ascii=False))
write(out/(model+('_first64.json' if len(results)==64 else '_inputs.json')),dict(summary=summary,records=checks))

