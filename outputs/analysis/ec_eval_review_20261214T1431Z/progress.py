"""Count complete rows only, retaining the interrupted run's validated prefix."""
from pathlib import Path
from datetime import datetime,timezone
import json,sys,os,csv
from collections import Counter, defaultdict
import numpy as np
out=Path(__file__).resolve().parent
root=out.parents[2]
sys.path.insert(0,str(root/'scripts/eval'))
sys.argv=['review','minedojo300']
import ec_benchmark_queue as q
original=q.OUT
new=root/'outputs/eval/ec_minedojo300_20261214r1'
plan=q.load_plan()
rec=q.read(new/'recovery.json')
status=q.read(new/'status.json')
assert q.ticks(q.read(new/'process.json')['pid'])==q.read(new/'process.json')['proc_start_ticks'] or (new/'complete.json').exists()
print(status['utc'],status['phase'],status.get('model'),status.get('completed'),status.get('engines'),status.get('accepted_first_batch'))
def head(f,limit):
 if not f.is_file():return []
 return q.prefix(f,limit)
data={}
coverage=[]
errors=[]
for rank,n in enumerate(rec['skips']):
 trials=plan['trials'][rank::8]
 old=original/q.NAME/'GROW'/f'worker{rank}'
 w=new/'remainder'/q.NAME/'GROW'/f'worker{rank}'
 st=q.read(w/'status.json') if (w/'status.json').is_file() else {'completed':0}
 before=head(old/'results.jsonl',n)
 newly=head(w/'results.jsonl',st['completed'])
 assert len(before)==n and len(newly)==st['completed']
 observed=head(w/'initializations.jsonl',300)
 if (w/'infra_attempts.jsonl').exists():errors+=head(w/'infra_attempts.jsonl',300)
 last=None
 if (w/'requests.jsonl').exists():
  last=round(datetime.now(timezone.utc).timestamp()-(w/'requests.jsonl').stat().st_mtime,1)
 for i,r in enumerate(before+newly):
  t=trials[i]
  q.suite.terminal(t,r['final_info'])
  assert r['trial_id']==t['trial_id'] and r['trial_id'] not in data and r['model_id']=='GROW' and r['task']==t['task_name']
  assert all(r[k]==t[k] for k in ['world_seed','inference_seed','reset_seed','trial_index','repeat_index','report_group','record_id'])
  assert r['success']==r['final_info']['won'] and r['environment_action_steps']==r['final_info']['step_count']
  data[r['trial_id']]=r
 coverage.append(dict(gpu=rank,prefix=n,new=len(newly),observed_starts=len(observed),last_request_mtime_age_s=last))
print('progress',[(r['gpu'],r['new'],r['observed_starts'],r['last_request_mtime_age_s']) for r in coverage])
def stats(rows):
 valid=[r for r in rows if r['status']=='complete']
 count=Counter(r['task'] for r in valid)
 hits=[r for r in valid if r['success']]
 complete=[r for r in valid if count[r['task']]==3]
 return dict(rows=len(rows),valid=len(valid),hits=len(hits),raw=round(100*len(hits)/len(valid),3) if valid else None,
             tasks=len(count),tasks_with_three=len(complete)//3,all_three_pct=round(100*sum(r['success'] for r in complete)/len(complete),3) if complete else None,
             steps=round(np.mean([r['environment_action_steps'] for r in hits]),1) if hits else None,
             invalid_actions=sum(r['invalid_action_calls'] for r in rows),calls=sum(r['inference_calls'] for r in rows),
             retries=sum(r['attempt_count']-1 for r in rows))
results={g:stats([r for r in data.values() if g=='all' or r['report_group']==g]) for g in ('all','combat','harvest')}
print('GROW',results)
snapshot=dict(utc=datetime.now(timezone.utc).isoformat(),workers=coverage,errors=len(errors),status=status,results=results,
              interrupted_restarted_separate=len(rec['interrupted']),partial_requests_separate=sum(r['observed_requests'] for r in rec['interrupted']))
print('errors',len(errors),'previous_partial_requests',snapshot['partial_requests_separate'])
q.write(out/'minedojo_snapshot.json',snapshot)
if errors:print([r['reason'][-160:] for r in errors][:3])

