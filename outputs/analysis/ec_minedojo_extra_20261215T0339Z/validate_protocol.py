"""CPU only. Inspect the actual frozen inputs and exercise six-model aggregation in a temporary directory."""
from pathlib import Path
import sys,os,json,tempfile
from datetime import datetime,timezone
from collections import Counter
out=Path(__file__).resolve().parent
root=out.parents[2]
sys.path.insert(0,str(root/'scripts/eval'))
sys.argv=['audit','minedojo300']
import ec_dojo_extra_retry as retry
from ec_dojo_extra import q,read,write,sha,previous_rows,EXTRA,BASELINE,ALL,PREVIOUS,OLD_PLAN
from ec_dojo_extra import summarize,finish
from ec_robust_plan import ROOT
import numpy as np
data=previous_rows()
orig=read(OLD_PLAN)
retry.configure()
retry.extra.install()
plan=q.load()
assert read(q.OUT/'process.json')['receipt']==sha(q.CPU)
assert orig==dict(plan,models=BASELINE)
assert [k for k in orig if orig[k]!=plan[k]]==['models']
assert q.load_plan()['models']==EXTRA==['e4','e4b','ec0']
assert q.suite.schedule()==plan
assert q.suite.test_protocol(plan)['passed']
trials=plan['trials']
ids={t['trial_id'] for t in trials}
assert len(ids)==900 and len({t['task_name'] for t in trials})==300
for t in trials:
 for m in BASELINE:
  r=data[m][t['trial_id']]
  assert all(r[k]==t[k] for k in ('world_seed','inference_seed','reset_seed','record_id','report_group','trial_index','repeat_index'))
  assert r['task']==t['task_name']
for arm in ALL:
 assert q.checkpoint(arm)==q.receipt()['models'][arm]
assert all(read(q.CPU.parent/'models.json')['models'][a]==q.receipt()['models'][a] for a in EXTRA)
assert [len(trials[k::8]) for k in range(8)]==[113]*4+[112]*4
assert all(sorted(t['repeat_index'] for t in trials if t['task_name']==name)==[0,1,2] for name in {t['task_name'] for t in trials})
# Exercise aggregation with synthetic zero/one rows at these 900 keys. This does not evaluate a model.
fake={}
for j,m in enumerate(ALL):
 fake[m]={t['trial_id']:dict(t,task=t['task_name'],success=bool((i+j)%3==0),status='complete',
        environment_action_steps=100+(i%50),attempt_count=1) for i,t in enumerate(trials)}
with tempfile.TemporaryDirectory() as directory:
 temp=Path(directory)
 (temp/'minedojo300').mkdir()
 retry.extra.OUT=temp
 finish(fake,0)
 result=read(temp/'minedojo300/analysis.json')
 assert len(result['models'])==8 and result['retained_per_model']==900
 assert np.isclose(result['comparisons']['EC150-RL150']['overall']['delta_pp'],0.)
 assert all(abs(x['overall']['ASR']-1/3)<1e-10 for x in result['models'].values())
 fake['e4b'][trials[200]['trial_id']]['status']='invalid'
 fake['ec0'][trials[100]['trial_id']]['status']='invalid'
 fake['ecL'][trials[200]['trial_id']]['status']='invalid'
 s=summarize(fake)
 assert s['invalid']['union_trials']==2 and s['retained_per_model']==898
 assert not (q.OUT/'complete.json').exists()
cert=dict(utc=q.ec.stamp(),plan_fields_changed=['models'],matched_formal_baseline_episodes=2700,full_replay=len(trials),
   count_by_rank=[len(trials[k::8]) for k in range(8)],unique_world_task_pairs=len({(t['world_seed'],t['reset_seed']) for t in trials}),
   category_trials=dict(Counter(t['report_group'] for t in trials)),models=EXTRA,protocol_tests=True,
   comparison_mask_and_export_tests=True,extra_simulator_steps=0,plan_sha256=sha(q.PLAN),trial_sha256=plan['trials_sha256'])
write(out/'cpu_validation.json',cert)
print(cert)

