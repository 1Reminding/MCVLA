"""Independent paired MineDojo-300 audit. Run in the project environment."""
from pathlib import Path
import os,sys,json,csv,hashlib
from collections import Counter,defaultdict
from itertools import combinations
from datetime import datetime,timezone
out=Path(__file__).resolve().parent
root=out.parents[2]
prior=root/'outputs/eval/ec_minedojo300_20261214r1'
extra=root/'outputs/eval/ec_minedojo300_extra_20261215r1'
sys.path.insert(0,str(root/'scripts/eval'))
models=['GROW','e4','e4b','ec0','ec1','ecL']
baseline=['GROW','ec1','ecL']
def source(m):
    return (prior if m in baseline else extra)/'minedojo300'/m
def load(p):return json.loads(p.read_text())
def save(name,data):
    (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def table(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
plan=load(extra/'preparation/plan.json')
ref=load(extra/'minedojo300/analysis.json')

import math
import numpy as np
sys.argv=['verify','minedojo300']
import ec_dojo_extra_retry as retry
from ec_dojo_extra import q,previous_rows,summarize,OLD_PLAN,BASELINE,EXTRA
from ec_robust_plan import sha
stamp=datetime.now(timezone.utc).isoformat()
c=load(extra/'complete.json')
assert c==load(extra/'status.json') and c['phase']=='minedojo300_extra_complete' and c['formal']==2700 and c['combined']==5400
assert c['analysis_sha256']==sha(extra/'minedojo300/analysis.json') and (extra/'guard_restored.json').is_file()
assert not (extra/'failure.json').exists()
assert plan==dict(load(OLD_PLAN),models=EXTRA)
for d in [extra,prior]:
    assert load(d/'complete.json')['analysis_sha256']==sha(d/'minedojo300/analysis.json')
data=previous_rows()
retry.configure()
retry.extra.install()
assert q.load()==plan and q.suite.schedule()==plan
assert q.suite.validate(plan) is None
for m in EXTRA:
    data[m]=q.validate_rows(source(m),plan,m)
calc=summarize(data)
for k,v in calc.items():assert v==ref[k],k
assert calc['invalid']['union_trials']==0 and calc['retained_per_model']==900
assert set(data)==set(models)
trials=plan['trials']
assert len({t['trial_id'] for t in trials})==900
assert Counter(t['report_group'] for t in trials)=={'combat':600,'harvest':300}
assert {t['repeat_index'] for t in trials}=={0,1,2}
assert all(v==3 for v in Counter(t['task_name'] for t in trials).values())
assert len(set((t['world_seed'],t['reset_seed']) for t in trials))==900
checkpoint_meta={}
states=defaultdict(dict)
for m in models:
    d=source(m)
    done=load(d/'complete.json')
    assert done['completed']==done['scheduled']==900 and done['accepted_first_batch'] and not done['invalid']
    assert len(done['children'])==8 and all(v==0 for v in done['children'].values())
    assert q.checkpoint(m)==q.receipt()['models'][m]
    if m in EXTRA:
        assert q.checkpoint(m)==load(extra/'preparation/models.json')['models'][m]
    terminals=Counter()
    for rank in range(8):
        worker=d/f'worker{rank}'
        engine=load(worker/'engine.json')
        opts=load(source('ec1')/f'worker{rank}'/'engine.json')['options']
        assert engine['options']==dict(opts,model=str(q.MODELS[m]))
        assert engine['model']==m and engine['gpu']==rank
        starts=list(map(json.loads,(worker/'initializations.jsonl').open()))
        raw=list(map(json.loads,(worker/'results.jsonl').open()))
        assert len(raw)==len(starts)==len(trials[rank::8])
        for t,i,r in zip(trials[rank::8],starts,raw):
            k=t['trial_id']
            assert k==i['trial_id']==r['trial_id'] and r['world_seed']==t['world_seed']
            assert r['status']=='complete' and r['attempt_count']==1 and r['inference_calls']<=r['environment_action_steps']<=min(4*r['inference_calls'],1000)
            inf=r['final_info']
            assert inf['initial']==i['info']
            assert inf['evaluation']['success']==r['success'] and t['plan_sha256']==i['info']['plan_sha256']
            assert r['success']==all(x['passed'] for x in inf['evaluation']['criteria'])
            states[k][m]=inf['initial']['initial_state']
            terminals[inf['terminal_reason']]+=1
    vals=list(data[m].values())
    checkpoint_meta[m]=dict(utc=done['utc'],terminal=terminals,retries=done['retries'],
        total_ticks=sum(r['environment_action_steps'] for r in vals),
        total_requests=sum(r['inference_calls'] for r in vals),invalid_calls=sum(r['invalid_action_calls'] for r in vals),
        full_1000=sum(r['environment_action_steps']==1000 for r in vals))
    print(m,checkpoint_meta[m])
paired=[]
for t in trials:
    k=t['trial_id']
    init=states[k]
    positions=[[init[m]['player_pos'][x] for x in ('x','y','z')] for m in models]
    distances=[math.dist(a,b) for a,b in combinations(positions,2)]
    same={a+'_matches':int(len({q.ec.signature(init[m][a]) for m in models})==1) for a in ('inventory','equipped_items','player_pos','health','kill_entity')}
    assert len(init)==6
    paired.append(dict(task=t['task_name'],episode=k,category=t['report_group'],repeat=t['repeat_index'],world_seed=t['world_seed'],
        reset_seed=t['reset_seed'],inference_seed=t['inference_seed'],max_initial_position_delta=max(distances),
        **same,full_match=int(len({q.ec.signature(z) for z in init.values()})==1),
        **{m+'_hit':int(data[m][k]['success']) for m in models},
        **{m+'_steps':data[m][k]['environment_action_steps'] for m in models}))
table('paired_episodes.csv',paired)
matches={v:sum(r[v] for r in paired) for v in [*same,'full_match']}
max_diff=max(r['max_initial_position_delta'] for r in paired)
print('initial matches',matches,'maximum distance',max_diff)
save('verified.json',dict(utc=stamp,checked=5400,common_valid=900,task_count=300,models=checkpoint_meta,
          initial_matches=matches,maximum_initial_distance=max_diff,plan_hash=sha(q.PLAN),
          trial_hash=plan['trials_sha256'],official_result_hash=c['analysis_sha256'],official_recomputed=True))

