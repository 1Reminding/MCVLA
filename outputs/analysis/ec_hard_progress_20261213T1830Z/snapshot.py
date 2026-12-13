"""Read verified hard runs and a consistent ec1 prefix. No queue files are changed."""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import sys, json, csv
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[2]/'scripts/eval'))
import ec_robust_report as report
import ec_robust_worker as worker
from ec_robust_plan import base, read, ec, GROUPS, OUT, write, require
plan=worker.load('hard')
models=plan['models'][:4]
assert models==['GROW','e4','e4b','ec0']
hard={m:report.rows_for(OUT/'hard',plan,m) for m in models}
zero_plan=base.frozen_check()
zero={m:report.rows_for(base.BASE,zero_plan,m,True) for m in models}
partial={}
rank_status=[]
for rank in range(8):
    w=OUT/'hard/ec1'/f'worker{rank}'
    st=read(w/'status.json')
    rank_status.append(st)
    trials=plan['trials'][rank::8]
    with (w/'results.jsonl').open() as f:
        for i in range(st['completed']):
            t=trials[i]
            r=json.loads(next(f)); info=r.pop('final_info')
            assert r['model_id']=='ec1' and r['suite']=='hard' and r['task']==t['task_name']
            assert all(r[k]==t[k] for k in ['trial_id','record_id','trial_index','repeat_index','reset_seed','inference_seed','report_group','report_category'])
            assert r['trial_id'] not in partial
            ec.terminal_accept(t,info)
            assert r['status']==('invalid' if info.get('eval_invalid') else 'complete')
            assert r['success']==bool(info.get('won')) and r['environment_action_steps']==info['step_count']
            if r['status']=='complete': r['initial']=worker.verify_initial(t,info)
            partial[r['trial_id']]=r
now=datetime.now(ZoneInfo('America/Los_Angeles')).isoformat()
valid,mask=report.metrics.common_cohort(hard)
t=report.table(valid)
both,cmask=report.metrics.common_cohort({**hard,**{'zero_'+m:v for m,v in zero.items()}})
ct=report.table(both)
counts=Counter(x['record_id'] for x in partial.values())
ids={tid for tid,x in partial.items() if counts[x["record_id"]]==3}
subset,pmask=report.metrics.common_cohort({m:{tid:r for tid,r in rows.items() if tid in ids} for m,rows in {**hard,'ec1':partial}.items()})
pt=report.table(subset)
def stats(rows):
    return dict(total=len(rows),groups=Counter(r["report_group"] for r in rows.values()),
                invalid=sum(r['status']=='invalid' for r in rows.values()),
                retry=sum(r['attempt_count']-1 for r in rows.values()),invalid_actions=sum(r['invalid_action_calls'] for r in rows.values()),
                successes=sum(r['success'] for r in rows.values()),
                tool_mismatches=sum(r['initial']['tool_matches'] is False for r in rows.values() if r['status']=='complete'))
def diagnostics(d):
    return dict(common=len(d['e4']),same_initial_inventory=sum(len({v[tid]['initial']['inventory_sha256'] for v in d.values()})==1 for tid in d['e4']))
def display(t):
    for m,v in t.items(): print(m,*[round(v['groups'][g]['ASR']*100,2) for g in GROUPS], 'macro',round(100*v['macro_ASR'],3),'curve', [round(a*100,2) for a in v["macro_by_budget"].values()], 'successful steps',round(v['overall']['Steps_success_pooled'],2))
print(now)
health={m:stats(rows) for m,rows in {**hard,'ec1':partial}.items()}
print("health", health, diagnostics(valid), diagnostics(subset))
print("hard",mask); display(t)
print("paired zero",cmask)
for m in models: print(m,*[round(ct[k]['macro_ASR']*100,3) for k in ['zero_'+m,m]],'drop',round(100*(ct['zero_'+m]['macro_ASR']-ct[m]['macro_ASR']),3))
print('matched interim',len(ids),pmask,Counter(v['report_group'] for v in subset['ec1'].values()))
display(pt)
def paired(d, weights):
    # Paired task-name bootstrap with duplicates kept as individual records.
    rng=np.random.default_rng(20261213)
    estimates={}
    sims={}
    for g in GROUPS:
        clusters=defaultdict(lambda:defaultdict(list))
        for tid,r in d['e4'].items():
            if r['report_group']==g:
                diff=sum(int(d[k][tid]['success'])*v for k,v in weights.items())
                clusters[r['task']][r['record_id']].append(diff*100)
        vals=[[np.mean(v) for v in sub.values()] for sub in clusters.values()]
        sums=np.array(list(map(sum,vals)));size=np.array(list(map(len,vals)))
        estimates[g]=sums.sum()/size.sum()
        sim=[]
        for i in range(20):
            take=rng.integers(0,len(sums),size=(500,len(sums)))
            sim.extend(sums[take].sum(1)/size[take].sum(1))
        sims[g]=np.array(sim)
    estimates['macro']=np.mean(list(estimates.values()))
    sims['macro']=np.mean(list(sims.values()),axis=0)
    return {g:[round(float(u),3) for u in (v,*np.quantile(sims[g],[.025,.975]))] for g,v in estimates.items()}
tests={'ec0_minus_e4':paired(valid,dict(ec0=1,e4=-1)),'ec0_minus_e4b':paired(valid,dict(ec0=1,e4b=-1)),
       'ec1_minus_e4b_partial_records':paired(subset,dict(ec1=1,e4b=-1)),
       'ec0_e4_advantage_change_hard_minus_zero':paired(both,dict(ec0=1,e4=-1,zero_ec0=-1,zero_e4=1))}
print("differences",tests)
with (out/'curves.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['model','step','collection_pct','gui_pct','combat_pct','macro_pct'])
    for m,rows in valid.items():
        curves=[]
        for g in GROUPS:
            rs=[r for r in rows.values() if r['report_group']==g]
            c=Counter(r['record_id'] for r in rs)
            v=np.zeros(601)
            for r in rs:
                if r['success']:v[r['environment_action_steps']]+=100/len(c)/c[r['record_id']]
            curves.append(np.cumsum(v))
        curves.append(np.mean(curves,axis=0))
        for b,p in t[m]['macro_by_budget'].items():assert abs(curves[-1][int(b)]-p*100)<1e-7
        for i in range(601):w.writerow([m,i,*[round(a[i],7) for a in curves]])
write(out/'snapshot.json',dict(as_of_pacific=now,progress=rank_status,health=health,hard_complete_models=t,hard_mask=mask,
      cross_difficulty=ct,cross_mask=cmask,hard_alignment=diagnostics(valid),interim_ec1_matched=pt,
      interim_mask=pmask,interim_records_pre_mask=len(ids)//3,interim_alignment=diagnostics(subset),
      paired_difference_pp_and_95pct_task_CI=tests,bootstrap_replicates=10000,bootstrap_seed=20261213))

