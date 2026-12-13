"""CPU-only descriptive analysis of the immutable first 125 EC/e4 updates.

No checkpoint selection, training input changes, or benchmark evaluation.
Bootstrap intervals concern paired diagnostic tasks, not training-seed variance.
"""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import json
import statistics as st
import sys
import numpy as np

ROOT = Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA')
OUT = Path(__file__).resolve().parent
AUDIT = ROOT/'outputs/rl_runs/_launch/ec_audit'
N = 125
FAMS = ['mine', 'craft2x2', 'craft3x3', 'kill', 'smelt']
meta = json.loads((ROOT/'configs/atlas_meta.json').read_text())
cat, pool = meta['category'], meta['pool_sizes']
train_pool = set(json.loads((ROOT/'configs/ec_train_pool_tasks.json').read_text()))
sys.path.insert(0, str(ROOT/'scripts/rl'))
from ec_training_diagnostics import collect

def read_jsonl(p):
    raw = p.read_bytes()
    lines = raw.splitlines()
    if not raw.endswith(b'\n'):
        lines = lines[:-1]
    return [json.loads(x) for x in lines]

def mean(v):
    v = list(v)
    return float(np.mean(v)) if v else None

def paired(a, b):
    assert len(a) == len(b)
    assert all((x['round'],x['env_id'],x['task'],x['seed']) ==
               (y['round'],y['env_id'],y['task'],y['seed']) for x,y in zip(a,b))
    task = defaultdict(list)
    for x,y in zip(a,b):
        task[x['task']].append(float(y['won'])-float(x['won']))
    return {'episodes':len(a), 'tasks':len(task),
            'e4_wins':sum(bool(x['won']) for x in a),
            'ec_wins':sum(bool(x['won']) for x in b),
            'e4_rate':mean(x['won'] for x in a), 'ec_rate':mean(x['won'] for x in b),
            'delta_pp':100*mean(y['won']-x['won'] for x,y in zip(a,b)) if a else None,
            'task_macro_delta_pp':100*mean(mean(v) for v in task.values()) if task else None,
            'gain_slots':sum(not x['won'] and bool(y['won']) for x,y in zip(a,b)),
            'loss_slots':sum(bool(x['won']) and not y['won'] for x,y in zip(a,b))}

def lengths(rows):
    good = [r for r in rows if r['won']]
    bad = [r for r in rows if not r['won']]
    return {'mean_turns':mean(r['turns'] for r in rows),
            'success_mean_turns':mean(r['turns'] for r in good),
            'success_median_turns':float(np.median([r['turns'] for r in good])) if good else None,
            'failure_mean_turns':mean(r['turns'] for r in bad),
            'failure_at_limit':sum(r['steps']>=600 for r in bad), 'failures':len(bad),
            'win_within40_rate':mean(bool(r['won']) and r['turns']<=40 for r in rows),
            'win_within80_rate':mean(bool(r['won']) and r['turns']<=80 for r in rows),
            'death_episodes':sum(r.get('last_deaths',0)>r.get('initial_deaths',0) for r in rows)}

def groups(rows):
    d=defaultdict(list)
    for r in rows: d[(r['round'],r['env_id']//8)].append(r)
    assert all(len(v)==8 for v in d.values())
    counts=[sum(bool(r['won']) for r in v) for v in d.values()]
    return {'groups':len(counts), 'win_count_histogram':dict(sorted(Counter(counts).items())),
            'coverage':mean(x>0 for x in counts), 'full_success':mean(x==8 for x in counts),
            'mixed':mean(0<x<8 for x in counts),
            'success_rate_on_covered_groups':mean(x/8 for x in counts if x>0)}

def val_compare(a,b):
    ka={(r['task'],r['seed']):r for r in a}
    kb={(r['task'],r['seed']):r for r in b}
    keys=sorted(set(ka)&set(kb))
    keys=[k for k in keys if not ka[k].get('eval_invalid') and not kb[k].get('eval_invalid')]
    d=defaultdict(list)
    for k in keys:d[k[0]].append(kb[k]['won']-ka[k]['won'])
    vals=np.array([mean(d[k]) for k in sorted(d)])
    rng=np.random.default_rng(0)
    boot=vals[rng.integers(0,len(vals),size=(20000,len(vals)))].mean(1)*100
    return {'valid':len(keys),'tasks':len(d),'before_wins':sum(ka[k]['won'] for k in keys),
            'after_wins':sum(kb[k]['won'] for k in keys),'delta_pp':100*mean(vals),
            'task_cluster_ci95_pp':np.percentile(boot,[2.5,97.5]).tolist(),
            'gain_slots':sum(not ka[k]['won'] and bool(kb[k]['won']) for k in keys),
            'loss_slots':sum(bool(ka[k]['won']) and not kb[k]['won'] for k in keys),
            'by_family':{f:{'slots':sum(cat[k[0]]==f for k in keys),
                            'before':sum(ka[k]['won'] for k in keys if cat[k[0]]==f),
                            'after':sum(kb[k]['won'] for k in keys if cat[k[0]]==f)} for f in FAMS},
            'by_task':{t:{'before':sum(ka[k]['won'] for k in keys if k[0]==t),
                          'after':sum(kb[k]['won'] for k in keys if k[0]==t)} for t in sorted(d)}}

all_rows={'e4':read_jsonl(ROOT/'outputs/rl_runs/e4/episodes.jsonl'), 'ec0':[]}
for k in range(1,6):
    all_rows['ec0'] += [{**r,'segment':k} for r in read_jsonl(ROOT/f'outputs/rl_runs/ec0s{k}/episodes.jsonl')]
tr={arm:sorted([r for r in rows if r['split']=='train' and r['round']<N],
               key=lambda r:(r['round'],r['env_id'])) for arm,rows in all_rows.items()}
assert all(len(rows)==N*64 for rows in tr.values())
excluded={arm:{(r['round'],r['env_id']) for r in rows if r.get('excluded_from_update')} for arm,rows in tr.items()}
common_excluded=excluded['e4']|excluded['ec0']
tr={arm:[r for r in rows if (r['round'],r['env_id']) not in common_excluded] for arm,rows in tr.items()}
metrics,_,_=collect(ROOT/'outputs/rl_runs', False)
metrics=[r for r in metrics if r['global_step']<=N]
assert len(metrics)==2*N

result={'snapshot_updates':N,'created_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'Descriptive ongoing training snapshot; final unseen evaluation pending.',
        'excluded_slots_by_arm':{k:len(v) for k,v in excluded.items()},
        'overall':paired(tr['e4'],tr['ec0']), 'segments':[], 'sft':[], 'validation':[],
        'global_length':{a:lengths(r) for a,r in tr.items()}, 'global_groups':{a:groups(r) for a,r in tr.items()}}

previous_rows=set(); union_rows=set(); reuse=Counter(); sft_taskrows={}
for k in range(1,6):
    dat=read_jsonl(ROOT/f'outputs/sft/ec0_s{k}_data.jsonl')
    sums=json.loads((ROOT/f'outputs/sft/ec0_s{k}_data.jsonl.summary.json').read_text())
    rowids={(r['round'],r['env_id'],r['turn']) for r in dat}
    assert len(rowids)==len(dat)
    t=Counter(r['task'] for r in dat); sft_taskrows[k]=t
    per_family={f:{'rows':sum(cat[r['task']]==f for r in dat),
                   'tasks':sum(cat[x]==f for x in t),
                   'episodes':len({(r['round'],r['env_id']) for r in dat if cat[r['task']]==f})} for f in FAMS}
    entry={'stage':k,'rows':len(dat),'tasks':len(t),'selected_success_episodes':sums['stats']['selected_success_episodes'],
           'cap600_tasks':sum(v==600 for v in t.values()),'candidate_rows':sums['candidate_samples'],
           'by_family':per_family,'row_source_segments':dict(sorted(Counter(r['round']//25+1 for r in dat).items())),
           'rows_already_used_earlier':len(rowids&union_rows),'rows_shared_with_previous':len(rowids&previous_rows),
           'new_rows':len(rowids-union_rows),'new_tasks':len(set(t)-set(sft_taskrows.get(k-1,{}))),
           'median_rows_per_task':float(np.median(list(t.values())))}
    rep=ROOT/f'outputs/sft/ec0_s{k}/sft_report.json'
    if rep.exists():
        j=json.loads(rep.read_text());entry['loss']=j['metrics']['train_loss'];entry['train_wall_seconds']=j['train_wall_seconds']
    union_rows|=rowids;reuse.update(rowids);previous_rows=rowids
    result['sft'].append(entry)
result['sft_unique_rows_across_prepared_sets']=len(union_rows)
result['sft_row_reuse_histogram']=dict(sorted(Counter(reuse.values()).items()))

for k in range(1,6):
    rs={a:[r for r in rows if (k-1)*25<=r['round']<k*25] for a,rows in tr.items()}
    entry={'stage':k,**paired(rs['e4'],rs['ec0']), 'family':{},'lengths':{},'groups':{},'metrics':{},'prior_exposure':{}}
    for f in FAMS:
        entry['family'][f]=paired([r for r in rs['e4'] if cat[r['task']]==f], [r for r in rs['ec0'] if cat[r['task']]==f])
    for arm,rows in rs.items():
        entry['lengths'][arm]=lengths(rows);entry['groups'][arm]=groups(rows)
        ms=[m for m in metrics if m['arm']==arm and (k-1)*25<m['global_step']<=k*25]
        entry['metrics'][arm]={field:mean(m[field] for m in ms) for field in
          ['entropy_token_mean','grad_norm','pg_loss','traj_positive_credit_fraction','row_positive_credit_fraction','real_rollout_rows','real_actor_rows','step_seconds']}
    common=[(x,y) for x,y in zip(rs['e4'],rs['ec0']) if x['won'] and y['won']]
    entry['common_success_length']={'slots':len(common),'e4_mean_turns':mean(x['turns'] for x,y in common),
                                    'ec_mean_turns':mean(y['turns'] for x,y in common),
                                    'mean_delta':mean(y['turns']-x['turns'] for x,y in common)}
    seen={r['task'] for r in tr['ec0'] if r['round']<(k-1)*25}
    selected=set(sft_taskrows.get(k-1,{}))
    exposure=lambda t:'consolidated' if t in selected else ('seen_no_success' if t in seen else 'not_yet_sampled')
    for label in ['consolidated','seen_no_success','not_yet_sampled']:
        a=[r for r in rs['e4'] if exposure(r['task'])==label];b=[r for r in rs['ec0'] if exposure(r['task'])==label]
        entry['prior_exposure'][label]=paired(a,b)
    result['segments'].append(entry)

va=defaultdict(list);vb=defaultdict(list)
for r in all_rows['e4']:
    if r['split']=='val':va[(r['call']-1)*25].append(r)
for r in all_rows['ec0']:
    if r['split']=='val':vb[(r['segment'],r['call'])].append(r)
for k in range(1,6):
    before=vb[(k,2)]
    row={'stage':k,'rl_pre_post':val_compare(vb[(k,1)],before),
         'ec_vs_e4_pre_sft':val_compare(va[k*25],before)}
    if k<5:
        row['sft_pre_post']=val_compare(before,vb[(k+1,1)])
        lookup=row['sft_pre_post']['by_task']
        row['sft_exposure']={label:{'tasks':len(ts),'before':sum(lookup[t]['before'] for t in ts),
                                  'after':sum(lookup[t]['after'] for t in ts)}
                            for label,ts in [('has_rows',[t for t in lookup if t in sft_taskrows[k]]),
                                             ('no_rows',[t for t in lookup if t not in sft_taskrows[k]])]}
        row['sft_then_next_rl']=val_compare(before,vb[(k+1,2)])
    result['validation'].append(row)
result['validation_task_counts']=dict(Counter(cat[r['task']] for r in vb[(1,1)]))
result['validation_initial']=val_compare(va[0],vb[(1,1)])
result['validation_125_vs_initial']=val_compare(vb[(1,1)],vb[(5,2)])

bytask={a:defaultdict(list) for a in tr}
for a,rs in tr.items():
    for r in rs:bytask[a][r['task']].append(r)
taskrows=[]
for t in sorted(train_pool):
    a,b=bytask['e4'][t],bytask['ec0'][t]
    common=[(x,y) for x,y in zip(a,b) if x['won'] and y['won']]
    taskrows.append({'task':t,'family':cat[t],'episodes':len(a),'e4_wins':sum(r['won'] for r in a),
                     'ec_wins':sum(r['won'] for r in b),'delta_pp':100*mean(y['won']-x['won'] for x,y in zip(a,b)),
                     'first_success_round_ec':min((r['round'] for r in b if r['won']),default=None),
                     **{f'sft{k}_rows':sft_taskrows[k][t] for k in range(1,6)}})
with (OUT/'task_details.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(taskrows[0]));w.writeheader();w.writerows(taskrows)
result['task_coverage']={a:{'sampled':len(d),'any_success':sum(any(r['won'] for r in rs) for rs in d.values()),
                            'episode_count_histogram':dict(sorted(Counter(len(rs) for rs in d.values()).items()))} for a,d in bytask.items()}
result['unresolved_tasks']=[t for t in taskrows if t['ec_wins']==0]
result['only_ec_ever_succeeds']=[t for t in taskrows if t['e4_wins']==0 and t['ec_wins']>0]
result['only_e4_ever_succeeds']=[t for t in taskrows if t['ec_wins']==0 and t['e4_wins']>0]
result['family_totals']={f:{**paired([r for r in tr['e4'] if cat[r['task']]==f], [r for r in tr['ec0'] if cat[r['task']]==f]),
                          'train_pool_tasks':sum(cat[t]==f for t in train_pool),'benchmark_weight':pool[f]/sum(pool.values()),
                          'sft5_rows':result['sft'][4]['by_family'][f]['rows']} for f in FAMS}
result['largest_training_gains']=sorted(taskrows,key=lambda r:r['ec_wins']-r['e4_wins'],reverse=True)[:15]
result['largest_training_losses']=sorted(taskrows,key=lambda r:r['ec_wins']-r['e4_wins'])[:15]

result['cost']={}
for label,names in [('e4_rl_full',['train_e4']),('ec_rl_125',[f'train_ec0s{k}' for k in range(1,6)]),
                    ('ec_completed_sft_1to4',[f'sft_ec{k}' for k in range(1,5)])]:
    ds=[json.loads((AUDIT/(n+'.done.json')).read_text()) for n in names]
    result['cost'][label]={'wall_hours':sum(d['wall_seconds'] for d in ds)/3600,
                           'allocated_gpu_hours':sum(d['allocated_GPU_hours'] for d in ds)}
(OUT/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'output':str(OUT/'analysis.json'),'overall':result['overall'],
                  'family_totals':result['family_totals'],'task_coverage':result['task_coverage']},ensure_ascii=False))
