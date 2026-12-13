"""Read-only reconciliation and descriptive analysis of completed EC phase 1."""
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timezone
import csv
import json
import math
import sys
import numpy as np

ROOT=Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA')
AUDIT=ROOT/'outputs/rl_runs/_launch/ec_audit'
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scripts/rl'))
from analyze_ckpt import episode_records,FAMS
from analyze_clean import model,evaluation_exclusions,weighted_cluster_ci

meta=json.loads((ROOT/'configs/atlas_meta.json').read_text())
cat,pool=meta['category'],meta['pool_sizes']
test=set(json.loads((ROOT/'configs/clean_test_tasks.json').read_text()))
trained=set(json.loads((ROOT/'configs/clean_eval_trained_tasks.json').read_text()))
trainpool=set(json.loads((ROOT/'configs/ec_train_pool_tasks.json').read_text()))
assert len(test)==137 and len(trained)==138 and not test&trainpool and not test&trained
# The frozen historical trained split retains wheat, removed from this run's pool.
# Preserve the preregistered cohort and report this explicitly, with sensitivity.
assert trained-trainpool=={'mine_block:wheat'}
excluded,exclusions=evaluation_exclusions(['','e4','ec0','c0g'])
official=json.loads((AUDIT/'phase1_summary.json').read_text())
datasets={a:model(a,cat,test,trained,excluded) for a in ['e4','ec0']}
raw={a:{} for a in datasets}
source_counts={}
for arm in raw:
    source_counts[arm]={}
    for tag in ['atlas','r4probe2','etr']:
        records=list(episode_records(f'{tag}_{arm}'))
        source_counts[arm][tag]=len(records)
        for ch,r in records:
            if tag=='r4probe2' and cat.get(r['task'])!='smelt':continue
            if r['task'] not in test|trained:continue
            key=(tag,ch,int(r['env_id']))
            assert key not in raw[arm],(arm,key)
            assert not r.get('infra_error') and not r.get('eval_invalid') and not r.get('hinted')
            assert r['terminal_protocol_version']==2 and not r['done_on_death_enabled']
            raw[arm][key]=r
    assert sum(source_counts[arm].values())==2392
    assert set(raw[arm])==set(datasets[arm]['unseen'])|set(datasets[arm]['trained'])
    assert len(raw[arm])==2200
for key,r in raw['e4'].items():
    q=raw['ec0'][key]
    assert (r['task'],r['seed'],r['task_config_sha256'])==(q['task'],q['seed'],q['task_config_sha256'])

def avg(v):
    v=list(v)
    return float(np.mean(v)) if v else None

def passk(w,k):
    return 1-(math.comb(8-w,k)/math.comb(8,k) if 8-w>=k else 0)

def boot(rows,field='delta_p1',omit=(),n=10000):
    rng=np.random.default_rng(0);samples=np.zeros(n);denom=0.
    for fam in FAMS:
        v=np.array([r[field] for r in rows if r['family']==fam])
        if fam in omit or not len(v):continue
        samples+=pool[fam]*v[rng.integers(0,len(v),size=(n,len(v)))].mean(1)
        denom+=pool[fam]
    return (np.percentile(samples/denom,[2.5,97.5])*100).tolist()

result={'observed_utc':datetime.now(timezone.utc).isoformat(),'official':official,
        'split_audit':{'unseen_in_training_pool':[], 'nominal_trained_absent_current_pool':sorted(trained-trainpool)},
        'raw_counts':source_counts,'pairing_checks':{'scored_slots':2200,'task_seed_config_mismatches':0,'invalid_pairs':len(excluded)},
        'evaluation':{},'segments':[],'sft':[],'diagnostic':[]}
csvrows=[]
for split,tasks in [('unseen',test),('trained',trained)]:
    a,b=datasets['e4'][split],datasets['ec0'][split]
    keys=sorted(a)
    assert set(a)==set(b)
    bytask=defaultdict(list)
    for key in keys:bytask[a[key][0]].append(key)
    assert set(bytask)==tasks and all(len(v)==8 for v in bytask.values())
    taskrows=[]
    for task,ks in sorted(bytask.items()):
        assert len({raw['e4'][k]['seed'] for k in ks})==8
        wa=sum(a[k][2] for k in ks);wb=sum(b[k][2] for k in ks)
        row={'split':split,'task':task,'family':cat[task],'e4_wins':int(wa),'ec_wins':int(wb),
             'delta_p1':(wb-wa)/8,'delta_p8':float(wb>0)-float(wa>0),
             'paired_gain_slots':sum(not a[k][2] and bool(b[k][2]) for k in ks),
             'paired_loss_slots':sum(bool(a[k][2]) and not b[k][2] for k in ks)}
        for arm in ['e4','ec0']:
            rr=[raw[arm][k] for k in ks]
            row[f'{arm}_mean_turns']=avg(r['turns'] for r in rr)
            row[f'{arm}_successful_mean_turns']=avg(r['turns'] for r in rr if r['won'])
        taskrows.append(row)
    csvrows.extend(taskrows)
    family={}
    for fam in FAMS:
        rr=[r for r in taskrows if r['family']==fam]
        delta=avg(r['delta_p1'] for r in rr)
        family[fam]={'tasks':len(rr),'delta_pp':100*delta,'contribution_to_weighted_pp':100*pool[fam]/sum(pool.values())*delta,
                     'better':sum(r['delta_p1']>0 for r in rr),'worse':sum(r['delta_p1']<0 for r in rr),
                     'unchanged':sum(r['delta_p1']==0 for r in rr),
                     'newly_covered':sum(r['e4_wins']==0 and r['ec_wins']>0 for r in rr),
                     'lost_coverage':sum(r['e4_wins']>0 and r['ec_wins']==0 for r in rr)}
    weighted_delta=sum(v['contribution_to_weighted_pp'] for v in family.values())
    assert abs(weighted_delta-official[split+'_gain_pp'])<1e-10
    ci=boot(taskrows)
    assert np.allclose(ci,np.array(weighted_cluster_ci(a,b,pool))*100)
    chosen=[k for k in keys if a[k][2] and b[k][2]]
    lengths={arm:{'all_mean_turns':avg(raw[arm][k]['turns'] for k in keys),
                  'successful_mean_turns':avg(raw[arm][k]['turns'] for k in keys if raw[arm][k]['won']),
                  'common_success_mean_turns':avg(raw[arm][k]['turns'] for k in chosen),
                  'wins_by40turns':sum(raw[arm][k]['won'] and raw[arm][k]['turns']<=40 for k in keys),
                  'death_episodes':sum(raw[arm][k]['last_deaths']>raw[arm][k]['initial_deaths'] for k in keys)} for arm in ['e4','ec0']}
    curves={arm:{k:sum(pool[f]*avg(passk(r[f'{arm}_wins'],k) for r in taskrows if r['family']==f) for f in FAMS)/sum(pool.values()) for k in [1,2,4,8]} for arm in ['e4','ec']}
    # The score field uses ec_wins, while raw model labels use ec0.
    for arm,key in [('e4','e4'),('ec','ec0')]:
        assert abs(curves[arm][1]-official['scores'][key][split]['weighted_pass1'])<1e-10
        assert abs(curves[arm][8]-official['scores'][key][split]['weighted_pass8'])<1e-10
    ns=[r for r in taskrows if r['family']!='smelt']
    sft_counts=json.loads((ROOT/'outputs/sft/ec0_s6_data.jsonl.summary.json').read_text())['per_task']
    exposure=[]
    if split=='trained':
        for label,pred in [('no_sft_rows',lambda n:n==0),('1to599_rows',lambda n:0<n<600),('600_rows',lambda n:n==600)]:
            rr=[r for r in taskrows if pred(sft_counts.get(r['task'],{}).get('selected_rows',0))]
            exposure.append({'cohort':label,'tasks':len(rr),'delta_pp':100*avg(r['delta_p1'] for r in rr) if rr else None,
                             'e4_rate':avg(r['e4_wins']/8 for r in rr),'ec_rate':avg(r['ec_wins']/8 for r in rr)})
    wheat=[r for r in taskrows if r['task']=='mine_block:wheat']
    if wheat:
        assert wheat[0]['e4_wins']==wheat[0]['ec_wins']==0
        actual=[r for r in taskrows if r['task'] in trainpool]
        result['split_audit']['trained_without_wheat']={
            'tasks':len(actual),'weighted_delta_pp':100*sum(pool[f]*avg(r['delta_p1'] for r in actual if r['family']==f) for f in FAMS)/sum(pool.values()),
            'ci95_pp':boot(actual)}
    result['evaluation'][split]={'weighted_delta_pp':weighted_delta,'ci95_pp':ci,
        'without_smelt_delta_pp':sum(v['contribution_to_weighted_pp'] for f,v in family.items() if f!='smelt')/(1-pool['smelt']/sum(pool.values())),
        'without_smelt_ci95_pp':boot(ns),'family':family,'weighted_passk':curves,'pass8_delta_ci95_pp':boot(taskrows,'delta_p8'),
        'task_outcomes':{arm:dict(sorted(Counter(r[f'{arm}_wins'] for r in taskrows).items())) for arm in ['e4','ec']},
        'newly_covered':[r for r in taskrows if r['e4_wins']==0 and r['ec_wins']>0],
        'lost_coverage':[r for r in taskrows if r['e4_wins']>0 and r['ec_wins']==0],
        'net_win_slots':sum(r['ec_wins']-r['e4_wins'] for r in taskrows),
        'paired_gain_slots':sum(r['paired_gain_slots'] for r in taskrows),'paired_loss_slots':sum(r['paired_loss_slots'] for r in taskrows),
        'lengths':lengths,'common_success_slots':len(chosen),'training_exposure_cohorts':exposure,
        'top_gains':sorted(taskrows,key=lambda r:r['delta_p1'],reverse=True)[:12],
        'top_losses':sorted(taskrows,key=lambda r:r['delta_p1'])[:12]}

with (OUT/'final_task_results.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
metrics=json.loads((AUDIT/'diagnostics/training_diagnostics.json').read_text())['rows']
alltrain={a:[] for a in ['e4','ec0']}
val={'e4':{},'ec0':{}}
for arm,names in [('e4',['e4']),('ec0',[f'ec0s{k}' for k in range(1,7)]+['ec0v6'])]:
    for name in names:
        records=[json.loads(l) for l in (ROOT/f'outputs/rl_runs/{name}/episodes.jsonl').open()]
        alltrain[arm].extend(r for r in records if r['split']=='train' and not r.get('excluded_from_update'))
        for call in sorted({r['call'] for r in records if r['split']=='val'}):
            rs=[r for r in records if r['split']=='val' and r['call']==call]
            assert len(rs)==64 and not any(r['eval_invalid'] for r in rs)
            val[arm][(name,call)]=rs
for k in range(1,7):
    segment={'stage':k}
    for arm in ['e4','ec0']:
        rs=[r for r in alltrain[arm] if 25*(k-1)<=r['round']<25*k]
        ms=[r for r in metrics if r['arm']==arm and 25*(k-1)<r['global_step']<=25*k]
        segment[arm]={'success_rate':avg(r['won'] for r in rs),'wins':sum(r['won'] for r in rs),
                      'entropy':avg(r['entropy_token_mean'] for r in ms),'grad_norm':avg(r['grad_norm'] for r in ms)}
    result['segments'].append(segment)
    pre=val['ec0'][(f'ec0s{k}',2)]
    post=val['ec0'][(f'ec0s{k+1}',1)] if k<6 else val['ec0'][('ec0v6',1)]
    start=val['ec0'][(f'ec0s{k}',1)]
    result['diagnostic'].append({'stage':k,'start':sum(r['won'] for r in start),'pre_sft':sum(r['won'] for r in pre),
                                 'post_sft':sum(r['won'] for r in post),'e4_same_step':sum(r['won'] for r in val['e4'][('e4',k+1)])})
    report=json.loads((ROOT/f'outputs/sft/ec0_s{k}/sft_report.json').read_text())
    data=json.loads((ROOT/f'outputs/sft/ec0_s{k}_data.jsonl.summary.json').read_text())
    result['sft'].append({'stage':k,'samples':report['samples'],'tasks':report['tasks'],
                         'loss':report['metrics']['train_loss'],'selected_episodes':report['success_episodes'],
                         'success_episodes_available':data['stats']['success_plain'],'cap_truncated_tasks':data['stats'].get('capped_tasks')})
result['training']={a:{'valid_episodes':len(rs),'wins':sum(r['won'] for r in rs),'success_rate':avg(r['won'] for r in rs),
                      'tasks_with_success':len({r['task'] for r in rs if r['won']})} for a,rs in alltrain.items()}
cost=official['allocated_GPU_hours']
result['cost']={'e4_training_with_diagnostics_gpu_hours':sum(v for k,v in cost['e4'].items() if k!='evaluation'),
                'ec_training_with_diagnostics_gpu_hours':sum(v for k,v in cost['ec0'].items() if k!='evaluation'),
                'total_sft_presented_rows':sum(r['samples'] for r in result['sft'])}
result['cost']['training_cost_increase_fraction']=result['cost']['ec_training_with_diagnostics_gpu_hours']/result['cost']['e4_training_with_diagnostics_gpu_hours']-1
(OUT/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'output':str(OUT/'analysis.json'),'main':{s:{k:v for k,v in r.items() if k in ['weighted_delta_pp','ci95_pp','without_smelt_delta_pp','without_smelt_ci95_pp','pass8_delta_ci95_pp','net_win_slots','lengths']} for s,r in result['evaluation'].items()},'cost':result['cost']},ensure_ascii=False))
