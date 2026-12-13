from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime,timedelta
import csv,json,math,sys
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
sys.path[:0]=[str(ROOT/'scripts/eval'),str(ROOT/'scripts/rl')]
import analyze_ec_all as aa
from ec_all import terminal_accept,sha
from ec_training_diagnostics import parse_log
from run_ec1_pipeline import validate_rows
BASE=ROOT/'outputs/eval/ec_phase2_all'
MODELS=['GROW','e4','ec0','ec1']
aa.MODELS={m:None for m in MODELS}
plan=json.loads((BASE/'preparation/plan.json').read_text())
raw=aa.read_models(BASE,plan)
trials={r['trial_id']:r for r in plan['trials']}
for rows in raw.values():
    for k,r in rows.items():terminal_accept(trials[k],r['final_info'])
data,exclusions=aa.common_cohort(raw)
metrics=aa.analyze(raw)
saved=json.loads((OUT/'ec1_all_analysis.json').read_text())
def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:same(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):same(x,y)
    elif isinstance(a,float):assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),(a,b)
    else:assert a==b,(a,b)
same(metrics['models'],saved['models']);same(metrics['vs_e4'],saved['vs_e4'])
metrics['two_training_runs']=saved['two_training_runs']
record={}
for m,rows in data.items():
    record[m]=defaultdict(list)
    for r in rows.values():record[m][r['record_id']].append(r)

def subset(m,predicate):return {k:r for k,r in data[m].items() if predicate(r)}

def macro_compare(base,method):
    """Each side may be a list of runs. Resample task names within report groups."""
    rng=np.random.default_rng(0);boot=np.zeros(10000);point=0.
    for group in ['collection','gui','combat']:
        names=defaultdict(list)
        for rid,rr in record[base[0]].items():
            if rr[0]['report_group']!=group:continue
            a=np.mean([np.mean([r['success'] for r in record[m][rid]]) for m in base])
            b=np.mean([np.mean([r['success'] for r in record[m][rid]]) for m in method])
            names[rr[0]['task']].append(b-a)
        ns=sorted(names);sums=np.array([sum(names[n]) for n in ns]);counts=np.array([len(names[n]) for n in ns])
        ids=rng.integers(0,len(ns),size=(10000,len(ns)))
        boot+=sums[ids].sum(1)/counts[ids].sum(1)/3
        point+=sums.sum()/counts.sum()/3
    return {'difference':float(point),'ci95':np.percentile(boot,[2.5,97.5]).tolist(),
        'method':'Paired task-name clusters stratified by report group, original record weights retained, 10000 resamples, seed0; does not estimate training-run variance'}

comparisons={}
for name,predicate in [('all',lambda r:True),('trained',lambda r:r['seen_in_current_rl_pool']),
                       ('unseen',lambda r:not r['seen_in_current_rl_pool'])]:
    comparisons[name]=aa.comparison(subset('ec0',predicate),subset('ec1',predicate))
families={}
for name in ['mine','craft3x3','craft2x2','smelt','kill']:
    rows={m:subset(m,lambda r:r['report_category']==name) for m in MODELS}
    families[name]={'scores':{m:aa.stats(list(rr.values())) for m,rr in rows.items()},
        'ec1_minus_ec0':aa.comparison(rows['ec0'],rows['ec1']),
        'ec1_minus_e4':aa.comparison(rows['e4'],rows['ec1'])}
macro={name:macro_compare(base,method) for name,base,method in [
    ('ec1_minus_ec0',['ec0'],['ec1']),('ec1_minus_e4',['e4'],['ec1']),
    ('ec0_minus_e4',['e4'],['ec0']),('EC_mean_minus_e4',['e4'],['ec0','ec1'])]}
reliability={};budget_curves={}
for m in MODELS:
    rr=record[m];complete=[v for v in rr.values() if len(v)==3]
    hist=Counter(sum(r['success'] for r in v) for v in complete)
    reliability[m]={'records_with_3_trials':len(complete),'histogram':dict(hist),
        'all3_fraction':hist[3]/len(complete),'FT':metrics['models'][m]['all']['overall']['FT_record']}
    hist_budget=np.zeros(601)
    for values in rr.values():
        for r in values:
            if r['success']:hist_budget[r['environment_action_steps']]+=1/len(rr)/len(values)
    curve=np.cumsum(hist_budget)
    assert abs(curve[-1]-metrics['models'][m]['all']['overall']['ASR'])<1e-12
    budget_curves[m]=curve.tolist()
paired=Counter((int(data['ec0'][k]['success']),int(data['ec1'][k]['success'])) for k in data['ec0'])

snapshot=json.loads((OUT/'snapshot.json').read_text())
parsed,_=parse_log(OUT/'e4b_metrics.log','e4b',expected_steps=150)
cutoff=min(snapshot['requested_cutoff_update'],len(parsed))
history={};episodes={};audit=ROOT/'outputs/rl_runs/_launch/ec_followup_20261207'
for m in ['e4','ec0','ec1','e4b']:
    if m=='e4b':
        logs=[r for r in parsed if r['global_step']<=cutoff]
        rawrows=list(map(json.loads,(OUT/'e4b_episodes.jsonl').read_text().splitlines()))
    else:
        names=[m] if m=='e4' else [f'{m}s{i}' for i in range(1,7)]
        logs=[];rawrows=[]
        for i,name in enumerate(names):
            path=ROOT/'outputs/rl_runs'/name
            values,_=parse_log(path/'train.log',name,offset=25*i if m!='e4' else 0,
                               arm=m,expected_steps=150 if m=='e4' else 25,allow_partial=False)
            logs+=values
            rawrows+=list(map(json.loads,(path/'episodes.jsonl').read_text().splitlines()))
    episodes[m]=rawrows
    train={}
    for r in rawrows:
        if r['split']=='train':train.setdefault(r['round']+1,[]).append(r)
    for row in logs:
        rows=train[row['global_step']]
        assert len(rows)==64
        valid=[r for r in rows if not r.get('excluded_from_update')]
        row['train_success_exact']=sum(r['won'] for r in valid)/len(valid)
        row['valid_episodes']=len(valid)
    history[m]=logs

train=[r for r in episodes['e4b'] if r['split']=='train' and r['round']<cutoff]
schedule=json.loads((audit/'paired_schedule.json').read_text())
wanted={(r['round'],r['env_id']):(r['task'],r['seed']) for r in schedule if r['round']<cutoff}
groups={(r['round'],r['group_id']) for r in map(json.loads,(OUT/'e4b_infra_groups.jsonl').read_text().splitlines())}
retained,_=validate_rows(train,wanted,groups,1)
ref={(r['round'],r['env_id']):r for r in episodes['ec1'] if r['split']=='train' and r['round']<cutoff}
cfg_pairs=[(r,ref[(r['round'],r['env_id'])]) for r in train
           if r.get('task_config_sha256') and ref[(r['round'],r['env_id'])].get('task_config_sha256')]
assert all(a['task_config_sha256']==b['task_config_sha256'] for a,b in cfg_pairs)
pair_rows=[(r,ref[(r['round'],r['env_id'])]) for r in train
           if not r.get('excluded_from_update') and not ref[(r['round'],r['env_id'])].get('excluded_from_update')]
windows=[]
for start in range(0,cutoff,25):
    end=min(cutoff,start+25);rr=[(a,b) for a,b in pair_rows if start<=a['round']<end]
    windows.append({'start_update':start+1,'end_update':end,'paired_valid_episodes':len(rr),
        'e4b_success':float(np.mean([a['won'] for a,b in rr])),
        'ec1_success':float(np.mean([b['won'] for a,b in rr])),
        'ec1_minus_e4b_pp':100*float(np.mean([int(b['won'])-int(a['won']) for a,b in rr])),
        'note':'Descriptive on-policy training comparison; no evaluation or causal claim'})

# Check metadata for every retained, already-updated episode; sample image files
# rather than stat hundreds of thousands of shared-filesystem images mid-training.
retained_by_key={(r['round'],r['env_id']):r for r in retained}
metas={}
for p in (ROOT/'outputs/rl_runs/e4b_frames').glob('*/meta.json'):
    try:m=json.loads(p.read_text())
    except json.JSONDecodeError:continue
    key=m.get('round'),m.get('env_id')
    if key not in retained_by_key:continue
    assert key not in metas
    r=retained_by_key[key]
    assert m['task']==r['task'] and m['seed']==r['seed'] and bool(m['won'])==bool(r['won'])
    assert len(m['actions'])==r['turns'] and len(m['turn_ends'])==len(m['actions'])+1
    metas[key]=(m,p.parent)
assert metas.keys()==retained_by_key.keys(),(len(metas),len(retained_by_key))
keys=sorted(metas);image_checks=0
for i in np.linspace(0,len(keys)-1,min(32,len(keys)),dtype=int):
    m,p=metas[keys[i]]
    for turn in sorted({0,len(m['actions'])//2,len(m['actions'])}):
        assert (p/f't{turn:03d}.jpg').is_file();image_checks+=1

validation={}
for m in ['e4','e4b']:
    calls=defaultdict(list)
    for r in episodes[m]:
        if r['split']=='val':calls[r['call']].append(r)
    validation[m]=[]
    for i,(call,rows) in enumerate(sorted(calls.items())):
        if len(rows)!=64:continue
        valid=[r for r in rows if not r.get('eval_invalid') and not r.get('infra_error')]
        validation[m].append({'update':25*i,'call':call,'valid':len(valid),'wins':sum(r['won'] for r in valid),
                              'ASR':sum(r['won'] for r in valid)/len(valid)})
for m in ['ec0','ec1']:
    validation[m]=[]
    for stage in range(1,7):
        rows=list(map(json.loads,(ROOT/f'outputs/rl_runs/{m}s{stage}/episodes.jsonl').read_text().splitlines()))
        calls=defaultdict(list)
        for r in rows:
            if r['split']=='val':calls[r['call']].append(r)
        for i,(call,rr) in enumerate(sorted(calls.items())):
            valid=[r for r in rr if not r.get('eval_invalid') and not r.get('infra_error')]
            validation[m].append({'update':25*(stage-1)+25*i,'stage':stage,'call':call,
                'valid':len(valid),'wins':sum(r['won'] for r in valid),'ASR':sum(r['won'] for r in valid)/len(valid)})
    rr=list(map(json.loads,(ROOT/f'outputs/rl_runs/{m}v6/episodes.jsonl').read_text().splitlines()))
    vv=[r for r in rr if not r.get('eval_invalid') and not r.get('infra_error')]
    validation[m].append({'update':150,'stage':'post_final_SFT','valid':len(vv),'wins':sum(r['won'] for r in vv),'ASR':sum(r['won'] for r in vv)/len(vv)})

events=list(map(json.loads,(OUT/'queue_events.jsonl').read_text().splitlines()))
started=next(r['utc'] for r in events if r['event']=='stage_started' and r.get('name')=='train_e4b')
checked=datetime.fromisoformat(snapshot['checked_at']);elapsed=(checked-datetime.fromisoformat(started)).total_seconds()
recent=[r['step_seconds'] for r in history['e4b'][-10:] if r['step_seconds'] is not None]
eta_recent=(150-cutoff)*float(np.mean(recent))/3600
eta_elapsed=(150-cutoff)*elapsed/cutoff/3600
progress={'cutoff_update':cutoff,'target_updates':150,'fraction':cutoff/150,'started_utc':started,
    'elapsed_wall_hours':elapsed/3600,'elapsed_allocated_GPU_hours':8*elapsed/3600,
    'observed_training_slots':sum(r['split']=='train' for r in episodes['e4b']),
    'included_updated_training_slots':len(train),'retained_updated_slots':len(retained),
    'excluded_groups':len(groups),'schedule_mismatches':0,'compared_configurations':len(cfg_pairs),
    'config_mismatches':0,'observed_state_mismatches':sum(a['initial_state_sha256']!=b['initial_state_sha256'] for a,b in cfg_pairs),
    'frame_metadata_validated':len(metas),'sampled_image_files_present':image_checks,
    'training_success_retained':sum(r['won'] for r in retained)/len(retained),
    'checkpoint_at_snapshot':snapshot['checkpoint'],'recent_mean_update_seconds':float(np.mean(recent)),
    'estimated_RL_hours_remaining_from_recent_updates':eta_recent,
    'estimated_RL_hours_remaining_including_elapsed_overhead':eta_elapsed,
    'ETA_note':'Only remaining RL150, excludes merge/SFT/diagnostic/development/All; approximate throughput extrapolation',
    'paired_training_windows':windows,'e4bF_state':'not_started_waiting_for_RL150',
    'health':{p.stem:json.loads(p.read_text()) for p in (audit/'health').glob('*.json')}}
audit_result={'models':{m:{'scheduled':len(raw[m]),'retained':len(data[m]),
    'retained_successes':sum(r['success'] for r in data[m].values()),
    'retries':sum(r['attempt_count']-1 for r in raw[m].values()),
    'invalid':sum(r['status']=='invalid' for r in raw[m].values()),
    'invalid_action_calls':sum(r['invalid_action_calls'] for r in raw[m].values())} for m in MODELS},
    'worker_files_hash_checked':32,'checked_terminal_records':sum(map(len,raw.values())),
    'stored_metrics_reproduced':True,'exclusions':exclusions}
result={'snapshot':snapshot,'audit':audit_result,'All_metrics':metrics,'ec1_vs_ec0':comparisons,
    'macro_comparisons':macro,'families':families,'reliability':reliability,'budget_curves':budget_curves,
    'paired_outcomes_ec0_ec1':{f'{a}_{b}':v for (a,b),v in paired.items()},
    'training_history':history,'diagnostic_validation':validation,'e4b_progress':progress}
(OUT/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

with (OUT/'All_metrics.csv').open('w',newline='') as f:
    fields=['model','split','category','records','ASR','task_std','Steps_success_pooled','FT_record','normalized_AUC_0_600',
            'budget100','budget200','budget300','budget400','budget600']
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
    for m,splits in metrics['models'].items():
        for split,values in splits.items():
            for cat,stats in {**values['groups'],'overall':values['overall']}.items():
                w.writerow({'model':m,'split':split,'category':cat,**{k:stats[k] for k in fields[3:9]},
                    **{f'budget{b}':stats['success_by_budget'][str(b)] for b in [100,200,300,400,600]}})
with (OUT/'per_record.csv').open('w',newline='') as f:
    fields=['record_id','task','family','seen_in_current_RL_pool','trials',*MODELS,'ec1_minus_ec0_pp']
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
    for rid,rr in record['ec0'].items():
        rates={m:float(np.mean([r['success'] for r in record[m][rid]])) for m in MODELS}
        w.writerow({'record_id':rid,'task':rr[0]['task'],'family':rr[0]['report_category'],
            'seen_in_current_RL_pool':rr[0]['seen_in_current_rl_pool'],'trials':len(rr),**rates,
            'ec1_minus_ec0_pp':100*(rates['ec1']-rates['ec0'])})
for m,rows in history.items():
    with (OUT/f'{m}_updates.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('AUDIT',json.dumps(audit_result))
print('EC1_VS_EC0',json.dumps(comparisons))
print('MACRO',json.dumps(macro))
for fam,r in families.items():print('FAMILY',fam,{m:100*v['ASR'] for m,v in r['scores'].items()},r['ec1_minus_ec0'])
print('RELIABILITY',json.dumps(reliability));print('PAIRED',result['paired_outcomes_ec0_ec1'])
print('PROGRESS',json.dumps(progress));print('E4B_VALIDATION',validation['e4b'])
print('OUTPUT',OUT)
