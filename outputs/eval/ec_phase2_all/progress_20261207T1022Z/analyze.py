"""CPU snapshot analysis; never treats partial EC GUI coverage as a full score."""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import csv
import json
import shutil
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/'scripts/eval'))
import ec_all
from analyze_ec_all import stats, comparison

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
PLAN = json.loads((BASE/'preparation/plan.json').read_text())
TRIALS = {t['trial_id']: t for t in PLAN['trials']}
MODELS = ['GROW', 'e4', 'ec0']
GROUPS = ['collection', 'gui', 'combat']
FAMILIES = ['mine', 'craft3x3', 'craft2x2', 'smelt', 'kill']
data = {}
audit = {}
for path, digest in json.loads((BASE/'preparation/cpu_acceptance.json').read_text())['files'].items():
    assert ec_all.sha(ROOT/path) == digest, path
for model in MODELS:
    rows = {}; initial = 0; completed_workers = 0; workers = []
    for rank in range(8):
        directory = BASE/model/f'worker{rank}'
        assert not (directory/'failure.json').exists()
        result_file = directory/'results.jsonl'
        if not result_file.exists():
            continue
        if (directory/'complete.json').exists():
            complete = json.loads((directory/'complete.json').read_text())
            assert complete['plan_sha256'] == ec_all.sha(BASE/'preparation/plan.json')
            assert complete['results_sha256'] == ec_all.sha(result_file)
            completed_workers += 1
        local = []
        for line in result_file.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break  # Live file may have one unfinished final write.
            key = row['trial_id']; trial = TRIALS[key]
            assert key not in rows
            assert row['model_id'] == model and row['task'] == trial['task_name']
            for field in ['record_id', 'repeat_index', 'reset_seed', 'inference_seed',
                          'report_group', 'report_category', 'seen_in_current_rl_pool']:
                assert row[field] == trial[field], (model, key, field)
            ec_all.terminal_accept(trial, row['final_info'])
            rows[key] = row; local.append(row)
        for line in (directory/'initializations.jsonl').read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            ec_all.init_accept(TRIALS[row['trial_id']], row['info']); initial += 1
        request_file = directory/'requests.jsonl'
        workers.append(dict(rank=rank, completed=len(local), request_bytes=request_file.stat().st_size,
                            request_mtime=request_file.stat().st_mtime,
                            result_mtime=result_file.stat().st_mtime))
    data[model] = rows
    (OUT/f'{model}_snapshot.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows.values()))
    audit[model] = dict(completed=len(rows), completed_workers=completed_workers,
                       initializations_checked=initial, invalid=sum(r['status']=='invalid' for r in rows.values()),
                       retries=sum(r['attempt_count']-1 for r in rows.values()),
                       invalid_action_calls=sum(r['invalid_action_calls'] for r in rows.values()),
                       model_calls_completed=sum(r['inference_calls'] for r in rows.values()),workers=workers)
    if model in ('GROW', 'e4'):
        assert set(rows) == set(TRIALS) and completed_workers == 8

invalid = set().union(*({k for k,r in rows.items() if r['status']=='invalid'} for rows in data.values()))
record_keys = defaultdict(set)
for key,t in TRIALS.items():
    record_keys[t['record_id']].add(key)
all_three = set.intersection(*(set(rows) for rows in data.values()))
finished_records = {rid for rid,keys in record_keys.items() if keys <= all_three}
matched_keys = set().union(*(record_keys[rid] for rid in finished_records))
valid = {m:{k:r for k,r in rows.items() if k not in invalid} for m,rows in data.items()}

def enhanced_stats(rows):
    result = stats(rows)
    records = defaultdict(list)
    for r in rows:
        records[r['record_id']].append(r)
    n3 = [rr for rr in records.values() if len(rr)==3]
    result['records_with_3_valid_trials'] = len(n3)
    result['success_count_distribution_3_trials'] = dict(sorted(Counter(str(sum(r['success'] for r in rr)) for rr in n3).items()))
    result['all3_success_fraction'] = sum(all(r['success'] for r in rr) for rr in n3)/len(n3) if n3 else None
    return result

def detail(keys, model):
    return {k:r for k,r in valid[model].items() if k in keys}

def summarize(keys, models):
    cohorts = {m:detail(keys,m) for m in models}
    assert all(set(v)==set(next(iter(cohorts.values()))) for v in cohorts.values())
    result = {'models':{m:enhanced_stats(list(r.values())) for m,r in cohorts.items()},'comparisons':{}}
    for base,method in [('GROW','e4'),('e4','ec0'),('GROW','ec0')]:
        if base in models and method in models:
            a,b=cohorts[base],cohorts[method]
            comp=comparison(a,b)
            comp['episode_transitions'] = dict(Counter(
                f'{int(a[k]["success"])}->{int(b[k]["success"])}' for k in a))
            result['comparisons'][f'{method}_minus_{base}']=comp
    return result

full_base = {}
full_completed_categories = {}
matched = {}
for split,seen in [('all',None),('trained',True),('unseen',False)]:
    split_keys = {k for k,t in TRIALS.items() if seen is None or t['seen_in_current_rl_pool']==seen}
    full_base[split] = {'overall':summarize(split_keys,['GROW','e4']),'groups':{}}
    for group in GROUPS:
        keys={k for k in split_keys if TRIALS[k]['report_group']==group}
        full_base[split]['groups'][group]=summarize(keys,['GROW','e4'])
    for model in ['GROW','e4']:
        full_base[split]['overall']['models'][model]['three_category_macro_ASR']=float(np.mean([
            full_base[split]['groups'][g]['models'][model]['ASR'] for g in GROUPS]))
    full_completed_categories[split] = {}
    for family in FAMILIES:
        keys={k for k in split_keys if TRIALS[k]['report_category']==family}
        complete=keys <= all_three
        full_completed_categories[split][family]={'complete':complete,'planned_episodes':len(keys),
            'ec0_completed':sum(k in data['ec0'] for k in keys),
            'statistics':summarize(keys,MODELS) if complete else None}
    # Exploratory subset: all three scheduled repeats completed, same records for all arms.
    keys=split_keys & matched_keys
    matched[split]={'scope':'Exploratory scheduled prefix, all three repeats completed per record; not representative of full GUI/All',
                    'overall':summarize(keys,MODELS),'groups':{},'families':{}}
    for field,names in [('report_group',GROUPS),('report_category',FAMILIES)]:
        dest='groups' if field=='report_group' else 'families'
        for name in names:
            kk={k for k in keys if TRIALS[k][field]==name}
            if kk:matched[split][dest][name]=summarize(kk,MODELS)

# Paired bootstrap of the three-category macro score, retaining category weights.
macro_boot=[];rng=np.random.default_rng(0)
for group in GROUPS:
    by_name=defaultdict(list)
    for rid,keys in record_keys.items():
        tt=TRIALS[next(iter(keys))]
        if tt['report_group']!=group:continue
        kk=keys-invalid
        delta=np.mean([int(data['e4'][k]['success'])-int(data['GROW'][k]['success']) for k in kk])
        by_name[tt['task_name']].append(delta)
    ss=np.array([sum(v) for v in by_name.values()]);nn=np.array([len(v) for v in by_name.values()])
    ix=rng.integers(0,len(ss),size=(10000,len(ss)))
    macro_boot.append(ss[ix].sum(1)/nn[ix].sum(1))
macro_ci=np.percentile(np.mean(macro_boot,axis=0),[2.5,97.5]).tolist()

task_rows=[]
for rid,keys in record_keys.items():
    t=TRIALS[next(iter(keys))];kk=keys-invalid
    row=dict(record_id=rid,task=t['task_name'],family=t['report_category'],seen=t['seen_in_current_rl_pool'],
             ec0_all_trials_completed=keys<=all_three,retained_trial_count=len(kk))
    for model in MODELS:
        row[model]=float(np.mean([data[model][k]['success'] for k in kk])) if keys <=set(data[model]) else None
    row['e4_minus_GROW']=row['e4']-row['GROW']
    row['ec0_minus_e4']=row['ec0']-row['e4'] if row['ec0'] is not None else None
    task_rows.append(row)
with (OUT/'per_record_scores.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(task_rows[0]));writer.writeheader();writer.writerows(task_rows)

paper=json.loads((BASE/'progress_20261207T0540Z/paper_comparison.json').read_text())['paper']
report=dict(utc=datetime.now(timezone.utc).isoformat(),client_time=datetime.now(ZoneInfo('America/Los_Angeles')).isoformat(),
            planned_records=798,planned_episodes_per_model=2394,audit=audit,
            invalid_trial_ids=sorted(invalid),invalid_mask_note='Current union of all three models; recompute after EC finishes',
            matched_complete_records=len(finished_records),full_base=full_base,
            full_completed_categories=full_completed_categories,matched=matched,
            e4_minus_GROW_macro_ci95=macro_ci,paper=paper,
            paper_source='https://arxiv.org/html/2605.20246v2#S4.T1',
            disk_free_TiB=shutil.disk_usage(ROOT).free/2**40)
(OUT/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
print('FULL BASELINE TABLE')
for model in ['GROW','e4']:
    print(model,{g:full_base['all']['groups'][g]['models'][model]['ASR'] for g in GROUPS},
          'macro',full_base['all']['overall']['models'][model]['three_category_macro_ASR'])
print('FULL CATEGORY EC COMPARISONS')
for split,by_f in full_completed_categories.items():
    for family,r in by_f.items():
        if r['complete']:
            print(split,family, 'rates',{m:s['ASR'] for m,s in r['statistics']['models'].items()},
                  'EC-e4',r['statistics']['comparisons']['ec0_minus_e4'])
print('EC AUDIT',audit['ec0']['completed'],'matched_complete_records',len(finished_records),'invalid',len(invalid))
print('FULL BASE e4-GROW macroCI',macro_ci)
for split in full_base:
    print('BASE_SPLIT',split,full_base[split]['overall']['comparisons']['e4_minus_GROW'])
print('MATCHED GUI (PARTIAL)',matched['all']['groups']['gui'])
