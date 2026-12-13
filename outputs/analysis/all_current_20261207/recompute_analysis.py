from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo
import csv
import hashlib
import json
import math
import shutil
import sys

ROOT = Path('/mnt/liyang/xingqinghua/MCVLA')
BASE = ROOT / 'outputs/eval/ec_phase2_all'
OUT = ROOT / 'outputs/analysis/all_current_20261207'
sys.path.insert(0, str(ROOT / 'scripts/eval'))
import analyze_ec_all as aa
from ec_all import terminal_accept
import numpy as np

OUT.mkdir(parents=True, exist_ok=True)
plan = json.loads((BASE / 'preparation/plan.json').read_text())
raw = aa.read_models(BASE, plan)
trials = {r['trial_id']: r for r in plan['trials']}
for rows in raw.values():
    for key, row in rows.items():
        terminal_accept(trials[key], row['final_info'])
        assert row['success'] == bool(row['final_info'].get('won'))
        assert row['environment_action_steps'] == row['final_info']['step_count']
data, exclusions = aa.common_cohort(raw)
fresh = aa.analyze(raw)
old = json.loads((BASE / 'analysis.json').read_text())

def same(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            same(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same(x, y)
    elif isinstance(a, float):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), (a, b)
    else:
        assert a == b, (a, b)

same(fresh, old)
def select(model, predicate):
    return {k:r for k,r in data[model].items() if predicate(r)}

families = ['mine', 'craft3x3', 'craft2x2', 'smelt', 'kill']
groups = ['collection', 'gui', 'combat']
family_results = {}
total_diff = fresh['vs_e4']['ec0']['all']['ASR_difference']
for family in families:
    rows = {m:select(m, lambda r: r['report_category'] == family) for m in data}
    scores = {m:aa.stats(list(v.values())) for m,v in rows.items()}
    comparison = aa.comparison(rows['e4'], rows['ec0'])
    count = scores['e4']['records']
    contribution = count / 798 * comparison['ASR_difference']
    family_results[family] = {'scores':scores, 'ec0_minus_e4':comparison,
        'contribution_to_all_gain_pp':100*contribution,
        'share_of_all_gain':contribution/total_diff}

dev_unseen = set(json.loads((ROOT/'configs/clean_test_tasks.json').read_text()))
dev_trained = set(json.loads((ROOT/'configs/clean_eval_trained_tasks.json').read_text()))
dev = dev_unseen | dev_trained
subsets = {}
for name,predicate in [
    ('in_development_tasks', lambda r:r['task'] in dev),
    ('outside_development_tasks', lambda r:r['task'] not in dev),
    ('outside_development_and_unseen_rl', lambda r:r['task'] not in dev and not r['seen_in_current_rl_pool']),
    ('excluding_smelt', lambda r:r['report_category'] != 'smelt')]:
    rows = {m:select(m,predicate) for m in data}
    subsets[name] = {'scores':{m:aa.stats(list(v.values())) for m,v in rows.items()},
        'ec0_minus_e4':aa.comparison(rows['e4'],rows['ec0'])}

reliability = {}
for model,rows in data.items():
    records = defaultdict(list)
    names = defaultdict(list)
    for r in rows.values():
        records[r['record_id']].append(r)
        names[r['task']].append(r)
    complete = {k:v for k,v in records.items() if len(v)==3}
    histogram = Counter(sum(r['success'] for r in rr) for rr in complete.values())
    reliability[model] = {'completed_three_trial_records':len(complete),
        'successes_0_1_2_3_histogram':dict(sorted(histogram.items())),
        'all_three_success_fraction':histogram[3]/len(complete),
        'any_success_records':sum(any(r['success'] for r in rr) for rr in records.values()),
        'distinct_name_equal_ASR':float(np.mean([np.mean([r['success'] for r in rr]) for rr in names.values()]))}
paired = Counter((int(data['e4'][k]['success']), int(data['ec0'][k]['success'])) for k in data['e4'])
transition = np.zeros((4,4), dtype=int)
by_model_record = {}
for model,rows in data.items():
    records = defaultdict(list)
    for r in rows.values():records[r['record_id']].append(r)
    by_model_record[model] = records
for rid, rows in by_model_record['e4'].items():
    if len(rows)==3:
        transition[sum(r['success'] for r in rows),
                   sum(r['success'] for r in by_model_record['ec0'][rid])] += 1

macro_comparisons = {}
for method, baseline in [('e4','GROW'), ('ec0','GROW'), ('ec0','e4')]:
    rng = np.random.default_rng(0)
    boot = np.zeros(10000)
    for group in groups:
        by_name = defaultdict(list)
        for rid, rr in by_model_record[method].items():
            if rr[0]['report_group'] != group:continue
            diff = np.mean([r['success'] for r in rr])-np.mean([r['success'] for r in by_model_record[baseline][rid]])
            by_name[rr[0]['task']].append(diff)
        names = sorted(by_name)
        sums = np.array([sum(by_name[k]) for k in names])
        counts = np.array([len(by_name[k]) for k in names])
        idx = rng.integers(0,len(names),size=(10000,len(names)))
        boot += (sums[idx].sum(1)/counts[idx].sum(1))/3
    macro_comparisons[f'{method}_minus_{baseline}'] = {
        'difference':fresh['models'][method]['all']['macro_ASR']-fresh['models'][baseline]['all']['macro_ASR'],
        'ci95':np.percentile(boot,[2.5,97.5]).tolist(),
        'method':'paired task-name cluster bootstrap stratified by report category; 10000 replicates, seed 0'}

audit = {'checked_at':datetime.now(ZoneInfo('America/Los_Angeles')).isoformat(),
    'result_hashes_and_identity_pairing':'all 24 worker result files passed',
    'terminal_checks':sum(map(len,raw.values())), 'existing_analysis_reproduced':True,
    'plan_sha256':hashlib.sha256((BASE/'preparation/plan.json').read_bytes()).hexdigest(),
    'models':{m:{'scheduled':len(rows),'retained':len(data[m]),
        'raw_successes':sum(r['success'] for r in rows.values()),
        'retained_successes':sum(r['success'] for r in data[m].values()),
        'retry_episodes':sum(r['attempt_count']>1 for r in rows.values()),
        'extra_attempts':sum(r['attempt_count']-1 for r in rows.values()),
        'invalid':sum(r['status']=='invalid' for r in rows.values()),
        'invalid_action_calls':sum(r['invalid_action_calls'] for r in rows.values())} for m,rows in raw.items()},
    'exclusions':exclusions,
    'final_completion':json.loads((BASE/'control/complete.json').read_text()),
    'last_status_snapshot':json.loads((BASE/'control/status.json').read_text()),
    'disk_free_TiB':shutil.disk_usage(ROOT).free/(1024**4)}
costs = {m:json.loads((BASE/'control'/f'{m}_complete.json').read_text()) for m in data}
report = {'audit':audit, 'all_metrics':fresh, 'costs':costs,
    'macro_comparisons':macro_comparisons,'families':family_results,'subsets':subsets,
    'reliability':reliability,
    'paired_episode_outcomes':{f'e4_{a}_ec0_{b}':n for (a,b),n in paired.items()},
    'e4_to_ec0_success_count_transition_797_records':transition.tolist(),
    'interpretation_limits':['Unseen refers only to current RL pool, not pretraining.','Task bootstrap does not estimate training-run variance.','Three trials per record do not permit pass@8.','Development and All use different task composition and inference protocols.','Observed reliability change does not identify a causal mechanism.']}
report['development_label_note'] = {
    'old_development_trained_but_outside_current_rl_pool':sorted({r['task'] for r in data['e4'].values() if r['task'] in dev_trained and not r['seen_in_current_rl_pool']}),
    'meaning':'Development uses historical split labels; All uses membership in the current EC RL task pool. Outside-development and outside-RL-pool filters are computed separately.'}
(OUT/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
csvrows = []
for rid,rr in by_model_record['e4'].items():
    row={'record_id':rid,'task':rr[0]['task'],'family':rr[0]['report_category'],
         'seen_in_current_rl_pool':rr[0]['seen_in_current_rl_pool'],
         'in_development_tasks':rr[0]['task'] in dev,'retained_repeats':len(rr)}
    for model in data:
        row[f'{model}_successes'] = sum(r['success'] for r in by_model_record[model][rid])
        row[f'{model}_ASR'] = row[f'{model}_successes']/len(rr)
    row['ec0_minus_e4_pp'] = 100*(row['ec0_ASR']-row['e4_ASR'])
    csvrows.append(row)
with (OUT/'per_record.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(csvrows[0]));writer.writeheader();writer.writerows(csvrows)
with (OUT/'metrics.csv').open('w',newline='') as f:
    fields=['model','split','category','records','ASR','task_std','FT_record','Steps_success_pooled','normalized_AUC_0_600']
    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
    for model,splits in fresh['models'].items():
        for split,results in splits.items():
            for category,metrics in {**results['groups'],'all_records':results['overall']}.items():
                writer.writerow({'model':model,'split':split,'category':category,**{k:metrics[k] for k in fields[3:]}})

print('AUDIT',json.dumps(audit,ensure_ascii=False))
print('MACRO',json.dumps(macro_comparisons))
print('COST',sum(v['allocated_GPU_hours'] for v in costs.values()))
print('RELIABILITY',json.dumps(reliability))
print('PAIRED_OUTCOMES',report['paired_episode_outcomes'])
print('TRANSITION',transition.tolist())
for family,r in family_results.items():
    print('FAMILY',family,'records',r['scores']['e4']['records'],'ASR',
        {m:round(v['ASR']*100,4) for m,v in r['scores'].items()},
        'delta_and_CI',r['ec0_minus_e4']['ASR_difference'],r['ec0_minus_e4']['ci95'],
        'contribution_pp',r['contribution_to_all_gain_pp'],'share',r['share_of_all_gain'])
for name,r in subsets.items():
    print('SUBSET',name,'records/names',r['scores']['e4']['records'],r['scores']['e4']['unique_task_names'],
        'ASR',{m:round(v['ASR']*100,4) for m,v in r['scores'].items()},
        'diff/CI',r['ec0_minus_e4']['ASR_difference'],r['ec0_minus_e4']['ci95'])
print('OUTPUT',OUT)
