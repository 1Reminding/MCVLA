"""Audit completed e4bF development and e4b All; generate paired comparisons.

CPU analysis only. No training/evaluation source or completed receipts are changed.
"""
from collections import Counter, defaultdict
from datetime import datetime
import csv
import json
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CONTROL = ROOT / 'outputs/rl_runs/_launch/ec_followup_resume_20261209'
ALL = ROOT / 'outputs/eval/ec_phase2_all'
sys.path[:0] = [str(ROOT / x) for x in ('scripts/rl', 'scripts/analysis', 'scripts/eval')]
import analyze_clean as ac
import paper_metrics_phase2 as pm
import run_ec_pipeline as core
import ec_all as ec
import analyze_ec_all as aa


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def csv_write(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


assert read(CONTROL / 'complete.json')['phase'] == 'updated_step2_complete'
assert read(CONTROL / 'eval_ebf.done.json')['returncode'] == 0
assert read(ALL / 'extensions/e4b/complete.json')['phase'] == 'All_extension_complete'
assert not (CONTROL / 'STOP_REQUESTED.json').exists()
fingerprints = {}
for relative in ['paper_metrics.json', 'ebf_vs_e4b.json', 'ec1_vs_ebf.json',
                 'ec1_vs_e4b.json', 'paired_two_sequence.json', 'ebf_eval_acceptance.json',
                 'eval_ebf.done.json', 'run_e4b_All.done.json', 'complete.json']:
    source = CONTROL / relative
    shutil.copy2(source, OUT / ('development_metrics.json' if relative == 'paper_metrics.json' else relative))
    fingerprints[str(source.relative_to(ROOT))] = ec.sha(source)
for name in ['analysis.json', 'complete.json', 'table.md', 'acceptance.json']:
    source = ALL / 'extensions/e4b' / name
    shutil.copy2(source, OUT / ('All_' + name))
    fingerprints[str(source.relative_to(ROOT))] = ec.sha(source)

dev_names = ['e4b', 'ebf', 'ec1']
labels = {'e4b': 'e4b', 'ebf': 'e4bF', 'ec1': 'ec1'}
dev_audit = {}
for model in dev_names:
    count = retries = invalid = observed_diffs = 0
    for tag, filename, chunks, base in [
        ('atlas', 'atlas_tasks.json', 15, 50000017),
        ('r4probe2', 'r4_probe_tasks.json', 8, 40000003),
        ('etr', 'clean_eval_trained_nosmelt.json', 15, 60000011),
    ]:
        tasks = read(ROOT / 'configs' / filename)
        for chunk in range(chunks):
            source = ROOT / f'outputs/rl_runs/eval_r2_grow_s0_{tag}_{model}_c{chunk}/episodes.jsonl'
            rows = [r for r in jsonl(source) if r['split'] == 'val']
            fingerprints[str(source.relative_to(ROOT))] = ec.sha(source)
            expected = Counter((task, base + j * 8 + k)
                               for j, task in enumerate(tasks[chunk::chunks]) for k in range(8))
            assert Counter((r['task'], r['seed']) for r in rows) == expected
            before = {(r['task'], r['seed']): r for r in jsonl(
                ROOT / f'outputs/rl_runs/eval_r2_grow_s0_{tag}_e4b_c{chunk}/episodes.jsonl') if r['split'] == 'val'}
            for r in rows:
                retries += r.get('eval_retry_count', 0)
                invalid += bool(r.get('eval_invalid'))
                assert not r.get('hinted') and core.valid_terminal(r)
                assert r['paired_init'] and r['effective_reset_seed'] == r['seed'] == r['callback_rng_seed']
                old = before[(r['task'], r['seed'])]
                assert r['task_config_sha256'] == old['task_config_sha256']
                observed_diffs += r['initial_state_sha256'] != old['initial_state_sha256']
            count += len(rows)
    assert count == 2392 and invalid == 0 and retries == 0
    dev_audit[model] = dict(scheduled=count, invalid=invalid, retries=retries, chunks=38,
                           requested_config_mismatches_vs_e4b=0,
                           observed_initial_state_hash_differences_vs_e4b=observed_diffs)

meta = read(ROOT / 'configs/atlas_meta.json')
cat, pool = meta['category'], meta['pool_sizes']
splits = {n: set(read(ROOT / 'configs' / f)) for n, f in [
    ('unseen', 'clean_test_tasks.json'), ('trained', 'clean_eval_trained_tasks.json')]}
tasks = splits['unseen'] | splits['trained']
excluded, exclusions = ac.evaluation_exclusions(['e4', 'ec0', *dev_names])
assert not excluded
raw = {m: pm.load(m, cat, tasks) for m in dev_names}
metrics = read(OUT / 'development_metrics.json')
curves = {}; comparisons = {}; step_comparisons = {}; family_contributions = {}
for m in dev_names:
    curves[m] = {}
    for split, selected in splits.items():
        rows = [r for r in raw[m].values() if r['task'] in selected]
        counts = Counter(r['task'] for r in rows)
        family_tasks = Counter(cat[t] for t in counts)
        weights = {t: pool[cat[t]] / sum(pool.values()) / family_tasks[cat[t]] for t in counts}
        histogram = np.zeros(601)
        for r in rows:
            if r['won']:
                histogram[r['steps']] += weights[r['task']] / counts[r['task']]
        curves[m][split] = np.cumsum(histogram).tolist()
        assert np.isclose(curves[m][split][-1], metrics['models'][m][split]['benchmark_weighted']['ASR'])
for method, base in [('ebf', 'e4b'), ('ec1', 'ebf'), ('ec1', 'e4b')]:
    key = f'{method}_minus_{base}'
    comparisons[key] = {}; step_comparisons[key] = {}; family_contributions[key] = {}
    source = read(CONTROL / f'{method}_vs_{base}.json')[method]
    for split, selected in splits.items():
        comparison = source[f'{split}_vs_{base}']
        comparisons[key][split] = comparison
        a = {k: r for k, r in raw[base].items() if r['task'] in selected}
        b = {k: r for k, r in raw[method].items() if r['task'] in selected}
        step_comparisons[key][split] = pm.compare(a, b, cat, pool)
        assert np.allclose(step_comparisons[key][split]['weighted_ci95'], comparison['weighted_ci95'])
        family_contributions[key][split] = {
            f: (v['b'] - v['a']) * pool[f] / sum(pool.values())
            for f, v in comparison['families'].items() if f != 'all'}

# Validate all five All runs using their completed worker hashes and exact trial IDs.
aa.MODELS = {m: None for m in ['GROW', 'e4', 'ec0', 'ec1', 'e4b']}
plan = read(ec.AUDIT / 'plan.json')
all_raw = aa.read_models(ALL, plan)
trials = {r['trial_id']: r for r in plan['trials']}
all_audit = {}
for m, rows in all_raw.items():
    for k, r in rows.items():
        ec.terminal_accept(trials[k], r['final_info'])
        assert r['environment_action_steps'] == r['final_info']['step_count']
        assert bool(r['success']) == bool(r['final_info']['won'])
    all_audit[m] = dict(scheduled=len(rows), workers=8,
        invalid=sum(r['status'] == 'invalid' for r in rows.values()),
        retries=sum(r['attempt_count'] - 1 for r in rows.values()))
    for rank in range(8):
        p = ALL / m / f'worker{rank}/results.jsonl'
        fingerprints[str(p.relative_to(ROOT))] = ec.sha(p)
all_data, all_exclusions = aa.common_cohort(all_raw)
assert all_exclusions['union_trials'] == 1 and all_audit['e4b']['invalid'] == 0
saved_all = read(OUT / 'All_analysis.json')
for m, rows in all_data.items():
    for group in ['collection', 'gui', 'combat']:
        actual = aa.stats([r for r in rows.values() if r['report_group'] == group])
        stored = saved_all['models'][m]['all']['groups'][group]
        for field in ['ASR', 'task_std', 'Steps_success_pooled', 'normalized_AUC_0_600']:
            assert np.isclose(actual[field], stored[field]), (m, group, field)


def record_rates(arms, keys):
    """Average training runs at each official record, preserving duplicate names."""
    result = {}
    for arm in arms:
        by_record = defaultdict(list)
        for k in sorted(keys):
            r = all_data[arm][k]
            by_record[r['record_id']].append(r)
        for rid, rows in by_record.items():
            rec = result.setdefault(rid, dict(task=rows[0]['task'], group=rows[0]['report_group'], scores=[]))
            rec['scores'].append(float(np.mean([r['success'] for r in rows])))
    return {rid: dict(task=v['task'], group=v['group'], score=float(np.mean(v['scores'])))
            for rid, v in result.items()}


def clustered_delta(base, method, rng):
    by_name = defaultdict(list)
    for rid in sorted(base):
        assert base[rid]['task'] == method[rid]['task']
        by_name[base[rid]['task']].append(method[rid]['score'] - base[rid]['score'])
    names = sorted(by_name)
    sums = np.array([sum(by_name[n]) for n in names])
    counts = np.array([len(by_name[n]) for n in names])
    idx = rng.integers(0, len(names), size=(10000, len(names)))
    bootstrap = sums[idx].sum(1) / counts[idx].sum(1)
    value = dict(records=len(base), tasks=len(names), base_ASR=float(np.mean([r['score'] for r in base.values()])),
                 method_ASR=float(np.mean([r['score'] for r in method.values()])),
                 difference=float(sums.sum() / counts.sum()), ci95=np.percentile(bootstrap, [2.5, 97.5]).tolist(),
                 task_win_tie_loss=dict(Counter('win' if np.mean(d) > 0 else 'loss' if np.mean(d) < 0 else 'tie'
                                               for d in by_name.values())))
    return value, bootstrap


def all_comparison(base_arms, method_arms, keys):
    a, b = record_rates(base_arms, keys), record_rates(method_arms, keys)
    rng = np.random.default_rng(0)
    groups = {}; bootstraps = []
    for group in ['collection', 'gui', 'combat']:
        ag = {k: v for k, v in a.items() if v['group'] == group}
        bg = {k: v for k, v in b.items() if v['group'] == group}
        groups[group], boot = clustered_delta(ag, bg, rng)
        bootstraps.append(boot)
    macro = dict(base_ASR=float(np.mean([g['base_ASR'] for g in groups.values()])),
                 method_ASR=float(np.mean([g['method_ASR'] for g in groups.values()])),
                 difference=float(np.mean([g['difference'] for g in groups.values()])),
                 ci95=np.percentile(np.mean(bootstraps, axis=0), [2.5, 97.5]).tolist())
    overall, _ = clustered_delta(a, b, np.random.default_rng(0))
    return dict(base_arms=base_arms, method_arms=method_arms, groups=groups, macro=macro, overall=overall,
        bootstrap='10000 paired task-name clusters; preserve duplicate-record weights; macro stratified by three reporting groups; average training runs before resampling')


keys = set(all_data['e4b'])
all_comparisons = {}
for label, base, method in [('ec0_minus_e4', ['e4'], ['ec0']), ('ec1_minus_e4b', ['e4b'], ['ec1']),
                             ('ECmean_minus_RLmean', ['e4', 'e4b'], ['ec0', 'ec1']),
                             ('e4b_minus_e4', ['e4'], ['e4b']), ('ec1_minus_ec0', ['ec0'], ['ec1'])]:
    all_comparisons[label] = {}
    for split, subset in [('all', keys),
        ('outside_development', {k for k in keys if all_data['e4b'][k]['task'] not in tasks}),
        ('unseen', {k for k in keys if not all_data['e4b'][k]['seen_in_current_rl_pool']}),
        ('trained', {k for k in keys if all_data['e4b'][k]['seen_in_current_rl_pool']})]:
        all_comparisons[label][split] = all_comparison(base, method, subset)

all_paired_steps = aa.comparison(all_data['e4b'], all_data['ec1'])
all_curves = {}
for m, rows in all_data.items():
    all_curves[m] = {}
    for group in ['collection', 'gui', 'combat', 'overall']:
        selected = [r for r in rows.values() if group == 'overall' or r['report_group'] == group]
        by_record = Counter(r['record_id'] for r in selected)
        hist = np.zeros(601)
        for r in selected:
            if r['success']:
                hist[r['environment_action_steps']] += 1 / len(by_record) / by_record[r['record_id']]
        all_curves[m][group] = np.cumsum(hist).tolist()
    all_curves[m]['macro'] = np.mean([all_curves[m][g] for g in ['collection', 'gui', 'combat']], axis=0).tolist()
    assert np.isclose(all_curves[m]['macro'][-1], saved_all['models'][m]['all']['macro_ASR'])
for label, arms in [('RLmean', ['e4', 'e4b']), ('ECmean', ['ec0', 'ec1'])]:
    all_curves[label] = {g: np.mean([all_curves[m][g] for m in arms], axis=0).tolist()
                         for g in all_curves[arms[0]]}

status = dict(checked_at=datetime.now(ZoneInfo('America/Los_Angeles')).isoformat(),
    phase=read(CONTROL / 'status.json')['phase'], development_audit=dev_audit, all_audit=all_audit,
    all_common_mask=all_exclusions, all_terminal_records_rechecked=sum(len(r) for r in all_raw.values()),
    all_result_worker_hashes_checked=40, free_TiB=shutil.disk_usage(ROOT).free / 2**40,
    next_planned_stage='e4 full-state continuation: compute-matched e4c then e4L250; not started',
    e4bF_development_completed=read(CONTROL / 'eval_ebf.done.json')['completed_utc'],
    e4b_All_completed=read(ALL / 'extensions/e4b/complete.json')['utc'])
result = dict(status=status, labels=labels, development_exclusions=exclusions, development_curves=curves,
    development_comparisons=comparisons, development_paired_steps=step_comparisons,
    weighted_family_gain_contributions=family_contributions, All_comparisons=all_comparisons,
    All_paired_ec1_vs_e4b=all_paired_steps, All_curves=all_curves,
    uncertainty_note='Task uncertainty only. Two RL/EC runs and one terminal-SFT run do not establish training-run variance or a timing-only causal effect.')
write('analysis.json', result)
write('status.json', status)
write('source_sha256.json', fingerprints)

rows = []
for m in dev_names:
    for split in splits:
        x = metrics['models'][m][split]
        for group, s in [*x['columns'].items(), ('benchmark_weighted', x['benchmark_weighted'])]:
            rows.append(dict(model=labels[m], split=split, group=group, ASR=s['ASR'], task_SD=s['task_SD'],
                Steps_success_pooled=s['Steps_success_pooled'], FT_task_equal=s['FT_task_equal'],
                all8_success_task_equal=s['all8_success_task_equal'], AUC_exact=s['AUC_exact'],
                **{f'budget_{b}': value for b, value in s['success_by_budget'].items()}))
csv_write('development_metrics.csv', rows)
csv_write('development_budget_curves.csv', [dict(model=labels[m], split=s, budget=b, ASR=value)
          for m, splits_ in curves.items() for s, values in splits_.items() for b, value in enumerate(values)])
csv_write('All_budget_curves.csv', [dict(model=m, group=g, budget=b, ASR=value)
          for m, groups in all_curves.items() for g, values in groups.items() for b, value in enumerate(values)])
csv_write('All_macro_comparisons.csv', [dict(comparison=label, split=split, **{k:v for k,v in x['macro'].items() if k!='ci95'},
          CI_low=x['macro']['ci95'][0], CI_high=x['macro']['ci95'][1])
          for label, splits_ in all_comparisons.items() for split, x in splits_.items()])

print('STATUS', json.dumps(status, ensure_ascii=False))
print('DEV_PAIRED_STEPS', json.dumps(step_comparisons))
print('ALL', json.dumps({k:{s:dict(macro=v['macro'], overall=v['overall']) for s,v in x.items() if s in ['all','outside_development']}
                          for k,x in all_comparisons.items()}))
print('ALL_PAIRED_STEPS', json.dumps(all_paired_steps))
print('DEV_WEIGHTED_CONTRIBUTIONS', json.dumps(family_contributions))
