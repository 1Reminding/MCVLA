#!/usr/bin/env python3
"""Recompute the six-model OpenHA All table from the archived terminal records."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import json
import math

SOURCE = Path(__file__).resolve().parents[1] / 'outputs/eval/ec_phase2_all'
MODELS = ('GROW', 'e4', 'e4b', 'ec0', 'ec1', 'ecL')
GROUPS = {'collection': 153, 'gui': 596, 'combat': 49}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read_trials(name):
    rows = {}
    for worker in range(8):
        path = SOURCE / name / f'worker{worker}' / 'results.jsonl'
        with path.open(encoding='utf-8') as file:
            for line in file:
                row = json.loads(line)
                trial = row['trial_id']
                require(trial not in rows and row['model_id'] == name, (name, trial))
                require(row['status'] in ('complete', 'invalid'), (name, trial, row['status']))
                require(isinstance(row['success'], bool), (name, trial, 'success'))
                rows[trial] = row
    require(len(rows) == 2394, (name, len(rows)))
    return rows


def main():
    report = json.loads((SOURCE / 'extensions/ecL/analysis.json').read_text())
    raw = {name: read_trials(name) for name in MODELS}
    excluded = {key for rows in raw.values() for key, row in rows.items()
                if row['status'] == 'invalid'}
    require(excluded == set(report['exclusions']['trial_ids']), 'invalid trial set')
    reference = raw['GROW']
    keys = ('record_id', 'task', 'repeat_index', 'reset_seed', 'inference_seed', 'report_group')
    scores = {}
    for name, rows in raw.items():
        require(rows.keys() == reference.keys(), (name, 'trial IDs'))
        data = {key: defaultdict(list) for key in GROUPS}
        for key, row in rows.items():
            require(all(row[k] == reference[key][k] for k in keys), (name, key, 'pairing'))
            if key not in excluded:
                data[row['report_group']][row['record_id']].append(row['success'])
        expected = report['models'][name]['all']
        values = []
        for group, count in GROUPS.items():
            records = data[group]
            require(len(records) == count, (name, group, len(records)))
            score = mean(mean(repeats) for repeats in records.values())
            require(math.isclose(score, expected['groups'][group]['ASR'], abs_tol=1e-12),
                    (name, group, score))
            values.append(score)
        scores[name] = mean(values)
        require(math.isclose(scores[name], expected['macro_ASR'], abs_tol=1e-12), name)
        print(f'{name:<5} {scores[name]:.4%}')
    rl = mean((scores['e4'], scores['e4b']))
    ec = mean((scores['ec0'], scores['ec1']))
    print(f'Excluded {len(excluded)} paired trial(s). RL150 {rl:.4%}, EC150 {ec:.4%}, '
          f'difference {(ec-rl)*100:+.4f} pp.')


if __name__ == '__main__':
    main()
