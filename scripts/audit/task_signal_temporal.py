"""Temporal task-signal audit; historical predictions, not counterfactual RL gains."""
import argparse
import collections
import json
import math
from pathlib import Path
import random
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=Path, required=True)
    parser.add_argument('--categories', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--group-size', type=int, default=8)
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    categories = json.loads(args.categories.read_text())['category'] if args.categories else {}
    groups = collections.defaultdict(list)
    for line in args.episodes.open():
        episode = json.loads(line)
        if episode.get('split') == 'train':
            groups[(int(episode['call']), int(episode['env_id']) // args.group_size)].append(episode)
    by_call = collections.defaultdict(list)
    for (call, slot), episodes in groups.items():
        assert len(episodes) == args.group_size, (call, slot, len(episodes))
        assert len({e['task'] for e in episodes}) == 1, (call, slot)
        task = episodes[0]['task']
        family = categories.get(task, episodes[0].get('fam', task.split(':')[0]))
        by_call[call].append((task, family, episodes))
    history = collections.defaultdict(list)
    global_counts = [0, 0]
    family_counts = collections.defaultdict(lambda: [0, 0])
    records = []
    for call, batch in sorted(by_call.items()):
        # Freeze predictions before revealing ANY result from this call.
        global_p = (global_counts[0] + 1) / (global_counts[1] + 2)
        for task, family, episodes in batch:
            if history[task]:
                previous = history[task][-2:]
                task_p = (1 + sum(s for s, n in previous)) / (2 + sum(n for s, n in previous))
                fs, fn = family_counts[family]
                family_p = (fs + 1) / (fn + 2)
                outcomes = [int(e['won'] > 0.5) for e in episodes]
                records.append(dict(task=task, call=call, p=task_p,
                    next_rate=statistics.mean(outcomes),
                    mixed=int(0 < sum(outcomes) < len(outcomes)),
                    score=math.sqrt(task_p * (1 - task_p)),
                    brier_task=statistics.mean((task_p-y)**2 for y in outcomes),
                    brier_global=statistics.mean((global_p-y)**2 for y in outcomes),
                    brier_family=statistics.mean((family_p-y)**2 for y in outcomes)))
        for task, family, episodes in batch:
            successes = sum(int(e['won'] > 0.5) for e in episodes)
            n = len(episodes)
            history[task].append((successes, n))
            global_counts[0] += successes
            global_counts[1] += n
            family_counts[family][0] += successes
            family_counts[family][1] += n
    if not records:
        raise ValueError('No repeated visits after an earlier training call')
    ranked = sorted(records, key=lambda r: (r['score'], r['task'], r['call']))
    quartiles = []
    for i in range(4):
        subset = ranked[len(ranked)*i//4:len(ranked)*(i+1)//4]
        quartiles.append(dict(quartile_low_to_high=i+1, n=len(subset),
            mean_score=statistics.mean(r['score'] for r in subset),
            next_group_mixed_rate=statistics.mean(r['mixed'] for r in subset),
            next_success_rate=statistics.mean(r['next_rate'] for r in subset)))
    by_task = collections.defaultdict(list)
    for r in records:
        by_task[r['task']].append(r)
    keys = sorted(by_task)
    intervals = {}
    for comparator in ('global', 'family'):
        rng = random.Random(0)
        boot = []
        for _ in range(args.bootstrap):
            sampled = rng.choices(keys, k=len(keys))
            boot.append(statistics.mean(r['brier_task']-r['brier_'+comparator]
                for key in sampled for r in by_task[key]))
        boot.sort()
        intervals[comparator] = [boot[int(.025*len(boot))], boot[min(len(boot)-1,int(.975*len(boot)))]]
    result = dict(
        purpose='Past-call-only predictive audit; not a counterfactual training improvement estimate.',
        source=str(args.episodes), group_identity='(call, env_id // group_size)',
        group_size=args.group_size, groups=len(groups), distinct_tasks=len(history),
        repeat_visits=len(records), tasks_with_repeat_visits=len(by_task),
        brier={k:statistics.mean(r['brier_'+k] for r in records) for k in ('task','global','family')},
        brier_difference_ci95_task_cluster=intervals,
        pearson_previous_estimate_next_rate=statistics.correlation([r['p'] for r in records],[r['next_rate'] for r in records]),
        learnability_quartiles=quartiles,
        limitations=[
            'Historical policy changes over time; this is observational and not a scheduler experiment.',
            'No independent training seeds are added by task-cluster bootstrap.',
            'Tied scores can straddle quartiles; quartiles are descriptive.',
            'Mixed terminal outcomes do not capture all e4 discounted-advantage information.',
            'Repeated world/spawn conditions limit extrapolation to new initializations.'
        ])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
