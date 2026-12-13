"""Build successful state/action SFT rows from immutable episode frame dumps.

Default selection preserves the original random per-task cap. EC uses
--newest-first --train-only --plain-only --strict, with a global round cutoff.
Newer complete episodes are considered first; if the final episode crosses the
row cap, sample only the remaining rows from that episode with the fixed seed.
"""
import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

END_TOKENS = ("<|im_end|>", "<|endoftext|>")


def clean(text: str) -> str:
    t = text.strip()
    for e in END_TOKENS:
        t = t.replace(e, "")
    return t.strip()


def load_excluded_groups(path):
    """Index whole infrastructure-invalid groups, including already saved successes.

    Round and train sequence are global across all six EC segments. Validation
    identities are intentionally never matched against this training-only log.
    A configured but missing/malformed log is an error, never an empty mask.
    """
    if not path:
        return {}, {}
    records, index = {}, {}
    for line_no, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        required = ('round', 'group_id', 'train_seq', 'task', 'seed', 'env_ids')
        if any(record.get(key) is None for key in required):
            raise ValueError(f'Incomplete excluded group at {path}:{line_no}')
        group = tuple(int(record[key]) for key in ('train_seq', 'round', 'group_id'))
        env_ids = record['env_ids']
        if not isinstance(env_ids, list) or not env_ids or len(set(env_ids)) != len(env_ids):
            raise ValueError(f'Invalid excluded group members at {path}:{line_no}')
        canonical = dict(train_seq=group[0], round=group[1], group_id=group[2],
                         task=record['task'], seed=int(record['seed']),
                         env_ids=sorted(int(env_id) for env_id in env_ids))
        if group in records and records[group] != canonical:
            raise ValueError(f'Conflicting excluded group {group} at {path}:{line_no}')
        records[group] = canonical
        for env_id in canonical['env_ids']:
            identity = (group[0], group[1], env_id)
            if identity in index and index[identity] != group:
                raise ValueError(f'Overlapping excluded groups at {path}:{line_no}')
            index[identity] = group
    return records, index


def excluded_group(meta, records, index):
    if meta.get('split') != 'train':
        return None
    identity = tuple(meta.get(key) for key in ('train_seq', 'round', 'env_id'))
    if None in identity:
        raise ValueError('Excluded-group filtering requires training sequence, round and env_id')
    group = index.get(tuple(int(value) for value in identity))
    if group is not None:
        record = records[group]
        if meta.get('task') != record['task'] or meta.get('seed') != record['seed']:
            raise ValueError(f'Excluded-group task/seed differs from episode {identity}')
    return group


def build(args):
    if args.max_per_task <= 0:
        raise ValueError('--max-per-task must be positive')
    excluded = set(json.loads(Path(args.exclude_tasks).read_text())) if args.exclude_tasks else set()
    excluded_path = getattr(args, 'excluded_groups', None)
    excluded_records, excluded_index = load_excluded_groups(excluded_path)
    encountered_excluded = set()
    rng = random.Random(args.seed)
    by_task = collections.defaultdict(list)
    episodes_by_task = collections.defaultdict(list)
    stats = collections.Counter()
    seen_paths, seen_identity = set(), set()
    enriched = args.newest_first or args.train_only or args.strict
    for root in args.frames:
        for directory in sorted(Path(root).iterdir()):
            if not directory.is_dir():
                continue
            meta_file = directory / 'meta.json'
            if not meta_file.exists():
                stats['no_meta'] += 1
                continue
            resolved = str(directory.resolve())
            if args.strict and resolved in seen_paths:
                raise ValueError(f'Duplicate episode input directory: {directory}')
            seen_paths.add(resolved)
            meta = json.loads(meta_file.read_text())
            if args.train_only and meta.get('split') != 'train':
                stats['excluded_nontraining'] += 1
                continue
            if args.through_round is not None:
                if meta.get('round') is None:
                    raise ValueError(f'Round cutoff requires episode provenance: {directory}')
                if int(meta['round']) > args.through_round:
                    stats['excluded_future_round'] += 1
                    continue
            if meta['task'] in excluded:
                stats['excluded_test_task'] += 1
                continue
            if args.plain_only and meta.get('hinted'):
                stats['excluded_hinted'] += 1
                continue
            if args.newest_first and (meta.get('round') is None or meta.get('env_id') is None):
                raise ValueError(f'Newest-first selection requires round/env_id: {directory}')
            if args.strict and meta.get('split') == 'train':
                identity = (meta.get('train_seq'), meta.get('round'), meta.get('env_id'))
                if None in identity:
                    raise ValueError(f'Missing training provenance: {directory}')
                if identity in seen_identity:
                    raise ValueError(f'Duplicate completed training episode {identity}: {directory}')
                seen_identity.add(identity)
            if excluded_path:
                group = excluded_group(meta, excluded_records, excluded_index)
                if group is not None:
                    encountered_excluded.add(group)
                    stats['infra_excluded_episodes'] += 1
                    if meta.get('won'):
                        stats['infra_excluded_success_episodes'] += 1
                        stats['infra_excluded_samples'] += sum(
                            bool(text and (directory / f't{turn:03d}.jpg').is_file() and clean(text))
                            for turn, text in enumerate(meta.get('actions') or []))
                    continue
            stats['episodes'] += 1
            stats[f"episodes_{'hint' if meta.get('hinted') else 'plain'}"] += 1
            if not meta.get('won'):
                continue
            actions = meta.get('actions') or []
            if args.strict:
                if not actions or len(meta.get('turn_ends', [])) != len(actions) + 1:
                    raise ValueError(f'Incomplete action/frame alignment: {directory}')
                if not (directory / f't{len(actions):03d}.jpg').is_file():
                    raise ValueError(f'Missing terminal observation: {directory}')
            stats[f"success_{'hint' if meta.get('hinted') else 'plain'}"] += 1
            episode_rows = []
            for turn, text in enumerate(actions):
                image = directory / f't{turn:03d}.jpg'
                if not text or not image.is_file():
                    if args.strict:
                        raise ValueError(f'Missing action or observation: {directory} turn={turn}')
                    stats['skipped_turns'] += 1
                    continue
                response = clean(text)
                if args.strict and not response:
                    raise ValueError(f'Empty cleaned action: {directory} turn={turn}')
                row = dict(image=str(image.resolve()), task_text=meta['task_text'], response=response,
                           task=meta['task'], fam=meta.get('fam'), hinted=bool(meta.get('hinted')),
                           turn=turn, n_turns=len(actions), weight=1.0)
                if enriched:
                    row.update(episode=resolved, round=meta.get('round'), env_id=meta.get('env_id'),
                               train_seq=meta.get('train_seq'), seed=meta.get('seed'),
                               image_size=meta.get('image_size'),
                               image_size_verified=bool(meta.get('image_size_verified')))
                by_task[meta['task']].append(row)
                episode_rows.append(row)
            episodes_by_task[meta['task']].append((meta, resolved, episode_rows))
    selected = []
    selected_per_task = {}
    for task, candidates in by_task.items():
        if args.newest_first:
            ordered = sorted(episodes_by_task[task],
                             key=lambda x: (int(x[0]['round']), int(x[0]['env_id']), x[1]), reverse=True)
            rows = []
            for meta, directory, episode_rows in ordered:
                remaining = args.max_per_task - len(rows)
                if remaining <= 0:
                    break
                if len(episode_rows) <= remaining:
                    rows.extend(episode_rows)
                else:
                    rows.extend(sorted(rng.sample(episode_rows, remaining), key=lambda r: r['turn']))
                    stats['partially_selected_episodes'] += 1
        else:
            # This is the original sampling order, including RNG use before the final shuffle.
            rows = rng.sample(candidates, args.max_per_task) if len(candidates) > args.max_per_task else candidates
        if len(candidates) > args.max_per_task:
            stats['capped_tasks'] += 1
        stats['capped_rows'] += len(candidates) - len(rows)
        selected_per_task[task] = dict(candidate_rows=len(candidates), selected_rows=len(rows),
                                      successful_episodes=len(episodes_by_task[task]))
        selected.extend(rows)
    rng.shuffle(selected)
    if args.strict and not selected:
        raise ValueError('No successful training samples; refusing empty consolidation')
    selected_episode_dirs = {str(Path(row['image']).parent) for row in selected}
    all_success_dirs = {directory for episodes in episodes_by_task.values() for _, directory, _ in episodes}
    stats['selected_success_episodes'] = len(selected_episode_dirs)
    stats['success_episodes_without_selected_rows'] = len(all_success_dirs - selected_episode_dirs)
    summary = dict(stats=dict(stats), samples=len(selected), tasks=len(by_task),
                   by_family=dict(collections.Counter(row['fam'] for row in selected)),
                   by_source=dict(collections.Counter('hint' if row['hinted'] else 'plain' for row in selected)),
                   selection='newest_episode_first' if args.newest_first else 'random_rows',
                   max_per_task=args.max_per_task, seed=args.seed, through_round=args.through_round,
                   train_only=args.train_only, strict=args.strict,
                   candidate_samples=sum(len(rows) for rows in by_task.values()),
                   per_task=selected_per_task)
    if excluded_path:
        stats_keys = ('infra_excluded_episodes', 'infra_excluded_success_episodes', 'infra_excluded_samples')
        summary['stats'].update({key: stats[key] for key in stats_keys})
        summary['stats']['infra_excluded_groups'] = len(encountered_excluded)
        summary['excluded_groups'] = dict(
            path=str(Path(excluded_path).resolve()),
            sha256=hashlib.sha256(Path(excluded_path).read_bytes()).hexdigest(),
            logged_groups=len(excluded_records),
            applicable_logged_groups=sum(args.through_round is None or key[1] <= args.through_round
                                         for key in excluded_records),
            encountered_groups=[list(key) for key in sorted(encountered_excluded)])
    return selected, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', nargs='+', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--max-per-task', type=int, default=600)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--exclude-tasks')
    parser.add_argument('--excluded-groups', help='Cumulative training infrastructure group JSONL; excludes all members')
    parser.add_argument('--plain-only', action='store_true')
    parser.add_argument('--newest-first', action='store_true')
    parser.add_argument('--train-only', action='store_true')
    parser.add_argument('--strict', action='store_true')
    parser.add_argument('--through-round', type=int, help='Inclusive global rollout round cutoff')
    parser.add_argument('--summary', help='Defaults to <out>.summary.json')
    args = parser.parse_args()
    rows, summary = build(args)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + '.tmp')
    with temporary.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary.replace(output)
    summary_path = Path(args.summary) if args.summary else Path(str(output) + '.summary.json')
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
