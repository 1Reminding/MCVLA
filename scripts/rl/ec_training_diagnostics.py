"""CPU-only training diagnostics for e4 and the six EC segments.

Default: collect every existing e4/ec0s1..ec0s6/train.log (partial runs allowed).
Add --require-complete to require 150 logged updates per arm and produce plots.
Single-run gate: --experiment esmk1 --offset 0 --expected-steps 1.

Values come from the console logger, currently rounded to three decimal places.
actor/entropy_loss is a token-mean diagnostic computed before the actor update;
it includes framework padding, and is NOT the trajectory-weighted entropy term
used by the optimizer. These logs cannot reconstruct that latter objective.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import tempfile

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = ROOT / 'outputs/rl_runs'
DEFAULT_OUT = DEFAULT_RUNS / '_launch/ec_audit/diagnostics'
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
STEP = re.compile(r'\bstep:(\d+)\s+-\s+')
PAIR = re.compile(r'^([A-Za-z_][A-Za-z0-9_./-]*):\s*(\S+)\s*$')
ENTROPY_NOTE = ('actor/entropy_loss is the legacy token-mean, pre-update diagnostic '
                'including framework padding; it is not the trajectory-weighted '
                'entropy regularizer optimized by e4/EC.')
METRICS = {
    'train_success_rate': 'episode/success_rate',
    'entropy_token_mean': 'actor/entropy_loss',
    'pg_loss': 'actor/pg_loss',
    'grad_norm': 'actor/grad_norm',
    'traj_positive_credit_fraction': 'mcvla/traj_positive_credit_fraction',
    'real_rollout_rows': 'mcvla/traj_norm_real_rows',
    'real_actor_rows': 'mcvla/real_actor_rows',
    'actor_padding_rows': 'mcvla/actor_padding_rows',
    'trajectory_count': 'mcvla/traj_norm_trajectories',
}
OPTIONAL = {
    'actor_sampling_seed': 'mcvla/actor_sampling_seed',
    'actor_weight_mean': 'mcvla/actor_weight_mean',
    'row_positive_credit_fraction': 'mcvla/row_positive_credit_fraction',
    'mean_episode_turns': 'training/avg_length',
    'step_seconds': 'timing_s/step',
    'infra_groups_excluded': 'mcvla/infra_groups_excluded',
    'infra_groups_excluded_cumulative': 'mcvla/infra_groups_excluded_cumulative',
    'infra_excluded_rows': 'mcvla/infra_excluded_rows',
    'infra_valid_rows': 'mcvla/infra_valid_rows',
}
FIELDS = ['arm', 'experiment', 'global_step', 'local_step', *METRICS, *OPTIONAL,
          'source_log', 'source_line']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_log(path, experiment, offset=0, arm=None, expected_steps=None, allow_partial=True):
    """Parse complete training metric lines; reject conflicts and nonfinite values."""
    path = Path(path)
    unique, locations = {}, {}
    duplicates = 0
    with path.open(errors='replace') as stream:
        for lineno, raw in enumerate(stream, 1):
            line = ANSI.sub('', raw).strip()
            match = STEP.search(line)
            if match is None or 'actor/pg_loss:' not in line[match.end():]:
                continue  # Initial/periodic validation-only logging is not an update.
            step = int(match.group(1))
            require(step > 0, f'{path}:{lineno}: nonpositive training step {step}')
            body = re.sub(r'\s*\[repeated .+ across cluster\]\s*$', '', line[match.end():])
            metrics = {}
            for token in body.split(' - '):
                item = PAIR.fullmatch(token.strip())
                require(item is not None, f'{path}:{lineno}: malformed metric {token!r}')
                key, value = item.groups()
                try:
                    value = float(value)
                except ValueError as exc:
                    raise ValueError(f'{path}:{lineno}: nonnumeric metric {key}={value}') from exc
                require(math.isfinite(value), f'{path}:{lineno}: nonfinite {key}={value}')
                require(key not in metrics, f'{path}:{lineno}: repeated metric key {key}')
                metrics[key] = value
            missing = sorted(set(METRICS.values()) - metrics.keys())
            require(not missing, f'{path}:{lineno}: missing metrics {missing}')
            if 'training/global_step' in metrics:
                require(metrics['training/global_step'] == step,
                        f'{path}:{lineno}: logger/local step mismatch')
            if 'mcvla/actor_sampling_seed' in metrics:
                require(metrics['mcvla/actor_sampling_seed'] == offset + step,
                        f'{path}:{lineno}: sampling seed does not match global step {offset + step}')
            if step in unique:
                differences = sorted(k for k in set(metrics) | set(unique[step])
                                     if metrics.get(k) != unique[step].get(k))
                require(not differences, f'{path}:{lineno}: conflicting duplicate step {step}; '
                        f'first line {locations[step]}, fields {differences}')
                duplicates += 1
                continue
            unique[step], locations[step] = metrics, lineno
    steps = sorted(unique)
    require(steps == list(range(1, len(steps) + 1)), f'{path}: missing/noncontiguous local steps {steps}')
    if expected_steps is not None:
        require(len(steps) <= expected_steps, f'{path}: {len(steps)} steps exceed expected {expected_steps}')
        if not allow_partial:
            require(len(steps) == expected_steps, f'{path}: {len(steps)} steps, expected {expected_steps}')
    rows = []
    for step in steps:
        metrics = unique[step]
        row = dict(arm=arm or experiment, experiment=experiment, global_step=offset + step,
                   local_step=step, source_log=str(path.resolve()), source_line=locations[step])
        row.update({name: metrics[key] for name, key in METRICS.items()})
        row.update({name: metrics.get(key) for name, key in OPTIONAL.items()})
        for key in ('real_rollout_rows', 'real_actor_rows', 'actor_padding_rows', 'trajectory_count'):
            require(row[key].is_integer() and row[key] >= 0, f'{path}: step {step}: invalid {key}')
            row[key] = int(row[key])
        require(0 < row['real_actor_rows'] <= row['real_rollout_rows'],
                f'{path}: step {step}: invalid actual row counts')
        require(0 < row['trajectory_count'] <= row['real_rollout_rows'],
                f'{path}: step {step}: invalid trajectory count')
        for key in ('train_success_rate', 'traj_positive_credit_fraction'):
            require(0 <= row[key] <= 1, f'{path}: step {step}: {key} outside [0,1]')
        require(row['grad_norm'] >= 0 and row['entropy_token_mean'] >= 0,
                f'{path}: step {step}: negative gradient norm/entropy')
        rows.append(row)
    return rows, dict(experiment=experiment, offset=offset, log=str(path.resolve()),
                     observed_steps=len(rows), expected_steps=expected_steps,
                     identical_duplicate_lines=duplicates, all_logged_metrics_finite=True)


def collect(runs, require_complete=False):
    rows, sources, missing = [], [], []
    specs = [('e4', 0, 'e4', 150)] + [(f'ec0s{k+1}', 25*k, 'ec0', 25) for k in range(6)]
    for experiment, offset, arm, expected in specs:
        path = Path(runs) / experiment / 'train.log'
        if not path.exists():
            missing.append(experiment)
            continue
        parsed, source = parse_log(path, experiment, offset, arm, expected, not require_complete)
        rows.extend(parsed)
        sources.append(source)
    for arm in ('e4', 'ec0'):
        steps = sorted(row['global_step'] for row in rows if row['arm'] == arm)
        require(steps == list(range(1, len(steps)+1)), f'{arm}: noncontiguous global steps {steps}')
        if require_complete:
            require(steps == list(range(1, 151)), f'{arm}: expected 150 steps, observed {len(steps)}')
    return sorted(rows, key=lambda row: (row['arm'], row['global_step'])), sources, missing


def plot_complete(rows, out):
    by_arm = {arm: [r for r in rows if r['arm'] == arm] for arm in ('e4', 'ec0')}
    if any([r['global_step'] for r in by_arm[arm]] != list(range(1, 151)) for arm in by_arm):
        return {'status': 'pending', 'reason': 'Both arms must have all 150 updates.'}
    try:
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
    except ImportError as exc:
        return {'status': 'unavailable', 'reason': str(exc)}
    paths = []
    for key, ylabel, filename in [
        ('entropy_token_mean', 'Legacy token-mean entropy (diagnostic)', 'entropy.png'),
        ('train_success_rate', 'Training success rate (retained complete groups)', 'train_success.png'),
    ]:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for arm, data in by_arm.items():
            ax.plot([r['global_step'] for r in data], [r[key] for r in data], label=arm, lw=1.2)
        for step in range(25, 150, 25):
            ax.axvline(step, color='gray', alpha=.25, linestyle='--', linewidth=.8)
        ax.set(xlabel='Global RL update', ylabel=ylabel, xlim=(1, 150))
        ax.grid(alpha=.2)
        ax.legend()
        if key == 'train_success_rate':
            ax.set_ylim(0, 1)
        fig.text(.5, .015, 'Console values rounded to 0.001; dashed lines mark EC consolidation boundaries.',
                 ha='center', fontsize=8)
        fig.tight_layout(rect=(0, .04, 1, 1))
        destination = Path(out) / filename
        fig.savefig(destination, dpi=180)
        plt.close(fig)
        paths.append(str(destination.resolve()))
    return {'status': 'created', 'files': paths}


def write_results(rows, sources, missing, out, stem, make_plots):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f'{stem}_steps.csv'
    csv_temp = csv_path.with_suffix('.csv.tmp')
    with csv_temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    csv_temp.replace(csv_path)
    counts = {arm: sum(r['arm'] == arm for r in rows) for arm in sorted({r['arm'] for r in rows})}
    summary = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'passed': True, 'steps_per_arm': counts, 'sources': sources, 'missing_experiments': missing,
        'entropy_definition': ENTROPY_NOTE,
        'precision_note': 'Source console values are rounded to 0.001; these are not full-precision tensors.',
        'train_success_definition': 'episode/success_rate, equal weight per trajectory in that update, from the console logger.',
        'credit_definition': 'Absolute normalized-advantage mass with trajectory weights; not measured optimizer gradient credit.',
        'plots': plot_complete(rows, out) if make_plots else {'status': 'not_requested'},
        'csv': str(csv_path.resolve()), 'rows': rows,
    }
    destination = out / f'{stem}_diagnostics.json'
    temporary = destination.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(destination)
    print(json.dumps({'passed': True, 'steps_per_arm': counts,
                      'identical_duplicate_lines': sum(s['identical_duplicate_lines'] for s in sources),
                      'json': str(destination.resolve()), 'csv': str(csv_path.resolve()),
                      'plots': summary['plots']}, indent=2))


def self_test():
    template = 'step:{step} - ' + ' - '.join(f'{key}:{{{name}}}' for name, key in METRICS.items())
    values = dict(train_success_rate=.5, entropy_token_mean=.6, pg_loss=-.1, grad_norm=2.,
                  traj_positive_credit_fraction=.75, real_rollout_rows=800, real_actor_rows=600,
                  actor_padding_rows=168, trajectory_count=64)
    with tempfile.TemporaryDirectory(prefix='ec_diagnostics_') as tmp:
        path = Path(tmp)/'train.log'
        line = template.format(step=1, **values)
        path.write_text('\x1b[36m(TaskRunner pid=1)\x1b[0m ' + line + '\n' + line + '\n')
        rows, source = parse_log(path, 'test', 25, expected_steps=1, allow_partial=False)
        assert len(rows) == 1 and rows[0]['global_step'] == 26 and source['identical_duplicate_lines'] == 1
        cases = [line+'\n'+line.replace('actor/grad_norm:2.0', 'actor/grad_norm:3.0'),
                 line.replace('actor/grad_norm:2.0', 'actor/grad_norm:nan'),
                 line.replace('actor/grad_norm:2.0', 'actor/grad_norm:inf'),
                 template.format(step=2, **values),
                 line.replace(' - actor/pg_loss:-0.1', '') + ' - actor/pg_loss:bad',
                 line + ' - mcvla/actor_sampling_seed:1']
        for invalid in cases:
            path.write_text(invalid+'\n')
            try:
                parse_log(path, 'test', 25, expected_steps=1, allow_partial=False)
            except ValueError:
                pass
            else:
                raise AssertionError(f'Invalid input accepted: {invalid}')
        for experiment, offset in [('e4', 0)] + [(f'ec0s{k+1}', 25*k) for k in range(6)]:
            n = 150 if experiment == 'e4' else 25
            directory = Path(tmp)/experiment
            directory.mkdir()
            (directory/'train.log').write_text('\n'.join(template.format(step=s, **values) for s in range(1,n+1))+'\n')
        rows, sources, missing = collect(tmp, True)
        assert len(rows) == 300 and len(sources) == 7 and not missing
    print('CPU self-test passed: ANSI/duplicate handling, conflicts, NaN/Inf, gaps, malformed values, offsets, six segments/300 total rows.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-dir', type=Path, default=DEFAULT_RUNS)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--experiment', help='Only this experiment; otherwise collect e4 + six EC stages')
    parser.add_argument('--offset', type=int, default=0, help='Global step offset for --experiment')
    parser.add_argument('--expected-steps', type=int, help='Require exactly this many local steps in --experiment')
    parser.add_argument('--require-complete', action='store_true', help='Require e4 and ec0 to each have all 150 updates')
    parser.add_argument('--no-plots', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    require(args.offset >= 0, '--offset must be nonnegative')
    require(args.expected_steps is None or args.expected_steps > 0, '--expected-steps must be positive')
    if args.experiment:
        require(re.fullmatch(r'[A-Za-z0-9_-]+', args.experiment), 'Invalid experiment name')
        require(not args.require_complete, '--require-complete applies to the two-arm collection')
        rows, source = parse_log(args.runs_dir / args.experiment / 'train.log', args.experiment,
                                 args.offset, expected_steps=args.expected_steps,
                                 allow_partial=args.expected_steps is None)
        require(rows, f'{args.experiment}: no training update metrics found')
        sources, missing, stem = [source], [], args.experiment
    else:
        require(args.expected_steps is None and args.offset == 0, '--offset/--expected-steps require --experiment')
        rows, sources, missing = collect(args.runs_dir, args.require_complete)
        stem = 'training'
    write_results(rows, sources, missing, args.out_dir, stem, not args.no_plots and not args.experiment)


if __name__ == '__main__':
    main()
