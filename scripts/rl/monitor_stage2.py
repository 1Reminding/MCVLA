"""Read-only Stage 2 monitor; snapshots survive the chat and stop with the queue.

Use system Python: python3 scripts/rl/monitor_stage2.py [--interval 300] [--once]
Outputs in outputs/rl_runs/_launch: stage2_monitor.json (latest), .jsonl (history),
and .events.jsonl (validation and health events). Training retries belong to
launch_clean.sh; this monitor never changes or terminates an experiment.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import datetime as dt
import fcntl
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'outputs/rl_runs'
LAUNCH = RUNS / '_launch'
ARMS = ('c2g', 'c0g', 'c2gb', 'c0gb', 'c2v')
ANSI = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')
METRIC = re.compile(r'(?<!\S)([A-Za-z_][\w/.-]*):(-?(?:\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|nan|inf))(?=\s|$)')


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def append_json(path, value):
    with path.open('a') as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def tail(path, size=8192):
    if not path.exists():
        return ''
    with path.open('rb') as f:
        f.seek(max(0, path.stat().st_size - size))
        return f.read().decode(errors='replace')


def queue_alive(pid):
    try:
        stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes()
        return stat[0] != 'Z' and b'scripts/rl/stage2_queue.sh' in cmd
    except (FileNotFoundError, ProcessLookupError):
        return False


class ArmMonitor:
    def __init__(self, name):
        self.name = name
        self.offsets = {}
        self.metrics = {}
        self.validations = []
        self.entropies = deque(maxlen=3)
        self.episodes, self.wins, self.protocol_errors = Counter(), Counter(), Counter()
        self.recent_train = deque(maxlen=64)
        self.last_round = self.last_metric_utc = self.latest_traceback = None
        self.runtime_step_errors = 0
        self.short_failed_episodes = Counter()
        self.latest_validation_call = None
        self.latest_validation_short_failures = []

    def lines(self, path):
        if not path.exists():
            return
        offset = self.offsets.get(path, 0)
        if path.stat().st_size < offset:
            offset = 0
        with path.open('rb') as f:
            f.seek(offset)
            while True:
                line = f.readline()
                if not line or not line.endswith(b'\n'):
                    break
                self.offsets[path] = f.tell()
                yield line.decode(errors='replace')

    def poll(self, events):
        directory = RUNS / self.name
        if not directory.exists():
            return {'state': 'pending'}
        log = directory / 'train.log'
        for line in self.lines(log):
            line = ANSI.sub('', line)
            if 'Traceback (most recent call last)' in line:
                self.latest_traceback = now()
            if 'Failed to take a step (' in line:
                self.runtime_step_errors += 1
                events.append({'event': 'environment_step_error', 'arm': self.name,
                               'last_logged_step': self.metrics.get('step'), 'message': line.strip()[:500]})
            if 'step:' not in line:
                continue
            metrics = {k: float(v) for k, v in METRIC.findall(line)}
            if 'step' not in metrics:
                continue
            metrics = {k: v if math.isfinite(v) else str(v) for k, v in metrics.items()}
            # A round without hints has no delta measurement: do not show an old one.
            if metrics.get('mc/hint_rows') == 0:
                for key in ('mc/delta_mean', 'mc/delta_std', 'mc/delta_pos_frac'):
                    self.metrics.pop(key, None)
            self.metrics.update(metrics)
            self.last_metric_utc = now()
            if 'actor/entropy_loss' in metrics:
                self.entropies.append(metrics['actor/entropy_loss'])
            if 'val/success_rate' in metrics:
                val = {'step': int(metrics['step']), 'success_rate': metrics['val/success_rate']}
                self.validations.append(val)
                events.append({'event': 'validation', 'arm': self.name, **val})
        for line in self.lines(directory / 'episodes.jsonl'):
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                self.protocol_errors['invalid_episode_json'] += 1
                continue
            split = e.get('split', 'unknown')
            self.episodes[split] += 1
            self.wins[split] += float(e.get('won', 0))
            if split == 'val' and e.get('call') != self.latest_validation_call:
                self.latest_validation_call = e.get('call')
                self.latest_validation_short_failures = []
            # Stage 2 uses 600 steps; failed episodes ending earlier need inspection.
            if float(e.get('won', 0)) < .5 and 0 <= int(e.get('steps', -1)) < 600:
                self.short_failed_episodes[split] += 1
                if split == 'val':
                    self.latest_validation_short_failures.append({
                        k: e.get(k) for k in ('task', 'env_id', 'seed', 'steps', 'turns')})
            if split == 'train':
                self.last_round = e.get('round')
                self.recent_train.append(e)
            if e.get('hinted'):
                self.episodes[f'{split}_hinted'] += 1
                if split == 'val':
                    self.protocol_errors['hinted_validation'] += 1
                elif self.name.startswith('c0') or int(e['env_id']) % 2 == 0:
                    self.protocol_errors['unexpected_training_hint'] += 1
        ck = directory / 'ckpt/latest_checkpointed_iteration.txt'
        raw_step = ck.read_text().strip() if ck.exists() else ''
        step = int(raw_step) if raw_step.isdecimal() else 0
        watched = ('step', 'val/success_rate', 'episode/success_rate', 'actor/entropy_loss',
                   'actor/grad_norm', 'timing_s/step', 'mc/hint_rows', 'mc/rows',
                   'mc/delta_mean', 'mc/delta_std', 'mc/w_max')
        alerts = list(self.protocol_errors)
        if any(v['step'] == 0 and isinstance(v['success_rate'], float) and v['success_rate'] < .3 for v in self.validations):
            alerts.append('initial_validation_below_0.3')
        if len(self.entropies) == 3 and all(isinstance(v, float) and v < .3 for v in self.entropies):
            alerts.append('entropy_below_0.3_for_three_updates')
        w = self.metrics.get('mc/w_max', 0)
        if isinstance(w, float) and w > 5.001:
            alerts.append('delta_weight_exceeds_5')
        # length_per_rewards is naturally NaN when no episode succeeds.
        if any(isinstance(v, str) for k, v in self.metrics.items()
               if k in watched or k.startswith(('actor/', 'mc/'))):
            alerts.append('nonfinite_metric')
        warnings = []
        validation_change_pp = None
        initial = next((v for v in self.validations if v['step'] == 0), None)
        if initial and self.validations[-1]['step'] > 0:
            baseline, latest = initial['success_rate'], self.validations[-1]['success_rate']
            if isinstance(baseline, float) and isinstance(latest, float):
                validation_change_pp = round(100 * (latest - baseline), 2)
                # A review flag only: this small validation set does not choose hyperparameters.
                if validation_change_pp <= -10:
                    warnings.append('latest_validation_down_at_least_10pp_from_initial')
        if self.latest_validation_short_failures:
            warnings.append('latest_validation_has_early_failed_episodes')
        recent = list(self.recent_train)
        groups = {}
        for e in recent:
            groups.setdefault((e.get('round'), int(e['env_id']) // 8), []).append(float(e.get('won', 0)))
        complete_groups = [g for g in groups.values() if len(g) == 8]
        rollout = {'episodes': len(recent),
                   'success_rate': sum(float(e.get('won', 0)) for e in recent) / len(recent) if recent else None,
                   'hinted_episodes': sum(bool(e.get('hinted')) for e in recent),
                   'complete_groups': len(complete_groups),
                   'all_failed_groups': sum(max(g) < .5 for g in complete_groups),
                   'all_successful_groups': sum(min(g) > .5 for g in complete_groups)}
        return {'state': 'trained' if step >= 150 else 'started', 'checkpoint_step': step,
                'latest_training_rollout': rollout,
                'validation_change_from_initial_pp': validation_change_pp,
                'latest_validation_short_failures': self.latest_validation_short_failures,
                'early_failed_episode_counts': dict(self.short_failed_episodes),
                'environment_step_error_count': self.runtime_step_errors,
                'warnings': warnings,
                'metrics': {k: self.metrics[k] for k in watched if k in self.metrics},
                'validations': self.validations, 'recent_entropies': list(self.entropies),
                'episodes': dict(self.episodes), 'cumulative_success_rates': {
                    s: self.wins[s] / self.episodes[s] for s in ('train', 'val') if self.episodes[s]},
                'latest_episode_round': self.last_round, 'last_metric_observed_utc': self.last_metric_utc,
                'train_log_age_seconds': round(time.time() - log.stat().st_mtime) if log.exists() else None,
                'traceback_last_observed_utc': self.latest_traceback, 'alerts': alerts}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--interval', type=int, default=300)
    ap.add_argument('--once', action='store_true')
    args = ap.parse_args()
    if args.interval < 1:
        ap.error('--interval must be positive')
    LAUNCH.mkdir(parents=True, exist_ok=True)
    with (LAUNCH / 'stage2_monitor.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Stage 2 monitor already running; read stage2_monitor.json')
        monitors = {name: ArmMonitor(name) for name in ARMS}
        previous_alerts = set()
        previous_warnings = set()
        while True:
            meta = json.loads((LAUNCH / 'stage2_launch.json').read_text())
            events = []
            arms = {name: monitor.poll(events) for name, monitor in monitors.items()}
            queue_tail = tail(LAUNCH / 'stage2.log')
            alive = queue_alive(meta['pid'])
            current_queue_log = queue_tail.split('stage2 start')[-1]
            done = 'stage2 done' in current_queue_log
            alerts = {f'{name}:{a}' for name, arm in arms.items() for a in arm.get('alerts', [])}
            if not alive and not done:
                alerts.add('stage2_queue_exited_before_completion')
            if 'STOP:' in current_queue_log:
                alerts.add('stage2_queue_reported_STOP')
            free_gb = round(shutil.disk_usage(ROOT).free / 1024 ** 3, 1)
            if free_gb < 100:
                alerts.add('disk_free_below_100_GiB')
            for alert in sorted(alerts - previous_alerts):
                events.append({'event': 'alert', 'message': alert})
            previous_alerts = alerts
            warnings = {f'{name}:{w}' for name, arm in arms.items() for w in arm.get('warnings', [])}
            for warning in sorted(warnings - previous_warnings):
                events.append({'event': 'review_warning', 'message': warning})
            previous_warnings = warnings
            try:
                gpu = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                      '--format=csv,noheader,nounits'], capture_output=True, text=True,
                                     timeout=15, check=True).stdout.strip().splitlines()
            except (OSError, subprocess.SubprocessError) as exc:
                gpu = [f'unavailable: {type(exc).__name__}']
            snapshot = {'observed_utc': now(), 'queue_pid': meta['pid'], 'queue_alive': alive,
                        'queue_done_marker': done, 'queue_tail': queue_tail.splitlines()[-8:],
                        'disk_free_GiB': free_gb, 'gpu_index_memoryMiB_utilPercent': gpu,
                        'arms': arms, 'alerts': sorted(alerts), 'warnings': sorted(warnings)}
            temporary = LAUNCH / 'stage2_monitor.json.tmp'
            temporary.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
            temporary.replace(LAUNCH / 'stage2_monitor.json')
            append_json(LAUNCH / 'stage2_monitor.jsonl', snapshot)
            for event in events:
                append_json(LAUNCH / 'stage2_monitor.events.jsonl', {'observed_utc': now(), **event})
            print(json.dumps({'observed_utc': snapshot['observed_utc'], 'queue_alive': alive,
                              'steps': {n: a.get('metrics', {}).get('step') for n, a in arms.items()},
                              'alerts': sorted(alerts), 'warnings': sorted(warnings)}), flush=True)
            if args.once or not alive:
                break
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
