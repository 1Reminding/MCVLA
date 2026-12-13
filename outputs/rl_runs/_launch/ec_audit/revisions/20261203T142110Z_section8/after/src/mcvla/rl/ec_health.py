"""EC section8 monitoring at validation/update boundaries; no policy mutation.

The next segment's initial validation measures the preceding SFT checkpoint
before any RL update. A validation-only seventh process checks the final SFT.
All files here are diagnostics and are never consolidation/training inputs.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path
import shutil


def _context():
    stage = os.environ.get('MCVLA_EC_HEALTH_STAGE', '')
    if not stage:
        return None
    stage = int(stage)
    if not 1 <= stage <= 7:
        raise RuntimeError(f'Invalid EC health stage: {stage}')
    directory = Path(os.environ['MCVLA_EC_HEALTH_DIR'])
    directory.mkdir(parents=True, exist_ok=True)
    return stage, directory, Path(os.environ['MCVLA_EPISODE_LOG'])


def _save(path, record):
    record = {**record, 'utc': dt.datetime.now(dt.timezone.utc).isoformat(),
              'disk_free_GiB': shutil.disk_usage(path.parent).free / 2**30}
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)
    return record


def _report(path, record):
    result = _save(path, record)
    print('[MCVLA EC health] ' + json.dumps(result, ensure_ascii=False), flush=True)
    return result


def _stop(directory, reason, report):
    _report(directory / 'STOP.json', dict(reason=reason, evidence=report,
            next='Await user interpretation; no checkpoint selection or automatic restart'))
    raise RuntimeError('EC section8 health stop: ' + reason)


def validation_rows(path, *, initial=False):
    rows = [r for r in map(json.loads, Path(path).read_text().splitlines()) if r['split'] == 'val']
    if not rows:
        raise RuntimeError(f'No EC diagnostic validation in {path}')
    call = min(r['call'] for r in rows) if initial else max(r['call'] for r in rows)
    rows = [r for r in rows if r['call'] == call]
    if len(rows) != 64 or len({(r['task'], r['seed']) for r in rows}) != 64:
        raise RuntimeError(f'EC diagnostic validation must have64 unique slots: {path}, call{call}')
    return rows


def validation_summary(rows):
    valid = [r for r in rows if not (r.get('eval_invalid') or r.get('infra_error'))]
    wins = sum(bool(r['won']) for r in valid)
    return dict(call=rows[0]['call'], slots=len(rows), valid=len(valid), wins=wins,
                success_rate=wins / len(valid) if valid else None,
                invalid=len(rows)-len(valid), retries=sum(r.get('eval_retry_count', 0) for r in rows))


def compare_validation(before, after):
    a = {(r['task'], r['seed']): r for r in before}
    b = {(r['task'], r['seed']): r for r in after}
    if a.keys() != b.keys() or len(a) != 64:
        raise RuntimeError('EC pre/post validation task/seed mismatch')
    valid = [k for k in a if not any(r.get('eval_invalid') or r.get('infra_error') for r in (a[k], b[k]))]
    if any(not a[k].get('task_config_sha256') or a[k]['task_config_sha256'] != b[k].get('task_config_sha256') for k in valid):
        raise RuntimeError('EC pre/post requested environment configuration mismatch')
    before_wins = sum(bool(a[k]['won']) for k in valid)
    after_wins = sum(bool(b[k]['won']) for k in valid)
    full = len(valid) == 64
    return dict(paired_valid=len(valid), before=validation_summary(before), after=validation_summary(after),
                paired_before_wins=before_wins, paired_after_wins=after_wins,
                lost_wins=before_wins-after_wins, eligible_for_64_episode_guard=full,
                large_drop=full and before_wins-after_wins >= 7,
                note='Invalid task/seed pairs removed on both sides; incomplete64-slot comparisons are inconclusive, not failures.')


def after_initial_validation():
    context = _context()
    if context is None:
        return
    stage, directory, episodes = context
    current = validation_rows(episodes, initial=True)
    _report(directory / f'stage{stage}_initial.json', dict(stage=stage, validation=validation_summary(current)))
    if stage == 1:
        return
    previous = Path(os.environ['MCVLA_EC_HEALTH_PREVIOUS_EPISODES'])
    result = compare_validation(validation_rows(previous), current)
    sft_stage = stage - 1
    prior = None
    if sft_stage > 1:
        prior = json.loads((directory / f'consolidation{sft_stage-1}.json').read_text())
    streak = (prior['consecutive_large_drops'] if prior else 0) + 1 if result['large_drop'] else 0
    result = _report(directory / f'consolidation{sft_stage}.json', dict(
        consolidation=sft_stage, before_source=str(previous), after_source=str(episodes),
        consecutive_large_drops=streak, **result))
    if streak >= 2:
        _stop(directory, 'Two consecutive SFT validations each lost at least7 wins out of64', result)


def after_update(metrics, step):
    context = _context()
    if context is None:
        return
    stage, directory, episodes = context
    step = int(step)
    if stage == 7 or not 1 <= step <= 25:
        raise RuntimeError(f'Unexpected EC stage/update: {stage}/{step}')
    if step <= 5:
        path = directory / f'stage{stage}_first5.json'
        rows = json.loads(path.read_text())['updates'] if path.exists() else []
        row = dict(step=step, entropy=float(metrics['actor/entropy_loss']),
                   train_success_rate=float(metrics['episode/success_rate']))
        if not all(math.isfinite(row[k]) for k in ('entropy', 'train_success_rate')):
            raise RuntimeError('Nonfinite EC health metric')
        if len(rows) != step-1:
            raise RuntimeError('EC first-five update sequence is incomplete or repeated')
        rows.append(row)
        result = dict(stage=stage, updates=rows, complete=step == 5,
                      entropy_mean=sum(r['entropy'] for r in rows)/len(rows),
                      train_success_mean=sum(r['train_success_rate'] for r in rows)/len(rows),
                      entropy_definition='actor/entropy_loss: pre-update token-mean logger diagnostic, including framework padding')
        result = (_report if step == 5 else _save)(path, result)
        if step == 5 and result['entropy_mean'] < 0.30:
            _stop(directory, f'Stage{stage} first5 mean entropy is below0.30', result)
    if step == 25:
        _report(directory / f'stage{stage}_before_sft.json', dict(stage=stage, validation=validation_summary(validation_rows(episodes))))
