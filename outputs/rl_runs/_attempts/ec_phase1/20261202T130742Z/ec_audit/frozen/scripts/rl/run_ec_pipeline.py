"""Execute the authorized e4 -> six-stage EC experiment, with fail-closed gates.

No second training seed or ablation is launched. Existing c0gb queues stay retired.
Use --prepare for a CPU-only plan check; --run requires launch_acceptance.json.
"""
from __future__ import annotations
import argparse
from collections import Counter
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'outputs/rl_runs'
AUDIT = RUNS / '_launch/ec_audit'
PLAN = ROOT / 'configs/ec_stage1_plan.json'
PYTHON = ROOT / '.venv-rl/bin/python'
GROW = ROOT / 'assets/models/GROW-b7d0a0b886b8'
FRAMES = RUNS / 'ec0_frames'
STATE = {'phase': 'starting', 'completed': [], 'children': []}
CLEAN = dict(PYTHONHASHSEED='0', GROW_MODEL_OVERRIDE='', MCVLA_PAIRED_INIT='1', MCVLA_HISTORY='', MCVLA_HINT='', MCVLA_SCHED='', MCVLA_SCHED_HINT='',
             MCVLA_PROMPT_SWAP='', MCVLA_DELTA_W='', MCVLA_DUMP_DIR='',
             MCVLA_DUMP_DIR_OVERRIDE='', MCVLA_DUMP_TRAIN_ONLY='', MCVLA_TRAJ_NORM='',
             MCVLA_STRICT_EPISODE_BUDGET='1', MCVLA_START_ROUND='0', MCVLA_SEGMENT_BASE_ROUND='0',
             MAX_STEPS='600', GEN_BATCHES='1', MCVLA_VAL_SEED_BASE='10000019', MAX_STEPS_OVERRIDE='600', VAL_TASK_PATH_OVERRIDE=str(ROOT/'configs/clean_val_tasks.json'),
             VAL_BEFORE_OVERRIDE='True', SAVE_FREQ_OVERRIDE='25', EVAL_EXP='', EVAL_STEP='')


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def disk():
    return round(shutil.disk_usage(ROOT).free / 2**30, 1)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def event(kind, **values):
    record = dict(event=kind, utc=now(), client_time=dt.datetime.now(ZoneInfo('America/Los_Angeles')).isoformat(), disk_free_GiB=disk(), **values)
    with (AUDIT / 'events.jsonl').open('a') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
    with (ROOT / 'docs/codex_log.md').open('a') as f:
        f.write('\n- EC ' + json.dumps(record, ensure_ascii=False) + '\n')
    print(json.dumps(record, ensure_ascii=False), flush=True)


def snapshot(**values):
    STATE.update(values, observed_utc=now(), disk_free_GiB=disk())
    write_json(AUDIT / 'status.json', STATE)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def guard_disk(minimum=1200):
    require(disk() >= minimum, f'Only {disk()} GiB free; stage requires {minimum} GiB headroom')


def gpu_free(timeout=180):
    deadline = time.monotonic() + timeout
    while True:
        result = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True)
        used = [int(x) for x in result.split()]
        require(len(used) == 8, f'Expected eight GPUs, got {len(used)}')
        if max(used) < 256:
            return
        require(time.monotonic() < deadline, f'GPUs are still occupied: {used}; no unrelated processes will be stopped')
        time.sleep(10)


def check_frozen():
    receipt = json.loads((AUDIT / 'launch_acceptance.json').read_text())
    require(receipt.get('accepted') is True, 'Launch acceptance is missing')
    for path, digest in receipt['files'].items():
        require(sha(ROOT / path) == digest, f'Frozen execution input changed: {path}')


PROGRESS_READER = {'path': None, 'offset': 0, 'pending': ''}


def progress():
    log = STATE.get('training_log')
    if log and Path(log).exists():
        if PROGRESS_READER['path'] != log or Path(log).stat().st_size < PROGRESS_READER['offset']:
            PROGRESS_READER.update(path=log, offset=0, pending='')
        with Path(log).open('rb') as stream:
            stream.seek(PROGRESS_READER['offset'])
            new = stream.read().decode(errors='replace')
            PROGRESS_READER['offset'] = stream.tell()
        combined = PROGRESS_READER['pending'] + new
        lines = combined.splitlines(keepends=True)
        PROGRESS_READER['pending'] = ''
        if lines and not lines[-1].endswith(('\n','\r')):
            PROGRESS_READER['pending'] = lines.pop()
        for line in lines:
            line = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', line).strip()
            match = re.search(r'\bstep:(\d+)\s+-\s+', line)
            if match and 'actor/pg_loss:' in line:
                STATE['latest_training_metrics'] = line
                STATE['completed_local_updates'] = int(match.group(1))
    snapshot()


def run(name, command, *, env=None, gpu=False, training_log=None):
    done = AUDIT / (name + '.done.json')
    if done.exists():
        receipt = json.loads(done.read_text())
        require(receipt['command'] == [str(c) for c in command], f'Completed stage command changed: {name}')
        return receipt
    require(not (AUDIT / 'STOP_REQUESTED.json').exists(), 'EC stop marker exists')
    guard_disk()
    check_frozen()
    if gpu:
        gpu_free()
    log = AUDIT / (name + '.log')
    require(not log.exists(), f'{name} already attempted; inspect existing log before any retry')
    environment = {**os.environ, **CLEAN, **({'CUDA_VISIBLE_DEVICES':'0,1,2,3,4,5,6,7'} if gpu else {}), **(env or {})}
    if not gpu:
        environment['CUDA_VISIBLE_DEVICES'] = ''
    environment['PYTHONPATH'] = ':'.join([str(ROOT / 'src'), str(ROOT), str(ROOT / 'third_party/GROW'), str(ROOT / 'third_party/GROW/third_party/OpenHA'), str(ROOT / 'third_party/GROW/third_party/OpenHA/CrossAgent/MTRL')])
    started = time.monotonic()
    with log.open('x') as out:
        proc = subprocess.Popen([str(c) for c in command], cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    ticks = Path(f'/proc/{proc.pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    child = dict(name=name, pid=proc.pid, proc_start_ticks=ticks, log=str(log), command=[str(c) for c in command])
    STATE['children'].append(child)
    snapshot(phase=name, training_log=str(training_log) if training_log else None)
    event('stage_started', **child)
    while proc.poll() is None:
        if disk() < 1200:
            event('active_stage_low_disk_stop', name=name, pid=proc.pid)
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                raise RuntimeError(f'{name}: low disk stop requested; process did not exit within60s, inspect PID{proc.pid}')
            raise RuntimeError(f'{name}: stopped because shared free space fell below1200GiB; preserve artifacts and audit before restart')
        progress()
        # A stop request prevents the NEXT phase; stopping an active job is a
        # separate targeted operation so checkpoints/results are not destroyed.
        time.sleep(30)
    seconds = time.monotonic() - started
    receipt = dict(name=name, command=child['command'], returncode=proc.returncode, wall_seconds=seconds,
                   allocated_GPU_hours=seconds * (8 if gpu else 0) / 3600, completed_utc=now(), log=str(log))
    require(proc.returncode == 0, f'{name} exited {proc.returncode}; artifacts preserved at {log}')
    write_json(done, receipt)
    STATE['completed'].append(name)
    snapshot(training_log=None)
    event('stage_complete', **receipt)
    return receipt


def expected_rows(offset, iterations):
    rows = json.loads((AUDIT / 'paired_schedule.json').read_text())
    return {(r['round'], r['env_id']): (r['task'], r['seed']) for r in rows if offset <= r['round'] < offset + iterations}


def valid_terminal(row):
    if row.get('terminal_protocol_version') != 1 or row.get('done_on_death_enabled') is not True:
        return False
    steps, reason = row.get('steps', -1), row.get('terminal_reason')
    if not 0 < steps <= 600:
        return False
    if row.get('won'):
        return reason == 'success'
    if reason == 'time_limit':
        return steps == 600
    if reason == 'death':
        health = row.get('last_health')
        initial, last = row.get('initial_deaths'), row.get('last_deaths')
        health_dead = isinstance(health, (int,float)) and math.isfinite(health) and health <= 0
        counter_dead = isinstance(initial, (int,float)) and isinstance(last, (int,float)) and math.isfinite(initial) and math.isfinite(last) and last > initial >= 0
        return health_dead or counter_dead
    if reason == 'environment_terminated':
        return row.get('environment_terminated') is True
    if reason == 'environment_truncated':
        return row.get('environment_truncated') is True
    return False


def accept_training(experiment, offset, iterations):
    out = RUNS / experiment
    step = int((out / 'ckpt/latest_checkpointed_iteration.txt').read_text().strip())
    require(step == iterations, f'{experiment}: checkpoint {step}, expected {iterations}')
    rows = [json.loads(x) for x in (out / 'episodes.jsonl').read_text().splitlines()]
    validation = [r for r in rows if r['split'] == 'val']
    expected_validation = 64 * (iterations // 25 + int(offset == 0))
    require(len(validation) == expected_validation, f'{experiment}: unexpected diagnostic validation budget')
    rows = [r for r in rows if r['split'] == 'train']
    expected = expected_rows(offset, iterations)
    require(len(rows) == len(expected), f'{experiment}: {len(rows)} raw train episodes != {len(expected)}')
    actual = {}
    for r in rows:
        key = (int(r['round']), int(r['env_id']))
        require(key not in actual, f'{experiment}: repeated actual interaction {key}')
        require(not r.get('hinted'), f'{experiment}: unexpected hint')
        require(0 < int(r['steps']) <= 600 and int(r['turns']) > 0, f'{experiment}: invalid episode length')
        require(valid_terminal(r), f'{experiment}: missing/invalid terminal reason; inspect environment error')
        require(r.get('paired_init') is True and r.get('effective_reset_seed') == r['seed'] and r.get('callback_rng_seed') == r['seed'], f'{experiment}: missing/faulty paired initialization at {key}')
        require(len(r.get('task_config_sha256', '')) == 64 and len(r.get('initial_state_sha256', '')) == 64, f'{experiment}: missing initialization audit at {key}')
        actual[key] = (r['task'], r['seed'])
    observed_initial_mismatches = None
    if experiment != 'e4':
        reference = {(r['round'], r['env_id']): r for r in map(json.loads, (RUNS/'e4/episodes.jsonl').read_text().splitlines()) if r['split'] == 'train'}
        require(all(r['task_config_sha256'] == reference[(r['round'],r['env_id'])]['task_config_sha256'] for r in rows), f'{experiment}: requested initialization differs from e4')
        observed_initial_mismatches = sum(r['initial_state_sha256'] != reference[(r['round'],r['env_id'])]['initial_state_sha256'] for r in rows)
    require(actual == expected, f'{experiment}: paired schedule mismatch')
    receipt = dict(experiment=experiment, offset=offset, iterations=iterations, episodes=len(rows),
                   train_success_rate=sum(bool(r['won']) for r in rows) / len(rows),
                   mismatched_schedule_slots=0, unique_tasks=len({r['task'] for r in rows}),
                   actual_environment_steps=sum(int(r['steps']) for r in rows),
                   actual_decision_rows=sum(int(r['turns']) for r in rows), terminal_reasons=dict(Counter(r['terminal_reason'] for r in rows)),
                   diagnostic_validation_episodes=len(validation), reset_retry_attempts=sum(r['reset_attempt'] for r in rows),
                   requested_initialization_mismatches=0, observed_initial_state_mismatches=observed_initial_mismatches,
                   initialization_note='Requested initial configuration and RNG are paired; Java physics and moving mobs need not produce bit-identical observations.')
    write_json(AUDIT / (experiment + '_train_acceptance.json'), receipt)
    event('training_accepted', **receipt)
    run('diagnostics_' + experiment, [PYTHON, 'scripts/rl/ec_training_diagnostics.py', '--experiment', experiment, '--offset', str(offset), '--expected-steps', str(iterations)])
    return rows


def model_ready(path):
    path = Path(path)
    require((path / 'config.json').exists(), f'Missing model config: {path}')
    index = path / 'model.safetensors.index.json'
    if index.exists():
        files = set(json.loads(index.read_text())['weight_map'].values())
    else:
        files = {'model.safetensors'}
    require(all((path / f).is_file() and (path / f).stat().st_size > 0 for f in files), f'Incomplete model weights: {path}')
    require((path / 'preprocessor_config.json').exists(), f'Missing processor: {path}')


def merge(experiment, step, base):
    run('merge_' + experiment, ['bash', 'scripts/rl/merge_ckpt.sh', experiment, str(step), base])
    result = RUNS / experiment / 'hf' / f'step_{step}'
    model_ready(result)
    return result


def accept_evaluation(name):
    configs = [('atlas', 'atlas_tasks.json', 15, 50000017), ('r4probe2', 'r4_probe_tasks.json', 8, 40000003), ('etr', 'clean_eval_trained_nosmelt.json', 15, 60000011)]
    count = 0
    for tag, filename, chunks, base in configs:
        tasks = json.loads((ROOT / 'configs' / filename).read_text())
        for chunk in range(chunks):
            p = RUNS / f'eval_r2_grow_s0_{tag}_{name}_c{chunk}' / 'episodes.jsonl'
            rows = [json.loads(x) for x in p.read_text().splitlines()]
            rows = [r for r in rows if r['split'] == 'val']
            expected = Counter((task, base + j * 8 + k) for j, task in enumerate(tasks[chunk::chunks]) for k in range(8))
            require(Counter((r['task'], r['seed']) for r in rows) == expected, f'Wrong evaluation coverage: {p}')
            require(all(not r.get('hinted') and valid_terminal(r) for r in rows), f'Invalid evaluation episodes: {p}')
            require(all(r.get('paired_init') and r.get('effective_reset_seed') == r['seed'] and r.get('callback_rng_seed') == r['seed'] for r in rows), f'Evaluation initialization audit absent: {p}')
            if name == 'ec0':
                reference_path = RUNS / f'eval_r2_grow_s0_{tag}_e4_c{chunk}' / 'episodes.jsonl'
                reference = {(r['task'],r['seed']):r for r in map(json.loads, reference_path.read_text().splitlines()) if r['split']=='val'}
                require(all(r['task_config_sha256'] == reference[(r['task'],r['seed'])]['task_config_sha256'] for r in rows), f'Paired evaluation configuration differs: {p}')
            count += len(rows)
    require(count == 2392, f'Expected2392raw evaluation episodes, got{count}')
    write_json(AUDIT / (name + '_eval_acceptance.json'), dict(name=name, raw_episodes=count, scored_unseen=1096, scored_trained=1104))
    event('evaluation_accepted', name=name, raw_episodes=count)


def evaluate(name, model):
    model_ready(model)
    run('eval_' + name, ['bash', 'scripts/rl/eval_clean.sh', name, model], gpu=True)
    accept_evaluation(name)


def accept_frames(through_round, rows):
    metas = {}
    for path in FRAMES.glob('*/meta.json'):
        m = json.loads(path.read_text())
        require(m.get('split') == 'train', f'Nontrain frame data: {path}')
        key = (int(m['round']), int(m['env_id']))
        require(key not in metas, f'Duplicate frame episode identity: {key}')
        require(0 <= key[0] < through_round, f'Future frame episode: {key}')
        require(m['actions'] and len(m['turn_ends']) == len(m['actions']) + 1, f'Frame/action alignment: {path}')
        metas[key] = (m, path.parent)
    require(len(metas) == len(rows), f'Frame episode count{len(metas)} != train count{len(rows)}')
    for row in rows:
        key = (row['round'], row['env_id'])
        require(key in metas, f'Missing frame data {key}')
        meta, directory = metas[key]
        require(meta['task'] == row['task'] and meta['seed'] == row['seed'], f'Frame identity mismatch {key}')
        require(bool(meta['won']) == bool(row['won']) and len(meta['actions']) == row['turns'], f'Frame result mismatch {key}')
        require(all(meta.get(k) == row.get(k) for k in ('terminal_reason','last_health','environment_terminated','environment_truncated','terminal_protocol_version','initial_deaths','last_deaths','done_on_death_enabled')), f'Frame terminal metadata mismatch {key}')
        require(all((directory / f't{t:03d}.jpg').exists() for t in range(len(meta['actions'])+1)), f'Missing episode frame {key}')
    event('frames_accepted', episodes=len(metas), through_round=through_round)


def consolidate(stage, base):
    data = ROOT / f'outputs/sft/ec0_s{stage}_data.jsonl'
    output = ROOT / f'outputs/sft/ec0_s{stage}'
    run(f'build_ec{stage}', [PYTHON, 'scripts/sft/build_rft_data.py', '--frames', FRAMES, '--out', data, '--max-per-task', '600', '--seed', '0', '--newest-first', '--train-only', '--plain-only', '--strict', '--through-round', str(stage*25-1)])
    rows = [json.loads(x) for x in data.read_text().splitlines()]
    require(rows and max(Counter(r['task'] for r in rows).values()) <= 600, 'Invalid consolidation dataset')
    require(all(not r.get('hinted') for r in rows), 'Hinted consolidation sample')
    run(f'check_ec{stage}_data', [PYTHON, 'scripts/sft/check_ec_data.py', '--data', data, '--model', base, '--out', AUDIT / f'ec{stage}_data_check.json'])
    run(f'sft_ec{stage}', ['bash', 'scripts/sft/run_rft.sh', data, output, '--lr', '3e-6', '--epochs', '1', '--per-device-bs', '4', '--grad-accum', '2', '--max-len', '1536', '--seed', '0'], env={'GROW_MODEL_OVERRIDE': str(base), 'NGPU': '8'}, gpu=True)
    model_ready(output)
    args = json.loads((output / 'rft_args.json').read_text())
    for key, expected in dict(lr=3e-6, epochs=1.0, per_device_bs=4, grad_accum=2, max_len=1536, seed=0, history=False, max_steps=-1).items():
        require(args.get(key) == expected, f'SFT setting changed:{key}={args.get(key)}')
    require(Path(args['model']).resolve() == Path(base).resolve(), 'Wrong SFT starting weights')
    report = json.loads((output / 'sft_report.json').read_text())
    require(report['samples'] == len(rows) and report['truncated_samples'] == 0, 'SFT sample count/truncation mismatch')
    require(report['max_sequence_length'] <= 1536 and report['effective_batch_size'] == 64, 'SFT length/batch mismatch')
    event('consolidation_accepted', stage=stage, samples=len(rows), covered_tasks=len({r['task'] for r in rows}), max_sequence_length=report['max_sequence_length'], truncated_samples=report['truncated_samples'], measured_train_gpu_hours=report['train_gpu_hours'], model=str(output))
    return output


def prepare():
    plan = json.loads(PLAN.read_text())
    pool = ROOT / plan['train_pool']
    tasks = json.loads(pool.read_text())
    require(len(tasks) == 752 and len(set(tasks)) == 506, 'Wrong task pool size')
    require('mine_block:wheat' not in tasks, 'Infeasible wheat task is present')
    require(sha(pool) == plan['sha256']['train_pool'], 'Task pool changed')
    require(sha(AUDIT / 'paired_schedule.json') == plan['sha256']['paired_schedule'], 'Schedule changed')
    require(len(expected_rows(0, 150)) == 9600, 'Wrong schedule budget')
    for k in range(6):
        require(len(expected_rows(k*25, 25)) == 1600, 'Wrong segment schedule')
    model_ready(GROW)
    guard_disk()
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    AUDIT.mkdir(parents=True, exist_ok=True)
    prepare()
    if not args.run:
        print(json.dumps(dict(prepared=True, episodes_per_arm=9600, segments=6, disk_free_GiB=disk()), indent=2))
        return
    lock = (AUDIT / 'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(not (AUDIT / 'STOP_REQUESTED.json').exists(), 'EC stop marker exists')
    check_frozen()
    common = dict(GROW_MODEL_OVERRIDE=str(GROW), MCVLA_TRAJ_NORM='1', MCVLA_TRAIN_SEQ='0', TASK_PATH_OVERRIDE=str(ROOT / 'configs/ec_train_pool_tasks.json'), MCVLA_MAX_ATTEMPTS='1', MCVLA_STRICT_EPISODE_BUDGET='1', CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7')
    run('train_e4', ['bash', 'scripts/rl/launch_clean.sh', 'e4', 'base', '150', '2e-6'], env=common, gpu=True, training_log=RUNS/'e4/train.log')
    accept_training('e4', 0, 150)
    e4 = merge('e4', 150, GROW)
    evaluate('e4', e4)
    run('analyze_e4_vs_c0g', [PYTHON, 'scripts/rl/analyze_clean.py', '--name', 'e4', '--ref', 'c0g', '--out', AUDIT/'analyze_e4_vs_c0g.json'])
    base = GROW
    all_rows = []
    for k in range(6):
        experiment = f'ec0s{k+1}'
        offset = 25*k
        env = {**common, 'VAL_BEFORE_OVERRIDE': 'True' if k == 0 else 'False', 'GROW_MODEL_OVERRIDE': str(base), 'MCVLA_START_ROUND': str(offset), 'MCVLA_SEGMENT_BASE_ROUND': str(offset), 'MCVLA_DUMP_DIR_OVERRIDE': str(FRAMES), 'MCVLA_DUMP_MOD': '1', 'MCVLA_DUMP_TRAIN_ONLY': '1'}
        run(f'train_{experiment}', ['bash', 'scripts/rl/launch_clean.sh', experiment, 'base', '25', '2e-6'], env=env, gpu=True, training_log=RUNS/experiment/'train.log')
        all_rows.extend(accept_training(experiment, offset, 25))
        accept_frames(offset+25, all_rows)
        base = consolidate(k+1, merge(experiment, 25, base))
    require(len(all_rows) == 9600, 'Wrong total EC interaction budget')
    write_json(AUDIT/'ec0_train_acceptance.json', dict(episodes=9600, schedule_mismatches=0, model=str(base), actual_environment_steps=sum(r['steps'] for r in all_rows)))
    evaluate('ec0', base)
    run('analyze_ec0_vs_e4', [PYTHON, 'scripts/rl/analyze_clean.py', '--name', 'ec0', '--ref', 'e4', '--out', AUDIT/'analyze_ec0_vs_e4.json'])
    run('diagnostics_all', [PYTHON, 'scripts/rl/ec_training_diagnostics.py', '--require-complete'])
    run('passk_and_cost', [PYTHON, 'scripts/rl/check_ec_pipeline.py', 'results'])
    snapshot(phase='phase1_complete_awaiting_interpretation', final_e4_model=str(e4), final_ec0_model=str(base))
    event('phase1_complete', full_analysis=str(AUDIT/'analyze_ec0_vs_e4.log'), next='User interpretation; no further training launched')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        AUDIT.mkdir(parents=True, exist_ok=True)
        snapshot(phase='STOP', error=repr(exc))
        event('STOP', error=repr(exc))
        raise
