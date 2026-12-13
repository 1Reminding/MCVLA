"""Authorized e4 update150 -> e4c compute boundary -> e4L update250 -> dev.

No elapsed-time termination, optimizer restart, rollout-seed override, or
automatic replay. Training and development use the frozen phase-1 recipes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time

import run_ec_pipeline as core

ROOT, RUNS, PYTHON, GROW = core.ROOT, core.RUNS, core.PYTHON, core.GROW
AUDIT = RUNS / '_launch/e4_continuation_20261209r3'
FAILED_PREFLIGHTS = [RUNS / f'_launch/{name}' for name in
                    ['e4_continuation_20261209','e4_continuation_20261209r1','e4_continuation_20261209r2']]
SOURCE = RUNS / 'e4/ckpt/global_step_150'
OUT = RUNS / 'e4L'
PHASE1 = RUNS / '_launch/ec_audit'
PREVIOUS = RUNS / '_launch/ec_followup_resume_20261209'
core.AUDIT = AUDIT
core.STATE = dict(phase='starting', completed=[], children=[], arm='e4L', train_sequence=0)
require, write, sha = core.require, core.write_json, core.sha


def training_env():
    return dict(GROW_MODEL_OVERRIDE=str(GROW), MCVLA_TRAJ_NORM='1', MCVLA_TRAIN_SEQ='0',
        MCVLA_START_ROUND='150', MCVLA_SEGMENT_BASE_ROUND='0', MCVLA_MAX_ATTEMPTS='1',
        MCVLA_INFRA_GROUP_LOG=str(AUDIT/'e4_infra_groups.jsonl'),
        MCVLA_E4_CONTINUATION_AUDIT=str(AUDIT), MCVLA_EC_HEALTH_STAGE='',
        MCVLA_DUMP_DIR='', MCVLA_DUMP_DIR_OVERRIDE='', MCVLA_DUMP_TRAIN_ONLY='',
        TASK_PATH=str(ROOT/'configs/ec_train_pool_tasks.json'),
        VAL_TASK_PATH=str(ROOT/'configs/clean_val_tasks.json'), VAL_REPEAT='2',
        N_TASKS='8', GROUP_N='8', MAX_STEPS='600', N_GPUS='8', PPO_MINI='256',
        MAX_UPDATE_ROWS='4096', LR='2e-6', VAL_BEFORE='False', EPOCHS='250',
        SAVE_FREQ='25', TEST_FREQ='25', ENFORCE_EAGER='False',
        MCVLA_PLASMA_DIR='/tmp/mcvla_plasma/e4L', MCVLA_OBJ_STORE_GB='64')


def training_command():
    return ['bash', str(AUDIT/'train_e4L.sh'), 'e4L', 'grow',
        'trainer.resume_mode=resume_path', f'trainer.resume_from_path={SOURCE}',
        'trainer.del_local_ckpt_after_load=False', 'trainer.total_training_steps=250']


def schedule():
    pool = json.loads((ROOT/'configs/ec_train_pool_tasks.json').read_text())
    require(len(pool) == 752 and len(set(pool)) == 506, 'Changed training task pool')
    random.Random(0).shuffle(pool)
    return [dict(round=r, env_id=e, task=pool[(8*r+e//8) % len(pool)], seed=100003*r+e//8)
            for r in range(250) for e in range(64)]


def check_source_metadata():
    report = json.loads((AUDIT/'source_checkpoint_audit.json').read_text())
    require(report['global_step'] == 150 and len(report['ranks']) == 8, 'Source checkpoint audit missing')
    for name, info in report['files'].items():
        path = SOURCE/name
        stat = path.stat()
        require(stat.st_size == info['bytes'] and stat.st_mtime_ns == info['mtime_ns'],
                f'Audited source checkpoint changed: {path}')
    require((RUNS/'e4/ckpt/latest_checkpointed_iteration.txt').read_text().strip() == '150', 'Source tracker changed')
    return report


def prepare():
    require(not (AUDIT/'launch_acceptance.json').exists(), 'Already frozen; do not reprepare')
    require(not OUT.exists(), 'Existing e4L artifacts must be preserved')
    require(not any(RUNS.glob('eval_*_e4c_c*')) and not any(RUNS.glob('eval_*_e4L_c*')), 'Existing development artifacts')
    require(json.loads((PREVIOUS/'complete.json').read_text())['phase'] == 'updated_step2_complete', 'Previous queue incomplete')
    require(json.loads((RUNS/'_launch/ec1_audit/continuation_gate.json').read_text())['continue'], 'Continuation gate failed')
    source_receipt = json.loads((PREVIOUS/'launch_acceptance.json').read_text())
    for name, digest in source_receipt['files'].items():
        require(sha(ROOT/name) == digest, f'Frozen execution input changed: {name}')
    source = check_source_metadata()
    core.model_ready(GROW)
    core.guard_disk()
    original = json.loads((PHASE1/'e4_train_acceptance.json').read_text())
    require(original['iterations'] == 150 and original['episodes'] == 9600, 'Source training incomplete')
    require(original['infra_groups_excluded_cumulative'] == 1, 'Changed original exclusion count')
    ledger = (PHASE1/'e4_infra_groups.jsonl').read_bytes()
    groups = [json.loads(s) for s in ledger.splitlines() if s]
    require(len(groups) == 1 and (groups[0]['train_seq'], groups[0]['round'], groups[0]['group_id']) == (0, 7, 6), 'Unexpected inherited ledger')
    (AUDIT/'original_e4_infra_groups.jsonl').write_bytes(ledger)
    (AUDIT/'e4_infra_groups.jsonl').write_bytes(ledger)
    rows = schedule()
    require(rows[:9600] == json.loads((PHASE1/'paired_schedule.json').read_text()), 'Original sequence0 schedule mismatch')
    write(AUDIT/'paired_schedule.json', rows[9600:])
    old_episodes = list(map(json.loads, (RUNS/'e4/episodes.jsonl').read_text().splitlines()))
    validation = [dict(task=r['task'], seed=r['seed']) for r in old_episodes if r['split'] == 'val'][:64]
    require(len(validation) == 64 and len({(x['task'], x['seed']) for x in validation}) == 64, 'Wrong fixed diagnostic')
    original_base = json.loads((PHASE1/'train_e4.done.json').read_text())['allocated_GPU_hours']
    overhead = 0.
    for failed in FAILED_PREFLIGHTS:
        failure_audit = json.loads((failed/'zero_interaction_failure_audit.json').read_text())
        require(failure_audit['training_interactions'] == failure_audit['diagnostic_interactions'] == 0,
                'Prior failed launch may have already consumed interactions')
        overhead += json.loads((failed/'train_e4L.exit.json').read_text())['allocated_GPU_hours']
    failed_overhead = overhead
    binding_overhead = json.loads((AUDIT/'gpu_binding_preflight.json').read_text())['allocated_GPU_hours']
    overhead += binding_overhead
    base = original_base + overhead
    require(base < 207.1988, 'Compute target already reached before continuation')
    plan = dict(source_checkpoint=str(SOURCE), source_global_step=150, first_update=151,
        first_round=150, last_update=250, last_round=249, new_updates=100,
        new_training_slots=6400, cumulative_training_slots=16000, train_sequence=0,
        original_e4_GPU_hours=original_base, prior_failed_launch_GPU_hours=failed_overhead,
        gpu_binding_preflight_GPU_hours=binding_overhead, prior_resume_overhead_GPU_hours=overhead,
        base_GPU_hours=base, target_GPU_hours=207.1988, additional_GPU_hours_to_target=207.1988-base,
        nominal_wall_seconds_to_target=(207.1988-base)*3600/8,
        compute_rule='8 x wall time from continuation launch, including model restore, diagnostics, checkpoints and continuation overhead; first complete update boundary reaching target; CPU preflight and official dev evaluation excluded',
        e4c_selection='compute only; no scores; record actual iteration; training continues without restart',
        elapsed_time_stop_limit=None, evaluation_names=['e4c','e4L'],
        diagnostic_updates=[175,200,225,250], new_diagnostic_slots=256, repeated_initial_validation=False,
        validation_schedule=validation, inherited_exclusion_groups=1, exclusion_limits=dict(per_update=2,cumulative=36),
        rng_policy='restore_saved_state_document_unpersisted_streams',
        user_authorization='2026-12-09: restore all saved states and record missing RNG streams; no actor_rollout_ref.rollout.seed; continuous updates151..250 and both development evaluations',
        rng_limitations=source['rng_limits'],
        rng_note='vLLM 和主进程的随机数状态没有保存，无法逐位续接；rollout 采样本来就没固定种子，续训在统计上等价。',
        rng_note_interpretation='统计等价指保持原随机采样配置与训练配方的续训假设，不声称逐位复现或已证明续训前后指标分布相同。',
        rollout_sampling_seed_override=False, optimizer_reset=False,
        training_command=training_command(), training_environment={**core.CLEAN, **training_env()},
        development_per_model=dict(raw_slots=2392, scored_slots=2200, unseen_tasks=137, trained_tasks=138, episodes_per_task=8, chunks=38),
        scope='Updated phase2 step3 only: e4c/e4L continuation and both dev suites; ecL is not started')
    write(AUDIT/'plan.json', plan)
    launcher = (ROOT/'scripts/rl/train_grow.sh').read_text()
    needle = 'python3 -m verl.trainer.main_ppo '
    require(launcher.count(needle) == 1, 'Frozen launcher entrypoint changed')
    (AUDIT/'train_e4L.sh').write_text(launcher.replace(needle, 'python3 -m mcvla.rl.e4_continuation '))
    subprocess.run(['bash', '-n', str(AUDIT/'train_e4L.sh')], check=True)
    # CPU tests include the real scheduler and first-crossing/restore guards.
    subprocess.run([str(PYTHON), 'scripts/rl/test_e4_continuation.py'], cwd=ROOT, check=True,
                   env={**os.environ, 'CUDA_VISIBLE_DEVICES':'', 'PYTHONPATH':str(ROOT/'src')+':'+str(ROOT)})
    runtime_test = json.loads((AUDIT/'cpu_runtime_check.json').read_text())
    require(runtime_test['dataloader_cursor_exact'] and runtime_test['actor_hook']
            and runtime_test['trainer_hook'] and runtime_test['parent_preinstalled'],
            'Canonical parent/child audit installation or DataLoader acceptance failed')
    binding = json.loads((AUDIT/'gpu_binding_preflight.json').read_text())
    require(binding['passed'] and len({r['device_uuid'] for r in binding['actors']}) == 8,
            'Late installation does not have eight distinct GPU bindings')
    require(json.loads((AUDIT/'cpu_full_config_check.json').read_text())['passed'],
            'Full frozen-launcher Hydra configuration has not passed CPU parsing')
    added = ['scripts/rl/run_e4_continuation.py','scripts/rl/test_e4_continuation.py',
             'scripts/analysis/e4_continuation_report.py','src/mcvla/rl/e4_continuation.py',
             'outputs/rl_runs/_launch/ec_audit/train_e4.done.json',
             'outputs/rl_runs/_launch/ec_audit/e4_train_acceptance.json',
             'outputs/rl_runs/_launch/ec_audit/e4_infra_groups.jsonl']
    added += [str((failed/name).relative_to(ROOT)) for failed in FAILED_PREFLIGHTS for name in
              ['zero_interaction_failure_audit.json','train_e4L.exit.json']]
    added += [str((AUDIT/name).relative_to(ROOT)) for name in
              ['plan.json','paired_schedule.json','original_e4_infra_groups.jsonl','source_checkpoint_audit.json','train_e4L.sh','cpu_tests.json',
               'gpu_binding_preflight.py','gpu_binding_preflight.json','cpu_late_install_check.py',
               'cpu_runtime_check.json','cpu_full_config_check.sh',
               'cpu_full_config_check.json','resolved_preflight_config.json']]
    files = dict(source_receipt['files'])
    files.update({name:sha(ROOT/name) for name in added})
    write(AUDIT/'launch_acceptance.json', dict(accepted=True, utc=core.now(), files=files,
        source_frozen_files_checked=len(source_receipt['files']), source_checkpoint_bytes=sum(v['bytes'] for v in source['files'].values()),
        cpu_only=False, preflight_GPU_hours=binding_overhead, new_smoke_interactions=0, no_rollout_seed_override=True,
        first_update=151, first_round=150, end_update=250, new_updates=100, new_training_slots=6400,
        base_GPU_hours=base, target_GPU_hours=207.1988, time_limit=None,
        user_authorization=plan['user_authorization']))
    core.event('e4_continuation_prepared', plan=str(AUDIT/'plan.json'), new_updates=100,
               new_training_slots=6400, target_GPU_hours=207.1988, no_time_stop=True)


def train():
    core.check_frozen()
    check_source_metadata()
    core.guard_disk()
    core.gpu_free()
    require(not OUT.exists(), 'Existing e4L run; automatic replay forbidden')
    require(not (AUDIT/'train_e4L.log').exists(), 'Training already attempted; preserve evidence')
    require((AUDIT/'e4_infra_groups.jsonl').read_bytes() == (AUDIT/'original_e4_infra_groups.jsonl').read_bytes(), 'Ledger not initialized from e4')
    (OUT/'ckpt').mkdir(parents=True)
    (OUT/'ckpt/global_step_150').symlink_to(SOURCE, target_is_directory=True)
    (OUT/'ckpt/latest_checkpointed_iteration.txt').write_text('150\n')
    environment = {**os.environ, **core.CLEAN, **training_env(), 'CUDA_VISIBLE_DEVICES':'0,1,2,3,4,5,6,7'}
    environment['PYTHONPATH'] = ':'.join(str(ROOT/p) for p in ['src','.', 'third_party/GROW',
        'third_party/GROW/third_party/OpenHA','third_party/GROW/third_party/OpenHA/CrossAgent/MTRL'])
    command = training_command()
    # Same eight-GPU allocated wall-clock accounting as phase1's run(). The
    # clock begins before the launcher/render/load overhead, without a timeout.
    started = time.monotonic()
    write(AUDIT/'train_clock.json', dict(start_monotonic=started, utc=core.now(), allocated_GPUs=8,
          boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip()))
    with (AUDIT/'train_e4L.log').open('x') as log:
        proc = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    child = dict(name='train_e4L', pid=proc.pid,
        proc_start_ticks=Path(f'/proc/{proc.pid}/stat').read_text().rsplit(')',1)[1].split()[19],
        command=command, log=str(AUDIT/'train_e4L.log'))
    core.STATE['children'].append(child)
    core.snapshot(phase='train_e4L', training_log=str(OUT/'train.log'))
    core.event('stage_started', **child)
    while proc.poll() is None:
        core.guard_disk()
        progress = AUDIT/'training_progress.json'
        if progress.exists():
            core.STATE['latest_update'] = json.loads(progress.read_text())
        core.snapshot()
        time.sleep(15)
    seconds = time.monotonic()-started
    receipt = dict(command=command, returncode=proc.returncode, wall_seconds=seconds,
        allocated_GPU_hours=8*seconds/3600, cumulative_GPU_hours=json.loads((AUDIT/'plan.json').read_text())['base_GPU_hours']+8*seconds/3600,
        completed_utc=core.now(), log=str(AUDIT/'train_e4L.log'))
    write(AUDIT/'train_e4L.exit.json', receipt)
    require(proc.returncode == 0, f'e4L training exited {proc.returncode}; no automatic retry')
    require((AUDIT/'training_boundary_complete.json').exists(), 'Missing final update acceptance')
    require((OUT/'ckpt/latest_checkpointed_iteration.txt').read_text().strip() == '250', 'Final checkpoint is not250')
    updates = list(map(json.loads, (AUDIT/'updates.jsonl').read_text().splitlines()))
    require([r['global_step'] for r in updates] == list(range(151,251)), 'Wrong update coverage')
    rows = list(map(json.loads, (OUT/'episodes.jsonl').read_text().splitlines()))
    require(Counter(r['split'] for r in rows) == {'train':6400,'val':256}, 'Unexpected interaction count')
    check_source_metadata()
    write(AUDIT/'train_e4L.done.json', receipt)
    core.STATE['completed'].append('train_e4L')
    core.snapshot(training_log=None)
    core.event('continuous_training_complete', **receipt)


def paired_evaluation(name, model):
    core.evaluate(name, model)
    checked, observed_differences = 0, 0
    for tag, chunks in [('atlas',15),('r4probe2',8),('etr',15)]:
        for chunk in range(chunks):
            reference = {(r['task'],r['seed']):r for r in map(json.loads,
                (RUNS/f'eval_r2_grow_s0_{tag}_e4_c{chunk}/episodes.jsonl').read_text().splitlines()) if r['split']=='val'}
            for row in map(json.loads,(RUNS/f'eval_r2_grow_s0_{tag}_{name}_c{chunk}/episodes.jsonl').read_text().splitlines()):
                if row['split'] != 'val':
                    continue
                old = reference[(row['task'],row['seed'])]
                if not row.get('eval_invalid') and not old.get('eval_invalid'):
                    require(row['task_config_sha256'] == old['task_config_sha256'], 'Development initialization configuration mismatch')
                    checked += 1
                    observed_differences += row.get('initial_state_sha256') != old.get('initial_state_sha256')
    write(AUDIT/f'{name}_development_pairing.json', dict(valid_config_pairs=checked,
        requested_configuration_mismatches=0, observed_state_mismatches=observed_differences))
    core.event('development_pairing_accepted', model=name, valid_config_pairs=checked,
               observed_state_mismatches=observed_differences)


def analyses():
    models = ['e4','ec0','ec1','e4b','ebf','e4c','e4L']
    for method, base in [('ec0','e4c'),('ec0','e4L'),('e4c','e4'),('e4L','e4'),('e4L','e4c')]:
        core.run(f'analyze_{method}_vs_{base}', [PYTHON,'scripts/rl/analyze_clean.py','--name',method,
            '--ref',base,'--invalid-models',*models,'--out',AUDIT/f'{method}_vs_{base}.json'])
    core.run('paper_metrics',[PYTHON,'scripts/analysis/paper_metrics_phase2.py','--models',*models,
        '--reference','e4','--out',AUDIT/'paper_metrics.json'])
    core.run('continuation_report',[core.PLOT_PYTHON,'scripts/analysis/e4_continuation_report.py',
        '--audit',AUDIT])


def stop_own_children():
    for child in core.STATE['children']:
        try:
            stat = Path(f"/proc/{child['pid']}/stat").read_text().rsplit(')',1)[1].split()[19]
            if stat == child['proc_start_ticks']:
                os.killpg(child['pid'], signal.SIGTERM)
        except OSError:
            pass


def run():
    core.check_frozen()
    require(not (AUDIT/'process.json').exists(), 'Queue already attempted; no automatic replay')
    require(not (AUDIT/'STOP_REQUESTED.json').exists(), 'Stop marker present')
    locks = []
    for path in [AUDIT/'pipeline.lock', PREVIOUS/'pipeline.lock', RUNS/'_launch/ec_followup_20261207/pipeline.lock']:
        lock = path.open('a')
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        locks.append(lock)
    write(AUDIT/'process.json', dict(pid=os.getpid(), utc=core.now(),
        proc_start_ticks=Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()[19]))
    def stop(signum, frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, stop)
    try:
        train()
        selected = json.loads((AUDIT/'e4c_checkpoint.json').read_text())
        step = selected['global_step']
        require(151 <= step <= 250, 'e4c checkpoint is outside the planned update range')
        for name, iteration in [('e4c',step),('e4L',250)]:
            core.run(f'merge_{name}', ['bash','scripts/rl/merge_ckpt.sh','e4L',str(iteration),GROW])
            model = OUT/'hf'/f'step_{iteration}'
            core.model_ready(model)
            paired_evaluation(name, model)
        analyses()
        receipt = dict(phase='updated_step3_complete', utc=core.now(), e4c_update=step, e4L_update=250,
            e4c=str(OUT/'hf'/f'step_{step}'), e4L=str(OUT/'hf/step_250'),
            report=str(AUDIT/'report.md'), metrics=str(AUDIT/'paper_metrics.json'),
            next_planned_stage='ecL; not launched by this queue')
        write(AUDIT/'complete.json',receipt)
        core.snapshot(**receipt)
        core.event('updated_step3_complete', report=receipt)
    except BaseException as exc:
        stop_own_children()
        write(AUDIT/'STOP_REQUESTED.json', dict(utc=core.now(),error=repr(exc),state=core.STATE))
        core.snapshot(phase='stopped_on_failure',error=repr(exc))
        core.event('e4_continuation_failed',error=repr(exc))
        raise
    finally:
        for lock in locks:
            lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prepare',action='store_true')
    modes.add_argument('--run',action='store_true')
    args = parser.parse_args()
    AUDIT.mkdir(parents=True, exist_ok=True)
    prepare() if args.prepare else run()
