"""Authorized ecL -> dev/All -> optimizer-only eor -> dev queue.

Separate outputs and completion markers; no wall-clock cutoff or automatic
replay. Other benchmarks and frequency ablations are outside this queue.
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

import run_ec_pipeline as core
import run_ec1_pipeline as validation

ROOT, RUNS, PYTHON, GROW = core.ROOT, core.RUNS, core.PYTHON, core.GROW
AUDIT = RUNS / '_launch/ec_remaining_20261210'
PHASE1 = RUNS / '_launch/ec_audit'
PREVIOUS = RUNS / '_launch/e4_continuation_20261209r3'
FRAMES = RUNS / 'ecL_frames'
OLD_FRAMES = RUNS / 'ec0_frames'
SOURCE = ROOT / 'outputs/sft/ec0_s6'
core.AUDIT, core.FRAMES = AUDIT, FRAMES
core.CLEAN.update(MCVLA_REMAINING_AUDIT='', MCVLA_E4_CONTINUATION_AUDIT='',
                  MCVLA_TRAIN_SEQ='0', MCVLA_MAX_ATTEMPTS='1')
core.STATE = dict(phase='starting', completed=[], children=[], scope='ecL_then_eor')
require, write, sha = core.require, core.write_json, core.sha


def schedule():
    pool = json.loads((ROOT / 'configs/ec_train_pool_tasks.json').read_text())
    random.Random(0).shuffle(pool)
    return [dict(round=r, env_id=e, task=pool[(8*r+e//8) % len(pool)], seed=100003*r+e//8)
            for r in range(250) for e in range(64)]


def jobs():
    output = {}
    for stage in range(7, 11):
        output[f'ecLs{stage}'] = dict(stage=stage, updates=25, offset=(stage-1)*25,
            initial_validation=stage != 7,
            model=str(SOURCE if stage == 7 else ROOT/f'outputs/sft/ecL_s{stage-1}'),
            reference_episodes=[str(RUNS/'e4L/episodes.jsonl')],
            train_pool=str(ROOT/'configs/ec_train_pool_tasks.json'))
    output['ecLv10'] = dict(stage=11, updates=0, offset=250, initial_validation=True,
        model=str(ROOT/'outputs/sft/ecL_s10'), reference_episodes=[],
        train_pool=str(ROOT/'configs/ec_train_pool_tasks.json'))
    output['eor'] = dict(stage=None, updates=150, offset=0, initial_validation=True,
        model=str(GROW), reference_episodes=[str(RUNS/'e4/episodes.jsonl')],
        reset_after_updates=[25,50,75,100,125], train_pool=str(ROOT/'configs/ec_train_pool_tasks.json'))
    return output


def training_env(name):
    job = jobs()[name]
    is_ec = name != 'eor'
    previous = ''
    if is_ec and job['stage'] > 7:
        previous = str(RUNS/f'ecLs{job["stage"]-1}/episodes.jsonl')
    return dict(GROW_MODEL_OVERRIDE=job['model'], MCVLA_TRAJ_NORM='1', MCVLA_TRAIN_SEQ='0',
        MCVLA_START_ROUND=str(job['offset']), MCVLA_SEGMENT_BASE_ROUND=str(job['offset']),
        MCVLA_REMAINING_AUDIT=str(AUDIT), MCVLA_MAX_ATTEMPTS='1', MCVLA_STRICT_EPISODE_BUDGET='1',
        MCVLA_INFRA_GROUP_LOG=str(AUDIT/('ecL_infra_groups.jsonl' if is_ec else 'eor_infra_groups.jsonl')),
        MCVLA_EC_HEALTH_STAGE=str(job['stage']) if is_ec else '',
        MCVLA_EC_HEALTH_DIR=str(AUDIT/'ec_health') if is_ec else '',
        MCVLA_EC_HEALTH_PREVIOUS_EPISODES=previous,
        MCVLA_DUMP_DIR=str(FRAMES) if is_ec and job['updates'] else '',
        MCVLA_DUMP_DIR_OVERRIDE=str(FRAMES) if is_ec and job['updates'] else '',
        MCVLA_DUMP_MOD='1', MCVLA_DUMP_TRAIN_ONLY='1' if is_ec and job['updates'] else '',
        TASK_PATH=job['train_pool'], VAL_TASK_PATH=str(ROOT/'configs/clean_val_tasks.json'), VAL_REPEAT='2',
        N_TASKS='8', GROUP_N='8', MAX_STEPS='600', N_GPUS='8', PPO_MINI='256', MAX_UPDATE_ROWS='4096',
        LR='2e-6', VAL_BEFORE=str(job['initial_validation']), EPOCHS=str(job['updates'] or 1),
        SAVE_FREQ='25' if job['updates'] else '-1', TEST_FREQ='25' if job['updates'] else '-1',
        ENFORCE_EAGER='False', MCVLA_PLASMA_DIR='/tmp/mcvla_plasma/'+name, MCVLA_OBJ_STORE_GB='64')


def training_command(name):
    return ['bash', str(AUDIT/'train_remaining.sh'), name, 'grow', 'trainer.resume_mode=disable',
            *(['+trainer.val_only=True'] if not jobs()[name]['updates'] else [])]


def check_original():
    receipt = json.loads((PREVIOUS/'launch_acceptance.json').read_text())
    for path, digest in receipt['files'].items():
        require(sha(ROOT/path) == digest, 'Frozen source changed: '+path)
    return receipt


def preflight():
    require(not (AUDIT/'launch_acceptance.json').exists(), 'Already accepted; do not rebuild inputs')
    require(json.loads((PREVIOUS/'complete.json').read_text())['e4L_update'] == 250, 'e4L is incomplete')
    original = check_original()
    core.guard_disk(); core.model_ready(SOURCE); core.model_ready(GROW)
    untouched = [FRAMES, *(RUNS/name for name in jobs()),
        *(ROOT/f'outputs/sft/ecL_s{k}' for k in range(7,11)),
        *(ROOT/f'outputs/sft/ecL_s{k}_data.jsonl' for k in range(7,11))]
    require(all(not p.exists() for p in untouched), 'A planned output already exists; preserve and inspect it')
    require(not any(RUNS.glob('eval_*_ecL_c*')) and not any(RUNS.glob('eval_*_eor_c*')), 'Existing evaluation outputs')
    require(not (ROOT/'outputs/eval/ec_phase2_all/extensions/ecL/acceptance.json').exists(), 'ecL All already prepared')
    AUDIT.mkdir(parents=True, exist_ok=True)
    pool = json.loads((ROOT/'configs/ec_train_pool_tasks.json').read_text())
    require(len(pool) == 752 and len(set(pool)) == 506, 'Wrong training pool size')
    require(not set(pool) & set(json.loads((ROOT/'configs/clean_test_tasks.json').read_text())), 'Training/test overlap')
    rows = schedule()
    require(rows[:9600] == json.loads((PHASE1/'paired_schedule.json').read_text()), 'Sequence0 formula mismatch')
    require(rows[9600:] == json.loads((PREVIOUS/'paired_schedule.json').read_text()), 'e4L/ecL continuation mismatch')
    write(AUDIT/'paired_schedule.json', rows)
    ledger = (PHASE1/'ec0_infra_groups.jsonl').read_bytes()
    groups = [json.loads(x) for x in ledger.splitlines()]
    require(len(groups) == 1 and (groups[0]['train_seq'], groups[0]['round'], groups[0]['group_id']) == (0,7,6),
            'Unexpected inherited EC exclusions')
    (AUDIT/'original_ec0_infra_groups.jsonl').write_bytes(ledger)
    (AUDIT/'ecL_infra_groups.jsonl').write_bytes(ledger)
    (AUDIT/'eor_infra_groups.jsonl').write_text('')
    (AUDIT/'ec_health').mkdir(exist_ok=True)
    for stage in range(1,7):
        shutil.copyfile(PHASE1/f'ec_health/consolidation{stage}.json', AUDIT/f'ec_health/consolidation{stage}.json')
    last = json.loads((AUDIT/'ec_health/consolidation6.json').read_text())
    require(last['paired_valid'] == 64 and last['consecutive_large_drops'] < 2, 'Inherited EC health not accepted')
    write(AUDIT/'reused_initial_diagnostic.json', dict(source=str(PHASE1/'ec_health/consolidation6.json'),
          source_sha256=sha(PHASE1/'ec_health/consolidation6.json'), new_interactions=0, comparison=last))
    model_files = {}
    for folder in (SOURCE,GROW):
        index = json.loads((folder/'model.safetensors.index.json').read_text())
        files = set(index['weight_map'].values()) | {'model.safetensors.index.json','config.json','tokenizer.json',
                'tokenizer_config.json','preprocessor_config.json'}
        for name in files:
            p=folder/name; s=p.stat()
            model_files[str(p)]=dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)
    write(AUDIT/'source_model_metadata.json',model_files)
    plan = dict(jobs=jobs(), train_sequence=0, weighted_pool_entries=752, unique_training_tasks=506,
        ecL=dict(first_update=151, first_round=150, final_update=250, final_round=249,
                 new_updates=100, new_training_slots=6400, total_training_slots=16000,
                 SFT_after_updates=[175,200,225,250], additional_diagnostic_slots=512,
                 initial_post_SFT6_diagnostic_reused=True, frames=[str(OLD_FRAMES),str(FRAMES)],
                 dataset='cumulative successful valid training episodes; newest first; max600rows/task',
                 final_model=str(ROOT/'outputs/sft/ecL_s10'), evaluation_name='ecL'),
        eor=dict(first_update=1,first_round=0,final_update=150,final_round=149,training_slots=9600,
                 diagnostic_slots=448, reset_after_updates=[25,50,75,100,125],
                 reset_location='before actor updates26/51/76/101/126; after preceding full update',
                 no_SFT=True,no_frames=True,continuous_process=True,evaluation_name='eor'),
        RL=dict(lr=2e-6,episodes_per_update=64,groups=8,episodes_per_group=8,max_steps=600,
                max_actor_rows=4096,ppo_mini_batch=256,trajectory_normalization=True),
        SFT=dict(lr=3e-6,epochs=1,effective_batch=64,max_len=1536,seed=0,freeze_visual=True,
                 scheduler='cosine',warmup_ratio=.03,truncation=False),
        rollout_seed_override=False, elapsed_time_stop_limit=None,
        automatic_training_retries=0, health_thresholds=dict(first5_entropy=.30,large_drop_wins=7,consecutive=2),
        training_cost='8 x measured training/SFT/diagnostic wall hours, including startup and saving; dev/All separate',
        execution_order=['ecL_RL_SFT_7_to_10','ecL_final_diagnostic','ecL_development','ecL_All',
                         'eor_150_updates','eor_development','final_analysis'],
        development_per_model=dict(raw_slots=2392,nominal_scored_slots=2200),
        All_ecL=dict(records=798,episodes=2394,difficulty='zero'),
        other_benchmarks=False, frequency_ablation=False,
        authorization='User: 按照审查后的计划执行，先完成评测前的两个任务。检查训练正常启动，注意数据参数和实验规模的正确性',
        sources=['docs/claude_notes_20261210.md','docs/ec_remaining_plan_review_20261210.md'])
    write(AUDIT/'plan.json', plan)
    launcher = (ROOT/'scripts/rl/train_grow.sh').read_text()
    needle = 'python3 -m verl.trainer.main_ppo '
    require(launcher.count(needle) == 1, 'Unexpected frozen launch entry')
    (AUDIT/'train_remaining.sh').write_text(launcher.replace(needle,'python3 -m mcvla.rl.ec_remaining '))
    # Parse the complete original CLI without invoking GLX, Ray, or environments.
    cli = launcher[launcher.index(needle):].replace(needle,
          '"$MCVLA_ROOT/.venv-rl/bin/python" -m mcvla.rl.ec_remaining --cfg job --resolve ',1)
    cli = cli.replace(' 2>&1 | tee -a "$OUT/train.log"','')
    preamble = '''set -euo pipefail
source scripts/env.sh
export PYTHONPATH="$MCVLA_ROOT/third_party/GROW/third_party/OpenHA/CrossAgent/MTRL:$PYTHONPATH"
EXP=${MCVLA_PREFLIGHT_NAME:?}
ADV=grow
OUT="$MCVLA_ROOT/outputs/rl_runs/$EXP"
TASKS="mine_block:oak_log,kill_entity:sheep,craft_item:crafting_table,craft_item:cooked_cod"
PROMPT_LEN=1536
LIMIT_IMAGES=1
VAL_N=64
cd "$OPENHA_ROOT"
'''
    (AUDIT/'config_check.sh').write_text(preamble+cli)
    for script in ('train_remaining.sh','config_check.sh'):
        subprocess.run(['bash','-n',str(AUDIT/script)],check=True)
    write(AUDIT/'preflight_inputs.json',dict(original_frozen_files=len(original['files']),GPU_interactions=0))
    print(json.dumps(dict(preflight_inputs=str(AUDIT),ecL_new_slots=6400,eor_slots=9600),indent=2),flush=True)


def check_source_models():
    for name,record in json.loads((AUDIT/'source_model_metadata.json').read_text()).items():
        s=Path(name).stat()
        require((s.st_size,s.st_mtime_ns)==(record['bytes'],record['mtime_ns']), 'Initial model changed: '+name)


def config_checks():
    from omegaconf import OmegaConf
    from mcvla.rl.ec_remaining import validate_config
    accepted={}
    for name,job in jobs().items():
        env={**os.environ,**core.CLEAN,**training_env(name),
             'CUDA_VISIBLE_DEVICES':'','MCVLA_PREFLIGHT_NAME':name}
        command=['bash',str(AUDIT/'config_check.sh'),'trainer.resume_mode=disable']
        if not job['updates']:command.append('+trainer.val_only=True')
        result=subprocess.run(command,cwd=ROOT,env=env,text=True,capture_output=True)
        (AUDIT/f'{name}_config_check.log').write_text(result.stdout+'\nSTDERR\n'+result.stderr)
        require(result.returncode==0,f'{name} configuration parse failed: {result.stderr[-2000:]}')
        # The resolved original trainer YAML begins with data; import messages
        # from optional libraries precede it on stdout.
        marker='\ndata:\n'
        require(marker in result.stdout,'Missing full Hydra configuration')
        cfg=OmegaConf.create(result.stdout[result.stdout.index(marker)+1:])
        resolved=validate_config(cfg,job)
        write(AUDIT/f'{name}_resolved_config.json',resolved)
        accepted[name]=dict(accepted=True,updates=job['updates'],model=job['model'],rollout_seed_override=False)
        print(name+' complete configuration accepted',flush=True)
    write(AUDIT/'config_acceptance.json',dict(accepted=True,jobs=accepted,GPU_interactions=0))


def accept():
    require(not (AUDIT/'launch_acceptance.json').exists(), 'Already accepted')
    original=check_original();check_source_models();core.guard_disk()
    tests=json.loads((AUDIT/'cpu_tests.json').read_text())
    require(tests['passed'], 'CPU regression checks failed')
    configs=json.loads((AUDIT/'config_acceptance.json').read_text())
    require(configs['accepted'] and set(configs['jobs'])==set(jobs()), 'Complete launch configs not checked')
    require(json.loads((AUDIT/'schedule_acceptance.json').read_text())['slots_checked']==16000,
            'Actual task scheduler not verified')
    require(json.loads((AUDIT/'old_frames_acceptance.json').read_text())['retained_episodes']==9592,
            'Inherited frame data not accepted')
    require(json.loads((AUDIT/'report_acceptance.json').read_text())['passed'], 'Report acceptance failed')
    added=['scripts/rl/run_ec_remaining.py','scripts/rl/test_ec_remaining.py',
           'scripts/analysis/ec_remaining_report.py','src/mcvla/rl/ec_remaining.py',
           'docs/claude_notes_20261210.md','docs/ec_remaining_plan_review_20261210.md',
           'docs/ec_remaining_launch_20261210.md',
           'scripts/analysis/paper_metrics_phase2.py','scripts/eval/run_ec_all_extension.py']
    added += [str((AUDIT/name).relative_to(ROOT)) for name in
        ('plan.json','paired_schedule.json','source_model_metadata.json','original_ec0_infra_groups.jsonl',
         'reused_initial_diagnostic.json','train_remaining.sh','config_check.sh','cpu_tests.json',
         'config_acceptance.json','schedule_acceptance.json','old_frames_acceptance.json','report_acceptance.json')]
    added += [str((AUDIT/f'{name}_resolved_config.json').relative_to(ROOT)) for name in jobs()]
    added += [str((AUDIT/f'ec_health/consolidation{k}.json').relative_to(ROOT)) for k in range(1,7)]
    files=dict(original['files']);files.update({name:sha(ROOT/name) for name in added})
    write(AUDIT/'launch_acceptance.json',dict(accepted=True,utc=core.now(),files=files,
         CPU_only=True,new_GPU_smoke_episodes=0,ecL_new_training_slots=6400,eor_training_slots=9600,
         total_new_training_slots=16000,planned_diagnostic_slots=960,wall_time_limit=None,
         scope='ecL + dev/All then eor + dev; no other benchmarks',original_files_verified=len(original['files'])))
    core.snapshot(phase='prepared');core.event('ecL_eor_queue_accepted',ecL_new_updates=100,eor_updates=150,
         ecL_diagnostic_slots=512,eor_diagnostic_slots=448,rollout_seed_override=False,wall_time_limit=None)


def train(name):
    job=jobs()[name]
    require(not (RUNS/name).exists(), 'Training output exists; automatic replay forbidden: '+name)
    core.snapshot(arm='eor' if name=='eor' else 'ecL',segment_base_round=job['offset'],current_stage=job['stage'])
    core.run('train_'+name,training_command(name),env=training_env(name),gpu=True,
             training_log=RUNS/name/'train.log' if job['updates'] else None)
    if not job['updates']:
        rows=list(map(json.loads,(RUNS/name/'episodes.jsonl').read_text().splitlines()))
        require(len(rows)==64 and all(r['split']=='val' for r in rows), 'Wrong final diagnostic budget')
        final=json.loads((AUDIT/'ec_health/consolidation10.json').read_text())
        require(final['consecutive_large_drops']<2,'Final EC SFT health stop')
        core.event('ecL_final_health_accepted',comparison=final)
        return []
    require(int((RUNS/name/'ckpt/latest_checkpointed_iteration.txt').read_text())==job['updates'], 'Incomplete checkpoint')
    allrows=list(map(json.loads,(RUNS/name/'episodes.jsonl').read_text().splitlines()))
    rows=[r for r in allrows if r['split']=='train']; val=[r for r in allrows if r['split']=='val']
    expected={(r['round'],r['env_id']):(r['task'],r['seed']) for r in schedule()
              if job['offset']<=r['round']<job['offset']+job['updates']}
    groups=core.group_exclusions('eor' if name=='eor' else 'ecL')
    retained,_=validation.validate_rows(rows,expected,groups,0)
    require(len(val)==64*(job['updates']//25+int(job['initial_validation'])), 'Diagnostic budget changed')
    records=list(map(json.loads,(AUDIT/f'{name}_updates.jsonl').read_text().splitlines()))
    require([r['local_step'] for r in records]==list(range(1,job['updates']+1)), 'Boundary audit incomplete')
    require(json.loads((AUDIT/f'{name}_runtime_acceptance.json').read_text())['accepted'], 'Runtime gate not passed')
    if name!='eor':
        health=json.loads((AUDIT/f'ec_health/stage{job["stage"]}_first5.json').read_text())
        require(health['complete'] and health['entropy_mean']>=.30, 'Segment health guard failed')
    else:
        require(len(list((AUDIT/'eor_resets').glob('after*_rank*.json')))==40,'Expected five resets on eight ranks')
        for after in job['reset_after_updates']:
            for rank in range(8):
                receipt=json.loads((AUDIT/f'eor_resets/after{after}_rank{rank}.json').read_text())
                require(receipt['state_entries_after']==0 and receipt['weights_unchanged'] and receipt['rng_unchanged'],
                        'Optimizer-only reset audit failed')
    receipt=dict(accepted=True,experiment=name,updates=job['updates'],offset=job['offset'],
                 training_slots=len(rows),retained_training_slots=len(retained),diagnostic_slots=len(val),
                 train_sequence=0,task_seed_mismatches=0,cumulative_excluded_groups=len(groups))
    write(AUDIT/f'{name}_train_acceptance.json',receipt);core.event('training_accepted',**receipt)
    core.run('diagnostics_'+name,[PYTHON,'scripts/rl/ec_training_diagnostics.py','--experiment',name,
             '--offset',str(job['offset']),'--expected-steps',str(job['updates']),'--out-dir',AUDIT/'diagnostics'])
    return rows


def consolidate(stage,base):
    data=ROOT/f'outputs/sft/ecL_s{stage}_data.jsonl'; output=ROOT/f'outputs/sft/ecL_s{stage}'
    core.run(f'build_ecL_s{stage}',[PYTHON,'scripts/sft/build_rft_data.py','--frames',OLD_FRAMES,FRAMES,
        '--out',data,'--max-per-task','600','--seed','0','--newest-first','--train-only','--plain-only','--strict',
        '--through-round',str(stage*25-1),'--excluded-groups',AUDIT/'ecL_infra_groups.jsonl'])
    rows=list(map(json.loads,data.read_text().splitlines()))
    pool=set(json.loads((ROOT/'configs/ec_train_pool_tasks.json').read_text()))
    require(rows and max(Counter(r['task'] for r in rows).values())<=600,'Invalid SFT cap')
    require(set(r['task'] for r in rows)<=pool and all(r['train_seq']==0 and not r['hinted'] for r in rows),
            'Wrong consolidation task/sequence/split')
    require(all(0<=r['round']<=stage*25-1 for r in rows),'Future SFT round')
    provenance=Counter('original' if r['round']<150 else 'continuation' for r in rows)
    write(AUDIT/f'ecL_s{stage}_provenance.json',dict(samples=len(rows),source_rows=dict(provenance),
          frames=[str(OLD_FRAMES),str(FRAMES)],max_round=stage*25-1,
          selection='both roots offered to the unchanged cumulative newest-first builder'))
    core.run(f'check_ecL_s{stage}_data',[PYTHON,'scripts/sft/check_ec_data.py','--data',data,'--model',base,
        '--out',AUDIT/f'ecL_s{stage}_data_check.json','--excluded-groups',AUDIT/'ecL_infra_groups.jsonl'])
    core.run(f'sft_ecL_s{stage}',['bash','scripts/sft/run_rft.sh',data,output,'--lr','3e-6','--epochs','1',
        '--per-device-bs','4','--grad-accum','2','--max-len','1536','--seed','0'],
        env={'GROW_MODEL_OVERRIDE':str(base),'NGPU':'8'},gpu=True)
    core.model_ready(output)
    args=json.loads((output/'rft_args.json').read_text());report=json.loads((output/'sft_report.json').read_text())
    for key,value in dict(lr=3e-6,epochs=1.0,per_device_bs=4,grad_accum=2,max_len=1536,seed=0,history=False,max_steps=-1).items():
        require(args.get(key)==value, 'Unexpected SFT setting '+key)
    require(Path(args['model']).resolve()==Path(base).resolve(),'Wrong SFT initial weights')
    require(report['samples']==len(rows) and report['truncated_samples']==0 and report['effective_batch_size']==64,
            'SFT sample loss, truncation or wrong batch')
    core.event('consolidation_accepted',stage=stage,samples=len(rows),model=str(output),
               provenance=dict(provenance),measured_train_GPU_hours=report['train_gpu_hours'])
    return output


def evaluate(name,model):
    core.evaluate(name,model)
    paired=0
    for tag,chunks in [('atlas',15),('r4probe2',8),('etr',15)]:
        for chunk in range(chunks):
            old={(r['task'],r['seed']):r for r in map(json.loads,
                (RUNS/f'eval_r2_grow_s0_{tag}_e4_c{chunk}/episodes.jsonl').read_text().splitlines()) if r['split']=='val'}
            for row in map(json.loads,(RUNS/f'eval_r2_grow_s0_{tag}_{name}_c{chunk}/episodes.jsonl').read_text().splitlines()):
                if row['split']!='val':continue
                reference=old[row['task'],row['seed']]
                if row.get('eval_invalid') or reference.get('eval_invalid'):continue
                require(row['task_config_sha256']==reference['task_config_sha256'],'Evaluation configuration mismatch')
                paired+=1
    write(AUDIT/f'{name}_development_pairing.json',dict(valid_paired_configurations=paired,mismatches=0))


def analyze(include_eor):
    names=['e4','ec0','ec1','e4b','ebf','e4c','e4L','ecL']+(['eor'] if include_eor else [])
    phase='final' if include_eor else 'ecL'
    output=AUDIT/phase
    output.mkdir(exist_ok=True)
    pairs=[('ecL','ec0'),('ecL','e4L')]+([('eor','e4'),('ec0','eor')] if include_eor else [])
    for arm,ref in pairs:
        core.run(f'{phase}_{arm}_vs_{ref}',[PYTHON,'scripts/rl/analyze_clean.py','--name',arm,'--ref',ref,
                 '--invalid-models',*names,'--out',output/f'{arm}_vs_{ref}.json'])
    core.run(phase+'_paper_metrics',[PYTHON,'scripts/analysis/paper_metrics_phase2.py','--models',*names,
             '--reference','e4','--out',output/'paper_metrics.json'])
    core.run(phase+'_report',[core.PLOT_PYTHON,'scripts/analysis/ec_remaining_report.py','--audit',AUDIT,
             '--phase',phase])


def run():
    locks=[]
    for path in (AUDIT/'pipeline.lock', PHASE1/'pipeline.lock', PREVIOUS/'pipeline.lock'):
        lock=path.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
    core.check_frozen();check_source_models();core.guard_disk()
    require(not (AUDIT/'STOP_REQUESTED.json').exists(),'Queue stop marker exists')
    write(AUDIT/'process.json',dict(pid=os.getpid(),utc=core.now(),
          proc_start_ticks=Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()[19]))
    def stop(signum,frame):
        raise RuntimeError(f'Queue received signal {signum}; no automatic restart')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        core.event('ecL_eor_queue_started',pid=os.getpid(),plan=str(AUDIT/'plan.json'))
        all_new=[]
        for stage in range(7,11):
            name=f'ecLs{stage}';job=jobs()[name]
            all_new.extend(train(name))
            core.accept_frames(stage*25,all_new)
            base=core.merge(name,25,Path(job['model']))
            consolidate(stage,base)
        require(len(all_new)==6400,'Wrong ecL total interaction budget')
        train('ecLv10')
        model=ROOT/'outputs/sft/ecL_s10'
        evaluate('ecL',model);analyze(False)
        core.run('prepare_ecL_All',[PYTHON,'scripts/eval/run_ec_all_extension.py','--model','ecL','--prepare'])
        core.run('eval_ecL_All',[PYTHON,'scripts/eval/run_ec_all_extension.py','--model','ecL','--run'],gpu=True)
        require(json.loads((ROOT/'outputs/eval/ec_phase2_all/extensions/ecL/complete.json').read_text())['episodes']==2394,
                'ecL All coverage incomplete')
        write(AUDIT/'ecL_complete.json',dict(utc=core.now(),updates=250,new_training_slots=6400,
              new_diagnostic_slots=512,development_slots=2392,All_slots=2394,model=str(model),
              report=str(AUDIT/'ecL/report.md')))
        core.event('ecL_complete_starting_eor',report=str(AUDIT/'ecL/report.md'))
        train('eor')
        model=core.merge('eor',150,GROW)
        evaluate('eor',model);analyze(True)
        result=dict(phase='ecL_eor_complete',utc=core.now(),ecL_update=250,eor_update=150,
                    new_training_slots=16000,diagnostic_slots=960,report=str(AUDIT/'final/report.md'),
                    next='Other benchmarks not started by this queue')
        write(AUDIT/'complete.json',result);core.snapshot(**result);core.event('ecL_eor_complete',result=result)
    except BaseException as exc:
        write(AUDIT/'STOP_REQUESTED.json',dict(utc=core.now(),error=repr(exc),next='Inspect; no replay or automatic restart'))
        core.snapshot(phase='stopped',error=repr(exc));core.event('ecL_eor_STOP',error=repr(exc))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    for name in ('preflight','check-config','accept','run'):mode.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if args.preflight:preflight()
    elif args.check_config:config_checks()
    elif args.accept:accept()
    else:run()
