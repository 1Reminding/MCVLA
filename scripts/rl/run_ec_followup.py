"""Updated phase-2 steps 1 -> 2: wait for ec1 All, then e4b/e4bF and evaluations.

Uses frozen training, environment, SFT, and evaluation implementations. The
continuous e4b optimizer is never reset at the diagnostic 25-update boundaries.
No retries of failed training, repeated scheduled interactions, or ablations.
"""
from __future__ import annotations
import argparse
from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time

import run_ec_pipeline as core
import run_ec1_pipeline as replicate
from ec_training_diagnostics import parse_log

ROOT,RUNS,PYTHON,GROW=core.ROOT,core.RUNS,core.PYTHON,core.GROW
AUDIT=RUNS/'_launch/ec_followup_20261207'
FRAMES=RUNS/'e4b_frames'
EC1=RUNS/'_launch/ec1_audit'
NOTES=ROOT/'docs/claude_notes_20261207.md'
ALL=ROOT/'outputs/eval/ec_phase2_all/extensions/ec1'
core.AUDIT,core.FRAMES=AUDIT,FRAMES
core.STATE={'phase':'starting','completed':[],'children':[],'plan':'Claude 2026-12-07 steps1-2'}
require,write,sha=core.require,core.write_json,core.sha
_original_progress=core.progress


def training_env():
    return dict(GROW_MODEL_OVERRIDE=str(GROW),MCVLA_TRAJ_NORM='1',MCVLA_TRAIN_SEQ='1',
        TASK_PATH_OVERRIDE=str(ROOT/'configs/ec_train_pool_tasks.json'),MCVLA_MAX_ATTEMPTS='1',
        MCVLA_INFRA_GROUP_LOG=str(AUDIT/'e4b_infra_groups.jsonl'),MCVLA_DUMP_DIR_OVERRIDE=str(FRAMES),
        MCVLA_DUMP_MOD='1',MCVLA_DUMP_TRAIN_ONLY='1',MCVLA_EC_HEALTH_STAGE='',
        MCVLA_EC_HEALTH_DIR='',MCVLA_EC_HEALTH_PREVIOUS_EPISODES='')


def expected():
    return {(r['round'],r['env_id']):(r['task'],r['seed'])
            for r in json.loads((AUDIT/'paired_schedule.json').read_text())}


def prepare():
    require(not (AUDIT/'launch_acceptance.json').exists(),'Followup already prepared')
    require((ALL/'acceptance.json').exists(),'ec1 All must be prepared first')
    require(json.loads((EC1/'continuation_gate.json').read_text())['continue'],'ec1 gate failed')
    source=json.loads((EC1/'launch_acceptance.json').read_text())
    for name,digest in source['files'].items():require(sha(ROOT/name)==digest,f'Frozen source changed: {name}')
    for path in [RUNS/'e4b',FRAMES,ROOT/'outputs/sft/e4bF',ROOT/'outputs/sft/e4bF_data.jsonl',RUNS/'e4bfv']:
        require(not path.exists(),f'Existing output must be preserved: {path}')
    require(not list(RUNS.glob('eval_*_e4b_c*')) and not list(RUNS.glob('eval_*_e4bF_c*')),'Existing development evaluation')
    pool=json.loads((ROOT/'configs/ec_train_pool_tasks.json').read_text())
    require(len(pool)==752 and len(set(pool))==506,'Changed task pool')
    core.model_ready(GROW);core.guard_disk()
    AUDIT.mkdir(parents=True,exist_ok=True)
    schedule=replicate.schedule(1)
    require(schedule==json.loads((EC1/'paired_schedule.json').read_text()),'Sequence1 schedule changed')
    write(AUDIT/'paired_schedule.json',schedule)
    # Replay the real continuous scheduler, using zero Minecraft or policy calls.
    os.environ['MCVLA_TRAIN_SEQ']='1'
    sys.path[:0]=[str(ROOT/'src'),str(ROOT/'third_party/GROW'),str(ROOT/'third_party/GROW/third_party/OpenHA')]
    from mcvla.rl.grow_env import GrowMultiProcessEnv,TRAIN_SEQ
    require(TRAIN_SEQ==1,'Wrong imported sequence')
    env=object.__new__(GrowMultiProcessEnv)
    env.env_num=8;env.group_n=8;env.is_train=True;env.sched=None
    env.env_round={};env.env_seed={};env.max_steps=600
    env.tasks=list(pool);random.Random(1).shuffle(env.tasks)
    env._call=lambda env_id,name,kw,**unused:kw
    observed={}
    for r in range(150):
        env._round=r
        for eid in range(64):
            kw=env.reset_single(eid);observed[(r,eid)]=(kw['task_name'],kw['seed'])
    require(observed==expected(),'Continuous e4b scheduler differs from ec1')
    tests=replicate.self_test()
    for name in ('scripts/rl/launch_clean.sh','scripts/rl/train_grow.sh','scripts/rl/eval_clean.sh','scripts/sft/run_rft.sh'):
        require(b'\r' not in (ROOT/name).read_bytes(),f'CRLF script: {name}')
        subprocess.run(['bash','-n',str(ROOT/name)],check=True)
    receipt=dict(accepted=True,cpu_only=True,actual_scheduler_slots=9600,schedule_mismatches=0,
        inherited_training_validation_fault_tests=tests,continuous_training_updates=150,
        optimizer_resets_within_e4b=0,training_sequence=1,new_smoke_episodes=0)
    write(AUDIT/'cpu_acceptance.json',receipt)
    plan=dict(source_notes=str(NOTES),source_notes_sha256=sha(NOTES),
        execution_order=['wait ec1 All acceptance and report','e4b continuous RL150',
                         'e4bF terminal SFT','e4bF diagnostic64','e4b development',
                         'e4bF development','paired two-sequence analysis','e4b official All'],
        starting_model=str(GROW),training_updates=150,training_slots=9600,training_sequence=1,
        paired_with='ec1',rl_lr=2e-6,training_diagnostic_slots=448,post_sft_diagnostic_slots=64,
        frames=str(FRAMES),additional_training_interactions=0,
        sft=dict(max_rows_per_task=600,newest_first=True,valid_successful_train_only=True,
                 learning_rate=3e-6,epochs=1,batch_size=64,max_len=1536,seed=0),
        development_episodes_each=2392,development_scored_slots_each=2200,e4b_All_episodes=2394,
        optimizer='same single continuous run as e4; never reset within150 updates',
        health='Existing environment exclusion limits; first-five entropy by25-update window monitored outside trainer; one final64-slot post-SFT diagnostic',
        after_this_queue=['e4c/e4L full-state continuation','ecL250 and evaluations','Mini/Bench/perturbed All','e4r'],
        mechanism_ablations='Remain deferred to the separate Claude decision')
    write(AUDIT/'plan.json',plan)
    (AUDIT/'e4b_infra_groups.jsonl').touch(exist_ok=False)
    files=dict(source['files'])
    for path in [Path(__file__).resolve(),ROOT/'scripts/analysis/analyze_ec_replicates.py',
                 ROOT/'scripts/eval/run_ec_all_extension.py',NOTES,AUDIT/'plan.json',
                 AUDIT/'paired_schedule.json',AUDIT/'cpu_acceptance.json']:
        files[str(path.relative_to(ROOT))]=sha(path)
    write(AUDIT/'launch_acceptance.json',dict(accepted=True,utc=core.now(),files=files,
        user_authorized=True,scope='Updated Claude plan: ec1 All followed by e4b/e4bF and prescribed evaluations',
        source_ec1_receipt_sha256=sha(EC1/'launch_acceptance.json'),frozen_original_files=len(source['files'])))
    core.snapshot(phase='prepared',training_slots=9600)
    core.event('followup_prepared',schedule_slots=9600,train_sequence=1,continuous_optimizer=True,new_smoke_episodes=0)


def monitored_progress():
    _original_progress()
    if core.STATE.get('phase')!='train_e4b':return
    path=RUNS/'e4b/train.log'
    if not path.exists():return
    # Ignore a partially flushed tail; all completed lines are checked next poll.
    with path.open('rb') as stream:
        stream.seek(0,2)
        if not stream.tell():return
        stream.seek(-1,2)
        if stream.read(1)!=b'\n':return
    rows,_=parse_log(path,'e4b',expected_steps=150,allow_partial=True)
    for start in range(0,150,25):
        selected=[r for r in rows if start<r['local_step']<=start+5]
        dest=AUDIT/f'health/window{start//25+1}_first5.json'
        if len(selected)==5 and not dest.exists():
            entropy=sum(r['entropy_token_mean'] for r in selected)/5
            report=dict(updates=[r['local_step'] for r in selected],entropy_mean=entropy,
                        train_success_mean=sum(r['train_success_rate'] for r in selected)/5,
                        optimizer_reset=False,utc=core.now())
            write(dest,report);core.event('e4b_first5_health',**{k:v for k,v in report.items() if k!='utc'})
            require(entropy>=.30,'e4b five-update mean entropy below0.30')
        if len(rows)>=start+25:
            dest=AUDIT/f'health/window{start//25+1}_complete.json'
            if not dest.exists():
                selected=[r for r in rows if start<r['local_step']<=start+25]
                report=dict(through_update=start+25,train_success_mean=sum(r['train_success_rate'] for r in selected)/25,
                            entropy_mean=sum(r['entropy_token_mean'] for r in selected)/25)
                write(dest,report);core.event('e4b_25update_report',**report)


core.progress=monitored_progress


def wait_ec1_all():
    core.check_frozen()
    while not (ALL/'complete.json').exists():
        require(not (ALL/'STOP_REQUESTED.json').exists(),'ec1 All stopped; no e4b launch')
        record=json.loads((ALL/'process.json').read_text())
        stat=Path(f"/proc/{record['pid']}/stat")
        require(stat.exists() and stat.read_text().rsplit(')',1)[1].split()[19]==record['proc_start_ticks'],
                'ec1 All controller exited without completion')
        state=json.loads((ALL/'status.json').read_text())
        core.snapshot(phase='waiting_ec1_All',ec1_All_completed=state.get('completed',0),ec1_All_scheduled=2394)
        core.guard_disk();time.sleep(30)
    receipt=json.loads((ALL/'complete.json').read_text())
    require(receipt['phase']=='All_extension_complete' and receipt['episodes']==2394,'Bad ec1 All completion')
    require((ALL/'table.md').is_file() and (ALL/'analysis.json').is_file(),'ec1 All not reported')
    require(json.loads((ALL/'first_batch_acceptance.json').read_text())['accepted'],'ec1 first-batch gate absent')
    report=json.loads((ALL/'analysis.json').read_text())
    core.event('ec1_All_reported_starting_e4b',ec1_macro_ASR=report['models']['ec1']['all']['macro_ASR'],
               two_EC_run_macro_ASR=report['two_training_runs']['EC']['macro_ASR'],report=str(ALL/'table.md'))


def accept_training():
    folder=RUNS/'e4b'
    require(int((folder/'ckpt/latest_checkpointed_iteration.txt').read_text())==150,'e4b did not reach150')
    allrows=[json.loads(line) for line in (folder/'episodes.jsonl').read_text().splitlines()]
    rows=[r for r in allrows if r['split']=='train'];val=[r for r in allrows if r['split']=='val']
    require(len(val)==448,'Continuous e4b diagnostic budget changed')
    groups=core.group_exclusions('e4b')
    retained,_=replicate.validate_rows(rows,expected(),groups,1)
    ec1rows={}
    for k in range(1,7):
        for row in map(json.loads,(RUNS/f'ec1s{k}/episodes.jsonl').read_text().splitlines()):
            if row['split']=='train':ec1rows[(row['round'],row['env_id'])]=row
    paired=[(r,ec1rows[(r['round'],r['env_id'])]) for r in rows]
    valid_pairs=[(a,b) for a,b in paired if a.get('task_config_sha256') and b.get('task_config_sha256')]
    require(all(a['task_config_sha256']==b['task_config_sha256'] for a,b in valid_pairs),'e4b/ec1 initial configurations differ')
    report=dict(training_slots=len(rows),retained_training_slots=len(retained),excluded_groups=len(groups),
        train_sequence=1,paired_configurations=len(valid_pairs),schedule_mismatches=0,
        observed_state_mismatches=sum(a['initial_state_sha256']!=b['initial_state_sha256'] for a,b in valid_pairs),
        training_success_rate=sum(r['won'] for r in retained)/len(retained),diagnostic_validation_slots=len(val))
    write(AUDIT/'e4b_train_acceptance.json',report);core.event('e4b_training_accepted',**report)
    core.run('diagnostics_e4b',[PYTHON,'scripts/rl/ec_training_diagnostics.py','--experiment','e4b',
        '--expected-steps','150','--out-dir',AUDIT/'diagnostics'])
    core.accept_frames(150,rows)
    return rows


def consolidate_once(base):
    data=ROOT/'outputs/sft/e4bF_data.jsonl';output=ROOT/'outputs/sft/e4bF'
    core.run('build_e4bF',[PYTHON,'scripts/sft/build_rft_data.py','--frames',FRAMES,'--out',data,
        '--max-per-task','600','--seed','0','--newest-first','--train-only','--plain-only','--strict',
        '--through-round','149','--excluded-groups',AUDIT/'e4b_infra_groups.jsonl'])
    rows=[json.loads(line) for line in data.read_text().splitlines()]
    require(rows and max(Counter(r['task'] for r in rows).values())<=600,'Invalid e4bF data cap')
    require(all(not r.get('hinted') for r in rows),'Hinted e4bF data')
    core.run('check_e4bF_data',[PYTHON,'scripts/sft/check_ec_data.py','--data',data,'--model',base,
        '--out',AUDIT/'e4bF_data_check.json','--excluded-groups',AUDIT/'e4b_infra_groups.jsonl'])
    core.run('sft_e4bF',['bash','scripts/sft/run_rft.sh',data,output,'--lr','3e-6','--epochs','1',
        '--per-device-bs','4','--grad-accum','2','--max-len','1536','--seed','0'],
        env={'GROW_MODEL_OVERRIDE':str(base),'NGPU':'8'},gpu=True)
    core.model_ready(output)
    args=json.loads((output/'rft_args.json').read_text());report=json.loads((output/'sft_report.json').read_text())
    for key,value in dict(lr=3e-6,epochs=1.0,per_device_bs=4,grad_accum=2,max_len=1536,seed=0,history=False,max_steps=-1).items():
        require(args.get(key)==value,f'Unexpected SFT setting {key}')
    require(Path(args['model']).resolve()==base.resolve(),'Wrong e4bF starting checkpoint')
    require(report['samples']==len(rows) and report['truncated_samples']==0 and report['effective_batch_size']==64,'SFT sample or length mismatch')
    core.event('e4bF_consolidation_accepted',samples=len(rows),covered_tasks=len({r['task'] for r in rows}),
        truncated_samples=0,model=str(output),measured_train_GPU_hours=report['train_gpu_hours'])
    return output


def post_sft_diagnostic(model):
    env={**training_env(),'GROW_MODEL_OVERRIDE':str(model),'MCVLA_DUMP_DIR_OVERRIDE':'',
        'MCVLA_EC_HEALTH_STAGE':'2','MCVLA_EC_HEALTH_DIR':str(AUDIT/'health'),
        'MCVLA_EC_HEALTH_PREVIOUS_EPISODES':str(RUNS/'e4b/episodes.jsonl'),
        'VAL_BEFORE':'True','VAL_TASK_PATH':str(ROOT/'configs/clean_val_tasks.json'),'VAL_REPEAT':'2',
        'TASK_PATH':str(ROOT/'configs/ec_train_pool_tasks.json'),'N_TASKS':'8','GROUP_N':'8',
        'N_GPUS':'8','EPOCHS':'1','SAVE_FREQ':'-1','TEST_FREQ':'-1','PPO_MINI':'256',
        'MAX_UPDATE_ROWS':'4096','LR':'2e-6','ENFORCE_EAGER':'False',
        'MCVLA_PLASMA_DIR':'/tmp/mcvla_plasma/e4bfv','MCVLA_OBJ_STORE_GB':'64'}
    core.run('health_e4bF',['bash','scripts/rl/train_grow.sh','e4bfv','grow','+trainer.val_only=True'],env=env,gpu=True)
    rows=list(map(json.loads,(RUNS/'e4bfv/episodes.jsonl').read_text().splitlines()))
    require(len(rows)==64 and all(r['split']=='val' for r in rows),'Post-SFT diagnostic exceeded64 val-only slots')
    core.event('e4bF_diagnostic_report',comparison=json.loads((AUDIT/'health/consolidation1.json').read_text()))


def paired_evaluation(name,model):
    core.evaluate(name,model)
    checked=0
    for tag,chunks in [('atlas',15),('r4probe2',8),('etr',15)]:
        for chunk in range(chunks):
            before={}
            for r in map(json.loads,(RUNS/f'eval_r2_grow_s0_{tag}_e4_c{chunk}/episodes.jsonl').read_text().splitlines()):
                if r['split']=='val':before[(r['task'],r['seed'])]=r
            path=RUNS/f'eval_r2_grow_s0_{tag}_{name}_c{chunk}/episodes.jsonl'
            for row in map(json.loads,path.read_text().splitlines()):
                if row['split']!='val':continue
                old=before[(row['task'],row['seed'])]
                if not row.get('eval_invalid') and not old.get('eval_invalid'):
                    require(row['task_config_sha256']==old['task_config_sha256'],f'{name} development initialization mismatch')
                    checked+=1
    core.event('development_pairing_accepted',model=name,valid_config_pairs=checked)


def analyses():
    for method,base in [('ec1','e4b'),('ec1','e4bF'),('e4bF','e4b')]:
        core.run(f'analyze_{method}_vs_{base}',[PYTHON,'scripts/rl/analyze_clean.py','--name',method,
            '--ref',base,'--invalid-models','e4','ec0','ec1','e4b','e4bF',
            '--out',AUDIT/f'{method}_vs_{base}.json'])
    core.run('paired_two_sequence',[PYTHON,'scripts/analysis/analyze_ec_replicates.py',
        '--arm','ec0','ec1','--base','e4','e4b','--out',AUDIT/'paired_two_sequence.json'])
    core.run('paper_metrics',[PYTHON,'scripts/analysis/paper_metrics_phase2.py',
        '--models','e4','ec0','ec1','e4b','e4bF','--reference','e4','--out',AUDIT/'paper_metrics.json'])
    gate=json.loads((AUDIT/'paired_two_sequence.json').read_text())['replication_gate']
    core.event('two_sequence_and_terminal_SFT_report',replication_gate=gate,
        ec1_vs_e4bF=str(AUDIT/'ec1_vs_e4bF.json'),metrics=str(AUDIT/'paper_metrics.json'))


def stop_own_children():
    for child in core.STATE['children']:
        path=Path(f"/proc/{child['pid']}/stat")
        try:
            if path.read_text().rsplit(')',1)[1].split()[19]==child['proc_start_ticks']:
                os.killpg(child['pid'],signal.SIGTERM)
        except OSError:pass


def run():
    core.check_frozen()
    require(not (AUDIT/'process.json').exists(),'Followup was already attempted; no automatic replay')
    with (AUDIT/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(AUDIT/'process.json',dict(pid=os.getpid(),utc=core.now(),
            proc_start_ticks=Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()[19]))
        def stop(signum,frame):raise SystemExit(128+signum)
        signal.signal(signal.SIGTERM,stop)
        try:
            wait_ec1_all()
            core.run('train_e4b',['bash','scripts/rl/launch_clean.sh','e4b','base','150','2e-6'],
                env=training_env(),gpu=True,training_log=RUNS/'e4b/train.log')
            accept_training()
            base=core.merge('e4b',150,GROW)
            final=consolidate_once(base)
            post_sft_diagnostic(final)
            paired_evaluation('e4b',base);paired_evaluation('e4bF',final)
            analyses()
            core.run('prepare_e4b_All',[PYTHON,'scripts/eval/run_ec_all_extension.py','--prepare','--model','e4b'])
            core.run('run_e4b_All',[PYTHON,'scripts/eval/run_ec_all_extension.py','--run','--model','e4b'],gpu=True)
            receipt=dict(phase='updated_step2_complete',utc=core.now(),e4b=str(base),e4bF=str(final),
                development_metrics=str(AUDIT/'paper_metrics.json'),
                All_report=str(ROOT/'outputs/eval/ec_phase2_all/extensions/e4b/table.md'),
                next_planned_stage='e4c/e4L full-state continuation with207.1988 GPU-hour checkpoint and250-update endpoint')
            write(AUDIT/'complete.json',receipt);core.snapshot(**receipt);core.event('updated_step2_complete',report=receipt)
        except BaseException as exc:
            stop_own_children()
            write(AUDIT/'STOP_REQUESTED.json',dict(utc=core.now(),error=repr(exc),state=core.STATE))
            core.snapshot(phase='stopped_on_failure',error=repr(exc))
            core.event('followup_failed',error=repr(exc))
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true');mode.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.prepare:prepare()
    else:run()
