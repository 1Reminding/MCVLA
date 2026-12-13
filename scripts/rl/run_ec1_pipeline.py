"""Run the authorized EC replicate, reusing the frozen phase-1 training code.

--prepare performs CPU-only acceptance and freezes a separate launch receipt.
--run executes ec1's six RL25/SFT stages, its development evaluation, and the
predeclared +3pp continuation gate. It never starts another research arm.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

import run_ec_pipeline as core

ROOT, RUNS, PYTHON, GROW = core.ROOT, core.RUNS, core.PYTHON, core.GROW
PHASE1 = RUNS / '_launch/ec_audit'
AUDIT = RUNS / '_launch/ec1_audit'
FRAMES = RUNS / 'ec1_frames'
PLAN = ROOT / 'configs/ec1_plan.json'
# Only the imported orchestration utilities' destinations are changed. The
# source file, loss, environment, sampler, health guards and SFT are unchanged.
core.AUDIT, core.FRAMES = AUDIT, FRAMES
core.STATE = {'phase': 'starting', 'arm': 'ec1', 'train_sequence': 1,
              'completed': [], 'children': [], 'completed_global_updates': 0}
require, save, sha = core.require, core.write_json, core.sha


def schedule(sequence=1):
    tasks = json.loads((ROOT/'configs/ec_train_pool_tasks.json').read_text())
    random.Random(sequence).shuffle(tasks)
    return [dict(round=r, env_id=e, task=tasks[(8*r+e//8) % len(tasks)],
                 seed=100003*r+e//8+1000003*sequence)
            for r in range(150) for e in range(64)]


def expected(offset, iterations):
    return {(r['round'], r['env_id']): (r['task'], r['seed'])
            for r in json.loads((AUDIT/'paired_schedule.json').read_text())
            if offset <= r['round'] < offset+iterations}


def common_env():
    return dict(GROW_MODEL_OVERRIDE=str(GROW), MCVLA_TRAJ_NORM='1',
                MCVLA_TRAIN_SEQ='1', TASK_PATH_OVERRIDE=str(ROOT/'configs/ec_train_pool_tasks.json'),
                MCVLA_MAX_ATTEMPTS='1', MCVLA_STRICT_EPISODE_BUDGET='1',
                MCVLA_INFRA_GROUP_LOG=str(AUDIT/'ec1_infra_groups.jsonl'),
                CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7')


def segment_env(stage, base):
    offset = 25*(stage-1)
    return {**common_env(), 'VAL_BEFORE_OVERRIDE': 'True',
            'GROW_MODEL_OVERRIDE': str(base), 'MCVLA_START_ROUND': str(offset),
            'MCVLA_SEGMENT_BASE_ROUND': str(offset), 'MCVLA_DUMP_DIR_OVERRIDE': str(FRAMES),
            'MCVLA_DUMP_MOD': '1', 'MCVLA_DUMP_TRAIN_ONLY': '1',
            'MCVLA_EC_HEALTH_STAGE': str(stage), 'MCVLA_EC_HEALTH_DIR': str(AUDIT/'ec_health'),
            'MCVLA_EC_HEALTH_PREVIOUS_EPISODES': str(RUNS/f'ec1s{stage-1}/episodes.jsonl') if stage>1 else ''}


def validate_rows(rows, wanted, excluded, sequence):
    require(len(rows) == len(wanted), 'Wrong number of raw training episodes')
    actual, retained = {}, []
    for r in rows:
        key = (int(r['round']), int(r['env_id']))
        require(key not in actual, f'Repeated interaction: {key}')
        group_excluded = (key[0], key[1]//8) in excluded
        require(bool(r.get('excluded_from_update')) == group_excluded, f'Partial exclusion: {key}')
        require(r.get('train_seq') == sequence, f'Wrong training sequence: {key}')
        require(not r.get('hinted'), f'Unexpected hint: {key}')
        require(0 <= int(r['steps']) <= 600 and int(r['turns']) >= 0, f'Invalid length: {key}')
        if r.get('infra_error'):
            require(group_excluded and not r['won'] and r['terminal_reason']=='infra_error'
                    and r.get('error_reason'), f'Invalid infrastructure outcome: {key}')
        else:
            require(core.valid_terminal(r), f'Invalid terminal metadata: {key}')
            require(r.get('paired_init') is True and r.get('effective_reset_seed') == r['seed']
                    and r.get('callback_rng_seed') == r['seed'], f'Invalid initialization seed: {key}')
            require(len(r.get('task_config_sha256',''))==64 and len(r.get('initial_state_sha256',''))==64,
                    f'Missing initialization hash: {key}')
        actual[key] = (r['task'], r['seed'])
        if not group_excluded:
            retained.append(r)
    require(actual == wanted, 'Task/seed schedule mismatch')
    local_groups = {k for k in excluded if any(r == k[0] for r,e in wanted)}
    require(len(rows)-len(retained) == 8*len(local_groups), 'Wrong excluded episode count')
    require(retained, 'No valid training episodes')
    return retained, local_groups


def self_test():
    source = [r for r in map(json.loads,(RUNS/'ec0s1/episodes.jsonl').read_text().splitlines()) if r['split']=='train']
    original = {(r['round'],r['env_id']):(r['task'],r['seed']) for r in schedule(0) if r['round']<25}
    groups = {(r['round'],r['group_id']) for r in map(json.loads,(PHASE1/'ec0_infra_groups.jsonl').read_text().splitlines())}
    retained,_ = validate_rows(source, original, groups, 0)
    require(len(retained)==1592, 'Original phase-1 fixture changed')
    cases = {}
    bad = copy.deepcopy(source); bad[0]['seed'] += 1; cases['wrong_seed']=bad
    bad = copy.deepcopy(source); bad[0]['task']='mine_block:not_a_task'; cases['wrong_task']=bad
    bad = copy.deepcopy(source); bad[0]['train_seq']=1; cases['wrong_sequence']=bad
    cases['duplicate_and_missing_slot'] = [source[0],*source[:-1]]
    cases['short_budget'] = source[:-1]
    bad=copy.deepcopy(source)
    next(r for r in bad if r.get('excluded_from_update'))['excluded_from_update']=False
    cases['partial_error_group']=bad
    for name, rows in cases.items():
        try:
            validate_rows(rows, original, groups, 0)
        except RuntimeError:
            continue
        raise RuntimeError(f'Invalid training fixture was accepted: {name}')
    require(continuation_gate(.687, .7169)['continue'] is False, 'Gate accepted <3pp')
    require(continuation_gate(.5, .53)['continue'] is True, 'Gate rejected 3pp')
    require(continuation_gate(.687, .717)['continue'] is True, 'Gate roundoff at3pp')
    require(continuation_gate(.5, .54)['continue'] is True, 'Gate rejected >3pp')
    return dict(passed=True, original_valid_fixture=True, rejected_cases=list(cases),
                continuation_threshold_boundaries=True)


def continuation_gate(base, method):
    require(math.isfinite(base) and math.isfinite(method), 'Nonfinite continuation score')
    gain = 100*(method-base)
    return dict(unseen_gain_pp=gain, threshold_pp=3.0,
                **{'continue': gain>=3.0 or math.isclose(gain,3.0,rel_tol=0,abs_tol=1e-12)},
                interpretation='Continuation gate only; matched ec1-e4b repetition still required')


def prepare():
    require(not (AUDIT/'launch_acceptance.json').exists(), 'ec1 already prepared; inspect existing receipt')
    original = json.loads((PHASE1/'launch_acceptance.json').read_text())
    for path,digest in original['files'].items():
        require(sha(ROOT/path)==digest, f'Phase-1 frozen source changed: {path}')
    pool=json.loads((ROOT/'configs/ec_train_pool_tasks.json').read_text())
    require(len(pool)==752 and len(set(pool))==506 and 'mine_block:wheat' not in pool, 'Wrong pool')
    require(not set(pool)&set(json.loads((ROOT/'configs/clean_test_tasks.json').read_text())), 'Train/test overlap')
    untouched=[FRAMES, *(RUNS/f'ec1s{k}' for k in range(1,7)), RUNS/'ec1v6',
               *(ROOT/f'outputs/sft/ec1_s{k}' for k in range(1,7)),
               *(ROOT/f'outputs/sft/ec1_s{k}_data.jsonl' for k in range(1,7))]
    require(all(not p.exists() for p in untouched), 'An ec1 output already exists')
    require(not list(RUNS.glob('eval_*_ec1_c*')), 'ec1 evaluation already exists')
    core.model_ready(GROW); core.guard_disk()
    AUDIT.mkdir(parents=True,exist_ok=True)
    save(AUDIT/'paired_schedule.json', schedule(1))
    require(schedule(0)==json.loads((PHASE1/'paired_schedule.json').read_text()), 'Phase-1 schedule formula mismatch')
    # Exercise the real scheduler without constructing workers or Minecraft.
    os.environ['MCVLA_TRAIN_SEQ']='1'
    sys.path[:0]=[str(ROOT/'src'),str(ROOT/'third_party/GROW'),str(ROOT/'third_party/GROW/third_party/OpenHA')]
    from mcvla.rl.grow_env import GrowMultiProcessEnv, TRAIN_SEQ
    require(TRAIN_SEQ==1, 'Wrong imported training sequence')
    observed={}
    for offset in range(0,150,25):
        env=object.__new__(GrowMultiProcessEnv)
        env.env_num=8; env.group_n=8; env.is_train=True; env.sched=None
        env.env_round={}; env.env_seed={}; env.max_steps=600
        env.tasks=list(pool); random.Random(TRAIN_SEQ).shuffle(env.tasks)
        env._call=lambda env_id,name,kw,**unused:kw
        for step in range(25):
            env._round=offset+step
            for eid in range(64):
                kw=env.reset_single(eid)
                require(kw['train_seq']==1, 'Training sequence missing in actual reset')
                observed[(offset+step,eid)]=(kw['task_name'],kw['seed'])
    require(observed==expected(0,150), 'Actual scheduler disagrees with frozen sequence1 plan')
    tests=self_test()
    for path in ('scripts/rl/launch_clean.sh','scripts/rl/train_grow.sh','scripts/rl/eval_clean.sh','scripts/sft/run_rft.sh'):
        require(b'\r' not in (ROOT/path).read_bytes(), f'CRLF shell script: {path}')
        subprocess.run(['bash','-n',str(ROOT/path)],check=True)
    phase1=json.loads((ROOT/'configs/ec_stage1_plan.json').read_text())
    plan={**phase1, 'status':'ec1_launch_accepted', 'arms':['ec1'], 'train_sequence':1,
          'created_utc':core.now(), 'source_phase1_plan_sha256':sha(ROOT/'configs/ec_stage1_plan.json'),
          'source_phase2_runbook_sha256':sha(ROOT/'docs/codex_runbook_ec_phase2.md'),
          'diagnostic_validation_episodes_by_arm':{'ec1':832},
          'evaluation':{**phase1['evaluation'],'names':['ec1'],'reference':'e4'},
          'decision':{'continue_if_unseen_ec1_minus_e4_pp_at_least':3.0,
                      'otherwise':'Stop subsequent queue for user interpretation',
                      'repeat_confirmation':'ec1-e4b plus ec0-e4; ec1-e4 is only the continuation gate'},
          'sha256':{'train_pool':sha(ROOT/'configs/ec_train_pool_tasks.json'),
                    'paired_schedule':sha(AUDIT/'paired_schedule.json')},
          'execution_order':['six(RL25 + SFT)','final_post_SFT_diagnostic64','ec1_development_evaluation','analysis_and_gate'],
          'later_phase2_decisions':{'All_records':798,'interact_added':False,'extended_updates':250,
             'e4c_training_GPU_hours':207.1988,'e4b_save_training_frames':True,'e4bF_terminal_consolidation':True,
             'mechanism_ablations_require_further_confirmation':True},
          'outputs':{'audit':str(AUDIT),'frames':str(FRAMES),'model':str(ROOT/'outputs/sft/ec1_s6')}}
    # These fields described prior phase-1 failed attempts, not this fresh run.
    for key in ('attempt','previous_attempt','accepted_utc','historical_reference','cost_estimate_historical_sft_total_rows'):
        plan.pop(key,None)
    save(PLAN,plan)
    save(AUDIT/'cpu_acceptance.json',dict(**tests, actual_task_seed_slots=9600,
         unique_tasks=506, actual_scheduler_mismatches=0, frozen_phase1_files=len(original['files']),
         training_code_changed=False, shell_syntax_and_LF=True))
    (AUDIT/'ec1_infra_groups.jsonl').touch(exist_ok=False)
    (AUDIT/'source_phase2_runbook.md').write_bytes((ROOT/'docs/codex_runbook_ec_phase2.md').read_bytes())
    files={**original['files']}
    for path in (Path(__file__).resolve(),PLAN,AUDIT/'paired_schedule.json',AUDIT/'cpu_acceptance.json'):
        files[str(path.relative_to(ROOT))]=sha(path)
    save(AUDIT/'launch_acceptance.json',dict(accepted=True,accepted_utc=core.now(),files=files,
         source_phase1_acceptance_sha256=sha(PHASE1/'launch_acceptance.json'),
         user_authorized=True, scope='ec1 fresh sequence1 replicate plus its development evaluation',
         scheduled_training_episodes=9600,diagnostic_episodes=832,raw_development_episodes=2392,
         scored_development_episodes=2200,CPU_checks=str(AUDIT/'cpu_acceptance.json'),
         disk_free_GiB=core.disk()))
    core.snapshot(phase='prepared',plan=str(PLAN))
    core.event('ec1_launch_accepted',schedule_slots=9600,train_sequence=1,phase1_code_unchanged=True,
               new_GPU_smoke_episodes=0,scope='Fresh ec1 only; no old queue or ablations')


def accept_training(stage):
    name=f'ec1s{stage}'; offset=(stage-1)*25; out=RUNS/name
    require(int((out/'ckpt/latest_checkpointed_iteration.txt').read_text())==25, 'Wrong segment checkpoint')
    rr=list(map(json.loads,(out/'episodes.jsonl').read_text().splitlines()))
    val=[r for r in rr if r['split']=='val']; rows=[r for r in rr if r['split']=='train']
    require(len(val)==128, 'Wrong segment diagnostic budget')
    exclusions=core.group_exclusions('ec1')
    retained,local=validate_rows(rows,expected(offset,25),exclusions,1)
    first5=json.loads((AUDIT/f'ec_health/stage{stage}_first5.json').read_text())
    require(first5['complete'] and first5['entropy_mean']>=.30,'First5 health guard failed')
    before=json.loads((AUDIT/f'ec_health/stage{stage}_before_sft.json').read_text())
    record=dict(experiment=name,offset=offset,iterations=25,episodes=len(rows),
        retained_training_episodes=len(retained),excluded_training_episodes=len(rows)-len(retained),
        infra_groups_excluded=len(local),infra_groups_excluded_cumulative=len(exclusions),
        train_success_rate=sum(bool(r['won']) for r in retained)/len(retained),
        schedule_mismatches=0,train_sequence=1,unique_tasks=len({r['task'] for r in rows}),
        observed_environment_steps=sum(r['steps'] for r in rows),
        environment_step_count_is_lower_bound=any(r.get('steps_lower_bound') for r in rows),
        diagnostic_validation_episodes=len(val),diagnostic_validation_retries=sum(r.get('eval_retry_count',0) for r in val),
        e4b_config_pairing='pending matched sequence1 baseline; do not compare to sequence0 e4 initialization')
    save(AUDIT/f'{name}_train_acceptance.json',record)
    core.event('training_accepted',**record)
    core.event('segment_health_accepted',stage=stage,first5=first5,before_sft=before)
    if stage>1:
        core.event('consolidation_health_accepted',health=json.loads((AUDIT/f'ec_health/consolidation{stage-1}.json').read_text()))
    core.run('diagnostics_'+name,[PYTHON,'scripts/rl/ec_training_diagnostics.py','--experiment',name,
             '--offset',str(offset),'--expected-steps','25','--out-dir',AUDIT/'diagnostics'])
    core.snapshot(completed_global_updates=offset+25)
    return rows


def consolidate(stage, base):
    data=ROOT/f'outputs/sft/ec1_s{stage}_data.jsonl'; output=ROOT/f'outputs/sft/ec1_s{stage}'
    core.run(f'build_ec1_s{stage}',[PYTHON,'scripts/sft/build_rft_data.py','--frames',FRAMES,'--out',data,
             '--max-per-task','600','--seed','0','--newest-first','--train-only','--plain-only','--strict',
             '--through-round',str(stage*25-1),'--excluded-groups',AUDIT/'ec1_infra_groups.jsonl'])
    rows=list(map(json.loads,data.read_text().splitlines()))
    pool=set(json.loads((ROOT/'configs/ec_train_pool_tasks.json').read_text()))
    require(rows and set(r['task'] for r in rows)<=pool and max(Counter(r['task'] for r in rows).values())<=600,'Invalid SFT task/sample selection')
    require(all(not r.get('hinted') for r in rows),'Hinted SFT sample')
    core.run(f'check_ec1_s{stage}_data',[PYTHON,'scripts/sft/check_ec_data.py','--data',data,'--model',base,
             '--out',AUDIT/f'ec1_s{stage}_data_check.json','--excluded-groups',AUDIT/'ec1_infra_groups.jsonl'])
    core.run(f'sft_ec1_s{stage}',['bash','scripts/sft/run_rft.sh',data,output,'--lr','3e-6','--epochs','1',
             '--per-device-bs','4','--grad-accum','2','--max-len','1536','--seed','0'],
             env={'GROW_MODEL_OVERRIDE':str(base),'NGPU':'8'},gpu=True)
    core.model_ready(output)
    args=json.loads((output/'rft_args.json').read_text())
    for key,value in dict(lr=3e-6,epochs=1.0,per_device_bs=4,grad_accum=2,max_len=1536,seed=0,history=False,max_steps=-1).items():
        require(args.get(key)==value,f'SFT parameter changed: {key}')
    require(Path(args['model']).resolve()==Path(base).resolve(),'Wrong SFT starting weights')
    report=json.loads((output/'sft_report.json').read_text())
    require(report['samples']==len(rows) and report['truncated_samples']==0,'SFT sample loss/truncation')
    require(report['max_sequence_length']<=1536 and report['effective_batch_size']==64,'SFT length/batch changed')
    core.event('consolidation_accepted',stage=stage,samples=len(rows),covered_tasks=len({r['task'] for r in rows}),
               max_sequence_length=report['max_sequence_length'],truncated_samples=0,model=str(output),
               measured_train_gpu_hours=report['train_gpu_hours'])
    return output


def final_diagnostic(base):
    core.run('health_ec1_final',['bash','scripts/rl/train_grow.sh','ec1v6','grow','+trainer.val_only=True'],
      env={**common_env(),'GROW_MODEL_OVERRIDE':str(base),'MCVLA_EC_HEALTH_STAGE':'7',
           'MCVLA_EC_HEALTH_DIR':str(AUDIT/'ec_health'),
           'MCVLA_EC_HEALTH_PREVIOUS_EPISODES':str(RUNS/'ec1s6/episodes.jsonl'),
           'VAL_BEFORE':'True','VAL_TASK_PATH':str(ROOT/'configs/clean_val_tasks.json'),'VAL_REPEAT':'2',
           'TASK_PATH':str(ROOT/'configs/ec_train_pool_tasks.json'),'N_TASKS':'8','GROUP_N':'8','N_GPUS':'8',
           'EPOCHS':'1','SAVE_FREQ':'-1','TEST_FREQ':'-1','PPO_MINI':'256','MAX_UPDATE_ROWS':'4096',
           'LR':'2e-6','ENFORCE_EAGER':'False','MCVLA_PLASMA_DIR':'/tmp/mcvla_plasma/ec1v6','MCVLA_OBJ_STORE_GB':'64'},gpu=True)
    rows=list(map(json.loads,(RUNS/'ec1v6/episodes.jsonl').read_text().splitlines()))
    require(len(rows)==64 and all(r['split']=='val' for r in rows),'Final health budget mismatch')
    health=json.loads((AUDIT/'ec_health/consolidation6.json').read_text())
    require(health['consecutive_large_drops']<2,'Final SFT health stop')
    core.event('consolidation_health_accepted',health=health)


def evaluate_and_gate(base):
    core.evaluate('ec1',base)
    from analyze_ckpt import episode_records, invalid_episode
    paired=0
    for tag in ('atlas','etr','r4probe2'):
        reference={(ch,int(r['env_id'])):r for ch,r in episode_records(tag+'_e4')}
        for ch,row in episode_records(tag+'_ec1'):
            old=reference[(ch,int(row['env_id']))]
            require((row['task'],row['seed'])==(old['task'],old['seed']),'Development evaluation not paired')
            if not invalid_episode(row) and not invalid_episode(old):
                require(row['task_config_sha256']==old['task_config_sha256'],'Development initialization differs')
                paired+=1
    core.run('analyze_ec1_vs_e4',[PYTHON,'scripts/rl/analyze_clean.py','--name','ec1','--ref','e4',
             '--invalid-models','ec0','--out',AUDIT/'analyze_ec1_vs_e4.json'])
    result=json.loads((AUDIT/'analyze_ec1_vs_e4.json').read_text())['ec1']
    unseen=result['unseen_vs_e4']; trained=result['trained_vs_e4']
    gate=continuation_gate(*unseen['weighted'])
    gate.update(unseen_ci95_pp=[100*x for x in unseen['weighted_ci95']],
                trained_gain_pp=100*(trained['weighted'][1]-trained['weighted'][0]),
                paired_valid_raw_config_checks=paired,
                full_analysis=str(AUDIT/'analyze_ec1_vs_e4.log'))
    save(AUDIT/'continuation_gate.json',gate)
    if not gate['continue']:
        save(AUDIT/'STOP_REQUESTED.json',dict(reason='ec1-e4 unseen gain below3pp',gate=gate))
        core.snapshot(phase='stopped_at_ec1_continuation_gate',gate=gate)
        core.event('ec1_continuation_STOP',**gate)
    else:
        core.snapshot(phase='ec1_complete_gate_passed',gate=gate,final_ec1_model=str(base))
        core.event('ec1_complete',**gate,next='Report step1 before scheduling prepared All; no ablations started')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    require(args.prepare != args.run,'Choose exactly one of --prepare or --run')
    if args.prepare:
        prepare(); return
    require((AUDIT/'launch_acceptance.json').exists(),'Run CPU acceptance first')
    lock=(AUDIT/'pipeline.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(not (AUDIT/'STOP_REQUESTED.json').exists(),'ec1 stop marker exists')
    core.check_frozen()
    core.event('ec1_pipeline_started',pid=os.getpid(),plan=str(PLAN))
    base=GROW; all_rows=[]
    for stage in range(1,7):
        name=f'ec1s{stage}'
        core.snapshot(current_stage=stage,segment_base_round=25*(stage-1))
        core.run('train_'+name,['bash','scripts/rl/launch_clean.sh',name,'base','25','2e-6'],
                 env=segment_env(stage,base),gpu=True,training_log=RUNS/name/'train.log')
        all_rows.extend(accept_training(stage))
        core.accept_frames(25*stage,all_rows)
        base=consolidate(stage,core.merge(name,25,base))
    require(len(all_rows)==9600,'Wrong full ec1 training budget')
    final_diagnostic(base)
    save(AUDIT/'ec1_train_acceptance.json',dict(scheduled_episodes=9600,
         retained_training_episodes=sum(not r.get('excluded_from_update') for r in all_rows),
         infra_groups_excluded=len(core.group_exclusions('ec1')),schedule_mismatches=0,
         train_sequence=1,model=str(base),diagnostic_episodes=832,
         observed_environment_steps=sum(r['steps'] for r in all_rows)))
    evaluate_and_gate(base)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        AUDIT.mkdir(parents=True,exist_ok=True)
        core.snapshot(phase='STOP',error=repr(exc))
        core.event('ec1_STOP',error=repr(exc))
        raise
