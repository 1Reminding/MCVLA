"""Resume the unstarted e4bF evaluation using the three-character alias ebf.

Preserves the stopped controller and every completed training/evaluation output.
No training, SFT, diagnostic or e4b development interactions are repeated.
The frozen evaluator, task lists, seeds, retry policy and All worker are reused.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess

import run_ec_followup as previous

core=previous.core
ROOT,RUNS,PYTHON=core.ROOT,core.RUNS,core.PYTHON
SOURCE=previous.AUDIT
AUDIT=RUNS/'_launch/ec_followup_resume_20261209'
ALIAS='ebf'
MODEL=ROOT/'outputs/sft/e4bF'
NOTES=ROOT/'docs/claude_notes_20261208.md'
core.AUDIT=AUDIT
core.STATE={'phase':'starting','completed':[],'children':[],
    'plan':'Resume remaining Claude steps1-2 after pre-execution name-length failure',
    'logical_model':'e4bF','evaluation_alias':ALIAS,'previous_control':str(SOURCE)}
require,write,sha=core.require,core.write_json,core.sha


def alive(record):
    stat=Path(f"/proc/{record['pid']}/stat")
    if not stat.exists():return False
    fields=stat.read_text().rsplit(')',1)[1].split()
    return fields[19]==record['proc_start_ticks'] and fields[0]!='Z'


def evaluation_paths(name):
    return [RUNS/f'eval_r2_grow_s0_{tag}_{name}_c{n}'
            for tag,count in [('atlas',15),('r4probe2',8),('etr',15)] for n in range(count)]


def source_ready():
    state=json.loads((SOURCE/'status.json').read_text())
    require(state['phase']=='stopped_on_failure','Original controller has not stopped on failure')
    require(not alive(json.loads((SOURCE/'process.json').read_text())),'Original controller still alive')
    require(all(not alive(c) for c in state['children']),'A source controller child still runs')
    require((SOURCE/'eval_e4bF.log').read_text().strip()==
            'name too long (4 > 3 chars, Ray socket path limit): e4bF',
            'Failure is not the known pre-execution name validation')
    require(not any(p.exists() for p in evaluation_paths('e4bF')),'Unexpected e4bF interactions already exist')
    require(not any(p.exists() for p in evaluation_paths(ALIAS)),'Alias already has evaluation outputs')
    require(not list((RUNS/'_launch').glob(f'evalclean_{ALIAS}_*.log')),'Alias launcher was already attempted')
    require(not (ROOT/'outputs/eval/ec_phase2_all/extensions/e4b').exists(),'e4b All was already prepared')
    for name in ['train_e4b','diagnostics_e4b','merge_e4b','build_e4bF',
                 'check_e4bF_data','sft_e4bF','health_e4bF','eval_e4b']:
        require(json.loads((SOURCE/f'{name}.done.json').read_text())['returncode']==0,
                f'Prerequisite incomplete: {name}')
    require(int((RUNS/'e4b/ckpt/latest_checkpointed_iteration.txt').read_text())==150,'e4b is incomplete')
    train=json.loads((SOURCE/'e4b_train_acceptance.json').read_text())
    require(train['training_slots']==9600 and train['schedule_mismatches']==0,'Training acceptance mismatch')
    require(json.loads((SOURCE/'e4b_eval_acceptance.json').read_text())['scheduled_episodes']==2392,
            'e4b development acceptance absent')
    health=json.loads((SOURCE/'health/consolidation1.json').read_text())
    require(health['paired_valid']==64 and not health['large_drop'],'Post-SFT diagnostic not accepted')
    core.model_ready(MODEL)
    args=json.loads((MODEL/'rft_args.json').read_text())
    require(Path(args['model']).resolve()==(RUNS/'e4b/hf/step_150').resolve(),'Wrong e4bF base')
    for key,value in dict(lr=3e-6,epochs=1.0,per_device_bs=4,grad_accum=2,max_len=1536,seed=0).items():
        require(args[key]==value,f'SFT hyperparameter mismatch: {key}')
    sft=json.loads((MODEL/'sft_report.json').read_text())
    require(sft['samples']==213194 and sft['tasks']==463 and sft['truncated_samples']==0,
            'Unexpected completed SFT report')
    source=json.loads((SOURCE/'launch_acceptance.json').read_text())
    for name,digest in source['files'].items():
        require(sha(ROOT/name)==digest,f'Frozen original input changed: {name}')
    core.guard_disk()
    return source


def prepare():
    require(not (AUDIT/'launch_acceptance.json').exists(),'Resume already prepared')
    require(not (AUDIT/'process.json').exists(),'Resume already attempted')
    source=source_ready()
    require(len(ALIAS)<=3,'Alias does not fit evaluator socket-path limit')
    require(NOTES.is_file(),'Latest analysis instructions missing')
    subprocess.run(['bash','-n',str(ROOT/'scripts/rl/eval_clean.sh')],check=True)
    subprocess.run(['bash','-n',str(ROOT/'scripts/rl/run_probe_queue.sh')],check=True)
    AUDIT.mkdir(parents=True,exist_ok=True)
    # Recheck completed e4b coverage and terminal/initialization metadata on CPU.
    core.accept_evaluation('e4b')
    mapping={'logical_name':'e4bF','evaluation_alias':ALIAS,'checkpoint':str(MODEL),
             'reason':'Frozen eval_clean.sh requires names of at most3characters for Ray sockets',
             'logical_model_unchanged':True,'original_failed_attempt_interactions':0}
    write(AUDIT/'model_aliases.json',mapping)
    plan={'source_control':str(SOURCE),'source_failure_log_sha256':sha(SOURCE/'eval_e4bF.log'),
          'order':['e4bF development (alias ebf)','paired two-sequence and terminal-SFT analyses','e4b All'],
          'logical_name':'e4bF','evaluation_alias':ALIAS,'checkpoint':str(MODEL),
          'new_training_interactions':0,'repeated_diagnostic_interactions':0,
          'repeated_e4b_development_interactions':0,'scheduled_e4bF_development':2392,
          'scheduled_e4b_All':2394,'original_stop_marker_preserved':True,
          'analysis_notes':str(NOTES),'after_this_queue':'e4c/e4L full-state continuation remains next'}
    write(AUDIT/'plan.json',plan)
    files=dict(source['files'])
    added=[Path(__file__).resolve(),SOURCE/'launch_acceptance.json',SOURCE/'STOP_REQUESTED.json',
           SOURCE/'status.json',SOURCE/'eval_e4bF.log',SOURCE/'e4b_train_acceptance.json',
           SOURCE/'e4b_eval_acceptance.json',SOURCE/'health/consolidation1.json',
           MODEL/'sft_report.json',MODEL/'rft_args.json',MODEL/'config.json',NOTES,
           AUDIT/'plan.json',AUDIT/'model_aliases.json']
    added += [SOURCE/f'{n}.done.json' for n in ['train_e4b','sft_e4bF','health_e4bF','eval_e4b']]
    added += [p/'episodes.jsonl' for p in evaluation_paths('e4b')]
    for p in added:files[str(p.relative_to(ROOT))]=sha(p)
    write(AUDIT/'launch_acceptance.json',{'accepted':True,'cpu_only':True,'utc':core.now(),
        'files':files,'original_frozen_files_checked':len(source['files']),
        'alias_length_check':True,'completed_e4b_revalidated':2392,
        'user_authorization':'Prior instruction to continue the current experiment plan; routine launch-name repair',
        'new_smoke_episodes':0})
    core.snapshot(phase='prepared')
    core.event('resume_prepared',**mapping,scheduled_evaluation=2392,new_training=0)


def analyses():
    names=['e4','ec0','ec1','e4b',ALIAS]
    for method,base in [('ec1','e4b'),('ec0','e4'),('e4b','e4'),('ec1','ec0'),('ec1',ALIAS),(ALIAS,'e4b')]:
        core.run(f'analyze_{method}_vs_{base}',[PYTHON,'scripts/rl/analyze_clean.py',
            '--name',method,'--ref',base,'--invalid-models',*names,
            '--out',AUDIT/f'{method}_vs_{base}.json'])
    core.run('paired_two_sequence',[PYTHON,'scripts/analysis/analyze_ec_replicates.py',
        '--arm','ec0','ec1','--base','e4','e4b','--out',AUDIT/'paired_two_sequence.json'])
    core.run('paper_metrics',[PYTHON,'scripts/analysis/paper_metrics_phase2.py',
        '--models',*names,'--reference','e4','--out',AUDIT/'paper_metrics.json'])
    report=json.loads((AUDIT/'paper_metrics.json').read_text())
    report['model_labels']={ALIAS:'e4bF'}
    write(AUDIT/'paper_metrics.json',report)
    gate=json.loads((AUDIT/'paired_two_sequence.json').read_text())['replication_gate']
    core.event('two_sequence_and_terminal_SFT_report',replication_gate=gate,
        alias_mapping=str(AUDIT/'model_aliases.json'),metrics=str(AUDIT/'paper_metrics.json'))


def run():
    require(not (AUDIT/'process.json').exists(),'Resume controller already attempted')
    core.check_frozen();source_ready()
    with (SOURCE/'pipeline.lock').open('a') as original_lock, (AUDIT/'pipeline.lock').open('a') as lock:
        fcntl.flock(original_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(AUDIT/'process.json',{'pid':os.getpid(),'utc':core.now(),
            'proc_start_ticks':Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()[19]})
        def stop(signum,frame):raise SystemExit(128+signum)
        signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
        try:
            previous.paired_evaluation(ALIAS,MODEL)
            analyses()
            core.run('prepare_e4b_All',[PYTHON,'scripts/eval/run_ec_all_extension.py','--prepare','--model','e4b'])
            core.run('run_e4b_All',[PYTHON,'scripts/eval/run_ec_all_extension.py','--run','--model','e4b'],gpu=True)
            receipt={'phase':'updated_step2_complete','utc':core.now(),'e4bF':str(MODEL),
                'evaluation_alias':ALIAS,'development_metrics':str(AUDIT/'paper_metrics.json'),
                'All_report':str(ROOT/'outputs/eval/ec_phase2_all/extensions/e4b/table.md'),
                'next_planned_stage':'e4c/e4L full-state continuation with207.1988GPUh checkpoint and250updates'}
            write(AUDIT/'complete.json',receipt);core.snapshot(**receipt);core.event('updated_step2_complete',report=receipt)
        except BaseException as exc:
            previous.stop_own_children()
            write(AUDIT/'STOP_REQUESTED.json',{'utc':core.now(),'error':repr(exc),'state':core.STATE})
            core.snapshot(phase='stopped_on_failure',error=repr(exc));core.event('resume_failed',error=repr(exc))
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true');mode.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.prepare:prepare()
    else:run()
