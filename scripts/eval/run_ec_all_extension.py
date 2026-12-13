"""Evaluate newly authorized EC checkpoints with the unchanged, accepted All worker.

Each model has separate control/analysis artifacts. The original plan, worker,
three-model results and analysis are never rewritten. No extra smoke episodes.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import numpy as np
import ec_all as ec
import analyze_ec_all as analysis

ROOT = ec.ROOT
BASE = ROOT / 'outputs/eval/ec_phase2_all'
NOTES = ROOT / 'docs/claude_notes_20261207.md'
EXTRA = {'ec1': ROOT/'outputs/sft/ec1_s6',
         'e4b': ROOT/'outputs/rl_runs/e4b/hf/step_150',
         'ecL': ROOT/'outputs/sft/ecL_s10'}
require, write, sha = ec.require, ec.write, ec.sha


def control(model):
    return BASE/'extensions'/model


def models_through(model):
    names = {'ec1':['ec1'], 'e4b':['ec1','e4b'], 'ecL':['ec1','e4b','ecL']}[model]
    return {**ec.MODELS, **{n:EXTRA[n] for n in names}}


def frozen_check():
    ec.check_source_files()
    receipt=json.loads((ec.AUDIT/'cpu_acceptance.json').read_text())
    require(receipt['accepted'] and receipt['python_hash_seed']==0,'All CPU receipt not accepted')
    for path,digest in receipt['files'].items():
        require(sha(ROOT/path)==digest, f'Frozen All implementation changed: {path}')
    plan=json.loads((ec.AUDIT/'plan.json').read_text())
    require(ec.signature(plan['trials'])==plan['trials_sha256'],'Changed All trials')
    require(plan['records_per_model']==798 and len(plan['trials'])==2394,'Wrong All budget')
    require(plan['interact_tasks']==0 and plan['maximum_environment_steps']==600,'Changed All scope')
    return plan


def check_model(path):
    require(path.is_dir(),f'Missing model {path}')
    index=json.loads((path/'model.safetensors.index.json').read_text())
    for name in set(index['weight_map'].values()):
        require((path/name).is_file() and (path/name).stat().st_size>0,f'Missing weights: {name}')
    for name in ('config.json','preprocessor_config.json','tokenizer.json','tokenizer_config.json'):
        require((path/name).is_file(),f'Missing model metadata: {name}')


def prepare(model):
    dest=control(model)
    require(not (dest/'acceptance.json').exists(),'Extension already prepared')
    require(not (BASE/model).exists(),'Preserve existing model evaluation')
    require(json.loads((BASE/'control/complete.json').read_text())['phase']=='All_complete',
            'Original All is incomplete')
    require(json.loads((ROOT/'outputs/rl_runs/_launch/ec1_audit/continuation_gate.json').read_text())['continue'],
            'ec1 continuation gate failed')
    require(NOTES.is_file(),'Missing updated execution instructions')
    plan=frozen_check();check_model(EXTRA[model])
    previous=models_through(model);previous.pop(model)
    analysis.MODELS=previous
    prior=analysis.read_models(BASE,plan)
    require(all(len(rows)==2394 for rows in prior.values()),'Prior result coverage mismatch')
    # SFT preserves the same prompt/token/image contract; check its actual files.
    reference=ROOT/'outputs/sft/ec0_s6'
    prompt_files=['tokenizer.json','tokenizer_config.json','chat_template.json','preprocessor_config.json']
    for name in prompt_files:
        require(sha(EXTRA[model]/name)==sha(reference/name),f'New model changes prompt/image contract: {name}')
    dest.mkdir(parents=True,exist_ok=True)
    files={str(Path(__file__).relative_to(ROOT)):sha(__file__),
           str(NOTES.relative_to(ROOT)):sha(NOTES)}
    write(dest/'acceptance.json',dict(accepted=True,utc=ec.stamp(),model=model,checkpoint=str(EXTRA[model]),
        records=798,unique_task_names=788,episodes=2394,plan_sha256=sha(ec.AUDIT/'plan.json'),
        unchanged_worker_sha256=sha(ROOT/'scripts/eval/ec_all.py'),files=files,
        prompt_image_files_identical_to_ec0=prompt_files,previous_models=list(previous),
        previous_results_validated=True,new_gpu_smoke_episodes=0,
        source_notes=str(NOTES),common_mask='union over all included models; old reports preserved'))
    write(dest/'status.json',dict(phase='prepared',model=model,utc=ec.stamp()))
    print(json.dumps(dict(prepared=True,model=model,episodes=2394,control=str(dest))),flush=True)


def acceptance(model):
    receipt=json.loads((control(model)/'acceptance.json').read_text())
    require(receipt['accepted'] and receipt['model']==model,'Wrong extension acceptance')
    require(receipt['plan_sha256']==sha(ec.AUDIT/'plan.json'),'Plan changed since extension acceptance')
    for path,digest in receipt['files'].items():
        require(sha(ROOT/path)==digest,f'Extension input changed: {path}')
    return receipt


def worker(model,rank):
    acceptance(model)
    ec.MODELS={**ec.MODELS,model:EXTRA[model]}
    def stop(signum,frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop)
    try:
        ec.worker(model,rank)
    except BaseException as exc:
        write(BASE/model/f'worker{rank}/failure.json',dict(utc=ec.stamp(),error=repr(exc)))
        raise


def first_batch(model,plan):
    dest=control(model)
    if (dest/'first_batch_acceptance.json').exists():return
    trials={r['trial_id']:r for r in plan['trials']}
    checked=0;completed=0
    for rank in range(8):
        folder=BASE/model/f'worker{rank}'
        init=folder/'initializations.jsonl';req=folder/'requests.jsonl';res=folder/'results.jsonl'
        if not all(p.is_file() for p in (init,req,res)):return
        initials=[]
        with init.open() as stream:
            for _ in range(8):
                line=stream.readline()
                if not line.endswith('\n'):return
                initials.append(json.loads(line))
        for row in initials:
            ec.init_accept(trials[row['trial_id']],row['info']);checked+=1
        with req.open() as stream:
            line=stream.readline()
            if not line.endswith('\n'):return
            row=json.loads(line)
            require(row['sampling_seed']==ec.request_seed(trials[row['trial_id']],row['turn']),
                    'First request has wrong inference seed')
        with res.open() as stream:
            for line in stream:
                if line.endswith('\n'):completed+=1
                if completed>=8:break
    if completed<8:return
    write(dest/'first_batch_acceptance.json',dict(accepted=True,utc=ec.stamp(),
        initial_configurations_checked=checked,scheduled_results_seen=completed,
        extra_episodes=0,worker='unchanged ec_all.worker'))


def summarize(model):
    analysis.MODELS=models_through(model)
    plan=frozen_check()
    raw=analysis.read_models(BASE,plan)
    trials={r['trial_id']:r for r in plan['trials']}
    for rows in raw.values():
        for key,row in rows.items():ec.terminal_accept(trials[key],row['final_info'])
    report=analysis.analyze(raw)
    data,_=analysis.common_cohort(raw)
    pairs={'EC':['ec0','ec1']}
    if 'e4b' in data:pairs['RL']=['e4','e4b']
    replicate={}
    for name,arms in pairs.items():
        result={}
        for group in ('collection','gui','combat'):
            rates=[];steps=[];by_record=defaultdict(list)
            for arm in arms:
                for row in data[arm].values():
                    if row['report_group']==group:
                        by_record[(arm,row['record_id'])].append(row)
                        if row['success']:steps.append(row['environment_action_steps'])
            for rid in {rid for arm,rid in by_record}:
                rates.append(np.mean([np.mean([r['success'] for r in by_record[(a,rid)]]) for a in arms]))
            result[group]=dict(ASR=float(np.mean(rates)),task_std=float(np.std(rates)),
                Steps_success_pooled=float(np.mean(steps)) if steps else None,
                each_run_ASR={a:report['models'][a]['all']['groups'][group]['ASR'] for a in arms},
                run1_minus_run0_pp=100*(report['models'][arms[1]]['all']['groups'][group]['ASR']-
                                         report['models'][arms[0]]['all']['groups'][group]['ASR']))
        result['macro_ASR']=float(np.mean([result[g]['ASR'] for g in ('collection','gui','combat')]))
        replicate[name]=result
    report['two_training_runs']=replicate
    report['replicate_note']='Task SD is across per-record ASR averaged over the two runs; training-run variance is not estimated from two runs. Steps pool successful episodes.'
    dest=control(model);write(dest/'analysis.json',report)
    lines=['# All extension: '+model,'',
        'Original 798 records / 788 names, 3 trials. Common invalid mask across all included models.',
        'ASR +/- task SD (%); Steps average successful episodes only. Previous reports are preserved.','',
        '| Model | Collection ASR / Steps | GUI ASR / Steps | Combat ASR / Steps | Macro ASR |',
        '|---|---:|---:|---:|---:|']
    for arm,r in report['models'].items():
        cells=[arm]
        for group in ('collection','gui','combat'):
            s=r['all']['groups'][group]
            cells.append(f"{100*s['ASR']:.2f} +/- {100*s['task_std']:.2f} / {s['Steps_success_pooled']:.1f}")
        cells.append(f"{100*r['all']['macro_ASR']:.2f}");lines.append('| '+' | '.join(cells)+' |')
    for arm,r in replicate.items():
        cells=[arm+' (two-run mean)']
        for group in ('collection','gui','combat'):
            s=r[group];cells.append(f"{100*s['ASR']:.2f} +/- {100*s['task_std']:.2f} / {s['Steps_success_pooled']:.1f}")
        cells.append(f"{100*r['macro_ASR']:.2f}");lines.append('| '+' | '.join(cells)+' |')
    (dest/'table.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)
    with (ROOT/'docs/codex_log.md').open('a') as stream:
        stream.write('\n\n'+ '\n'.join(lines) +'\n\nAnalysis: '+str(dest/'analysis.json')+'\n')
    return report


def run(model):
    acceptance(model);plan=frozen_check();dest=control(model)
    require(not (dest/'process.json').exists(),'Do not repeat an attempted All extension')
    require(not (BASE/model).exists(),'Existing extension outputs must be preserved')
    with (BASE/'control/lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
            '--format=csv,noheader,nounits'],text=True).splitlines()
        require(len(gpu)==8 and all(int(s.split(',')[1])<500 and int(s.split(',')[2])<5 for s in gpu),'GPUs occupied')
        require(shutil.disk_usage(ROOT).free/2**30>=1200,'Insufficient disk')
        write(dest/'process.json',dict(pid=os.getpid(),utc=ec.stamp(),model=model,
            proc_start_ticks=Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()[19]))
        write(dest/'checkpoint.json',dict(model=model,path=str(EXTRA[model]),files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p))
            for p in sorted(EXTRA[model].iterdir()) if p.is_file() and (p.suffix in ('.json','.safetensors') or p.name=='merges.txt')}))
        children=[];logs=[];start=time.monotonic()
        def stop(signum,frame):raise SystemExit(128+signum)
        signal.signal(signal.SIGTERM,stop)
        try:
            for rank in range(8):
                log=(dest/f'worker{rank}.log').open('x');logs.append(log)
                env={**os.environ,'CUDA_VISIBLE_DEVICES':str(rank),'PYTHONHASHSEED':'0'}
                child=subprocess.Popen(['bash','-c',
                    'source scripts/env.sh\nexec .venv-rl/bin/python -u scripts/eval/run_ec_all_extension.py --worker --model "$1" --rank "$2"',
                    'all_extension',model,str(rank)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,start_new_session=True)
                children.append(child)
            while any(p.poll() is None for p in children):
                require(not list((BASE/model).glob('worker*/failure.json')),'Worker failure marker detected')
                require(not any(p.poll() not in (None,0) for p in children),'Worker exited with failure')
                require(shutil.disk_usage(ROOT).free/2**30>=1200,'Insufficient disk')
                first_batch(model,plan)
                completed=sum(json.loads(p.read_text())['completed'] for p in (BASE/model).glob('worker*/status.json'))
                write(dest/'status.json',dict(phase='running',model=model,utc=ec.stamp(),completed=completed,scheduled=2394,
                    children=[dict(pid=p.pid,returncode=p.poll()) for p in children],disk_free_GiB=shutil.disk_usage(ROOT).free/2**30))
                time.sleep(15)
            require(all(p.returncode==0 for p in children),'Worker did not exit successfully')
            seconds=time.monotonic()-start
            first_batch(model,plan)
            report=summarize(model)
            receipt=dict(phase='All_extension_complete',model=model,utc=ec.stamp(),episodes=2394,
                wall_seconds=seconds,allocated_GPU_hours=8*seconds/3600,
                plan_sha256=sha(ec.AUDIT/'plan.json'),analysis=str(dest/'analysis.json'),exclusions=report['exclusions'])
            write(dest/'complete.json',receipt);write(dest/'status.json',receipt)
        except BaseException as exc:
            write(dest/'STOP_REQUESTED.json',dict(utc=ec.stamp(),model=model,error=repr(exc)))
            for p in children:
                if p.poll() is None:p.terminate()
            deadline=time.monotonic()+30
            while any(p.poll() is None for p in children) and time.monotonic()<deadline:time.sleep(1)
            for p in children:
                if p.poll() is None:os.killpg(p.pid,signal.SIGKILL)
            tags={f'MCVLA_RUN_TAG=eca_{model}_{r}'.encode() for r in range(8)}
            for path in Path('/proc').glob('[0-9]*/environ'):
                try:
                    if tags.intersection(path.read_bytes().split(b'\0')):os.kill(int(path.parent.name),signal.SIGKILL)
                except OSError:pass
            raise
        finally:
            for log in logs:log.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    for name in ('prepare','run','worker','summarize'):mode.add_argument('--'+name,action='store_true')
    p.add_argument('--model',choices=list(EXTRA),required=True);p.add_argument('--rank',type=int)
    a=p.parse_args()
    if a.prepare:prepare(a.model)
    elif a.worker:worker(a.model,a.rank)
    elif a.run:run(a.model)
    else:summarize(a.model)
