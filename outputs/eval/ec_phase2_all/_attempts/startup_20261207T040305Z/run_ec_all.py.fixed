"""Run only the phase-2 All stage after ec1's accepted continuation gate.

This file is prepared during ec1; it does not auto-start when imported. Launch
with .venv-rl/bin/python scripts/eval/run_ec_all.py --run after reporting ec1.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from ec_all import ROOT,AUDIT,MODELS,N_WORKERS,require,sha,write,stamp,check_source_files


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true',required=True)
    parser.parse_args()
    require(json.loads((ROOT/'outputs/rl_runs/_launch/ec1_audit/continuation_gate.json').read_text())['continue'],
            'ec1 did not pass continuation gate')
    require(json.loads((AUDIT/'cpu_acceptance.json').read_text())['accepted'],'All CPU acceptance missing')
    check_source_files()
    audit=ROOT/'outputs/eval/ec_phase2_all/control';audit.mkdir(parents=True,exist_ok=True)
    with (audit/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (audit/'process.json').exists(),'Do not silently resume/repeat a partial All run')
        write(audit/'process.json',dict(pid=os.getpid(),utc=stamp()))
        for model in MODELS:
            # Do not compete with ec1, another scheduled arm, or any other user.
            gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                '--format=csv,noheader,nounits'],text=True).splitlines()
            require(len(gpus)==8,'All expects8 GPUs')
            require(all(int(line.split(',')[1])<500 and int(line.split(',')[2])<5 for line in gpus),
                    'GPUs are occupied; no existing processes were interrupted')
            require(shutil.disk_usage(ROOT).free/2**30>=1200,'Disk below1200GiB')
            start=time.monotonic();children=[];logs=[]
            model_path=MODELS[model]
            # Snapshot the actual payload once, before using the checkpoint.
            write(audit/f'{model}_checkpoint.json',dict(model=model,path=str(model_path.resolve()),
                files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(model_path.iterdir())
                       if p.is_file() and (p.suffix in ('.json','.safetensors') or p.name=='merges.txt')}))
            try:
                for rank in range(N_WORKERS):
                    log=(audit/f'{model}_worker{rank}.log').open('x');logs.append(log)
                    env={**os.environ,'CUDA_VISIBLE_DEVICES':str(rank),'PYTHONHASHSEED':'0'}
                    proc=subprocess.Popen(['bash','-c',
                        'source scripts/env.sh\nexec .venv-rl/bin/python -u scripts/eval/ec_all.py --worker --model "$1" --rank "$2"',
                        'ec_all',model,str(rank)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    children.append(proc)
                while any(p.poll() is None for p in children):
                    error_files=list((ROOT/f'outputs/eval/ec_phase2_all/{model}').glob('worker*/failure.json'))
                    require(not error_files,f'All worker reported failure:{error_files}')
                    failures=[p.returncode for p in children if p.poll() not in (None,0)]
                    require(not failures,f'All worker failed:{failures}')
                    require(shutil.disk_usage(ROOT).free/2**30>=1200,'Disk below1200GiB')
                    write(audit/'status.json',dict(phase='running',model=model,utc=stamp(),
                        children=[dict(pid=p.pid,returncode=p.poll()) for p in children],
                        disk_free_GiB=shutil.disk_usage(ROOT).free/2**30))
                    time.sleep(15)
                require(all(p.returncode==0 for p in children),'All worker failed')
                write(audit/f'{model}_complete.json',dict(model=model,utc=stamp(),
                    wall_seconds=time.monotonic()-start,allocated_GPU_hours=8*(time.monotonic()-start)/3600,
                    manifest_plan_sha256=sha(AUDIT/'plan.json')))
            except BaseException as exc:
                write(audit/'STOP_REQUESTED.json',dict(utc=stamp(),model=model,error=repr(exc)))
                # Terminate only these exact children; each handles its own MC workers.
                for p in children:
                    if p.poll() is None:p.terminate()
                deadline=time.monotonic()+30
                while any(p.poll() is None for p in children) and time.monotonic()<deadline:
                    time.sleep(1)
                for p in children:
                    if p.poll() is None:os.killpg(p.pid,signal.SIGKILL)
                # ProcWorker MC processes have separate sessions. Only this
                # model's exact run tags are eligible for orphan cleanup.
                tags={f'MCVLA_RUN_TAG=eca_{model}_{rank}'.encode() for rank in range(N_WORKERS)}
                for environ in Path('/proc').glob('[0-9]*/environ'):
                    try:
                        if tags.intersection(environ.read_bytes().split(b'\0')):
                            os.kill(int(environ.parent.name),signal.SIGKILL)
                    except (OSError,ProcessLookupError):
                        pass
                raise
            finally:
                for log in logs:log.close()
        subprocess.run([str(ROOT/'.venv-rl/bin/python'),'scripts/eval/analyze_ec_all.py'],cwd=ROOT,check=True)
        write(audit/'complete.json',dict(utc=stamp(),phase='All_complete',models=list(MODELS)))


if __name__=='__main__':
    main()
