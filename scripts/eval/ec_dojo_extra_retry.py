"""Isolated retry of the pre-inference startup failure. Use the host's voluntary GPU handoff."""
from datetime import datetime,timezone
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import traceback
import time
import fcntl
import ec_dojo_extra as extra

q=extra.q
prior=extra.OUT
out=q.ROOT/'outputs/eval/ec_minedojo300_extra_20261215r1'
script=Path(__file__).resolve()
guard=Path('/mnt/chenhanting/liyang/xingqinghua/gpu_idle_guard/gpu_idle_guard.py')
read,write,require=extra.read,extra.write,extra.require


def call(action):
    cmd=['/usr/bin/python3','-B',str(guard),action]
    if action=='status':
        cmd.append('--json')
    value=subprocess.check_output(cmd,text=True,cwd=guard.parent,env={k:v for k,v in os.environ.items()
            if k not in ('PYTHONPATH','PYTHONHOME','LD_LIBRARY_PATH')},timeout=45)
    if action=='status':
        return json.loads(value)
    print(q.ec.stamp(),action,value.strip(),flush=True)


def configure():
    extra.OUT=out
    extra.PRE=out/'preparation'
    extra.HERE=script


def prepare():
    require(not (out/'process.json').exists() and not (out/'preparation/acceptance.json').exists(),'Do not overwrite')
    fail=read(prior/'failure.json')
    require(fail['last']['completed']==0 and fail['last']['model']=='e4'
            and q.ticks(read(prior/'process.json')['pid']) is None,'Previous attempt active')
    require(all(not f.stat().st_size for f in (prior/q.NAME).glob('*/worker*/*.jsonl')),
            'Found previous episodes')
    original=read(prior/'preparation/acceptance.json')
    require(original['accepted'] and original['models']==extra.EXTRA,'Bad original receipt')
    for f,h in original['files'].items():
        require(q.sha(q.ROOT/f)==h,'Plan drift '+f)
    dst=out/'preparation'
    dst.mkdir(parents=True,exist_ok=True)
    for f in ('models.json','plan.json'):
        shutil.copyfile(prior/'preparation'/f,dst/f)
    a=dict(original,utc=q.ec.stamp(),prior_attempt=str(prior),prior_formal_rows=0,
            retry_reason='vLLM startup memory profiling interrupted before first request')
    for f in (script,prior/'preparation/acceptance.json',dst/'models.json',dst/'plan.json'):
        a['files'][str(f.relative_to(q.ROOT))]=q.sha(f)
    require(read(dst/'plan.json')==dict(read(extra.OLD_PLAN),models=extra.EXTRA),'Changed data')
    configure()
    extra.install()
    for m in extra.EXTRA:
        require(q.checkpoint(m)==q.receipt()['models'][m],'Bad model')
    write(q.CPU,a)
    q.load()
    print('Verified unchanged input',q.sha(q.PLAN),flush=True)


def run():
    configure()
    with (out/'handoff.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (out/'process.json').exists(),'Already launched')
        initial=call('status') if guard.is_file() else {}
        owner=initial.get('supervisor')
        live=owner and q.ticks(owner)
        acquired=False
        try:
            if live and not initial.get('pause_requested') and not initial.get('paused'):
                require(initial.get('fresh'),'Stale guard status')
                call('pause')
                acquired=True
                after=call('status')
                require(after['paused'] and not after.get('workers') and after['supervisor']==owner,'Handoff failed')
            write(out/'handoff.json',dict(utc=q.ec.stamp(),supervisor=owner,supervisor_start_ticks=live,
                paused_by_queue=acquired,original_pause_requested=initial.get('pause_requested')))
            q.guard_gpus()
            time.sleep(4)
            q.guard_gpus()
            extra.queue()
        except BaseException:
            write(out/'launch_error.json',dict(utc=q.ec.stamp(),error=traceback.format_exc()))
            raise
        finally:
            if acquired and live==q.ticks(owner):
                state=call('status')
                if state.get('supervisor')==owner and state.get('pause_requested'):
                    call('resume')
                    write(out/'guard_restored.json',dict(utc=q.ec.stamp(),supervisor=owner))


if __name__=='__main__':
    if sys.argv[2:]==['prepare']:
        prepare()
    elif sys.argv[2:]==['queue']:
        run()
    elif sys.argv[2]=='worker':
        configure()
        extra.install()
        model,rank=sys.argv[3:]
        try:
            q.worker(model,int(rank))
        except BaseException:
            write(out/q.NAME/model/f'failure{rank}.json',dict(utc=q.ec.stamp(),error=traceback.format_exc()))
            raise
    else:
        raise SystemExit('minedojo300 prepare|queue')

