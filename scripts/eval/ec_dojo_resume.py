"""Recover interrupted MineDojo-300 once, preserving all accepted trials and original rank/seed mapping."""
import errno
import fcntl
import json
import os
import signal
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import ec_benchmark_queue as q

ec, require, sha, write = q.ec, q.require, q.sha, q.write
BASE = q.OUT
OLD = BASE/q.NAME/'GROW'
OUT = q.ROOT/'outputs/eval/ec_minedojo300_20261214r1'
SEG = OUT/'remainder'
REC = OUT/'recovery.json'
SCRIPT = Path(__file__).resolve()
require(q.NAME=='minedojo300' and q.NAMES==['GROW','ec1','ecL'], 'Unexpected suite')
read_once = q.read


def robust_read(path, reader=read_once):
    for i in range(9):
        try:
            return reader(path)
        except OSError as exc:
            if exc.errno != errno.ESTALE or i==8:
                raise
            print(ec.stamp(), 'ESTALE reopening',path,i+1,flush=True)
            time.sleep(min(.05*2**i,1))


def allocation(plan, skips, rank):
    # Only rank::8 is used by this child and the frozen worker.
    return dict(plan,trials=plan['trials'][skips[rank]*8:])


def selected_lines(path, allowed):
    with path.open() as stream:
        for line in stream:
            if json.loads(line)['trial_id'] in allowed:
                yield line


def inspect():
    plan=q.load()
    failed=robust_read(BASE/'failure.json')
    require('Stale file handle' in failed['error'] and failed['last']['accepted_first_batch']
            and failed['last']['model']=='GROW' and not (BASE/'complete.json').exists(),'Wrong run')
    require(robust_read(BASE/'process.json')['receipt']==sha(q.CPU), 'Wrong original CPU receipt')
    q.check_predecessor(q.PRIOR)
    for m in q.NAMES:
        require(q.checkpoint(m)==q.receipt()['models'][m],'Changed model '+m)
    kept,partial,skip,hashes=[],[],[],{}
    counts=Counter()
    for rank in range(8):
        w=OLD/f'worker{rank}'
        meta=robust_read(w/'engine.json')
        require(meta['plan_sha256']==sha(q.PLAN) and meta['gpu']==rank and meta['model']=='GROW'
             and meta['options']['model']==str(q.MODELS['GROW']), 'Engine')
        trials=plan['trials'][rank::8]
        lines=(w/'results.jsonl').read_text().splitlines()
        n=len(lines)
        require(n==robust_read(w/'status.json')['completed'] and n%8==0 and n<len(trials)-8,'Prefix')
        skip.append(n)
        inits=[json.loads(l) for l in (w/'initializations.jsonl').open()]
        require(n<=len(inits)<=n+8 and not (w/'infra_attempts.jsonl').exists(),'Check reset attempts manually')
        for t,i in zip(trials,inits):
            require(i['trial_id']==t['trial_id'] and i['info']['eval_retry_count']==0 and
                    not i['info'].get('infra_error'),'Unexpected retry')
            q.suite.verify_initial(t,i['info'])
        req=Counter()
        byid={t['trial_id']:t for t in trials[:len(inits)]}
        for line in (w/'requests.jsonl').open():
            r=json.loads(line)
            key=r['trial_id']
            t=byid[key]
            require(r['turn']==req[key] and r['sampling_seed']==q.suite.sampling_kwargs(t,r['turn'])['seed']
                    and r['attempt']==0 and r['image_size']==[640,360] and r['prompt_token_ids']
                    and 0<len(r['output_token_ids'])<=1024,'Bad request')
            req[key]+=1
        for t,init,line in zip(trials,inits,lines):
            r=json.loads(line)
            key=t['trial_id']
            require(all(t[k]==r[k] for k in ('trial_id','record_id','trial_index','report_group','repeat_index',
                    'world_seed','reset_seed','inference_seed')) and r['task']==t['task_name'] and
                    r['inference_calls']==req[key] and r['model_id']=='GROW' and r['suite']==q.NAME and
                    r['attempt_count']==1 and r['status']=='complete','Mismatched result')
            info=r['final_info']
            q.suite.terminal(t,info)
            require(info['initial']==init['info'] and info['step_count']==r['environment_action_steps']
                    and r['success']==info['won'],'Score mismatch')
            kept.append(key)
            counts['calls']+=req[key]
            counts['successes']+=int(r['success'])
            counts['invalid_actions']+=r['invalid_action_calls']
            counts[t['report_group']]+=1
        for i in inits[n:]:
            key=i['trial_id']
            partial.append(dict(trial_id=key,rank=rank,observed_requests=req[key]))
        for f in ('initializations.jsonl','requests.jsonl','results.jsonl','engine.json','status.json'):
            hashes[str((w/f).relative_to(BASE))]=sha(w/f)
    resumed=[t['trial_id'] for r in range(8) for t in allocation(plan,skip,r)['trials'][r::8]]
    full={t['trial_id'] for t in plan['trials']}
    require(len(kept)==len(set(kept))==496 and len(resumed)==len(set(resumed))==404
            and set(kept).isdisjoint(resumed) and set(kept+resumed)==full
            and len(partial)==40 and all(i['trial_id'] in resumed for i in partial),'Wrong coverage')
    simulated=[1]
    def transient(_):
        if simulated:
            simulated.pop()
            raise OSError(errno.ESTALE,'test')
        return 42
    require(robust_read('simulated',transient)==42,'Status retry test')
    return dict(original=BASE.name,original_failure=failed['utc'],cpu_sha256=sha(q.CPU),plan_sha256=sha(q.PLAN),
          controller_sha256=sha(SCRIPT),skips=skip,retained=len(kept),retained_diagnostics=counts,
          remainder_ids=resumed,interrupted=partial,hashes=hashes,models=q.NAMES,planned=2700,
          new_trials=len(resumed)+1800,previous_active_wall_seconds=failed['last']['wall_seconds'])


def prepare():
    require(not REC.exists(),'Already prepared')
    rec=inspect()
    write(REC,rec)
    print('Retained',rec['retained'],rec['retained_diagnostics'],rec['skips'],
          'new',rec['new_trials'],'interrupted',len(rec['interrupted']),flush=True)

def check_inputs():
    rec=robust_read(REC)
    require(sha(SCRIPT)==rec['controller_sha256'] and sha(q.PLAN)==rec['plan_sha256']
            and sha(q.CPU)==rec['cpu_sha256'], 'Recovery input changed')
    return rec


def combine(plan,rec):
    # Build a new complete view. Do not modify, replay, or count the old partial requests.
    folder=OUT/q.NAME/'GROW'
    for r,n in enumerate(rec['skips']):
        w=f'worker{r}'
        before=OLD/w
        after=SEG/q.NAME/'GROW'/w
        merged=folder/w
        merged.mkdir(exist_ok=False)
        schedule=plan['trials'][r::8]
        allowed={t['trial_id'] for t in schedule[:n]}
        done=robust_read(after/'complete.json')
        require(done['plan_sha256']==sha(q.PLAN) and done['episodes']==len(schedule)-n,'Segment count')
        engine=robust_read(after/'engine.json')
        require(engine['options']==robust_read(before/'engine.json')['options'],'Engine drift')
        shutil.copyfile(after/'engine.json',merged/'engine.json')
        for name in ('results.jsonl','initializations.jsonl','requests.jsonl'):
            require(sha(before/name)==rec['hashes'][str((before/name).relative_to(BASE))], 'Old data changed')
            if name!='requests.jsonl':
                field='results_sha256' if name=='results.jsonl' else 'init_sha256'
                require(sha(after/name)==done[field], 'New data changed')
            with (merged/name).open('x') as dst:
                dst.writelines(selected_lines(before/name,allowed))
                with (after/name).open() as stream:
                    shutil.copyfileobj(stream,dst)
        if (after/'infra_attempts.jsonl').exists():
            shutil.copyfile(after/'infra_attempts.jsonl',merged/'infra_attempts.jsonl')
        write(merged/'complete.json',dict(worker=r,model='GROW',plan_sha256=sha(q.PLAN),retained=n,
            utc=ec.stamp(),episodes=len(schedule),results_sha256=sha(merged/'results.jsonl'),
            init_sha256=sha(merged/'initializations.jsonl'),requests_sha256=sha(merged/'requests.jsonl')))
        write(merged/'status.json',dict(worker=r,model='GROW',utc=ec.stamp(),completed=len(schedule),scheduled=len(schedule)))
    for f in ('startup.json','first_batch.json'):
        shutil.copyfile(SEG/q.NAME/'GROW'/f,folder/f)
    return q.validate_rows(folder,plan,'GROW')


def grow(rec):
    plan=q.load()
    folder=OUT/q.NAME/'GROW'
    segment=SEG/q.NAME/'GROW'
    gpu=q.guard_gpus()
    require(shutil.disk_usage(q.ROOT).free/2**30>=1200,'Disk low')
    folder.mkdir(parents=True,exist_ok=False)
    segment.mkdir(parents=True,exist_ok=False)
    write(folder/'start.json',dict(model='GROW',utc=ec.stamp(),gpus=gpu,plan=sha(q.PLAN),
          checkpoint=str(q.MODELS['GROW']),retained=rec['retained'],segment=str(segment)))
    suffix=[allocation(plan,rec['skips'],r)['trials'][r::8] for r in range(8)]
    first=dict(plan,trials=[suffix[r][j] for j in range(8) for r in range(8)])
    children=[]
    start=time.monotonic()
    try:
        for r in range(8):
            with (segment/f'worker{r}.log').open('x') as log:
                children.append(subprocess.Popen([sys.executable,'-u',str(SCRIPT),q.NAME,'worker','GROW',str(r)],
                    cwd=q.ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(r)},stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
        while True:
            codes={p.pid:p.poll() for p in children}
            require(all(v in (None,0) for v in codes.values()) and not list(segment.glob('failure*.json')),
                    f'GROW worker failure {codes}')
            q.first_batch(segment,first,'GROW')
            progress=sum(robust_read(p)['completed'] for p in segment.glob('worker?/status.json'))
            status=dict(phase='running',suite=q.NAME,model='GROW',utc=ec.stamp(),scheduled=900,children=codes,
                retained=rec['retained'],completed=rec['retained']+progress,completed_after_restart=progress,
                engines=len(list(segment.glob('worker?/engine.json'))),wall_seconds=time.monotonic()-start,
                accepted_first_batch=(segment/'first_batch.json').is_file())
            write(OUT/'status.json',status)
            if all(v==0 for v in codes.values()):
                break
            time.sleep(10)
        require(status['accepted_first_batch'] and status['completed']==900, 'Incomplete GROW')
        rows=combine(plan,rec)
        status.update(phase='model_complete',invalid=sum(r['status']=='invalid' for r in rows.values()),
            retries=sum(r['attempt_count']-1 for r in rows.values()),reserved_GPU_hours=8*status['wall_seconds']/3600)
        write(folder/'complete.json',status)
        print('GROW',status,flush=True)
        return rows
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            try:
                p.wait(timeout=90)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def queue():
    with (OUT/'queue.lock').open('a') as local, q.LOCK.open('a') as lock, (BASE/'queue.lock').open('a') as prev:
        for stream in (local,lock,prev):
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (OUT/'process.json').exists(),'Already started')
        rec=check_inputs()
        require(q.ticks(robust_read(BASE/'process.json')['pid']) is None, 'Original process active')
        q.check_predecessor(q.PRIOR)
        write(OUT/'process.json',dict(pid=os.getpid(),proc_start_ticks=q.ticks(os.getpid()),utc=ec.stamp(),
              models=q.NAMES,formal=2700,remaining=2204,receipt=sha(REC),original_receipt=sha(q.CPU)))
        start=time.monotonic()
        def stop(signum,frame):
            raise SystemExit(128+signum)
        signal.signal(signal.SIGTERM,stop)
        try:
            print(ec.stamp(),'resuming GROW, 496 retained, then ec1 and ecL',flush=True)
            data={'GROW':grow(rec)}
            for m in q.NAMES[1:]:
                data[m]=q.run_model(m)
            q.finish(data)
            elapsed=time.monotonic()-start
            complete=dict(utc=ec.stamp(),phase=q.NAME+'_complete',models=q.NAMES,formal=2700,
                  analysis_sha256=sha(OUT/q.NAME/'analysis.json'),wall_seconds=elapsed,reserved_GPU_hours=8*elapsed/3600,
                  elapsed_excludes_predecessor=True,retained=496,restarted_partial=40,predecessor=BASE.name)
            write(OUT/'complete.json',complete)
            write(OUT/'status.json',complete)
        except BaseException:
            fail=dict(utc=ec.stamp(),phase='stopped',error=traceback.format_exc())
            if (OUT/'status.json').exists():
                fail['last']=robust_read(OUT/'status.json')
            write(OUT/'failure.json',fail)
            write(OUT/'status.json',fail)
            raise


def child(model,rank):
    require(model in q.NAMES and 0<=rank<8,'Unknown worker')
    if model=='GROW':
        q.OUT=SEG
    try:
        rec=check_inputs()
        if model=='GROW':
            full=q.load()
            local=allocation(full,rec['skips'],rank)
            require(all(t['trial_id'] in rec['remainder_ids'] for t in local['trials'][rank::8]), 'Resuming old trial')
            q.load=lambda:local
        q.worker(model,rank)
    except BaseException:
        write(q.OUT/q.NAME/model/f'failure{rank}.json',dict(utc=ec.stamp(),error=traceback.format_exc()))
        raise


if __name__=='__main__':
    q.read=robust_read
    q.OUT=OUT
    q.HERE=SCRIPT
    if sys.argv[2:]==['prepare']:
        prepare()
    elif sys.argv[2:]==['queue']:
        queue()
    elif sys.argv[2]=='worker':
        child(sys.argv[3],int(sys.argv[4]))
    else:
        raise SystemExit('minedojo300 prepare|queue')

