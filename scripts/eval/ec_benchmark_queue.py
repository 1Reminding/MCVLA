"""One-shot sequential extension queue. Non-GPU wait, existing All file lock, isolated outputs."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from ec_robust_plan import ROOT, MODELS, base, ec, sha, read, require, write, checkpoint
from ec_robust import guard_gpus, prefix

if sys.argv[1] == 'mini':
    import ec_mini as suite
elif sys.argv[1] == 'minedojo300':
    import ec_minedojo as suite
else:
    raise ValueError('Select mini / minedojo300')

NAME, OUT, PRE, PRIOR = suite.SUITE, suite.OUT, suite.PRE, suite.PRIOR
NAMES = ['GROW','ec1','ecL']
PLAN, CPU = PRE/'plan.json', PRE/'acceptance.json'
HERE = Path(__file__).resolve()
LOCK = base.BASE/'control/lock'
MINI = NAME == 'mini'
COUNT = 300 if MINI else 900
PRIOR_MODELS = list(MODELS) if MINI else NAMES
PRIOR_COUNT = 2394 if MINI else 300
PRIOR_NAME = 'hard' if MINI else 'mini'
PRIOR_PHASE = 'robustness_complete' if MINI else 'mini_complete'


def ticks(pid):
    try:
        stats = Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return stats[19] if stats[0] != 'Z' else None
    except FileNotFoundError:
        return None


def load_plan():
    plan = read(PLAN)
    require(plan['suite']==NAME and plan['models']==NAMES==suite.SELECTED, 'Unapproved model list')
    require(plan['episodes_per_model']==len(plan['trials'])==suite.COUNT==COUNT
            and plan['maximum_steps']==suite.LIMIT==(600 if MINI else 1000), 'Workload mismatch')
    require(len(set(t['trial_id'] for t in plan['trials']))==COUNT
            and ec.signature(plan['trials'])==plan['trials_sha256'], 'Changed schedule')
    require(ec.N_WORKERS==ec.N_ENVS==8 and os.environ['PYTHONHASHSEED']=='0','Runtime changed')
    return plan


def load():
    accepted = read(CPU)
    require(accepted['accepted'] and accepted['models']==NAMES, 'Missing preflight')
    for f,digest in accepted['files'].items():
        require(sha(ROOT/f)==digest, f'Changed frozen input {f}')
    return load_plan()


def receipt():
    return read(ROOT/'outputs/eval/ec_mcu_mini_20261213/preparation/models.json')


def check_predecessor(root):
    require(not (root/'failure.json').exists(), 'Previous controller failed')
    done = read(root/'complete.json')
    folder = root/PRIOR_NAME
    require(done['phase']==PRIOR_PHASE and done['models']==PRIOR_MODELS
            and done['formal']==len(PRIOR_MODELS)*PRIOR_COUNT
            and (not MINI or done['level']=='hard'), 'Previous coverage')
    report = read(folder/'analysis.json')
    require(all(m in report['models'] for m in PRIOR_MODELS)
            and report['scheduled']==PRIOR_COUNT and report['retained_per_model']>0
            and (folder/'table.md').stat().st_size>0, 'Missing previous analysis')
    for m in PRIOR_MODELS:
        model = read(folder/m/'complete.json')
        require(model['completed']==model['scheduled']==PRIOR_COUNT and model['accepted_first_batch']
                and model['phase']=='model_complete' and model['model']==m and model['suite']==PRIOR_NAME
                and len(model['children'])==8 and all(c==0 for c in model['children'].values()), 'Prior model '+m)
    return dict(completed=done['utc'], analysis_sha256=sha(folder/'analysis.json'),models=PRIOR_MODELS)


def prepare():
    import tempfile
    require(not CPU.exists() and not (OUT/'process.json').exists(),'Already prepared')
    plan = load_plan()
    base.frozen_check()
    require(receipt()['verified_sha256'], 'Missing full weights verification')
    for m in NAMES:
        require(checkpoint(m)==receipt()['models'][m], 'Checkpoint mismatch '+m)
    previous = read(PRIOR/'process.json')
    if (PRIOR/'complete.json').exists():
        check_predecessor(PRIOR)
    else:
        require(ticks(previous['pid'])==previous['proc_start_ticks'] and not (PRIOR/'failure.json').exists(),
                'Predecessor not alive')
    if MINI:
        require(read(PRIOR/'decision.json')['selected']=='hard','Wrong previous difficulty')
        require(plan==suite.compile_plan(),'Cannot reproduce Mini')
    else:
        suite.validate(plan)
    ref = read(ROOT/'outputs/eval/ec_robust_20261213/preparation/acceptance.json')
    files = dict(ref['files'])
    extra = [HERE,Path(suite.__file__).resolve(),PLAN,PRIOR/'process.json',
             ROOT/'outputs/eval/ec_mcu_mini_20261213/preparation/models.json']
    if MINI:
        extra += [suite.AUDIT/'mini_mapping.csv',suite.AUDIT/'sources.json',
                  ec.OPENHA/'CrossAgent/STRL/data_processor/utils/task_list.json']
    else:
        extra += suite.inputs()
    files.update({str(p.relative_to(ROOT)):sha(p) for p in extra})
    for f,d in files.items():
        require(sha(ROOT/f)==d, 'Original hash mismatch '+f)
    # Check report endpoints and removal of a shared invalid trial on synthetic outcomes.
    fake = {}
    for m in NAMES:
        fake[m] = {t['trial_id']:dict(t,task=t['task_name'],status='complete',success=m!='GROW',
                        environment_action_steps=100 if m!='GROW' else suite.LIMIT)
                   for t in plan['trials']}
    fake['ec1'][plan['trials'][0]['trial_id']]['status']='invalid'
    report = suite.summarize(fake)
    require(report['retained_per_model']==COUNT-1 and report['models']['GROW']['overall']['ASR']==0
            and report['models']['ecL']['overall']['ASR']==1, 'Metric test')
    json.dumps(report,allow_nan=False)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        folder=root/PRIOR_NAME
        write(root/'complete.json',dict(utc='fixture',phase=PRIOR_PHASE,level='hard',models=PRIOR_MODELS,
                                       formal=len(PRIOR_MODELS)*PRIOR_COUNT))
        write(folder/'analysis.json',dict(models=PRIOR_MODELS,scheduled=PRIOR_COUNT,retained_per_model=PRIOR_COUNT))
        (folder/'table.md').write_text('test')
        for m in PRIOR_MODELS:
            write(folder/m/'complete.json',dict(phase='model_complete',model=m,suite=PRIOR_NAME,
                accepted_first_batch=True,completed=PRIOR_COUNT,scheduled=PRIOR_COUNT,children=dict.fromkeys(range(8),0)))
        check_predecessor(root)
        write(root/'failure.json',dict(error='test'))
        try:
            check_predecessor(root)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Failed predecessor accepted')
    write(CPU,dict(utc=ec.stamp(),accepted=True,models=NAMES,suite=NAME,scheduled=COUNT*len(NAMES),
        trials_sha256=plan['trials_sha256'],files=files,predecessor=previous,first_batch_required=True,
        synthetic_mask_test=True,success_and_failure_handoff_test=True,prior_suite=PRIOR_NAME))
    print('Preflight passed',NAME,NAMES,COUNT,sha(CPU),flush=True)


def worker(model, rank):
    plan = load()
    require(os.environ['CUDA_VISIBLE_DEVICES']==str(rank) and model in NAMES and 0<=rank<8, 'Wrong allocation')
    require(checkpoint(model)==receipt()['models'][model], 'Wrong checkpoint')
    folder=OUT/NAME/model/f'worker{rank}'
    folder.mkdir(exist_ok=False)
    tag=f'ec_{NAME}_{model}_{rank}'
    os.environ.update(MCVLA_PAIRED_INIT='1',MCVLA_STRICT_EPISODE_BUDGET='1',MCVLA_INFRA_POLICY='exclude_group',
        MCVLA_HINT='',MCVLA_HISTORY='',MCVLA_DUMP_DIR='',MCVLA_SCHED='',MCVLA_SCHED_HINT='',
        MCVLA_FAULT_INJECTION_FILE='',MCVLA_INFRA_ATTEMPT_LOG=str(folder/'infra_attempts.jsonl'),
        GROW_MODEL=str(MODELS[model]),GROW_TOKENIZER=str(MODELS['GROW']),MCVLA_RUN_TAG=tag,
        RAY_TMPDIR=f'/tmp/{tag}',JAVA_TOOL_OPTIONS='-XX:ActiveProcessorCount=2 -XX:ParallelGCThreads=2 -XX:ConcGCThreads=1 -XX:CICompilerCount=2',
        OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',LP_NUM_THREADS='2')
    os.environ.pop('MCVLA_ROBUST_LEVEL',None)
    Path(os.environ['RAY_TMPDIR']).mkdir(parents=True,exist_ok=True)
    os.chdir(ec.OPENHA)
    from transformers import AutoTokenizer
    from vllm import LLM
    if MINI:
        from mcvla.rl.grow_env import _jsonable
    else:
        from mcvla.rl.paired_init import jsonable as _jsonable
    tokenizer=AutoTokenizer.from_pretrained(MODELS[model],trust_remote_code=True)
    opts=dict(model=str(MODELS[model]),tensor_parallel_size=1,trust_remote_code=True,
        gpu_memory_utilization=.8,max_model_len=32768,enable_prefix_caching=False,
        limit_mm_per_prompt={'image':1},enforce_eager=True)
    engine=LLM(**opts)
    write(folder/'engine.json',dict(model=model,gpu=rank,utc=ec.stamp(),options=opts,plan_sha256=sha(PLAN)))
    completed=0
    scheduled=plan['trials'][rank::8]
    with (folder/'initializations.jsonl').open('x') as init, (folder/'requests.jsonl').open('x') as req, (folder/'results.jsonl').open('x') as res:
        def record_initial(slot,t,info):
            suite.verify_initial(t,info)
            init.write(json.dumps(_jsonable(dict(trial_id=t['trial_id'],slot=slot,info=info)),allow_nan=False)+'\n')
            init.flush()

        def record_request(t,info,turn,item,params,output):
            expected=(ec if MINI else suite).sampling_kwargs(t,turn)
            require(all(getattr(params,k)==v for k,v in expected.items()),'Sampling drift')
            pixels=list(item['multi_modal_data']['image'].size)
            require(pixels==[640,360] and len(output.outputs)==1, 'Request contract')
            row=dict(trial_id=t['trial_id'],turn=turn,attempt=info.get('eval_retry_count',0),
                sampling_seed=params.seed,prompt_sha256=ec.signature(item['prompt']),image_size=pixels,
                prompt_token_ids=output.prompt_token_ids,output_token_ids=output.outputs[0].token_ids,
                output_text=output.outputs[0].text,finish_reason=output.outputs[0].finish_reason)
            req.write(json.dumps(row,allow_nan=False)+'\n')
            req.flush()

        def save_batch(rows):
            nonlocal completed
            require(shutil.disk_usage(ROOT).free/2**30>=1200, 'Low storage')
            for row in rows:
                t=scheduled[completed]
                require(row['trial_id']==t['trial_id'],'Wrong batch order')
                suite.terminal(t,row['final_info'])
                res.write(json.dumps(_jsonable(dict(model_id=model,suite=NAME,**row)),allow_nan=False)+'\n')
                completed+=1
            res.flush()
            write(folder/'status.json',dict(worker=rank,model=model,completed=completed,
                  scheduled=len(scheduled),utc=ec.stamp()))
        with ThreadPoolExecutor(max_workers=8) as pool:
            suite.worker(folder,plan,rank,engine,tokenizer,pool,save_batch,record_request,record_initial)
    require(completed==len(scheduled),'Partial worker')
    write(folder/'complete.json',dict(worker=rank,model=model,utc=ec.stamp(),episodes=completed,plan_sha256=sha(PLAN),
         results_sha256=sha(folder/'results.jsonl'),init_sha256=sha(folder/'initializations.jsonl')))

def first_batch(folder,plan,model):
    if (folder/'first_batch.json').exists():
        return
    observed=sampled=complete=0
    for rank in range(8):
        path=folder/f'worker{rank}'
        first=plan['trials'][rank::8][:8]
        initial=prefix(path/'initializations.jsonl',8)
        requests=prefix(path/'requests.jsonl',8)
        if len(initial)<8 or not requests:
            return
        meta=read(path/'engine.json')
        require(meta['model']==model and meta['gpu']==rank and meta['options']['model']==str(MODELS[model])
                and meta['plan_sha256']==sha(PLAN), 'Wrong engine')
        for t,row in zip(first,initial):
            require(t['trial_id']==row['trial_id'], 'Bad first allocation')
            suite.verify_initial(t,row['info'])
            observed+=int(not row['info'].get('infra_error'))
        byid={t['trial_id']:t for t in first}
        for r in requests:
            t=byid[r['trial_id']]
            require(r['sampling_seed']==(ec if MINI else suite).sampling_kwargs(t,r['turn'])['seed']
                and r['image_size']==[640,360] and r['prompt_token_ids'] and 0<len(r['output_token_ids'])<=1024,
                'First requests')
            sampled+=1
        for r in prefix(path/'results.jsonl',8):
            suite.terminal(byid[r['trial_id']],r['final_info'])
            complete+=1
    require(observed>0, 'All starts failed')
    evidence=dict(model=model,suite=NAME,utc=ec.stamp(),gpus=8,observed=observed,requests=sampled,completed=complete)
    if not (folder/'startup.json').exists():
        write(folder/'startup.json',evidence)
    if complete==64:
        write(folder/'first_batch.json',evidence)


def validate_rows(folder,plan,model):
    rows={}
    for rank in range(8):
        path=folder/f'worker{rank}'
        done=read(path/'complete.json')
        require(done['plan_sha256']==sha(PLAN) and done['results_sha256']==sha(path/'results.jsonl')
                and done['init_sha256']==sha(path/'initializations.jsonl'), 'Result integrity')
        trials=plan['trials'][rank::8]
        lines=(path/'results.jsonl').read_text().splitlines()
        require(len(lines)==done['episodes']==len(trials), 'Missing results')
        for t,line in zip(trials,lines):
            r=json.loads(line)
            info=r.pop('final_info')
            suite.terminal(t,info)
            require(all(t[k]==r[k] for k in ('trial_id','trial_index','record_id','report_group','repeat_index',
                'reset_seed','inference_seed')) and r['model_id']==model and r['task']==t['task_name'] and
                r['suite']==NAME and r['status']==('invalid' if info.get('eval_invalid') else 'complete')
                and r['success']==bool(info.get('won')) and r['environment_action_steps']==info['step_count']
                and 1<=r['attempt_count']<=2, 'Wrong trial identity or score')
            rows[r['trial_id']]=r
    require(len(rows)==COUNT,'Wrong count')
    return rows


def run_model(model):
    plan=load()
    folder=OUT/NAME/model
    gpus=guard_gpus()
    require(shutil.disk_usage(ROOT).free/2**30>=1200,'Low storage')
    folder.mkdir(parents=True,exist_ok=False)
    write(folder/'start.json',dict(model=model,utc=ec.stamp(),gpus=gpus,plan=sha(PLAN),checkpoint=str(MODELS[model])))
    start=time.monotonic()
    children=[]
    try:
        for rank in range(8):
            with (folder/f'worker{rank}.log').open('x') as log:
                children.append(subprocess.Popen([sys.executable,'-u',str(HERE),NAME,'worker',model,str(rank)],
                    cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(rank)},stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
        while True:
            codes={p.pid:p.poll() for p in children}
            require(all(c in (None,0) for c in codes.values()) and not list(folder.glob('failure*.json')),
                    f'Worker failed {model} {codes}')
            first_batch(folder,plan,model)
            status=dict(phase='running',utc=ec.stamp(),suite=NAME,model=model,scheduled=COUNT,children=codes,
                        completed=sum(read(f)['completed'] for f in folder.glob('worker*/status.json')),
                        engines=len(list(folder.glob('worker*/engine.json'))),wall_seconds=time.monotonic()-start,
                        accepted_first_batch=(folder/'first_batch.json').is_file())
            write(OUT/'status.json',status)
            if all(c==0 for c in codes.values()):
                break
            time.sleep(10)
        require(status['accepted_first_batch'] and status['completed']==COUNT, 'Model incomplete')
        rows=validate_rows(folder,plan,model)
        require(any(r['status']=='complete' for r in rows.values()),'No valid results')
        status.update(phase='model_complete',invalid=sum(r['status']=='invalid' for r in rows.values()),
               retries=sum(r['attempt_count']-1 for r in rows.values()),reserved_GPU_hours=8*status['wall_seconds']/3600)
        write(folder/'complete.json',status)
        print(status,flush=True)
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


def finish(data):
    report=suite.summarize(data)
    report.update(scheduled=COUNT,suite=NAME,utc=ec.stamp(),formal=COUNT*len(NAMES),
            retries={m:sum(r['attempt_count']-1 for r in d.values()) for m,d in data.items()})
    folder=OUT/NAME
    groups=['collection','gui','combat'] if MINI else ['combat','harvest']
    labels=['采集','GUI','战斗'] if MINI else ['战斗','采集']
    columns=['模型']+labels+['总体 ASR','FT','成功步数']
    lines=['# '+('MCU Mini' if MINI else 'MineDojo-300'), '',
        f"每模型共同有效 {report['retained_per_model']} / {COUNT} 局。逐任务等权，成功局步数按局平均。两项 EC 分属不同训练序列。",'',
        '| '+' | '.join(columns)+' |','|---|'+'---:|'*(len(columns)-1)]
    for m,v in report['models'].items():
        overall=v['overall']
        values=[v['groups'][g]['ASR'] for g in groups]+[overall['ASR'],overall['FT_record']]
        steps=overall['Steps_success_pooled']
        cells=[m]+[f'{100*x:.2f}%' for x in values]+['—' if steps is None else f'{steps:.1f}']
        lines.append('| '+' | '.join(cells)+' |')
    lines.extend(['','## 预算成功率',''])
    budgets=list(report['models']['GROW']['overall']['success_by_budget'])
    lines.extend(['| 模型 | '+' | '.join(budgets)+' |','|---|'+'---:|'*len(budgets)])
    for m,v in report['models'].items():
        lines.append('| '+m+' | '+' | '.join(f'{100*x:.2f}%' for x in v['overall']['success_by_budget'].values())+' |')
    (folder/'table.md').write_text('\n'.join(lines)+'\n')
    write(folder/'analysis.json',report)


def queue():
    # Exclusive registration serializes double launches without taking the GPU lock early.
    with (OUT/'queue.lock').open('a') as local:
        fcntl.flock(local,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (OUT/'process.json').exists(), 'Already registered')
        load()
        prior=read(PRIOR/'process.json')
        write(OUT/'process.json',dict(pid=os.getpid(),proc_start_ticks=ticks(os.getpid()),utc=ec.stamp(),
              models=NAMES,formal=COUNT*len(NAMES),predecessor=prior['pid'],receipt=sha(CPU)))
        def stop(signum,frame):
            raise SystemExit(128+signum)
        signal.signal(signal.SIGTERM,stop)
        try:
            print(ec.stamp(),'awaiting',PRIOR_NAME,prior['pid'],NAMES,flush=True)
            while not (PRIOR/'complete.json').exists():
                require(not (PRIOR/'failure.json').exists(),'Previous queue failed')
                if ticks(prior['pid'])!=prior['proc_start_ticks']:
                    require((PRIOR/'complete.json').exists(),'Predecessor exited without completion')
                    break
                current=read(PRIOR/'status.json') if (PRIOR/'status.json').exists() else {}
                write(OUT/'status.json',dict(utc=ec.stamp(),phase='waiting_for_'+PRIOR_NAME,
                    prior_model=current.get('model'), prior_completed=current.get('completed'),
                    prior_phase=current.get('phase'),predecessor_pid=prior['pid'],models=NAMES,formal=COUNT*len(NAMES)))
                time.sleep(15)
            with LOCK.open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                verified=check_predecessor(PRIOR)
                load()
                write(OUT/'handoff.json',dict(utc=ec.stamp(),previous=verified,models=NAMES))
                start=time.monotonic()
                data={m:run_model(m) for m in NAMES}
                finish(data)
                elapsed=time.monotonic()-start
                completed=dict(utc=ec.stamp(),phase=NAME+'_complete',models=NAMES,formal=COUNT*len(NAMES),
                    analysis_sha256=sha(OUT/NAME/'analysis.json'),wall_seconds=elapsed,reserved_GPU_hours=8*elapsed/3600)
                write(OUT/'complete.json',completed)
                write(OUT/'status.json',completed)
        except BaseException:
            failure=dict(utc=ec.stamp(),phase='stopped',error=traceback.format_exc())
            if (OUT/'status.json').exists():
                failure['last']=read(OUT/'status.json')
            write(OUT/'failure.json',failure)
            write(OUT/'status.json',failure)
            raise


if __name__=='__main__':
    if sys.argv[2:]==['prepare']:
        prepare()
    elif sys.argv[2:]==['queue']:
        queue()
    elif sys.argv[2]=='worker':
        model,rank=sys.argv[3:]
        try:
            worker(model,int(rank))
        except BaseException:
            write(OUT/NAME/model/f'failure{rank}.json',dict(utc=ec.stamp(),error=traceback.format_exc()))
            raise
    else:
        raise SystemExit('mini|minedojo300 prepare|queue')

