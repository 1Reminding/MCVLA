"""OpenHA All zero, e4L@250 only. Run --prepare on CPU, then --run under the Mini chain's guard handoff.

The unmodified ec_all.worker owns BASE/e4L/workerN. Control and paired
2x2 reports live in BASE/extensions/e4L. No prior model is evaluated again.
"""
import argparse
from collections import defaultdict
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

import numpy as np
from ec_robust import guard_gpus, prefix
from ec_robust_plan import (ROOT, PRE, MODELS, GROUPS, base, ec, read,
                            require, sha, write, checkpoint)
from ec_robust_report import metrics, rows_for, table

NAME = 'e4L'
BASE = base.BASE
OUT = base.control(NAME)
RAW = BASE / NAME
HERE = Path(__file__).resolve()
TRAIN = ROOT/'outputs/rl_runs/_launch/e4_continuation_20261209r3'
CKPT = ROOT/'outputs/rl_runs/e4L/hf/step_250'
HISTORY = ROOT/'outputs/analysis/cleanup_tier1_execution_20261211/static_files_before.json'
ARMS = ('e4', 'ec0', 'e4L', 'ecL')
N = 2394
PLAN = ec.AUDIT/'plan.json'


def freeze_checkpoint():
    info = read(TRAIN/'complete.json')
    require(info['phase']=='updated_step3_complete' and info['e4L_update']==250
            and info['e4L']==str(CKPT), 'Not the trained e4L checkpoint')
    t = read(TRAIN/'plan.json')
    require([t[k] for k in ('source_global_step','first_update','last_update','train_sequence',
                            'cumulative_training_slots')]==[150,151,250,0,16000], 'Incorrect continuation')
    require(read(TRAIN/'training_boundary_complete.json')['global_step']==250
            and read(TRAIN/'merge_e4L.done.json')['returncode']==0, 'Incomplete training or merge')
    base.check_model(CKPT)
    history = read(HISTORY)
    files = {}
    for f in sorted(CKPT.iterdir()):
        if not f.is_file() or f.name=='README.md':
            continue
        old = history[str(f.relative_to(ROOT))]
        st = f.stat()
        require((st.st_size,st.st_mtime_ns)==(old['identity']['bytes'],old['identity']['mtime_ns']),
                f'Checkpoint inventory drift {f}')
        digest = sha(f)
        require(old['sha256'] in (None,digest), f'Historical SHA mismatch {f}')
        files[f.name] = dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns,sha256=digest)
    shards=set(read(CKPT/'model.safetensors.index.json')['weight_map'].values())
    require(len(shards)==4 and shards=={f for f in files if f.endswith('.safetensors')}, 'Wrong shards')
    for f in ('tokenizer.json','tokenizer_config.json','chat_template.json','preprocessor_config.json'):
        require(files[f]['sha256']==sha(MODELS['e4']/f)==sha(MODELS['ec0']/f), 'Prompt contract '+f)
    return dict(model=NAME,path=str(CKPT),files=files,weights=ec.signature([files[f]['sha256'] for f in sorted(shards)]),
                note='Original merge and historical metadata checked. Payload SHA-256 computed for this extension.')


def verify_checkpoint(full):
    config=read(OUT/'checkpoint.json')
    require(config['model']==NAME and config['path']==str(CKPT), 'Checkpoint identity')
    require({f.name for f in CKPT.iterdir() if f.is_file() and f.name!='README.md'}==set(config['files']),
            'Changed model directory')
    for name,meta in config['files'].items():
        f=CKPT/name
        s=f.stat()
        require((s.st_size,s.st_mtime_ns)==(meta['bytes'],meta['mtime_ns']), f'Changed {name}')
        if full or f.suffix!='.safetensors':
            require(sha(f)==meta['sha256'], 'Model digest '+name)


def old_data(plan):
    raw={m:rows_for(BASE,plan,m,zero=True) for m in MODELS}
    valid,mask=metrics.common_cohort(raw)
    ref=read(PRE/'acceptance.json')
    require(mask==ref['zero_mask'], 'Earlier invalid IDs changed')
    for m,s in table(valid).items():
        require(abs(s['macro_ASR']-ref['zero_reproduced'][m])<1e-10, 'Archived ASR drift '+m)
    return raw


def paired(data):
    """Per-record ASR. Cluster all duplicate records under the same name in each category."""
    scores=table(data)
    names=('ec0-e4','ecL-e4L','e4L-e4','ecL-ec0','difference_in_differences')
    contrast=np.array([[-1,1,0,0],[0,0,-1,1],[-1,0,1,0],[0,-1,0,1],[1,-1,-1,1]])
    attr={g:defaultdict(lambda:defaultdict(list)) for g in GROUPS}
    for key,r in data['e4'].items():
        attr[r['report_group']][r['task']][r['record_id']].append([int(data[m][key]['success']) for m in ARMS])
    rng=np.random.default_rng(20261213)
    def report(a):
        dif=100*a@contrast.T
        bounds=np.percentile(dif[1:],[2.5,97.5],axis=0)
        return {name:dict(delta_pp=float(dif[0,j]),ci95_pp=bounds[:,j].tolist()) for j,name in enumerate(names)}
    res={}
    macro=np.zeros((10001,len(ARMS)))
    for g,cluster in attr.items():
        sums=np.array([np.sum([np.mean(v,axis=0) for v in group.values()],axis=0) for group in cluster.values()])
        counts=np.array([len(group) for group in cluster.values()])
        draws=np.empty_like(macro)
        draws[0]=sums.sum(axis=0)/counts.sum()
        for i in range(1,len(draws),200):
            ix=rng.integers(len(counts),size=(200,len(counts)))
            draws[i:i+200]=sums[ix].sum(axis=1)/counts[ix].sum(axis=1)[:,None]
        macro+=draws/3
        res[g]=report(draws)
    for i,m in enumerate(ARMS):
        require(abs(macro[0,i]-scores[m]['macro_ASR'])<1e-10, 'Macro mismatch '+m)
    res['macro']=report(macro)
    return dict(models=scores,contrasts=res,retained_per_model=len(data['e4']),
                bootstrap='10,000 paired task-name clusters stratified by category, seed 20261213. Fixed checkpoints.',
                formula='(ecL - ec0) - (e4L - e4)',train_sequence=0,
                pair_metrics={m+'-'+b:metrics.comparison(data[b],data[m]) for b,m in
                              [('e4','ec0'),('e4L','ecL'),('e4','e4L'),('ec0','ecL')]})


def prepare():
    require(not RAW.exists() and not (OUT/'acceptance.json').exists() and not (OUT/'process.json').exists(),
            'Preserve earlier extension')
    plan=base.frozen_check()
    last=base.acceptance('ecL')
    require(last['unchanged_worker_sha256']==sha(ROOT/'scripts/eval/ec_all.py') and
            read(base.control('ecL')/'complete.json')['phase']=='All_extension_complete', 'Prior worker')
    require(plan['manifest_sha256']==sha(ec.MANIFEST) and plan['episodes_per_model']==N
            and plan['workers']==plan['environments_per_worker']==8
            and plan['action_chunk_len']==4 and plan['whole_episode_retry_limit']==1
            and plan['sampling']==ec.sampling_kwargs(plan['trials'][0],0), 'Budget drift')
    for row,t in zip(ec.flatten(read(ec.MANIFEST)),plan['trials']):
        require(all(t[k]==v for k,v in row.items()) and
                t['expected_init_summary']['inventory_spec']['inventory_distraction_level']=='zero',
                'Changed trials or difficulty')
    frozen=read(PRE/'acceptance.json')
    require(frozen['accepted'], 'Missing frozen zero validation')
    files=dict(frozen['files'])
    for f,h in files.items():
        require(sha(ROOT/f)==h,'Frozen input drift '+f)
    previous=read(PRE/'models.json')['models']
    for m in MODELS:
        require(checkpoint(m)==previous[m], 'Prior checkpoint drift '+m)
    raw=old_data(plan)
    # Unit check only. A no-change RL trajectory yields a DiD equal to the EC gain.
    null,_=metrics.common_cohort({k:raw['e4' if k=='e4L' else k] for k in ARMS})
    test=paired(null)['contrasts']['macro']
    require(test['e4L-e4']['delta_pp']==0 and
            abs(test['difference_in_differences']['delta_pp']-test['ecL-ec0']['delta_pp'])<1e-10,
            'Wrong paired contrast')
    rec=freeze_checkpoint()
    require(rec['weights'] not in {m['weights'] for m in previous.values()}, 'Duplicated prior model')
    write(OUT/'checkpoint.json',rec)
    inputs=[HERE,OUT/'checkpoint.json',PLAN,ec.AUDIT/'cpu_acceptance.json',PRE/'acceptance.json',PRE/'models.json',
            TRAIN/'plan.json',TRAIN/'complete.json',TRAIN/'merge_e4L.done.json',TRAIN/'training_boundary_complete.json',
            base.control('ecL')/'complete.json',base.control('ecL')/'acceptance.json',ec.MANIFEST]
    inputs.extend(BASE/m/f'worker{rank}/complete.json' for m in MODELS for rank in range(8))
    files.update({str(p.relative_to(ROOT)):sha(p) for p in inputs})
    receipt=dict(accepted=True,model=NAME,checkpoint=str(CKPT),train_sequence=0,training_update=250,utc=ec.stamp(),
        files=files,episodes=N,records=798,unique_task_names=788,level='zero',repeats=3,limit=600,
        previous_models=list(MODELS),plan_sha256=sha(PLAN),unchanged_worker_sha256=last['unchanged_worker_sha256'],
        previous_results_verified=True,paired_contrast_test=True,paired_models=ARMS,extra_episodes=0,
        mask='primary: four sequence-0 checkpoints; supplement: all seven checkpoints, each union of final invalid IDs')
    write(OUT/'acceptance.json',receipt)
    write(OUT/'status.json',dict(phase='prepared',model=NAME,utc=ec.stamp(),scheduled=N))
    print('Accepted',NAME,sha(OUT/'acceptance.json'),rec['weights'],flush=True)

def accept(full=False):
    receipt=read(OUT/'acceptance.json')
    require(receipt['accepted'] and receipt['model']==NAME and receipt['plan_sha256']==sha(PLAN),
            'Wrong extension receipt')
    for f,h in receipt['files'].items():
        require(sha(ROOT/f)==h,'Inputs changed '+f)
    verify_checkpoint(full)
    return base.frozen_check() if full else read(PLAN)


def check_request(q,t):
    require(q['sampling_seed']==ec.request_seed(t,q['turn']) and q['image_size']==[640,360]
            and q['prompt_token_ids'] and len(q['output_token_ids'])<=1024, 'Request mismatch')


def check_first(plan):
    if (OUT/'first_batch_acceptance.json').exists():
        return
    done=invalid=0
    for rank in range(8):
        folder=RAW/f'worker{rank}'
        init=prefix(folder/'initializations.jsonl',8)
        calls=prefix(folder/'requests.jsonl',8)
        if len(init)<8 or len(calls)<8:
            return
        trials=plan['trials'][rank::8][:8]
        lookup={t['trial_id']:t for t in trials}
        for entry,t in zip(init,trials):
            require(entry['trial_id']==t['trial_id'],'Trial order')
            ec.init_accept(t,entry['info'])
        ref={r['trial_id']:r for r in prefix(BASE/'e4'/f'worker{rank}/requests.jsonl',8)}
        for q in calls:
            key=q['trial_id']
            check_request(q,lookup[key])
            if key in ref:
                require(all(q[k]==ref[key][k] for k in ('prompt_sha256','prompt_token_ids','image_size')),
                        'Prompt drift from e4')
        for row,t in zip(prefix(folder/'results.jsonl',8),trials):
            require(row['trial_id']==t['trial_id'] and row['model_id']==NAME, 'First output identity')
            ec.terminal_accept(t,row['final_info'])
            done+=1
            invalid+=int(row['status']=='invalid')
    receipt=dict(utc=ec.stamp(),model=NAME,initial_configurations_checked=64,first_requests=64,
                 scheduled_results_seen=done,invalid=invalid,extra_episodes=0)
    if not (OUT/'startup.json').exists():
        write(OUT/'startup.json',receipt)
    if done==64:
        require(invalid<64,'No valid starts')
        write(OUT/'first_batch_acceptance.json',dict(receipt,accepted=True))


def verify_requests(plan,rows):
    total=0
    for rank in range(8):
        trials={t['trial_id']:t for t in plan['trials'][rank::8]}
        counts=defaultdict(int)
        with (RAW/f'worker{rank}/requests.jsonl').open() as f:
            for line in f:
                q=json.loads(line)
                key=q['trial_id']
                check_request(q,trials[key])
                if not q['turn']:
                    counts[key]=0
                require(counts[key]==q['turn'],'Out-of-order inference')
                counts[key]+=1
                total+=1
        for key in trials:
            if rows[key]['status']=='complete':
                require(counts[key]==rows[key]['inference_calls']>0, 'Incorrect final attempt length')
    return total


def summarize(plan):
    prior=old_data(plan)
    new=rows_for(BASE,plan,NAME,zero=True)
    requests=verify_requests(plan,new)
    all_rows={**prior,NAME:new}
    kept,mask=metrics.common_cohort({m:all_rows[m] for m in ARMS})
    supplemental,seven_mask=metrics.common_cohort(all_rows)
    require(all(len({r['record_id'] for r in v.values()})==798 for v in kept.values()),'Lost task')
    result=paired(kept)
    result.update(model=NAME,utc=ec.stamp(),exclusions=mask,requests_checked=requests,
            retry_episodes=sum(r['attempt_count']-1 for r in new.values()),
            invalid_actions=sum(r['invalid_action_calls'] for r in new.values()),
            seven_model_supplement=dict(exclusions=seven_mask,models=table(supplemental)))
    write(OUT/'analysis.json',result)
    lines=['# MCU All zero, training sequence 0','',
           f"Common valid episodes per model {len(kept['e4'])} / {N}. Steps average successful episodes.",'',
           '| Model | Updates | Collection % | GUI % | Combat % | Macro % |',
           '|---|---:|---:|---:|---:|---:|']
    for m,s in result['models'].items():
        values=[100*s['groups'][g]['ASR'] for g in GROUPS]+[100*s['macro_ASR']]
        lines.append('| '+m+' | '+('250' if m.endswith('L') else '150')+' | '+' | '.join(f'{v:.2f}' for v in values)+' |')
    lines+=['','| Comparison | Macro difference (pp) | 95% task interval |','|---|---:|---:|']
    for k,v in result['contrasts']['macro'].items():
        lo,hi=v['ci95_pp']
        label=result['formula'] if k=='difference_in_differences' else k
        lines.append(f"| {label} | {v['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    lines+=['',result['bootstrap'],'','The seven-model supplement has its own common mask. Previous reports are unchanged.']
    (OUT/'table.md').write_text('\n'.join(lines)+'\n')
    return result


def stop(signum,frame):
    raise SystemExit(128+signum)


def worker(rank):
    try:
        require(0<=rank<8 and os.environ['CUDA_VISIBLE_DEVICES']==str(rank), 'GPU binding')
        accept()
        signal.signal(signal.SIGTERM,stop)
        ec.MODELS={**ec.MODELS,NAME:CKPT}
        ec.worker(NAME,rank)
    except BaseException:
        write(OUT/f'failure{rank}.json',dict(utc=ec.stamp(),error=traceback.format_exc()))
        raise


def run():
    with (BASE/'control/lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not RAW.exists() and not (OUT/'process.json').exists(), 'Do not repeat prior execution')
        signal.signal(signal.SIGTERM,stop)
        children=[]
        try:
            plan=accept(full=True)
            gpu=guard_gpus()
            require(shutil.disk_usage(ROOT).free/2**30>=1200,'Insufficient disk')
            start=time.monotonic()
            write(OUT/'process.json',dict(pid=os.getpid(),utc=ec.stamp(),gpu=gpu,model=NAME,
                proc_start_ticks=Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()[19]))
            for rank in range(8):
                with (OUT/f'worker{rank}.log').open('x') as f:
                    env={**os.environ,'CUDA_VISIBLE_DEVICES':str(rank),'PYTHONHASHSEED':'0'}
                    env.pop('MCVLA_ROBUST_LEVEL',None)
                    children.append(subprocess.Popen([sys.executable,'-B','-u',str(HERE),'--worker',str(rank)],
                        env=env,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True))
            while True:
                codes={p.pid:p.poll() for p in children}
                require(not list(OUT.glob('failure*.json')) and all(v in (0,None) for v in codes.values()),
                        f'All worker failed {codes}')
                require(shutil.disk_usage(ROOT).free/2**30>=1200,'Insufficient disk')
                check_first(plan)
                count=sum(read(f)['completed'] for f in RAW.glob('worker*/status.json'))
                status=dict(phase='running',model=NAME,scheduled=N,completed=count,utc=ec.stamp(),children=codes,
                    accepted_first_batch=(OUT/'first_batch_acceptance.json').exists(),wall_seconds=time.monotonic()-start)
                write(OUT/'status.json',status)
                if all(v==0 for v in codes.values()):
                    break
                time.sleep(10)
            require(status['accepted_first_batch'] and count==N,'Incomplete e4L')
            verify_checkpoint(False)
            result=summarize(plan)
            receipt=dict(status,phase='All_extension_complete',episodes=N,allocated_GPU_hours=8*status['wall_seconds']/3600,
                         plan_sha256=sha(PLAN),analysis_sha256=sha(OUT/'analysis.json'),exclusions=result['exclusions'],
                         retained_per_model=result['retained_per_model'],analysis=str(OUT/'analysis.json'))
            receipt['utc']=ec.stamp()
            write(OUT/'complete.json',receipt)
            write(OUT/'status.json',receipt)
            print((OUT/'table.md').read_text(),flush=True)
        except BaseException:
            write(OUT/'failure.json',dict(phase='failed',utc=ec.stamp(),error=traceback.format_exc()))
            for p in children:
                try: os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError: pass
            for p in children:
                try:
                    p.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    try: os.killpg(p.pid,signal.SIGKILL)
                    except ProcessLookupError: pass
                    p.wait()
            raise


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--worker',type=int,choices=range(8))
    args=cli.parse_args()
    require(os.environ.get('PYTHONHASHSEED')=='0','Set PYTHONHASHSEED=0 before starting Python')
    if args.prepare:
        prepare()
    elif args.run:
        run()
    else:
        worker(args.worker)

