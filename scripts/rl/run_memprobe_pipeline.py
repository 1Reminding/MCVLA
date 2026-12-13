"""Run the authorized memprobe stages and c0gb, with persistent acceptance gates.

Attach to the already-started collection queues recorded in collection_launch.json.
All GPU stages are sequential. CPU analysis may run during c0gb. On failure, keep
artifacts and write STOP; never silently reduce coverage or change settings.
"""
from __future__ import annotations
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]
AUDIT=ROOT/'outputs/rl_runs/_launch/memprobe_audit'
RUNS=ROOT/'outputs/rl_runs'
MODEL=RUNS/'c0g/hf/step_150'
DATA=ROOT/'outputs/sft/memprobe_data.jsonl'
PYTHON=ROOT/'.venv-rl/bin/python'
STATUS={'phase':'starting','completed':[], 'children':[]}
BASE_ENV=os.environ.copy()
BASE_ENV.update(MCVLA_HISTORY='',MCVLA_HINT='',MCVLA_DUMP_DIR='',MCVLA_SCHED='',MCVLA_SCHED_HINT='',MCVLA_PROMPT_SWAP='',MCVLA_DELTA_W='')
BASE_ENV['PYTHONPATH']=str(ROOT/'third_party/GROW/third_party/OpenHA/CrossAgent/MTRL')+':'+BASE_ENV.get('PYTHONPATH','')
_log_offset=0
_seen_validation=False
_seen_train_end=False


def now():return dt.datetime.now(dt.timezone.utc).isoformat()

def disk():return round(shutil.disk_usage(ROOT).free/2**30,1)

def event(name, **data):
    record={'event':name,'utc':now(),'client_time':dt.datetime.now(ZoneInfo('America/Los_Angeles')).isoformat(),'disk_free_GiB':disk(),**data}
    with (AUDIT/'events.jsonl').open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
    with (ROOT/'docs/codex_log.md').open('a') as f:f.write('\n- memprobe '+json.dumps(record,ensure_ascii=False)+'\n')
    print(json.dumps(record,ensure_ascii=False),flush=True)


def snapshot(**data):
    STATUS.update(data,observed_utc=now(),disk_free_GiB=disk())
    tmp=AUDIT/'status.json.tmp';tmp.write_text(json.dumps(STATUS,indent=2,ensure_ascii=False)+'\n');tmp.replace(AUDIT/'status.json')


def disk_gate():
    if disk()<500:raise RuntimeError('Less than 500 GiB free: refusing to start next stage')


def alive(record):
    try:
        fields=Path(f'/proc/{record["pid"]}/stat').read_text().rsplit(')',1)[1].split()
        return fields[0]!='Z' and fields[19]==str(record['proc_start_ticks'])
    except FileNotFoundError:return False


def poll_c0gb():
    global _log_offset,_seen_validation,_seen_train_end
    log=RUNS/'c0gb/train.log'
    if log.exists():
        with log.open() as f:
            f.seek(_log_offset)
            for line in f:
                if 'step:0 ' in line and 'val/success_rate:' in line and not _seen_validation:
                    clean=re.sub(r'\x1b\[[0-9;]*[A-Za-z]','',line).strip()
                    event('c0gb_step0_validation',metrics=clean);_seen_validation=True
            _log_offset=f.tell()
    checkpoint=RUNS/'c0gb/ckpt/latest_checkpointed_iteration.txt'
    if checkpoint.exists():
        raw=checkpoint.read_text().strip(); step=int(raw) if raw.isdecimal() else None
        STATUS['c0gb_checkpoint_step']=step
        if step is not None and step>=150 and not _seen_train_end:
            event('c0gb_training_complete',checkpoint_step=step);_seen_train_end=True


def start(name,cmd,env=None,cwd=ROOT):
    disk_gate()
    log=AUDIT/(name+'.log')
    with log.open('x') as out:
        proc=subprocess.Popen([str(c) for c in cmd],cwd=cwd,env={**BASE_ENV,**(env or {})},stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    record={'name':name,'pid':proc.pid,'log':str(log),'command':[str(c) for c in cmd]}
    STATUS['children'].append(record);snapshot(phase=name)
    event(name+'_started',pid=proc.pid,log=str(log))
    return proc


def finish(name,proc):
    while proc.poll() is None:
        poll_c0gb();snapshot(phase=name)
        time.sleep(30)
    if proc.returncode:raise RuntimeError(f'{name} exited {proc.returncode}; inspect {AUDIT/name}.log')
    STATUS['completed'].append(name);snapshot();event(name+'_complete')


def run(name,cmd,**kwargs):
    proc=start(name,cmd,**kwargs);finish(name,proc)


def check(name,command,*args):
    run(name,[PYTHON,ROOT/'scripts/rl/check_memprobe.py',command,*args],cwd=ROOT/'third_party/GROW/third_party/OpenHA')


def sft(label,seed=0):
    suffix='' if seed==0 else str(seed)
    out=ROOT/f'outputs/sft/memprobe_{label.lower()}{suffix}'
    if out.exists():raise RuntimeError(f'Refusing to overwrite SFT output {out}')
    cmd=['bash','scripts/sft/run_rft.sh',DATA,out,'--lr','3e-6','--epochs','1','--per-device-bs','4','--grad-accum','2','--max-len','1536' if label=='A' else '2560','--seed',str(seed)]
    if label=='B':cmd+=['--history']
    run('sft_'+label+suffix,cmd,env={'GROW_MODEL_OVERRIDE':str(MODEL),'NGPU':'8'})
    a=json.loads((out/'rft_args.json').read_text())
    expected={'lr':3e-6,'epochs':1.,'per_device_bs':4,'grad_accum':2,'max_len':1536 if label=='A' else 2560,'seed':seed,'history':label=='B','max_steps':-1}
    if any(a.get(k)!=v for k,v in expected.items()):raise RuntimeError(f'SFT arguments changed: {a}')
    if Path(a['model']).resolve()!=MODEL.resolve():raise RuntimeError('Wrong SFT starting checkpoint')
    if hashlib.sha256(DATA.read_bytes()).hexdigest()!=STATUS['data_sha256']:raise RuntimeError('Shared SFT sample file changed')
    if not (out/'model.safetensors.index.json').exists() and not (out/'model.safetensors').exists():raise RuntimeError('SFT model missing')
    event('sft_'+label+suffix+'_accepted',samples=STATUS['samples'],max_sequence_length=STATUS['lengths'][label]['max_sequence_length'],p99_sequence_length=STATUS['lengths'][label]['p99_sequence_length'],sample_keys_md5=STATUS['lengths'][label]['sample_keys_md5'],truncated_samples=0)
    return out


def evaluate(name,path,history):
    run('eval_'+name,['bash','scripts/rl/eval_clean.sh',name,path],env={'MCVLA_HISTORY':'1' if history else ''})
    check('check_eval_'+name,'evaluation','--name',name,'--ref','c0g')


def analysis(name,names,ref):
    run(name,[PYTHON,'scripts/rl/analyze_clean.py','--name',*names,'--ref',ref,'--out',AUDIT/(name+'.json')])


def main():
    stop_marker=AUDIT/'STOP_REQUESTED.json'
    if stop_marker.exists():
        raise SystemExit(f'Pipeline intentionally stopped; do not resume the retired queue. See {stop_marker}')
    AUDIT.mkdir(parents=True,exist_ok=True)
    lock=(AUDIT/'pipeline.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit("A memprobe pipeline is already running")
    frozen=json.loads((AUDIT/'preflight.json').read_text())['files']
    for f in ('configs/mem_probe_tasks.json','configs/mem_probe_meta.json'):
        if hashlib.sha256((ROOT/f).read_bytes()).hexdigest()!=frozen[f]:raise RuntimeError('Fixed task input changed')
    if not (AUDIT/'smoke_acceptance.json').exists():raise RuntimeError('Missing collection smoke acceptance')
    records=json.loads((AUDIT/'collection_launch.json').read_text())
    manifest={'collection_tasks':506,'collection_episodes_per_task':8,'collection_total':4048,'collection_seed_base':80000001,'collection_chunks':64,'sft_base':str(MODEL),'sft_seed':0,'optional_second_seed':1,'learning_rate':3e-6,'epochs':1,'effective_batch':64,'max_len_A':1536,'max_len_B':2560,'history_actions':8,'history_offsets':[32,8,2],'history_image_size':[320,180],'current_image_size':[640,360],'eval_raw_per_model':2392,'eval_unseen':137*8,'eval_trained':138*8,'c0gb_steps':150,'c0gb_train_seq':1,'c2v':False}
    (AUDIT/'plan.json').write_text(json.dumps(manifest,indent=2)+'\n')
    event('pipeline_attached',collection_pids=[r['pid'] for r in records],fixed_collection_episodes=4048)
    halfway=False
    while any(alive(r) for r in records):
        frames=list((RUNS/'memprobe_frames').glob('*/meta.json'))
        completed_chunks=0;episodes=0
        for k in range(64):
            f=RUNS/f'eval_r2_grow_s0_memprobe_c{k}/episodes.jsonl'
            if f.exists():
                lines=f.read_text().splitlines();n=sum('"split": "val"' in s for s in lines);episodes+=n
                if n==(8 if k<58 else 7)*8:completed_chunks+=1
        snapshot(phase='collection',collection={'episodes_logged':episodes,'completed_frame_metadata':len(frames),'completed_chunks':completed_chunks,'target_episodes':4048,'queues_alive':[r['slot'] for r in records if alive(r)]})
        if len(frames)>=2024 and not halfway:event('collection_halfway',frame_episodes=len(frames),logged_episodes=episodes);halfway=True
        time.sleep(30)
    check('check_collection','collection')
    collection=json.loads((AUDIT/'collection_acceptance.json').read_text());event('collection_accepted',report=collection)
    if DATA.exists():raise RuntimeError(f'Refusing to overwrite existing training data {DATA}')
    run('build_data',[PYTHON,'scripts/sft/build_rft_data.py','--frames',RUNS/'memprobe_frames','--out',DATA])
    STATUS['data_sha256']=hashlib.sha256(DATA.read_bytes()).hexdigest()
    check('check_lengths','lengths')
    lengths=json.loads((AUDIT/'sft_preflight.json').read_text())['modes']
    STATUS['lengths']=lengths;STATUS['samples']=lengths['A']['samples'];snapshot()
    if lengths['A']['sample_keys_md5']!=lengths['B']['sample_keys_md5']:raise RuntimeError('Unpaired SFT data')
    # Check before SFT as well, so a prompt error never wastes training compute.
    check('check_prompts_before_sft','prompts')
    a=sft('A');b=sft('B')
    check('check_prompts_before_eval','prompts')
    evidence=json.loads((AUDIT/'prompt_consistency.json').read_text())
    if evidence['data_sha256']!=STATUS['data_sha256'] or not evidence['token_ids_equal']:raise RuntimeError('Invalid prompt consistency evidence')
    event('prompt_consistency_accepted',random_samples_per_mode=20,total_checks=len(evidence['checks']),pixels_equal=evidence['pixels_equal'])
    evaluate('ma',a,False);evaluate('mb',b,True)
    # Start c0gb immediately after both complete evaluations, before CPU analysis.
    c0gb=start('c0gb',['bash','-c','source scripts/rl/stage2_queue.sh\nunset GROW_MODEL_OVERRIDE\nexport MCVLA_HISTORY=\nrun_arm c0gb base GROW configs/clean_sched_prior_grow.json c0b 1'])
    analysis('analyze_ma_mb_vs_c0g',['ma','mb'],'c0g')
    analysis('analyze_mb_vs_ma',['mb'],'ma')
    report=json.loads((AUDIT/'analyze_mb_vs_ma.json').read_text())
    values=report['mb']['unseen_vs_ma']['weighted'];delta=100*(values[1]-values[0])
    STATUS['unseen_B_minus_A_pp']=delta;STATUS['repeat_seed_required']=1.5<=delta<=4.5
    event('primary_analysis_ready',unseen_B_minus_A_pp=delta,repeat_seed_required=STATUS['repeat_seed_required'],full_outputs=[str(AUDIT/'analyze_ma_mb_vs_c0g.log'),str(AUDIT/'analyze_mb_vs_ma.log')])
    features=start('memory_features',[PYTHON,'scripts/analysis/memprobe_features.py','--workers','8'])
    finish('c0gb',c0gb)
    check('check_eval_c0b','evaluation','--name','c0b','--ref','c0g')
    analysis('analyze_c0b_vs_c0g',['c0b'],'c0g')
    run('analyze_stage2_seeds',[PYTHON,'scripts/rl/analyze_seeds.py','--arm','c2g','c2b','--base','c0g','c0b','--out',AUDIT/'analyze_stage2_seeds.json'])
    finish('memory_features',features)
    if STATUS['repeat_seed_required']:
        event('borderline_repeat_started',data_order_seed=1)
        a1=sft('A',1);b1=sft('B',1)
        check('check_prompts_before_repeat_eval','prompts')
        evaluate('ma1',a1,False);evaluate('mb1',b1,True)
        analysis('analyze_repeat_vs_c0g',['ma1','mb1'],'c0g')
        analysis('analyze_mb1_vs_ma1',['mb1'],'ma1')
        run('analyze_memprobe_seeds',[PYTHON,'scripts/rl/analyze_seeds.py','--arm','mb','mb1','--base','ma','ma1','--out',AUDIT/'analyze_memprobe_seeds.json'])
    snapshot(phase='complete');event('all_authorized_stages_complete',decision='Await user interpretation; no history RL/H2 launched')


if __name__=='__main__':
    try:main()
    except Exception as exc:
        snapshot(phase='STOP',error=repr(exc));event('STOP',error=repr(exc));raise
