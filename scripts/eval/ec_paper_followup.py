"""Wait without allocating GPUs. Start only the two accepted, one-shot paper evaluations."""
import contextlib
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT/'outputs/eval'
OUT = EVAL/'ec_paper_followup_20261215'
MINI = EVAL/'ec_mcu_mini_extra_20261215'
ALL = EVAL/'ec_phase2_all'
LONG = ALL/'extensions/e4L'
GUARD = ROOT.parent/'gpu_idle_guard/gpu_idle_guard.py'
JOBS = [('mini', MINI, MINI/'preparation/acceptance.json', ['scripts/eval/ec_mini_extra.py','mini','run'],900),
        ('all_e4L', LONG, LONG/'acceptance.json', ['scripts/eval/ec_all_e4L.py','--run'],2394)]
CANCEL = False
CLEAN = {k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONHOME','LD_LIBRARY_PATH')}
def now():
    return datetime.now(timezone.utc).isoformat()


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def read(path):
    for n in range(9):
        try:
            return json.loads(path.read_text())
        except OSError as ex:
            if ex.errno != errno.ESTALE or n==8:
                raise
            time.sleep(n+1)


def write(name, **values):
    f = OUT/(name+'.json')
    temp = f.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(utc=now(),**values), indent=2, allow_nan=False)+'\n')
    temp.replace(f)


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def observe(action='status'):
    if not GUARD.is_file() and action=='status':
        return {}
    cmd=['/usr/bin/python3','-B',str(GUARD),action]
    if action=='status':
        cmd.append('--json')
    text = subprocess.check_output(cmd,env=CLEAN,cwd=GUARD.parent,text=True,timeout=45)
    if action=='status':
        return json.loads(text)
    print(now(),action,text.strip(),flush=True)


def devices():
    def query(opt):
        return subprocess.check_output(['/usr/bin/nvidia-smi','--query-'+opt,
               '--format=csv,noheader,nounits'],env=CLEAN,text=True,timeout=25).splitlines()
    data = [tuple(map(int,row.split(','))) for row in query('gpu=index,memory.used,utilization.gpu')]
    require(len(data)==8 and {d[0] for d in data}==set(range(8)), 'Expected eight GPUs')
    pids = {int(row) for row in query('compute-apps=pid') if row.strip()}
    return data,pids


def available(state,data,pids):
    # The idle service alone is eligible to stand down. Any other client blocks startup.
    if state.get('supervisor') and not state.get('fresh'):
        return False
    workers = {int(k):int(v) for k,v in state.get('workers',{}).items()}
    if pids - set(workers.values()):
        return False
    return all((i in workers and workers[i] in pids) or (mem<500 and util<5) for i,mem,util in data)


def unlocked():
    with (ALL/'control/lock').open('a') as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


def wait_free(job):
    streak=0
    while not CANCEL:
        try:
            state=observe()
            data,pids=devices()
            free=available(state,data,pids) and unlocked()
        except (OSError,subprocess.SubprocessError,ValueError,RuntimeError) as ex:
            write('status',phase='waiting_for_device_check',job=job,error=repr(ex))
            streak=0
            time.sleep(20)
            continue
        streak=streak+1 if free else 0
        write('status',phase='waiting_for_8_idle_gpus',job=job,ready_checks=streak,
              external_compute_processes=len(pids-set(state.get('workers',{}).values())),
              gpu_memory_MiB=[x[1] for x in data],gpu_util_pct=[x[2] for x in data],
              disk_free_GiB=round(shutil.disk_usage(ROOT).free/2**30))
        if streak>=3:
            return state
        time.sleep(15 if free else 25)
    raise SystemExit('Cancelled before job start')


@contextlib.contextmanager
def handoff(job,state):
    owner = state.get('supervisor')
    acquired=False
    try:
        # Recheck owner and external jobs just before requesting voluntary release.
        last = observe()
        ok = last.get('supervisor')==owner and available(last,*devices()) and unlocked()
        if ok and owner and not last.get('paused') and not last.get('pause_requested'):
            acquired=True
            observe('pause')
            after=observe()
            ok=after.get('supervisor')==owner and after.get('paused') and not after.get('workers')
        for _ in range(2):
            if not ok:
                break
            time.sleep(5)
            data,pids=devices()
            ok=not pids and available({},data,pids) and unlocked()
        yield ok
    finally:
        if acquired:
            info=observe()
            if info.get('supervisor')==owner and info.get('pause_requested'):
                observe('resume')
                write(job+'_guard_restored',supervisor=owner)


def request_stop(*args):
    global CANCEL
    CANCEL=True


def launch(name,workdir,cmd,total):
    require(shutil.disk_usage(ROOT).free/2**30>=1200,'Insufficient shared disk')
    require(not (workdir/'process.json').exists() and not (workdir/'complete.json').exists(),'Already started')
    write(name+'_start',command=cmd,scheduled=total)
    env=dict(os.environ,PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1')
    env.pop('CUDA_VISIBLE_DEVICES',None)
    with (OUT/(name+'.log')).open('x') as f:
        p=subprocess.Popen([str(ROOT/'.venv-rl/bin/python'),'-B','-u',*cmd],cwd=ROOT,env=env,
             stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        while p.poll() is None:
            status=workdir/'status.json'
            try:
                child=read(status) if status.exists() else {}
                write('status',phase='executing',job=name,pid=p.pid,scheduled=total,detail=child)
            except (ValueError,OSError) as ex:
                print(now(),'status refresh',repr(ex),flush=True)
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
    require(p.returncode==0 and (workdir/'complete.json').exists(),f'{name} exit {p.returncode}')
    done=read(workdir/'complete.json')
    if name=='mini':
        require(done['formal']==900 and done['combined']==1800 and done['models']==['e4','e4b','ec0']
                and done['analysis_sha256']==digest(workdir/'mini/analysis.json'),'Invalid Mini completion')
    else:
        require(done['phase']=='All_extension_complete' and done['episodes']==2394
                and done['analysis_sha256']==digest(workdir/'analysis.json')
                and (workdir/'table.md').exists(), 'Missing All output')
    write(name+'_done',completion=done)


def run():
    require(os.environ.get('PYTHONHASHSEED')=='0','Missing deterministic hash seed')
    OUT.mkdir(exist_ok=True)
    with (OUT/'register.lock').open('a') as local:
        fcntl.flock(local,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (OUT/'process.json').exists(),'Already registered')
        pinned={str(f.relative_to(ROOT)):digest(f) for job,d,r,c,n in JOBS for f in [r,ROOT/c[0]]}
        for job,d,r,c,n in JOBS:
            require(not any((d/f).exists() for f in ['process.json','complete.json','failure.json']),job+' already started')
        require(read(JOBS[0][2])['accepted'] and read(JOBS[0][2])['models']==['e4','e4b','ec0'],'Mini receipt')
        long_receipt=read(JOBS[1][2])
        require(long_receipt['accepted'] and long_receipt['model']=='e4L' and
                long_receipt['training_update']==250 and long_receipt['episodes']==2394
                and long_receipt['level']=='zero', 'All receipt')
        require(not (ALL/'e4L').exists(),'All results exist')
        signal.signal(signal.SIGTERM,request_stop)
        signal.signal(signal.SIGINT,request_stop)
        write('process',pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
              steps=[dict(name=j,episodes=n,path=str(d)) for j,d,_,_,n in JOBS],sha256=pinned)
        try:
            for name,workdir,receipt,cmd,total in JOBS:
                while True:
                    state=wait_free(name)
                    with handoff(name,state) as ok:
                        if not ok:
                            continue
                        require(not CANCEL,'Cancelled')
                        for k,v in pinned.items():
                            require(digest(ROOT/k)==v,'Pinned input changed '+k)
                        launch(name,workdir,cmd,total)
                        break
            write('complete',phase='complete',additional=3294)
            write('status',phase='complete',additional=3294)
        except BaseException:
            error=dict(phase='stopped',error=traceback.format_exc())
            write('failure',**error)
            write('status',**error)
            raise


def test():
    idle=[(i,0,0) for i in range(8)]
    busy=[(i,34000,40) for i in range(8)]
    f=dict(supervisor=1,fresh=True,workers={str(i):i+10 for i in range(8)})
    own=set(f['workers'].values())
    require(available({},idle,set()) and available(f,busy,own),'Idle test')
    require(not available(f,busy,own|{100}) and not available(f,idle,{100}),'Foreign process test')
    require(not available({},busy,set()) and not available(dict(f,fresh=False),busy,own),'Stale test')
    info=observe()
    gpu,pids=devices()
    print(now(), 'live readiness',available(info,gpu,pids),'compute processes',len(pids),'lock free',unlocked())


if __name__=='__main__':
    if sys.argv[1:]==['test']:
        test()
    elif sys.argv[1:]==['queue']:
        run()
    else:
        raise SystemExit('test|queue')

