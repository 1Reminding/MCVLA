"""One-time restart after e4 and e4b completed on Mini. The only new workers are ec0 and e4L."""
import fcntl
import os
from pathlib import Path
import signal
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'scripts/eval'))
import ec_paper_followup as c
c.OUT=HERE
from ec_paper_followup import require,read,digest,write,now
inside=sys.argv[1:]==['mini','ec0']
sys.argv=[sys.argv[0],'mini']
import ec_mini_extra as m
q=m.q
orig=m.OUT
oldctl=q.ROOT/'outputs/eval/ec_paper_followup_8gpu_20261216'


def check():
    verify=read(HERE/'preflight.json')
    require(verify['accepted'] and verify['retained']==600 and verify['planned']=={'ec0':300,'e4L':2394},'Plan')
    require(verify['controller']==digest(Path(c.__file__)), 'Controller')
    for k,v in verify['pinned'].items():
        require(digest(c.ROOT/k)==v,k)
    for src in (oldctl,orig):
        before=read(src/'process.json')
        require(q.ticks(before['pid'])!=before.get('start_ticks',before.get('proc_start_ticks')), 'Prior job live')
    require('GPUs occupied' in read(orig/'failure.json')['error'], 'Unknown prior failure')
    require(not (orig/'mini/ec0').exists() and not (orig/'complete.json').exists(), 'Do not repeat ec0')
    require(not (c.ALL/'e4L').exists() and not (c.LONG/'process.json').exists(),'Do not repeat All')


def mini():
    check()
    with q.LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old=m.original_data()
        m.check_models()
        m.install()
        plan=q.load()
        require(plan==dict(read(m.ORIGINAL),models=m.EXTRA), 'Mini config differs')
        prior_time=0
        for model in ('e4','e4b'):
            d=orig/'mini'/model
            rc=read(d/'complete.json')
            require(rc['phase']=='model_complete' and rc['completed']==300 and rc['accepted_first_batch']
                    and set(rc['children'].values())=={0},'Previous Mini incomplete')
            old[model]=q.validate_rows(d,plan,model)
            prior_time+=rc['wall_seconds']
        require(not (orig/'mini/ec0').exists(), 'Output exists')
        start=time.monotonic()
        m.write(orig/'resume.json',dict(utc=now(),pid=os.getpid(),proc_start_ticks=q.ticks(os.getpid()),
                        new=['ec0'],retained=['e4','e4b'],controller=str(HERE),
                        archived_error=digest(orig/'failure.json'),plan_sha=m.sha(q.PLAN)))
        old['ec0']=q.run_model('ec0')
        require((orig/'mini/ec0/matched_inputs.json').is_file(),'No paired startup')
        report=m.score(old)
        report['utc']=now()
        dst=orig/'mini'
        with (dst/'table.md').open('x') as h:
            h.write(m.summary_table(report))
        m.write(dst/'analysis.json',report)
        elapsed=time.monotonic()-start
        done=dict(utc=now(),phase='mini_extra_complete',models=m.EXTRA,formal=900,combined=1800,
            retained_per_model=report['retained_per_model'],analysis_sha256=m.sha(dst/'analysis.json'),
            wall_seconds=elapsed+prior_time,prior_models_seconds=prior_time,resumed_seconds=elapsed,
            reserved_GPU_hours=(elapsed+prior_time)*8/3600,omitted='interrupted handoff and queue waiting time')
        m.write(orig/'complete.json',done)
        m.write(orig/'status.json',done)
        print((dst/'table.md').read_text(),flush=True)


def controller():
    with (HERE/'register.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (HERE/'process.json').exists(),'Already registered')
        check()
        signal.signal(signal.SIGINT,c.request_stop)
        signal.signal(signal.SIGTERM,c.request_stop)
        write('process',pid=os.getpid(),start_ticks=q.ticks(os.getpid()),jobs={'mini_ec0':300,'all_e4L':2394},
              prior=600,preflight=digest(HERE/'preflight.json'),source=digest(Path(__file__)))
        try:
            for job in ['mini','all_e4L']:
                while True:
                    state=c.wait_free(job)
                    with c.handoff(job,state) as ok:
                        if not ok:continue
                        require(not c.CANCEL,'Cancelled')
                        write(job+'_handoff',supervisor=state.get('supervisor'),prior_workers=state.get('workers'),checked=8)
                        if job=='mini':
                            check()
                            # Original process.json documents the two earlier completions. The new
                            # launch and status are written separately without replacing that file.
                            import subprocess
                            with (HERE/'mini.log').open('x') as stream:
                                child=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'mini','ec0'],
                                    cwd=c.ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
                                while child.poll() is None:
                                    try:
                                        live=read(orig/'status.json') if (orig/'mini/ec0').exists() else {}
                                        write('status',phase='executing',job='mini',model='ec0',pid=child.pid,
                                              scheduled=300,prior=600,detail=live if live.get('model')=='ec0' else {})
                                    except (OSError,ValueError) as err:
                                        print('status refresh',str(err),flush=True)
                                    try:child.wait(timeout=12)
                                    except subprocess.TimeoutExpired:pass
                                require(child.returncode==0,'Mini failed, see mini.log')
                            receipt=read(orig/'complete.json')
                            require(receipt['formal']==900 and receipt['combined']==1800 and
                                receipt['analysis_sha256']==digest(orig/'mini/analysis.json'),'Completion mismatch')
                            write('mini_done',completion=receipt)
                        else:
                            require((HERE/'mini_done.json').exists(),'No combined Mini')
                            require(read(orig/'complete.json')['analysis_sha256']==digest(orig/'mini/analysis.json'),'Mini drift')
                            c.launch(*[c.JOBS[1][k] for k in [0,1,3,4]])
                        break
            write('complete',phase='complete',scheduled=3294,resumed=2694,previously_completed=600)
            write('status',phase='complete',scheduled=3294,resumed=2694,previously_completed=600)
        except BaseException:
            error=dict(phase='stopped',error=traceback.format_exc())
            write('failure',**error)
            write('status',**error)
            raise

if __name__=='__main__':
    if inside:
        mini()
    else:
        controller()

