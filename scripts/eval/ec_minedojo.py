"""MineDojo-300, three repetitions per task on the frozen Player-1 port."""
from collections import Counter,defaultdict
import csv
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np
from ec_robust_plan import ROOT,ec,read,sha,write,require
import analyze_ec_all as metrics

SUITE='minedojo300'
SELECTED=['GROW','ec1','ecL']
OUT=ROOT/'outputs/eval/ec_minedojo300_20261213'
PRE=OUT/'preparation'
PRIOR=ROOT/'outputs/eval/ec_mcu_mini_20261213'
AUDIT=ROOT/'outputs/analysis/ec_benchmark_audit_20261213'
RUNTIME=ROOT/'runtime/ec_minedojo300'
SRC=RUNTIME/'upstream'
JAR=RUNTIME/'minecraft/engine/build/libs/mcprec-6.13.jar'
SIM=ROOT/'scripts/eval/ec_dojo_sim.py'
COUNT,LIMIT=900,1000
SMOKE=('combat_chicken_plains_barehand','harvest_1_cobblestone_with_wooden_pickaxe')


def sampling_kwargs(t,turn):
    require(0<=turn<LIMIT,'Exceeded decision budget')
    return dict(temperature=1.0,top_p=.99,top_k=-1,max_tokens=1024,skip_special_tokens=False,
                seed=t['inference_seed']+2394*turn)


def inputs():
    return [JAR,SIM,AUDIT/'minedojo300_trial_plan.csv',AUDIT/'sources.json',PRE/'probe.json',
            PRE/'protocol_checks.json',PRE/'source_hashes.json',
            *[x for x in SRC.rglob('*') if x.is_file() and '__pycache__' not in x.parts]]


def schedule(probe=False):
    import ec_dojo_sim as adapter
    from player1.evaluation.minestudio.minedojo_ported.env_spec import compile_env_plan
    from player1.evaluation.minestudio.minedojo_ported.scorer import MineDojoPortedScorer
    from player1.evaluation.minestudio.minedojo_ported import load_compiled_manifest
    source=read(AUDIT/'sources.json')['TencentARC/Player-1']
    require(source['commit']=='be3ee399bb351d5a1b05ed8ad6af1dd727f57ff9','Version drift')
    for path,digest in source['files_sha256'].items():
        require(sha(SRC/path)==digest,'Upstream drift '+path)
    with (AUDIT/'minedojo300_trial_plan.csv').open() as f:
        ref={(r['task_id'],int(r['trial_index'])):r for r in csv.DictReader(f)}
    require(len(ref)==2400 and len(load_compiled_manifest()['tasks'])==1581,'Catalog mismatch')
    catalog=adapter.ledger(8 if probe else 3)
    trials=[]
    for trial in catalog:
        key=trial.task_id
        rep=trial.trial_index
        if probe and (rep!=7 or key not in SMOKE):
            continue
        check=ref[key,rep]
        require(0<=rep<(8 if probe else 3) and (trial.world_seed,trial.task_rng_seed,trial.category,trial.max_decisions)
                == (int(check['world_seed']),int(check['task_rng_seed']),check['category'],LIMIT),'Wrong seed or category')
        p=compile_env_plan(dict(trial.task,task_rng_seed=trial.task_rng_seed,world_seed=trial.world_seed,max_decisions=LIMIT))
        require(p.world_seed==trial.world_seed and p.task_rng_seed==trial.task_rng_seed and p.max_decisions==LIMIT
            and p.episode_horizon_ticks==LIMIT and p.protocol_identity()['action_duration_ms']==50,'Tick/seed mismatch')
        goal=trial.task['target']
        require(goal['baseline']=='post_initialization' and (goal['kind']=='inventory_delta' if trial.category=='harvest'
            else goal['kind']=='stat_delta' and goal['stat']=='kill_entity'),'Wrong event')
        scorer=MineDojoPortedScorer(trial.task)
        obj=goal['objects'][0].split(':')[-1]
        def mock(n):
            return {'kill_entity':{obj:n}} if trial.category=='combat' else {'inventory':{'0':{'type':obj,'quantity':n}}}
        require(not scorer.reset(mock(4)).success and not scorer.step(mock(4+goal['gte']-1)).success and
                scorer.step(mock(4+goal['gte'])).success, 'Threshold mismatch')
        i=len(trials)
        trials.append(dict(trial_id=trial.rollout_id,task_name=key,record_id=key,trial_index=i,repeat_index=rep,
            world_seed=p.world_seed,reset_seed=p.task_rng_seed,inference_seed=(2040000019 if probe else 2030000019)+i,
            report_group=trial.category,instruction=trial.instruction,goal=goal,plan_sha256=adapter.identity(p.to_dict())))
    n=len(trials)
    require(n==(2 if probe else COUNT) and len({t['trial_id'] for t in trials})==n and
            len({(t['world_seed'],t['reset_seed']) for t in trials})==n,'Trial mismatch')
    if not probe:
        require(Counter(t['report_group'] for t in trials)==dict(combat=600,harvest=300)
            and set(Counter(t['task_name'] for t in trials).values())=={3},'Wrong suite')
    return dict(suite=SUITE,models=SELECTED,upstream=source['commit'],repeats=1 if probe else 3,
            maximum_steps=LIMIT,episodes_per_model=n,world_version='1.16.5',native_ms=50,
            render_size=[864,480],input_size=[640,360],instruction='original prompt without guidance',
            recipe=dict(action_chunk=4,history=0,workers=8,environments_per_worker=8,tp=1,
                whole_episode_retry_limit=1,request_seed_stride=2394,sampling=sampling_kwargs(trials[0],0)),
            trials_sha256=ec.signature(trials),trials=trials)


def verify_initial(t,info):
    if info.get('infra_error'):
        return
    require((info['rollout_id'],info['task_id'],info['world_seed'],info['task_rng_seed'],info['plan_sha256'])==
           (t['trial_id'],t['task_name'],t['world_seed'],t['reset_seed'],t['plan_sha256']),'Unexpected environment')
    require(info['image_size']==[864,480] and info['initial_tick']==0 and not info['initial_success'] and
            info['initial_state_sha256']==ec.signature(info['initial_state']),'Startup contract')
    key='kill_entity' if t['report_group']=='combat' else 'inventory'
    require(info['initial_state'][key] is not None, 'Missing baseline')


def terminal(t,info):
    n=info['step_count']
    require(0<=n<=LIMIT and info['eval_retry_count'] in (0,1),'Tick or retry count')
    if info.get('infra_error'):
        require(info['eval_invalid'] and info['eval_retry_count']==1 and not info['won'] and info['error_reason'],
                'Improper invalid episode')
        return
    verify_initial(t,info['initial'])
    s=info['evaluation']
    require(0<n==s['elapsed_steps'] and s['task_id']==t['task_name'] and s['category']==t['report_group']
            and s['success']==info['won'] and s['criteria'],'Wrong score')
    require(info['won'] or n==LIMIT or info['terminated'] or info['truncated'],'Short episode')
    require(info['terminal_reason']==reason(info),'Incorrect terminal reason')


def reason(info):
    return 'success' if info['won'] else 'time_limit' if info['step_count']==LIMIT else 'environment_end'


class Slot:
    def __init__(self,slot,folder,probe):
        self.slot,self.folder,self.probe=slot,folder,probe
        self.proc=self.conn=None

    def open(self):
        parent,child=socket.socketpair()
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','MINESTUDIO_DIR':str(RUNTIME/'minecraft'),
             'MCVLA_RUN_TAG':f'dojo_{self.slot}_{os.getpid()}','LP_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
        try:
            self.proc=subprocess.Popen([sys.executable,'-u',str(SIM),str(child.fileno()),str(self.slot),
                    'probe' if self.probe else 'formal'],cwd=ROOT,env=env,pass_fds=(child.fileno(),),
                    start_new_session=True,stdin=subprocess.DEVNULL)
            self.conn=Connection(parent.detach())
        finally:
            child.close()
            parent.close()

    def close(self):
        if self.conn is not None:
            try:
                self.conn.send(('close',None))
            except OSError:
                pass
            self.conn.close()
            self.conn=None
        if self.proc is not None:
            try:
                self.proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
            self.proc=None

    def rpc(self,op,arg):
        if self.conn is None:
            require(op=='reset', 'Disconnected mid-run')
            self.open()
        try:
            self.conn.send((op,arg))
            if not self.conn.poll(1800):
                raise TimeoutError('No simulator reply')
            code,img,value=self.conn.recv()
        except (EOFError,OSError) as exc:
            code,img,value='infra',None,repr(exc)
        if code=='fatal':
            raise RuntimeError(value)
        if code=='infra':
            self.close()
            return None,dict(infra_error=True,error_reason=value)
        require(code=='ok' and img.shape==(360,640,3),'Bad frame')
        return img,value

def batch(trials,slots,pool,policy,record_initial,folder):
    active=set(range(len(trials)))
    start=time.monotonic()
    replies={}
    initial={}
    calls=Counter()
    invalid=Counter()
    attempts=Counter()
    final={}

    def reset(indices):
        def one(i):
            return slots[i].rpc('reset',trials[i]['trial_id'])
        for i,(img,info) in zip(indices,pool.map(one,indices)):
            calls[i]=invalid[i]=0
            info['eval_retry_count']=attempts[i]
            verify_initial(trials[i],info)
            record_initial(i,trials[i],info)
            initial[i]=info
            replies[i]=(img,info)

    reset(sorted(active))
    while active:
        retry=[]
        for i in sorted(active):
            _,info=replies[i]
            if info.get('infra_error'):
                with (folder/'infra_attempts.jsonl').open('a') as f:
                    f.write(json.dumps(dict(utc=ec.stamp(),trial_id=trials[i]['trial_id'],attempt=attempts[i],
                        completed_inferences=calls[i],reason=info['error_reason']))+'\n')
                if attempts[i]==0:
                    attempts[i]=1
                    retry.append(i)
                else:
                    final[i]=dict(info,eval_invalid=True,eval_retry_count=1,won=False,step_count=0,terminal_reason='infra_error')
                    active.remove(i)
        if retry:
            reset(retry)
            continue
        if not active:
            break
        order=sorted(active)
        requests=[(trials[i],replies[i][0],calls[i],attempts[i]) for i in order]
        actions=policy(requests)
        require(len(actions)==len(order),'Request count')
        work={}
        for i,(chunk,ok) in zip(order,actions):
            require(len(chunk)<=4,'Long action')
            calls[i]+=1
            invalid[i]+=int(not ok)
            work[i]=chunk or [{}]
        def step(i):
            return slots[i].rpc('step',work[i])
        for i,(img,info) in zip(order,pool.map(step,order)):
            before=replies[i][1].get('step_count',0)
            replies[i]=(img,info)
            if info.get('infra_error'):
                continue
            require(before<info['step_count']<=min(before+len(work[i]),LIMIT),'Incorrect tick increment')
            if info['won'] or info['terminated'] or info['truncated'] or info['step_count']==LIMIT:
                final[i]=dict(info,initial=initial[i],terminal_reason=reason(info),eval_retry_count=attempts[i])
                active.remove(i)
    rows=[]
    for i,t in enumerate(trials):
        result=final[i]
        terminal(t,result)
        rows.append(dict(trial_id=t['trial_id'],trial_index=t['trial_index'],record_id=t['record_id'],
            task=t['task_name'],report_group=t['report_group'],repeat_index=t['repeat_index'],
            world_seed=t['world_seed'],reset_seed=t['reset_seed'],inference_seed=t['inference_seed'],
            status='invalid' if result.get('infra_error') else 'complete',success=result['won'],
            environment_action_steps=result['step_count'],inference_calls=calls[i],attempt_count=attempts[i]+1,
            invalid_action_calls=invalid[i],batch_wall_seconds=time.monotonic()-start,final_info=result))
    return rows


def worker(folder,plan,rank,engine,tokenizer,pool,save_batch,record_request,record_initial):
    from mcvla.rl.grow_io import get_decoder
    from vllm import SamplingParams
    decode=get_decoder()
    def generate(requests):
        inputs=[ec.policy_input(tokenizer,t['instruction'],img) for t,img,_,_ in requests]
        params=[SamplingParams(**sampling_kwargs(t,turn)) for t,_,turn,_ in requests]
        responses=engine.generate(inputs,params,use_tqdm=False)
        require(len(responses)==len(inputs),'Missing output')
        out=[]
        for (t,img,turn,retry),item,sp,r in zip(requests,inputs,params,responses):
            record_request(t,{'eval_retry_count':retry},turn,item,sp,r)
            out.append(decode(r.outputs[0].text))
        return out
    slots=[Slot(8*rank+i,folder,False) for i in range(8)]
    try:
        assigned=plan['trials'][rank::8]
        for j in range(0,len(assigned),8):
            save_batch(batch(assigned[j:j+8],slots,pool,generate,record_initial,folder))
    finally:
        list(pool.map(lambda s:s.close(),slots))


def probe():
    from concurrent.futures import ThreadPoolExecutor
    from transformers import AutoTokenizer
    from mcvla.rl.grow_io import get_decoder
    os.chdir(ec.OPENHA)
    trials=schedule(probe=True)['trials']
    decoder=get_decoder()
    tok=AutoTokenizer.from_pretrained(os.environ['GROW_MODEL'],trust_remote_code=True)
    chunks=[]
    for m in SELECTED:
        with (ec.ROOT/f'outputs/eval/ec_phase2_all/{m}/worker0/requests.jsonl').open() as f:
            chunks.append(decoder(json.loads(next(f))['output_text']))
    require(all(ok and len(c)==4 for c,ok in chunks),'Cannot decode recorded actions')
    def playback(items):
        # No model scores. Send three real decoded chunks, then idle to verify the 1000-tick cap.
        out=[]
        for t,img,turn,attempt in items:
            if turn==0:
                item=ec.policy_input(tok,t['instruction'],img)
                require(t['instruction'] in item['prompt'] and item['multi_modal_data']['image'].size==(640,360),
                        'Prompt smoke check')
            out.append(chunks[turn] if turn<len(chunks) else ([{}, {}, {}, {}],True))
        return out
    def initial(i,t,info):
        print('reset', t['trial_id'],info.get('rgb_std'),info.get('error_reason','')[-750:],flush=True)
    smoke=PRE/'smoke'
    smoke.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        slots=[Slot(72+j,smoke,True) for j in range(2)]
        try:
            rows=batch(trials,slots,pool,playback,initial,smoke)
        finally:
            list(pool.map(lambda s:s.close(),slots))
    for r in rows:
        print(r['task'],r['status'],r['environment_action_steps'],r['inference_calls'],flush=True)
        require(r['status']=='complete' and r['final_info']['initial']['rgb_std']>0
                and r['environment_action_steps']==1000 and r['inference_calls']==250,'Probe incomplete')
    write(PRE/'probe.json',dict(utc=ec.stamp(),non_scoring=True,models_loaded=0,recorded_action_chunks=3,
            ticks=1000,script=sha(Path(__file__).resolve()),sim=sha(SIM),engine=sha(JAR),rows=rows))


def group_stats(rows):
    by_id=defaultdict(list)
    for r in rows:
        by_id[r['record_id']].append(r)
    def avg(vals):
        return float(np.mean(vals)) if vals else None
    def equal(f):
        return avg([avg([f(r) for r in rr]) for rr in by_id.values()])
    rates=[avg([r['success'] for r in rr]) for rr in by_id.values()]
    return dict(records=len(by_id),retained_episodes=len(rows),ASR=avg(rates),task_std=float(np.std(rates)),
        Steps_success_pooled=avg([r['environment_action_steps'] for r in rows if r['success']]),
        FT_record=avg([any(r['success'] for r in rr) for rr in by_id.values()]),
        normalized_AUC_0_1000=equal(lambda r:int(r['success'])*(LIMIT-r['environment_action_steps'])/LIMIT),
        success_by_budget={str(b):equal(lambda r:r['success'] and r['environment_action_steps']<=b)
                           for b in (100,200,300,400,600,800,1000)})


def summarize(data):
    kept,mask=metrics.common_cohort(data)
    require(list(kept)==SELECTED,'Wrong comparisons')
    scores={}
    for m,d in kept.items():
        groups={g:group_stats([r for r in d.values() if r['report_group']==g]) for g in ('combat','harvest')}
        overall=group_stats(list(d.values()))
        require([s['records'] for s in groups.values()]==[200,100] and
            abs(overall['ASR']-(2*groups['combat']['ASR']+groups['harvest']['ASR'])/3)<1e-10
            and abs(overall['ASR']-overall['success_by_budget']['1000'])<1e-10,'Lost task or wrong aggregation')
        scores[m]=dict(groups=groups,overall=overall)
    return dict(models=scores,invalid=mask,retained_per_model=len(kept['GROW']),
          aggregation='equal tasks, 200 combat and 100 harvest',
          vs_GROW={m:metrics.comparison(kept['GROW'],kept[m]) for m in SELECTED[1:]})


def validate(plan):
    require(plan==schedule(),'Independent plan replay failed')
    expected=read(PRE/'source_hashes.json')
    require(expected['commit']==plan['upstream'],'Version')
    actual={str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    require(actual==expected['files'],'Source changed')
    receipt=read(PRE/'probe.json')
    require(receipt['non_scoring'] and receipt['engine']==sha(JAR) and receipt['sim']==sha(SIM),'Environment changed')
    cases=schedule(True)['trials']
    require(len(receipt['rows'])==2 and {t['trial_id'] for t in cases}.isdisjoint(
            t['trial_id'] for t in plan['trials']),'Unpaired or overlapping smoke')
    for t,row in zip(cases,receipt['rows']):
        terminal(t,row['final_info'])
        require(row['status']=='complete' and row['environment_action_steps']==1000 and
                row['inference_calls']==250 and row['trial_id']==t['trial_id'],'Smoke failed')
    require(read(PRE/'protocol_checks.json')['passed'],'CPU validation')


def test_protocol(plan):
    from concurrent.futures import ThreadPoolExecutor
    from tempfile import TemporaryDirectory
    import ec_dojo_sim as adapter
    from player1.evaluation.minestudio.minedojo_ported.scorer import MineDojoPortedScorer
    catalog={t.rollout_id:t.task for t in adapter.ledger()}
    def perform(threshold):
        cases=[plan['trials'][0],plan['trials'][600]]
        class Synthetic:
            def __init__(self,t):
                self.t=t
                self.n=0
            def rpc(self,op,arg):
                t=self.t
                key=t['goal']['objects'][0].split(':')[-1]
                def state(n):
                    if t['report_group']=='combat':
                        return dict(kill_entity={key:n})
                    return dict(inventory={'0':dict(type=key,quantity=n)})
                if op=='reset':
                    require(arg==t['trial_id'],'Changed retry')
                    self.n+=1
                    self.scorer=MineDojoPortedScorer(catalog[arg])
                    self.scorer.reset(state(2))
                    return None,dict(rollout_id=arg,task_id=t['task_name'],world_seed=t['world_seed'],
                        task_rng_seed=t['reset_seed'],plan_sha256=t['plan_sha256'],initial_tick=0,
                        initial_success=False,image_size=[864,480],initial_state=state(2),
                        initial_state_sha256=ec.signature(state(2)))
                if self.n<=threshold:
                    return None,dict(infra_error=True,error_reason='injected in synthetic test only')
                score=self.scorer.step(state(2+t['goal']['gte']))
                return None,dict(terminated=False,truncated=False,step_count=1,won=score.success,evaluation=score.to_dict())
        with TemporaryDirectory() as tmp,ThreadPoolExecutor(max_workers=2) as pool:
            out=batch(cases,[Synthetic(t) for t in cases],pool,lambda xs:[([{}]*4,True) for _ in xs],
                      lambda *a:None,Path(tmp))
        return [(r['status'],r['attempt_count'],r['success']) for r in out]
    require(perform(0)==[('complete',1,True)]*2 and perform(1)==[('complete',2,True)]*2
            and perform(2)==[('invalid',2,False)]*2,'Retry tests')
    require(len({t['inference_seed'] for t in plan['trials']})==COUNT and
            max(t['inference_seed'] for t in plan['trials'])-min(t['inference_seed'] for t in plan['trials'])<2394
            and sampling_kwargs(plan['trials'][-1],999)['seed']<2**31,'Sampling streams')
    return dict(utc=ec.stamp(),passed=True,checks=['native event thresholds for all 900 trials',
        'first tick success, one reset retry, two failures invalidate', 'seed ranges','1000 step horizon'])


if __name__=='__main__':
    if sys.argv[1:]==['probe']:
        probe()
    elif sys.argv[1:]==['prepare']:
        require(not (PRE/'acceptance.json').exists(),'Already registered')
        plan=schedule()
        write(PRE/'protocol_checks.json',test_protocol(plan))
        write(PRE/'plan.json',plan)
        print('Planned',plan['episodes_per_model'],plan['models'],plan['trials_sha256'])
    else:
        raise SystemExit('prepare | probe')

