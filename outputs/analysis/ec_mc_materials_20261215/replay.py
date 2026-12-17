"""CPU-only playback of existing MCU All zero action records, outside all evaluation directories.
Usage in this directory: bash replay.sh 0223_r1:e4,ec0 ...  (canonical trial suffix and arm).
No model inference. Only matching replays are eligible for publication as replays.
"""
from inventory import D, R
import hashlib,json,os,sys,traceback,time
from pathlib import Path
OUT=D/'work'/'replay'
OUT.mkdir(parents=True,exist_ok=True)
A=R/'outputs/eval/ec_phase2_all'
G=R/'third_party/GROW/third_party/OpenHA'
sys.path[:0]=[str(R/'scripts/eval'),str(G/'CrossAgent/MTRL')]
os.chdir(G)
os.environ.update(MCVLA_PAIRED_INIT='1',MCVLA_STRICT_EPISODE_BUDGET='1',
        MCVLA_INFRA_POLICY='exclude_group',MCVLA_HINT='',MCVLA_HISTORY='',MCVLA_DUMP_DIR='',
        MCVLA_SCHED='',MCVLA_SCHED_HINT='',MCVLA_FAULT_INJECTION_FILE='',
        GROW_TOKENIZER=str(R/'assets/models/GROW-b7d0a0b886b8'),
        MCVLA_RUN_TAG='mc_materials_'+str(os.getpid()))
import ec_all
from mcvla.rl.grow_env import GrowEnvCore,grow_projection,_jsonable
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['PYTHONHASHSEED']=='0' and os.environ['MINESTUDIO_GPU_RENDER']=='0'
plan=json.load(open(A/'preparation/plan.json'))
assert ec_all.signature(plan['trials'])==plan['trials_sha256']
trials={q['trial_id'].split('_',1)[-1]:q for q in plan['trials']}
def get(t,arm):
    assert arm in ('e4','e4b','ec0','ec1','GROW')
    needle=t['trial_id'].encode()
    def select(path):
        with open(path,'rb') as f:
            for line in f:
                if needle in line:
                    rec=json.loads(line)
                    if rec['trial_id']==t['trial_id']:yield rec
    hits=[(p,r) for p in sorted((A/arm).glob('worker*/results.jsonl')) for r in select(p)]
    (p,res),=hits
    assert res['status']=='complete' and res['attempt_count']==1 and res['invalid_action_calls']==0
    assert (res['reset_seed'],res['inference_seed'])==(t['reset_seed'],t['inference_seed'])
    req=p.parent/'requests.jsonl'
    rows=list(select(req))
    assert len(rows)==res['inference_calls']
    for i,r in enumerate(rows):
        assert r['turn']==i and r['attempt']==0 and r['sampling_seed']==ec_all.request_seed(t,i)
    return p,res,[r['output_text'] for r in rows]
def play(tid,arm):
    t=trials[tid]
    out=OUT/tid/arm
    if (out/'check.json').is_file():
        print('Exists',tid,arm,flush=True);return
    p,res,texts=get(t,arm)
    info0=res['final_info']
    print('Starting',tid,arm,t['task_name'],len(texts),flush=True)
    actions,ok=grow_projection(texts)
    assert all(ok) and len(actions)==len(texts)
    out.mkdir(exist_ok=True,parents=True)
    core=GrowEnvCore(0)
    try:
        tic=time.monotonic()
        pixels,info=core.reset(dict(task_name=t['task_name'],seed=t['reset_seed'],max_steps=600,reset_jitter=0,split='visualization'))
        ec_all.init_accept(t,info)
        print('Init',tid,arm,info['initial_state_sha256']==info0['initial_state_sha256'],pixels.shape,flush=True)
        core._dump=out
        core.dump_attempt=0
        core._dump_strict=True
        core._save_frame(pixels,0)
        for i,action in enumerate(actions):
            pixels,rew,done,info=core.step(action)
            if done:break
        original_ms=info0['ms_traj']['ms']
        ms=(info.get('ms_traj') or {}).get('ms',[])
        checks={k:info.get(k)==info0[k] for k in ['task_config_sha256','initial_state_sha256','effective_reset_seed','won','step_count','terminal_reason','phase_traj','ms_traj','stage','phi_traj']}
        checks['calls']=i+1==len(texts)
        checks['done']=bool(done)
        checks['dumps']=all((out/f't{j:03d}.jpg').is_file() for j in range(i+2))
        if done:ec_all.terminal_accept(t,info)
        checks['actions']=done and json.load(open(out/'meta.json'))['actions']==texts
        checks['gui_states']=all(info.get('stage',{}).get(k)==info0['stage'].get(k) for k in ['gui','rb','ws'])
        report=dict(source='MCU All zero / logged actions replayed in MineStudio on CPU',trial_id=t['trial_id'],task=t['task_name'],model=arm,
          results=str(p.relative_to(R)),requests=str((p.parent/'requests.jsonl').relative_to(R)),reset=t['reset_seed'],inference=t['inference_seed'],seen=res['seen_in_current_rl_pool'],
          calls=len(texts),steps=res['environment_action_steps'],won=res['success'],observed_steps=core.step_count,observed_won=bool(core.won),
          cfg=info0['task_config_sha256'],init=info0['initial_state_sha256'],action_list_sha256=ec_all.signature(texts),check=checks,
          different_ms=[j for j,(a,b) in enumerate(zip(original_ms,ms)) if a!=b],elapsed=round(time.monotonic()-tic,2))
        ec_all.write(out/'check.json',_jsonable(report))
        print('Checked',tid,arm,core.step_count,'ms diff',len(report['different_ms']),'mismatches',[k for k,v in checks.items() if not v],report['elapsed'],flush=True)
    finally:core.close()
if __name__=='__main__':
    for arg in sys.argv[1:]:
        tid,arms=arg.split(':')
        for arm in arms.split(','): play(tid,arm)

