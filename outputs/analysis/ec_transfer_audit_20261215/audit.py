"""CPU-only audit. Read raw dev, training and existing MCU All analysis. Run from repository root."""
from pathlib import Path
from collections import defaultdict, Counter
import sys, csv, json, hashlib, itertools
import numpy as np
D = Path(__file__).resolve().parent
R=D.parents[2]
RUN=R/'outputs/rl_runs'
sys.path.insert(0,str(R/'scripts/analysis'))
import paper_metrics_phase2 as pm
def load(p):
    return json.loads(p.read_text())
def save(n,values):
    with (D/f'{n}.csv').open('w') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(values[0]))
        wr.writeheader()
        wr.writerows(values)
def pct(x):
    return round(100*float(np.mean(x)),4) if len(x) else None
def ci(x):
    a=np.array(x,float)
    rng=np.random.default_rng(20261215)
    return [round(v,4) for v in 100*np.quantile(a[rng.integers(len(a),size=(10000,len(a)))].mean(axis=1),[.025,.975])]
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open() as fp:return list(csv.DictReader(fp))
def bootstrap(rows):
    return ci([r['gain']/8 for r in rows])
category=load(R/'configs/atlas_meta.json')['category']
dev=set(load(R/'configs/clean_test_tasks.json'))
pool=set(load(R/'configs/ec_train_pool_tasks.json'))
trained=set(load(R/'configs/clean_eval_trained_tasks.json'))
assert not dev&pool
targets=sorted(t for t in dev | trained if category[t]=='smelt')
assert len(targets)==35 and len(set(targets)&dev)==17 and len(set(targets)&pool)==18
models=['e4','e4b','ec0','ec1']
raw={m:pm.load(m,category,dev|trained) for m in models}
ids=sorted(k for k in raw['e4'] if k[0] in targets)
assert len(ids)==280 and all(k in raw[m] and raw[m][k]['fam']=='smelt' and not pm.invalid_episode(raw[m][k]) for k in ids for m in models)
for t in targets:
    assert sum(k[0]==t for k in ids)==8
out=[]; sm=[]; per=[]; sft=[]; diag=[]
for m in ['ec0','ec1']:
    for stage in range(1,7):
        mp=load(R/f'outputs/sft/{m}_s{stage}_data.jsonl.summary.json')['per_task']
        trained_m={t for t,v in mp.items() if v['selected_rows']>0}
        assert not trained_m & dev and trained_m<=pool
        sft.append(dict(model=m,stage=stage,all_tasks=len(trained_m),dev_hits=len(trained_m&dev),smelt_pool_names=len(trained_m&set(targets)),smelt_train_rows=sum(v['selected_rows'] for t,v in mp.items() if t in targets)))
save('sft_presence',sft)
for t in targets:
    ks=[k for k in ids if k[0]==t]
    hits={m:sum(raw[m][k]['won'] for k in ks) for m in models}
    same=sum(len({raw[m][k]['initial_state_sha256'] for m in models})==1 for k in ks)
    d=[(hits['ec0']-hits['e4']), (hits['ec1']-hits['e4b'])]
    per.append(dict(task=t,subset='heldout' if t in dev else 'in_pool',**hits,seq0_diff=d[0],seq1_diff=d[1],avg_diff_pp=100*sum(d)/16,matched_trials=same))
for subset in ['heldout','in_pool','all']:
    sel=[q for q in per if q['subset']==subset or subset=='all']
    for label,aa,bb in [('0',['e4'],['ec0']),('1',['e4b'],['ec1']),('both',['e4','e4b'],['ec0','ec1'])]:
        base=np.array([np.mean([q[x] for x in aa])/8 for q in sel])
        exp=np.array([np.mean([q[x] for x in bb])/8 for q in sel])
        delta=exp-base
        lo,hi=ci(delta)
        sm.append(dict(sequence=label,subset=subset,tasks=len(sel),RL=pct(base),EC=pct(exp),gain=pct(delta),ci_low=lo,ci_high=hi,w=int(sum(delta>0)),ties=int(sum(delta==0)),l=int(sum(delta<0))))
    for m in models:
        rows=[raw[m][k] for k in ids if k[0] in {q['task'] for q in sel}]
        fail=[x for x in rows if not x['won']]
        assert all(len(x['stage']['gui'])==len(x['stage']['ws'])==len(x['ms'])==x['turns']+1 for x in rows)
        diag.append(dict(model=m,subset=subset,n=len(rows),fail=len(fail),other_gui_any=sum('1' in x['stage']['ws'] for x in rows),other_gui_on_failed=sum('1' in x['stage']['ws'] for x in fail),other_gui_fail_pct=pct(['1' in x['stage']['ws'] for x in fail]),other_gui_pct=pct(['1' in x['stage']['ws'] for x in rows]),loaded_any=pct([any(y in (4,5,6) for y in x['ms']) for x in rows]),output_visible=pct([6 in x['ms'] for x in rows]),success=pct([x['won'] for x in rows]),success_mean_steps=round(np.mean([x['steps'] for x in rows if x['won']]),2)))
save('smelt_by_task',per)
save('smelt',sm)
save('smelt_diagnostics',diag)
print('tasks',sm)
print('matched',Counter(v['matched_trials'] for v in per))
print('diag',diag[-4:])
# Select first task alphabetically among held-out smelting targets for which all
# eight seeds match on initial state and config across all four checkpoints.
eligible=[q['task'] for q in per if q['subset']=='heldout' and q['matched_trials']==8]
t=min(eligible)
print('eligible',eligible)
panel=[]
for k in ids:
    if k[0]!=t:continue
    assert len({raw[m][k]['initial_state_sha256'] for m in models})==1
    assert len({raw[m][k]['task_config_sha256'] for m in models})==1
    for m in models:
        x=raw[m][k]
        assert not x['hinted']
        panel.append(dict(task=t,seed=k[1],model=m,config=x['task_config_sha256'],initial=x['initial_state_sha256'],steps=x['steps'],turns=x['turns'],won=int(x['won']),ms=''.join(str(i) for i in x['ms']),gui=x['stage']['gui'],wrong_station=x['stage']['ws']))
save('first_eligible_heldout',panel)
d=R/'outputs/analysis/ec_eval_review_20261214T1431Z'
for suite in ['zero','hard']:
    bad={v.rsplit('_r',1)[0] for v in load(d/'checked_scores.json')['masks'][suite]['trial_ids']}
    xs=[r for r in read(d/f'{suite}_tasks.csv') if r['record'] not in bad]
    for group in ['per_record','macro']:
        for tag,mm in [('e4',['e4']),('ec0',['ec0']),('e4b',['e4b']),('ec1',['ec1']),('RL150',['e4','e4b']),('EC150',['ec0','ec1'])]:
            buckets=[[q for q in xs if q['group']==g] for g in ['collection','gui','combat']] if group=='macro' else [xs]
            rates=[pct([np.mean([int(round(float(q[m])*3)>=h) for q in recs]) for recs in buckets for m in mm]) for h in (1,2,3)]
            out.append(dict(suite=suite,weighting=group,model=tag,records=len(xs),any=rates[0],at_least_two=rates[1],all_three=rates[2]))
save('all_repeat',out)

clean={k for k in ids if len({raw[m][k]['initial_state_sha256'] for m in models})==1}
difference=Counter()
for k in ids:
    assert len({raw[m][k]['task_config_sha256'] for m in models})==1
    assert len({raw[m][k]['effective_reset_seed'] for m in models})==1
    for attr in raw['e4'][k]['initial_state']:
        if len({str(raw[m][k]['initial_state'][attr]) for m in models})>1:
            difference[attr]+=1
    for attr in raw['e4'][k]['initial_state']['player_pos']:
        if len({str(raw[m][k]['initial_state']['player_pos'][attr]) for m in models})>1:
            difference[attr]+=1
print('initial hash matches',len(clean),difference)
sensitive=[]
for subset in ['heldout','in_pool','all']:
    ex=[q['task'] for q in per if q['subset']==subset or subset=='all']
    calc=np.array([[np.mean([raw[m][k]['won'] for k in clean if k[0]==t]) for t in ex] for m in models])
    est=np.array([calc[:2].mean(axis=0),calc[2:].mean(axis=0)])
    changes=est[1]-est[0]
    lo,hi=ci(changes)
    sensitive.append(dict(subset=subset,n_tasks=len(ex),valid=sum(k[0] in ex for k in clean),RL=pct(est[0]),EC=pct(est[1]),gain=pct(changes),lo=lo,hi=hi))
save('same_start',sensitive)
print('sensitivity',sensitive)
# Original same-seed training observations for potential side-by-side illustration.
def small(ds):
    ret={}
    for d in ds:
        for q in map(json.loads,(RUN/d/'episodes.jsonl').open()):
            if q['split']=='train' and q['fam']=='smelt' and q['round']>=125 and not q['excluded_from_update']:
                key=(q['round'],q['task'],q['env_id'],q['seed'])
                assert key not in ret
                ret[key]=q
    return ret
aa,bb=small(['e4b']),small(['ec1s6'])
cand=[]
for key in sorted(aa.keys()&bb.keys()):
    rn,tid,en,seed=key
    d=tid.replace(':','__')+f"_r{rn:04d}_e{en:04d}_s{seed}"
    a=RUN/'e4b_frames'/d
    b=RUN/'ec1_frames'/d
    p=aa[key]
    q=bb[key]
    if not all((f/'meta.json').exists() and (f/'t000.jpg').exists() for f in [a,b]):continue
    firstA=digest(a/'t000.jpg'); firstB=digest(b/'t000.jpg')
    cand.append(dict(task=tid,round=rn,env=en,seed=seed,RL=p['won'],EC=q['won'],RL_steps=p['steps'],EC_steps=q['steps'],initial_hash_equal=(p['initial_state_sha256']==q['initial_state_sha256']),image_hash_equal=firstA==firstB,RL_image_sha=firstA,EC_image_sha=firstB,RL_dir=str(a.relative_to(R)),EC_dir=str(b.relative_to(R))))
if cand:
    save('training_pairs_last_stage',cand)
    print('training last stage',len(cand),Counter((q['initial_hash_equal'],q['image_hash_equal']) for q in cand))
print('episode counts',[(m,sum(q['won'] for q in panel if q['model']==m)) for m in models])

